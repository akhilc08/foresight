"""Opponent population. Rule-based: time-dependent (boulware / linear / conceder), greedy-threshold, random,
tit-for-tat (held out), deadline hardliner (held out). Plus a held-out local LLM negotiator served by vLLM."""
import json, re, urllib.request
from env import all_offers, val, comp, fmt_items, ITEMS

TRAIN_TYPES = ("boulware", "linear", "conceder", "greedy", "random")
HELDOUT_TYPES = ("tft", "deadline")


def _pick(rng, ks):
    return ks[rng.randrange(len(ks))]


def _closest_above(rng, obs, target):
    ks = [k for k in all_offers(obs["c"]) if val(obs["v"], k) >= target - 1e-9]
    m = min(val(obs["v"], k) for k in ks)
    return _pick(rng, [k for k in ks if val(obs["v"], k) == m])


def _standing(obs):
    return val(obs["v"], obs["hist"][-1][1]) if obs["hist"] else None


class TimeDep:
    def __init__(self, rng, e):
        self.rng, self.e, self.R = rng, e, rng.uniform(3, 6)

    def __call__(self, obs):
        t, N, u = obs["t"], obs["N"], _standing(obs)
        target = 10 - (10 - self.R) * (t / (N - 1)) ** (1 / self.e)
        if u is not None and (u >= target or (t == N - 1 and u >= self.R)):
            return ("accept",)
        return ("offer", _closest_above(self.rng, obs, target))


class Greedy:
    def __init__(self, rng):
        self.rng, self.th = rng, rng.choice([5, 6, 7])

    def __call__(self, obs):
        u = _standing(obs)
        if u is not None and u >= self.th:
            return ("accept",)
        ks = [k for k in all_offers(obs["c"]) if val(obs["v"], k) >= min(10, self.th + 2)]
        return ("offer", _pick(self.rng, ks))


class Rand:
    def __init__(self, rng):
        self.rng = rng

    def __call__(self, obs):
        u = _standing(obs)
        if u is not None and u >= 1 and self.rng.random() < (0.5 if obs["t"] == obs["N"] - 1 else 0.25):
            return ("accept",)
        return ("offer", _pick(self.rng, [k for k in all_offers(obs["c"]) if val(obs["v"], k) >= 1]))


class TFT:
    """Relative tit-for-tat in own utility: concede by as much as the other side's last concession (>=0)."""
    def __init__(self, rng):
        self.rng, self.R, self.demand = rng, rng.uniform(3, 6), 10.0

    def __call__(self, obs):
        u = _standing(obs)
        theirs = [val(obs["v"], g) for w, g in obs["hist"] if w == "them"]
        if len(theirs) >= 2:
            self.demand = max(self.R, self.demand - max(0, theirs[-1] - theirs[-2]) - self.rng.choice([0, 0, 1]))
        if u is not None and (u >= self.demand or (obs["t"] == obs["N"] - 1 and u >= self.R)):
            return ("accept",)
        return ("offer", _closest_above(self.rng, obs, self.demand))


class Deadline:
    def __init__(self, rng):
        self.rng, self.R = rng, rng.uniform(2, 4)

    def __call__(self, obs):
        u, late = _standing(obs), obs["t"] >= obs["N"] - 3
        if u is not None and (u >= 9 or (late and u >= self.R)):
            return ("accept",)
        lo = 5 if late else 9
        return ("offer", _pick(self.rng, [k for k in all_offers(obs["c"]) if val(obs["v"], k) >= lo]))


def make(kind, rng):
    if kind == "boulware":
        return TimeDep(rng, rng.uniform(0.1, 0.4))
    if kind == "linear":
        return TimeDep(rng, rng.uniform(0.8, 1.25))
    if kind == "conceder":
        return TimeDep(rng, rng.uniform(1.5, 3.0))
    return {"greedy": Greedy, "random": Rand, "tft": TFT, "deadline": Deadline}[kind](rng)


# ---------------- held-out LLM negotiator (local vLLM OpenAI-compatible server) ----------------
LLM_URL = "http://127.0.0.1:8000/v1/chat/completions"
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SYS = ("You are a negotiator dividing a pool of items with another person. You want to maximize your own points. "
       "Reply with JSON only.")


def llm_prompt(obs):
    c, v, t, N = obs["c"], obs["v"], obs["t"], obs["N"]
    vs = ", ".join(f"{ITEMS[i]}={v[i]}" for i in range(3))
    lines = [f"The pool contains {fmt_items(c)}.",
             f"Your private point values per item: {vs} (all items together are worth 10 points to you). "
             "The other side has different, hidden values that also total 10.",
             f"Rules: the two of you alternate messages. Each offer states which items the offering side KEEPS; the other side "
             f"gets the rest. On your turn you either ACCEPT the other side's latest offer or make a counteroffer. There are at "
             f"most {N} messages in total; if no offer is accepted, both sides get 0 points.", "", "History:"]
    for i, (w, g) in enumerate(obs["hist"]):
        if w == "them":
            lines.append(f"Message {i + 1} (other side): they keep {fmt_items(comp(c, g))}; you would get {fmt_items(g)} "
                         f"(worth {val(v, g)} points to you).")
        else:
            lines.append(f"Message {i + 1} (you): you keep {fmt_items(g)} (worth {val(v, g)} points to you).")
    if not obs["hist"]:
        lines.append("(none, you make the first offer)")
    lines.append(f"\nThis is message {t + 1} of {N}.")
    if t == N - 1:
        lines.append("This is the LAST message: if you do not accept, the negotiation ends with no deal and 0 points for both.")
    lines.append("Think briefly in \"reason\" (what each option is worth to you, what the other side seems to want), then "
                 "decide. Reply with JSON only: {\"reason\": \"...\", \"action\": \"offer\", \"keep\": {\"books\": n, "
                 "\"hats\": n, \"balls\": n}}" + ("." if t == 0 else " or {\"reason\": \"...\", \"action\": \"accept\"}.") +
                 " \"keep\" is how many of each item YOU keep.")
    return "\n".join(lines)


SCHEMA = {"type": "object", "required": ["reason", "action"], "properties": {
    "reason": {"type": "string", "maxLength": 400}, "action": {"enum": ["accept", "offer"]},
    "keep": {"type": "object", "required": ["books", "hats", "balls"],
             "properties": {k: {"type": "integer", "minimum": 0, "maximum": 4} for k in ("books", "hats", "balls")}}}}


def parse_llm(txt, obs):
    m = re.search(r"\{.*\}", txt, re.S)
    try:
        d = json.loads(m.group(0))
        if str(d.get("action", "")).lower() == "accept" and obs["t"] > 0:
            return ("accept",)
        k = tuple(int(d["keep"][n]) for n in ("books", "hats", "balls"))
        if len(k) == 3 and all(0 <= a <= b for a, b in zip(k, obs["c"])):
            return ("offer", k)
    except Exception:
        pass
    return None


class LLMOpp:
    stats = {"calls": 0, "parse_fail": 0}

    def __init__(self, rng, temperature=0.7):
        self.rng, self.temp = rng, temperature

    def __call__(self, obs):
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": llm_prompt(obs)}]
        for attempt in range(3):
            body = {"model": LLM_MODEL, "messages": msgs, "temperature": self.temp, "max_tokens": 200,
                    "structured_outputs": {"json": SCHEMA},
                    "seed": self.rng.randrange(2 ** 31)}
            req = urllib.request.Request(LLM_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
            txt = json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
            LLMOpp.stats["calls"] += 1
            a = parse_llm(txt, obs)
            if a is not None:
                return a
            LLMOpp.stats["parse_fail"] += 1
        # fallback after 3 unparseable replies: repeat own last offer, else keep everything
        mine = [g for w, g in obs["hist"] if w == "me"]
        return ("offer", mine[-1] if mine else tuple(obs["c"]))
