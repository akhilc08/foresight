"""Opponent-response forecasting: candidate replies to our offer, text state, forecasters (uniform / heuristic / Laya)
and calibration metrics. A query is (obs, x): our observation at our turn t and the offer x (what WE would get).
The opponent replies at t+1 with one of the candidates; that distribution is the search's transition model."""
import itertools, math
import numpy as np
from env import val, comp, ITEMS, all_offers

def _ok(c, g):
    return all(0 <= a <= b for a, b in zip(g, c))


def cands(obs, x):
    """Candidate replies from public info only: accept, then one 'counter' per achievable value level u to US (the
    counter's representative offer is the one with value u closest in L1 to their last offer, or to 'they keep all'),
    or [accept, reject] when their reply is the last message.  Coverage of the opponent's actual reply is 100%."""
    c, t, N = obs["c"], obs["t"], obs["N"]
    if t + 1 >= N - 1:
        return [("accept",), ("reject",)]
    theirs = [g for w, g in obs["hist"] if w == "them"]
    anchor = theirs[-1] if theirs else (0, 0, 0)
    rep = {}
    for g in all_offers(c):
        u, key = val(obs["v"], g), (sum(abs(a - b) for a, b in zip(g, anchor)), g)
        if u not in rep or key < rep[u][0]:
            rep[u] = (key, g)
    return [("accept",)] + [("counter", rep[u][1], u) for u in sorted(rep)]


def label(obs, x, act):
    """Index of the opponent's actual reply `act` (opponent's ('accept',)|('offer', keep)) in cands(obs, x)."""
    cs = cands(obs, x)
    if act[0] == "accept":
        return 0
    if cs[-1] == ("reject",):
        return 1
    u = val(obs["v"], comp(obs["c"], act[1]))
    return [i for i, cn in enumerate(cs) if cn[0] == "counter" and cn[2] == u][0]


def _items(g):
    return ", ".join(f"{n} {ITEMS[i]}{'s' if n != 1 else ''}" for i, n in enumerate(g))


def cand_text(obs, cnd):
    if cnd[0] == "accept":
        return "accept our offer"
    if cnd[0] == "reject":
        return "reject (no deal)"
    return f"counteroffer worth {cnd[2]} pts to us"


def state_text(obs, x):
    c, v, t, N = obs["c"], obs["v"], obs["t"], obs["N"]
    L = [f"Pool: {_items(c)}. Our values: " + ", ".join(f"{ITEMS[i]} {v[i]}" for i in range(3)) +
         " (total 10; their values are hidden and also total 10).",
         f"Their reply will be message {t + 2} of {N}" + (" (the last one: no counteroffer possible)." if t + 2 == N else ".")]
    for i, (w, g) in enumerate(obs["hist"]):
        L.append(f"{i + 1}. {'Them' if w == 'them' else 'Us'}: we get {_items(g)} ({val(v, g)} pts), they get {_items(comp(c, g))}.")
    L.append(f"{t + 1}. Us (now): we get {_items(x)} ({val(v, x)} pts), they get {_items(comp(c, x))}.")
    return "\n".join(L)


# ---------------- forecasters: predict(list[(obs, x)]) -> list[np.array of log-probs over cands] ----------------
class Uniform:
    name = "uniform"

    def predict(self, qs):
        return [np.full(len(cands(o, x)), -math.log(len(cands(o, x)))) for o, x in qs]


def _vals(c, v):
    return [w for w in itertools.product(range(11), repeat=3) if val(c, w) == 10 and all(a > 0 or b > 0 for a, b in zip(v, w))]


class Heuristic:
    """Hand-built model: Bayesian posterior over the opponent's valuation (from its past offers, softmax-rational), a
    linearly decreasing aspiration, logistic acceptance, counters (value buckets) near the aspiration."""
    name = "heuristic"

    def __init__(self, beta=0.6, k_acc=1.2, k_ctr=0.6):
        self.beta, self.k_acc, self.k_ctr, self._cache = beta, k_acc, k_ctr, {}

    def _post(self, obs):
        key = (obs["c"], obs["v"], tuple(g for w, g in obs["hist"] if w == "them"))
        if key not in self._cache:
            c = obs["c"]
            W = _vals(c, obs["v"])
            offers = list(itertools.product(*[range(k + 1) for k in c]))
            lp = np.zeros(len(W))
            for g in key[2]:
                k = comp(c, g)
                for i, w in enumerate(W):
                    z = np.array([val(w, o) for o in offers]) * self.beta
                    lp[i] += self.beta * val(w, k) - (z.max() + np.log(np.exp(z - z.max()).sum()))
            p = np.exp(lp - lp.max())
            self._cache[key] = (W, p / p.sum())
        return self._cache[key]

    def predict(self, qs):
        out = []
        for obs, x in qs:
            W, pw = self._post(obs)
            c, t1, N = obs["c"], obs["t"] + 1, obs["N"]
            tau = 8.5 - 4.0 * t1 / (N - 1)
            ux = np.array([val(w, comp(c, x)) for w in W])
            pacc = float(pw @ (1 / (1 + np.exp(-self.k_acc * (ux - tau)))))
            cs = cands(obs, x)
            if cs[-1] == ("reject",):
                p = np.array([pacc, 1 - pacc])
            else:
                offs = all_offers(c)
                uo = np.array([[val(w, comp(c, g)) for g in offs] for w in W])  # opp value of each counter
                sc_g = pw @ np.exp(-self.k_ctr * np.abs(uo - tau))
                ours = np.array([val(obs["v"], g) for g in offs])
                sc = np.array([sc_g[ours == cn[2]].sum() for cn in cs[1:]])
                p = np.concatenate([[pacc], (1 - pacc) * sc / sc.sum()])
            out.append(np.log(np.clip(p, 1e-6, 1)) - np.log(np.clip(p, 1e-6, 1).sum()))
        return out


class Laya:
    name = "laya"

    def __init__(self, path=None, device="cuda", bs=32):
        import laya_util as U
        self.U, self.ag, self.bs = U, U.load(path, device=device), bs

    def items(self, qs):
        its = []
        for obs, x in qs:
            crit = {f"o{k}": cand_text(obs, cn) for k, cn in enumerate(cands(obs, x))}
            its.append(self.U.encode(self.ag, state_text(obs, x), "choice", self.U.Q_OPP, crit, max_len=512, head_max_len=288))
        return its

    def predict(self, qs):
        lg = self.U.predict_logits(self.ag, self.items(qs), bs=self.bs)
        return [l - (l.max() + np.log(np.exp(l - l.max()).sum())) for l in lg]


class Tempered:
    """Wraps a forecaster with a temperature on its log-probs (fit on validation)."""
    def __init__(self, base, T):
        self.base, self.T, self.name = base, T, base.name

    def predict(self, qs):
        out = []
        for l in self.base.predict(qs):
            z = l / self.T
            out.append(z - (z.max() + np.log(np.exp(z - z.max()).sum())))
        return out


# ---------------- metrics ----------------
def metrics(logps, ys, T=1.0):
    P = []
    for l in logps:
        z = np.asarray(l) / T
        z = np.exp(z - z.max())
        P.append(z / z.sum())
    conf = np.array([p.max() for p in P])
    hit = np.array([int(np.argmax(p) == y) for p, y in zip(P, ys)])
    nll = float(np.mean([-np.log(max(p[y], 1e-9)) for p, y in zip(P, ys)]))
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(hit[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    return {"n": len(ys), "acc": float(hit.mean()), "nll": nll, "ece": float(ece)}


def fit_T(logps, ys):
    grid = np.exp(np.linspace(np.log(0.2), np.log(5), 81))
    return float(min(grid, key=lambda T: metrics(logps, ys, T)["nll"]))


class Oracle:
    """Privileged ceiling (not a forecaster we could deploy): queries S copies of the TRUE opponent object (its hidden
    values and internal state, fresh tie-break RNG per copy) on the hypothetical position.  Equivalent to having an
    exact game engine + opponent simulator.  Rule-based opponents only."""
    name = "oracle"

    def __init__(self, opp, v_opp, S=16):
        self.opp, self.v, self.S = opp, v_opp, S

    def predict(self, qs):
        import copy, random
        out = []
        for obs, x in qs:
            c = obs["c"]
            o = {"c": c, "v": self.v, "t": obs["t"] + 1, "N": obs["N"],
                 "hist": [("them" if w == "me" else "me", comp(c, g)) for w, g in obs["hist"]] + [("them", comp(c, x))]}
            cnt = np.full(len(cands(obs, x)), 1e-3)
            for s in range(self.S):
                cp = copy.deepcopy(self.opp)
                cp.rng = random.Random(s)
                cnt[label(obs, x, cp(o))] += 1
            out.append(np.log(cnt / cnt.sum()))
        return out
