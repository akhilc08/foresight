"""Deal or No Deal (Lewis et al. 2017) item pools / private valuations, with a structured alternating-offers protocol.
An offer is always the vector of items the *receiving side* would get, from that side's point of view ("mine").
Protocol: N messages max. At t=0 the starter must offer. At t>=1 the actor accepts the standing offer or counteroffers.
At t=N-1 a counteroffer ends the game with no deal (= reject). No deal -> 0 for both."""
import itertools, os, re, random, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ITEMS = ("book", "hat", "ball")
N_TURNS = 6


def load_scenarios(path=os.path.join(HERE, "data", "train.txt")):
    """Unique (counts, values_A, values_B) triples from FAIR's end-to-end-negotiator train.txt, split by hash."""
    S = set()
    for line in open(path):
        a = list(map(int, re.search(r"<input> (.*?) </input>", line).group(1).split()))
        b = list(map(int, re.search(r"<partner_input> (.*?) </partner_input>", line).group(1).split()))
        S.add((tuple(a[0::2]), tuple(a[1::2]), tuple(b[1::2])))
    out = {"train": [], "val": [], "test": []}
    for s in sorted(S):
        h = zlib.crc32(repr(s).encode()) % 10
        out["train" if h < 7 else "val" if h < 8 else "test"].append(s)
    return out


def val(v, g):
    return sum(a * b for a, b in zip(v, g))


def all_offers(c):
    return [tuple(x) for x in itertools.product(*[range(k + 1) for k in c])]


def comp(c, g):
    return tuple(a - b for a, b in zip(c, g))


def fmt_items(g):
    return ", ".join(f"{n} {ITEMS[i]}{'s' if n != 1 else ''}" for i, n in enumerate(g))


def play(agent_a, agent_b, scen, starter=0, N=N_TURNS, log=None):
    """agents: callable(obs)->('accept',) | ('offer', keep_vec). obs = dict(c, v, t, N, hist[(who, mine_vec)]).
    Returns dict with deal (bool), alloc_a, score_a, score_b, turns."""
    c, va, vb = scen
    agents, vals = (agent_a, agent_b), (va, vb)
    hist = []  # (actor_idx, keep_vec_of_actor)
    for t in range(N):
        me = (starter + t) % 2
        obs = {"c": c, "v": vals[me], "t": t, "N": N,
               "hist": [("me" if w == me else "them", k if w == me else comp(c, k)) for w, k in hist]}
        act = agents[me](obs)
        if log is not None:
            log.append({"t": t, "actor": me, "obs": obs, "act": act})
        if act[0] == "accept" and t > 0:
            w, k = hist[-1]
            ga = k if w == 0 else comp(c, k)
            return {"deal": True, "alloc_a": ga, "score_a": val(va, ga), "score_b": val(vb, comp(c, ga)), "turns": t + 1}
        if t == N - 1 or act[0] != "offer":
            break
        keep = tuple(max(0, min(int(x), m)) for x, m in zip(act[1], c))
        hist.append((me, keep))
    return {"deal": False, "alloc_a": None, "score_a": 0, "score_b": 0, "turns": len(hist) + 1}


def episode_rng(seed, *tags):
    return random.Random(zlib.crc32(repr((seed,) + tags).encode()))
