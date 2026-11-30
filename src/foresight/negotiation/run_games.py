"""Play cells (our agent x opponent type) on test scenarios with paired seeds (episode i of every cell uses the same
scenario, orientation, starter and opponent parameters/RNG seed).  Appends one JSON line per episode.
usage: run_games.py AGENTS OPPS N OUT [THREADS]
AGENTS comma list of  search:<uniform|heuristic|laya|oracle>:<depth>  |  rule:<boulware|linear|conceder|tft>"""
import sys, json, os, time, threading
from concurrent.futures import ThreadPoolExecutor
import env as E, opponents as O
from search import SearchAgent
import forecast as F

LAYA_CKPT = os.environ.get("LAYA_CKPT", "ckpt/laya_negot.pt")
TEMPS = json.load(open("data/temps.json")) if os.path.exists("data/temps.json") else {}
K, M = int(os.environ.get("K", 3)), int(os.environ.get("M", 2))
_lock = threading.Lock()


class Locked:
    def __init__(self, fc):
        self.fc, self.name = fc, fc.name

    def predict(self, qs):
        with _lock:
            return self.fc.predict(qs)


_FC = {}


_init_lock = threading.Lock()


def forecaster(name):
    with _init_lock:
        return _forecaster(name)


def _forecaster(name):
    if name not in _FC:
        base = {"uniform": F.Uniform, "heuristic": F.Heuristic}.get(name)
        base = base() if base else F.Laya(LAYA_CKPT, bs=int(os.environ.get("LAYA_BS", 32)))
        _FC[name] = Locked(F.Tempered(base, TEMPS.get(name, 1.0)))
    return _FC[name]


def make_agent(spec, rng, opp=None, v_opp=None):
    p = spec.split(":")
    if p[0] == "rule":
        return O.make(p[1], rng)
    if p[1] == "oracle":
        return SearchAgent(F.Oracle(opp, v_opp), int(p[2]), K, M)
    return SearchAgent(forecaster(p[1]), int(p[2]), K, M)


def episode(spec, kind, i, seed=12345):
    rng = E.episode_rng(seed, "game", kind, i)
    pool = E.load_scenarios.cache["test"]
    scen = rng.choice(pool)
    if rng.random() < 0.5:
        scen = (scen[0], scen[2], scen[1])
    starter = rng.randrange(2)
    opp_rng = E.episode_rng(seed, "opp", kind, i)
    opp = O.LLMOpp(opp_rng) if kind == "llm" else O.make(kind, opp_rng)
    if kind == "llm" and ":oracle:" in spec:
        return None
    us = make_agent(spec, E.episode_rng(seed, "us", kind, i), opp, scen[2])
    t0 = time.time()
    r = E.play(us, opp, scen, starter=starter)
    r.update(agent=spec, opp=kind, i=i, sec=round(time.time() - t0, 3), calls=getattr(us, "calls", 0),
             decisions=getattr(us, "decisions", 0), alloc_a=list(r["alloc_a"]) if r["alloc_a"] else None)
    return r


def main():
    specs, opps, n, out = sys.argv[1].split(","), sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4]
    threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    E.load_scenarios.cache = E.load_scenarios()
    done = set()
    if os.path.exists(out):
        for l in open(out):
            d = json.loads(l); done.add((d["agent"], d["opp"], d["i"]))
    f = open(out, "a")
    for spec in specs:
        for kind in opps:
            t0 = time.time()
            k_, n_ = map(int, os.environ.get("IMOD", "0/1").split("/"))  # shard episodes across processes
            todo = [i for i in range(n) if (spec, kind, i) not in done and i % n_ == k_]
            rs = []
            with ThreadPoolExecutor(threads) as ex:
                for r in ex.map(lambda i: episode(spec, kind, i), todo):  # write as we go: a crash loses nothing
                    if r is not None:
                        rs.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            if rs:
                print(spec, kind, len(rs), "score %.2f opp %.2f deal %.2f" % (sum(r["score_a"] for r in rs) / len(rs),
                      sum(r["score_b"] for r in rs) / len(rs), sum(r["deal"] for r in rs) / len(rs)),
                      "%.0fs" % (time.time() - t0), O.LLMOpp.stats, flush=True)


if __name__ == "__main__":
    main()
