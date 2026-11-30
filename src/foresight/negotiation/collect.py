"""Collect forecaster data: a diverse data policy plays OUR side against an opponent; every offer we make is one row
(obs, x, the opponent's actual reply).  usage: collect.py SPLIT OPP_TYPES N_EPISODES OUT [SEED] [THREADS]
SPLIT in train|val|test selects the scenario pool; OPP_TYPES comma list (may include 'llm')."""
import sys, pickle, random, time
from concurrent.futures import ThreadPoolExecutor
import env as E, opponents as O
from search import SearchAgent, our_offers
from forecast import Heuristic, label


class DataPolicy:
    """Per episode one of: random offers from A (with random accepts), a time-dependent agent, or heuristic depth-1
    search with 20% random offers."""
    def __init__(self, rng, heur):
        self.rng, self.kind = rng, rng.choice(["rand", "td", "search"])
        self.td = O.TimeDep(rng, rng.choice([0.2, 1.0, 2.5])) if self.kind == "td" else None
        self.s = SearchAgent(heur, 1) if self.kind == "search" else None

    def __call__(self, obs):
        if self.kind == "td":
            return self.td(obs)
        if self.kind == "search" and self.rng.random() > 0.2:
            return self.s(obs)
        if obs["hist"] and self.rng.random() < 0.15:
            return ("accept",)
        return ("offer", self.rng.choice(our_offers(obs["c"], obs["v"])))


def run_episode(i, split, scen_pool, types, seed, heur):
    rng = E.episode_rng(seed, split, i)
    scen = rng.choice(scen_pool)
    if rng.random() < 0.5:
        scen = (scen[0], scen[2], scen[1])
    kind = types[i % len(types)]
    opp = O.LLMOpp(rng) if kind == "llm" else O.make(kind, rng)
    us = DataPolicy(rng, heur)
    log = []
    res = E.play(us, opp, scen, starter=rng.randrange(2), log=log)
    rows = []
    for j, step in enumerate(log):
        if step["actor"] == 0 and step["act"][0] == "offer" and step["t"] < step["obs"]["N"] - 1 and j + 1 < len(log):
            obs, x = step["obs"], tuple(step["act"][1])
            rows.append({"obs": obs, "x": x, "y": label(obs, x, log[j + 1]["act"]), "opp": kind, "split": split, "ep": i,
                         "policy": us.kind})
    return rows, res


def main():
    split, types, n, out = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), sys.argv[4]
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    pool = E.load_scenarios()[split]
    heur = Heuristic()
    t0, rows = time.time(), []
    with ThreadPoolExecutor(threads) as ex:
        for k, (r, res) in enumerate(ex.map(lambda i: run_episode(i, split, pool, types, seed, heur), range(n))):
            rows += r
            if k % 500 == 0:
                print(k, len(rows), round(time.time() - t0, 1), O.LLMOpp.stats, flush=True)
    pickle.dump(rows, open(out, "wb"))
    print("done", n, "episodes", len(rows), "rows", round(time.time() - t0, 1), "s", O.LLMOpp.stats, flush=True)


if __name__ == "__main__":
    main()
