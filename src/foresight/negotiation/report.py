"""Markdown tables from data/games.jsonl and data/fc_metrics.json.  Means with 95% normal CIs (t~1.96), agreement with
95% Wilson CIs, paired differences (same episode index = same scenario/starter/opponent seed) with 95% normal CIs."""
import json, math, sys, collections, glob
import numpy as np

GAMES = sys.argv[1] if len(sys.argv) > 1 else "data/games_*.jsonl"
OPPS = ["boulware", "linear", "conceder", "greedy", "random", "tft", "deadline", "llm"]
HELD = {"tft", "deadline", "llm"}


def mci(x):
    x = np.asarray(x, float)
    h = 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return x.mean(), h


def wilson(k, n):
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def load():
    D = collections.defaultdict(dict)
    for fn in sorted(glob.glob(GAMES)):  # several per-process files; first copy of (agent, opp, i) wins
        for l in open(fn):
            r = json.loads(l)
            D[(r["agent"], r["opp"])].setdefault(r["i"], r)
    return D


def fc_table():
    M = json.load(open("data/fc_metrics.json"))
    print("| eval set | forecaster | n | cands | top-1 acc [95% CI] | NLL raw → T | ECE raw → T |")
    print("|---|---|---|---|---|---|---|")
    for r in M["rows"]:
        print(f"| {r['group']} | {r['fc']} | {r['n']} | {r['ncand']:.1f} | {r['acc']:.3f} [{r['acc_ci'][0]:.3f}, {r['acc_ci'][1]:.3f}] "
              f"| {r['nll_raw']:.3f} → {r['nll_T']:.3f} | {r['ece_raw']:.3f} → {r['ece_T']:.3f} |")
    print("\nTemperatures (fit on val):", {k: round(v, 2) for k, v in M["temps"].items()})


def games_table(D, agents):
    for opp in OPPS:
        rows = [(a, D[(a, opp)]) for a in agents if D.get((a, opp))]
        if not rows:
            continue
        print(f"\n**vs {opp}{' (held out)' if opp in HELD else ''}**\n")
        print("| our agent | n | our score [95% CI] | agreement [95% CI] | joint score [95% CI] | opp score | forecasts/decision | s/episode |")
        print("|---|---|---|---|---|---|---|---|")
        for a, E in rows:
            R = list(E.values())
            s, sh = mci([r["score_a"] for r in R]); j, jh = mci([r["score_a"] + r["score_b"] for r in R])
            p, lo, hi = wilson(sum(r["deal"] for r in R), len(R))
            dec = sum(r["decisions"] for r in R)
            cpd = sum(r["calls"] for r in R) / dec if dec else 0
            print(f"| {a} | {len(R)} | {s:.2f} ± {sh:.2f} | {p:.2f} [{lo:.2f}, {hi:.2f}] | {j:.2f} ± {jh:.2f} | "
                  f"{np.mean([r['score_b'] for r in R]):.2f} | {cpd:.0f} | {np.mean([r['sec'] for r in R]):.2f} |")


def paired(D, a, b, opps, key="score_a"):
    d = []
    for o in opps:
        A, B = D.get((a, o), {}), D.get((b, o), {})
        d += [(A[i][key] if key != "joint" else A[i]["score_a"] + A[i]["score_b"]) -
              (B[i][key] if key != "joint" else B[i]["score_a"] + B[i]["score_b"]) for i in set(A) & set(B)]
    if len(d) < 2:
        return None
    m, h = mci(d)
    return m, h, len(d)


def diff_table(D, pairs):
    groups = [("train types", ["boulware", "linear", "conceder", "greedy", "random"]), ("held-out rule (tft, deadline)", ["tft", "deadline"]),
              ("held-out LLM", ["llm"])] + [(o, [o]) for o in OPPS]
    print("| comparison (our score, paired) | " + " | ".join(g for g, _ in groups) + " |")
    print("|---|" + "---|" * len(groups))
    for a, b in pairs:
        cells = []
        for g, os_ in groups:
            r = paired(D, a, b, os_)
            cells.append("—" if r is None else f"{r[0]:+.2f} ± {r[1]:.2f}" + ("*" if abs(r[0]) > r[1] else ""))
        print(f"| {a} − {b} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    D = load()
    agents = sorted({a for a, _ in D}, key=lambda s: (s.split(":")[0] != "rule", s))
    print("## Forecasters\n"); fc_table()
    print("\n## Games\n"); games_table(D, agents)
    pairs = [(f"search:laya:{d}", f"search:{b}:{d}") for d in (1, 2, 3) for b in ("heuristic", "uniform", "oracle")]
    pairs += [(f"search:{f}:{d}", f"search:{f}:1") for f in ("laya", "heuristic", "uniform", "oracle") for d in (2, 3)]
    print("\n## Paired differences (* = 95% CI excludes 0)\n"); diff_table(D, [p for p in pairs if any(k[0] == p[0] for k in D) and any(k[0] == p[1] for k in D)])
