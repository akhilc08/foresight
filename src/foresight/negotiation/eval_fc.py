"""Offline forecaster metrics on held-out rows. Temperature per forecaster is fit on val rows (train-type opponents,
val scenarios) by NLL; metrics are reported before (T=1) and after scaling.  ECE = 10 equal-width bins over the
top-label confidence, sum_b (n_b/n) |acc_b - conf_b|.  Writes data/fc_metrics.json and data/temps.json."""
import json, os, pickle, collections
import numpy as np
import forecast as F
from opponents import TRAIN_TYPES, HELDOUT_TYPES


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    b = [x[r.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def auroc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable")) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    R = {s: pickle.load(open(f"data/rows_{s}.pkl", "rb")) for s in ("val", "test", "llm")}
    L = pickle.load(open(os.environ.get("PREDS", "data/preds_laya.pkl"), "rb"))
    qs = lambda s: [(r["obs"], r["x"]) for r in R[s]]
    lp = {"uniform": {s: F.Uniform().predict(qs(s)) for s in R}, "heuristic": {s: F.Heuristic().predict(qs(s)) for s in R},
          "laya-zeroshot": L["zeroshot"], "laya": L["ft"]}
    temps = {k: F.fit_T(v["val"], [r["y"] for r in R["val"]]) for k, v in lp.items()}
    groups = [("val (train types)", "val", lambda r: True), ("test: train types", "test", lambda r: r["opp"] in TRAIN_TYPES)]
    groups += [(f"test: held-out {k}", "test", (lambda k: lambda r: r["opp"] == k)(k)) for k in HELDOUT_TYPES]
    groups += [("test: held-out LLM", "llm", lambda r: True)]
    groups += [(f"  per type: {k}", "test", (lambda k: lambda r: r["opp"] == k)(k)) for k in TRAIN_TYPES]
    out = {"temps": temps, "rows": []}
    for gname, s, f in groups:
        idx = [i for i, r in enumerate(R[s]) if f(r)]
        ys = [R[s][i]["y"] for i in idx]
        ncand = np.mean([len(F.cands(R[s][i]["obs"], R[s][i]["x"])) for i in idx])
        for k in lp:
            l = [lp[k][s][i] for i in idx]
            raw, cal = F.metrics(l, ys, 1.0), F.metrics(l, ys, temps[k])
            P = [np.exp(np.asarray(z) / temps[k] - np.logaddexp.reduce(np.asarray(z) / temps[k])) for z in l]
            hits = [int(np.argmax(p) == y) for p, y in zip(P, ys)]
            pa, ya = np.array([p[0] for p in P]), np.array([int(y == 0) for y in ys])
            brier = float(np.mean((pa - ya) ** 2))
            auc = auroc(pa, ya)
            out["rows"].append({"group": gname, "fc": k, "n": len(ys), "ncand": float(ncand), "acc": cal["acc"],
                                "acc_brier": brier, "acc_auroc": auc, "acc_rate": float(ya.mean()),
                                "acc_ci": boot_ci(hits), "nll_raw": raw["nll"], "ece_raw": raw["ece"],
                                "nll_T": cal["nll"], "ece_T": cal["ece"], "T": temps[k]})
            print(f"{gname:28s} {k:14s} n={len(ys):5d} cand={ncand:.1f} acc={cal['acc']:.3f} nll {raw['nll']:.3f}->{cal['nll']:.3f}"
                  f" ece {raw['ece']:.3f}->{cal['ece']:.3f} T={temps[k]:.2f} | P(accept) brier {brier:.3f} auroc {auc:.3f}", flush=True)
    json.dump(out, open(os.environ.get("OUT", "data/fc_metrics.json"), "w"), indent=1)
    if os.environ.get("OUT"):
        return
    json.dump({"uniform": 1.0, "heuristic": temps["heuristic"], "laya": temps["laya"]}, open("data/temps.json", "w"))


if __name__ == "__main__":
    main()
