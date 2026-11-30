"""Train the learned leaf value on logged engine states (data/vals_*.jsonl from VLOG=1 runs).
usage: train_value.py OUT_NAME [glob]   -> ckpt/OUT_NAME, prints held-out log-loss / ECE / accuracy vs the FP leaf.
Split is by battle (85/15); side-swapped copies (label flipped) double the training data."""
import glob, json, os, pickle, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import poke_engine as pe
import pe_state as P
import value_feats as VF
from value_model import flip

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(paths):
    out = []
    for p in paths:
        for l in open(p):
            out.append(json.loads(l))
    return out


def _feat_chunk(rows):
    X, Xf, fp = [], [], []
    for r in rows:
        s = pe.State.from_string(r["s0"])
        X.append(VF.feats(s)); Xf.append(VF.feats(flip(s))); fp.append(P.fp_value(s))
    return X, Xf, fp


def featurize(rows, workers):
    chunks = [rows[i:i + 2000] for i in range(0, len(rows), 2000)]
    X, Xf, fp = [], [], []
    with ProcessPoolExecutor(workers) as ex:
        for a, b, c in ex.map(_feat_chunk, chunks):
            X += a; Xf += b; fp += c
    return np.array(X, np.float32), np.array(Xf, np.float32), np.array(fp)


def ece(p, y, bins=10):
    """Expected calibration error of P(win): 10 equal-width bins, |mean p - win rate| weighted by bin size."""
    e, idx = 0.0, np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def report(name, p, y):
    print(f"{name:28s} logloss {ll(p, y):.4f}  ECE {ece(p, y):.4f}  acc {np.mean((p > .5) == y):.4f}", flush=True)


def main():
    out = sys.argv[1]
    paths = sorted(glob.glob(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "data", "vals_*.jsonl")))
    rows = _rows(paths)
    battles = sorted({r["battle"] for r in rows})
    random.Random(0).shuffle(battles)
    test_b = set(battles[: int(0.15 * len(battles))])
    print(f"{len(rows)} states from {len(battles)} battles ({len(paths)} files)", flush=True)
    t = time.time()
    X, Xf, fp = featurize(rows, os.cpu_count())
    y = np.array([float(r["won"]) for r in rows])
    print(f"features {X.shape} in {time.time() - t:.0f}s", flush=True)
    te = np.array([r["battle"] in test_b for r in rows])
    tr = ~te
    from sklearn.ensemble import HistGradientBoostingClassifier
    Xtr = np.concatenate([X[tr], Xf[tr]]); ytr = np.concatenate([y[tr], 1 - y[tr]])
    # calibration split inside train (by battle) for the temperature
    m = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=40,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.1, random_state=0)
    m.fit(Xtr, ytr)
    raw = lambda A: np.clip(m.predict_proba(A)[:, 1], 1e-4, 1 - 1e-4)
    p_te = 0.5 * (raw(X[te]) + 1 - raw(Xf[te]))
    # temperature on a held-in slice of train (symmetrised), grid search
    cal = tr & (np.arange(len(y)) % 7 == 0)
    pc = 0.5 * (raw(X[cal]) + 1 - raw(Xf[cal]))
    zc = np.log(pc / (1 - pc))
    T = min(np.arange(0.5, 3.01, 0.05), key=lambda T: ll(1 / (1 + np.exp(-zc / T)), y[cal]))
    z = np.log(p_te / (1 - p_te))
    p_cal = 1 / (1 + np.exp(-z / T))
    yt = y[te]
    print(f"test states {te.sum()}  T={T:.2f}")
    report("constant (train win rate)", np.full(te.sum(), y[tr].mean()), yt)
    report("FP leaf (hand-written)", fp[te], yt)
    report("learned (raw, symmetrised)", p_te, yt)
    report("learned (temperature)", p_cal, yt)
    # by game phase
    nt = np.array([r["turn"] / max(r["nturns"], 1) for r in rows])[te]
    for lo, hi in ((0, .33), (.33, .66), (.66, 1.01)):
        k = (nt >= lo) & (nt < hi)
        print(f"  phase {lo:.2f}-{hi:.2f} n={k.sum():6d}  FP ll {ll(fp[te][k], yt[k]):.4f}  learned ll {ll(p_cal[k], yt[k]):.4f}")
    pickle.dump({"model": m, "T": float(T), "sym": True, "n_train": int(tr.sum())}, open(os.path.join(HERE, "ckpt", out), "wb"))
    print("saved", out)


if __name__ == "__main__":
    main()
