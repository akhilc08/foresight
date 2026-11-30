"""Refit the opponent-model temperature of a saved Laya checkpoint on its val split, predicting in natural candidate
order (the order the bot sees at play time), report val/test accuracy, NLL and ECE, and write the new temperature
back into the checkpoint. Needed for checkpoints trained with SHUF=1 before eval-time shuffling was turned off.

usage: refit_temp.py CKPT_NAME DS_SLIM_PKL [DS_SLIM_PKL ...]   (env HIST=1 like training, FMT)"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SHUF"] = "0"
import numpy as np
import torch
import laya_util as U
_argv, sys.argv = sys.argv, sys.argv[:1]
import train_laya as TL  # parses sys.argv at import
sys.argv = _argv


def probs(lg, T):
    z = np.asarray(lg, dtype=np.float64) / T
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


def metrics(rows, logits, T):
    acc = nll = 0.0
    conf, hit = [], []
    for r, lg in zip(rows, logits):
        p = probs(lg, T)
        y = r["y_idx"]
        acc += p.argmax() == y
        nll -= np.log(max(p[y], 1e-9))
        conf.append(p.max()); hit.append(p.argmax() == y)
    conf, hit = np.array(conf), np.array(hit, dtype=float)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs(conf[bins == b].mean() - hit[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    n = len(rows)
    return {"n": n, "acc": round(acc / n, 4), "nll": round(nll / n, 4), "ece": round(float(ece), 4)}


def main():
    name, files = sys.argv[1], sys.argv[2:]
    rows = []
    for fn in files:
        rows += pickle.load(open(fn, "rb"))["opp"]
    rows = [r for r in rows if r["y_idx"] >= 0 and len(r["cands"]) >= 2]
    sp = {s: [r for r in rows if r["split"] == s] for s in ("val", "test")}
    path = os.path.join(U.CKPT, name)
    ag = U.load(path)
    res, lg = {}, {}
    for s, n in (("val", 2000), ("test", 4000)):
        sub = [sp[s][i] for i in TL.sub_idx(len(sp[s]), n)]
        lg[s] = U.predict_logits(ag, TL.items_for(ag, "opp", sub), bs=16)
        sp[s] = sub
    best = min(np.arange(0.3, 5.01, 0.05), key=lambda T: metrics(sp["val"], lg["val"], T)["nll"])
    for s in ("val", "test"):
        res[s] = {"T=1": metrics(sp[s], lg[s], 1.0), f"T={best:.2f}": metrics(sp[s], lg[s], best)}
    print(name, "old temp", ag.ft_temp, "new temp", round(float(best), 2), res, flush=True)
    if os.environ.get("NOSAVE"):
        return
    ck = torch.load(path, map_location="cpu")
    ck.setdefault("temp", {})["opp_old"] = ck["temp"].get("opp")
    ck["temp"]["opp"] = float(best)
    torch.save(ck, path)


if __name__ == "__main__":
    main()
