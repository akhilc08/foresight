"""Partial fine-tune of Laya (top-K encoder layers + decision head) as the opponent-response forecaster, with Laya's
RLCD proper-scoring loss (mirrors local_forecaster/train_laya.py, opp task only).  Training rows: train-type opponents
on train scenarios only.  Writes ckpt/laya_negot.pt (trainable-param overlay + val temperature) and data/preds_laya.pkl
(zero-shot and fine-tuned logits on val / test / llm rows).   usage: [TAG=_x TRAIN_FILES=a.pkl,b.pkl] train.py [K] [N_TRAIN] [EPOCHS]"""
import os, sys, time, pickle, random, json
import numpy as np
import torch
from laya.common import proper_reward
import laya_util as U
import forecast as F

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
BS = int(os.environ.get("BS", 16))
TAG = os.environ.get("TAG", "")
TRAIN_FILES = os.environ.get("TRAIN_FILES", "data/rows_train.pkl").split(",")
random.seed(0); torch.manual_seed(0)


def qs(rows):
    return [(r["obs"], r["x"]) for r in rows]


def main():
    R = {s: pickle.load(open(f"data/rows_{s}.pkl", "rb")) for s in ("val", "test", "llm")}
    R["train"] = [r for f in TRAIN_FILES for r in pickle.load(open(f, "rb"))]
    print("train rows", len(R["train"]), flush=True)
    fc = F.Laya(os.environ.get("INIT"))  # INIT=ckpt overlay to continue from (preds["zeroshot"] = before this run)
    ag, m = fc.ag, fc.ag.model
    preds = {"zeroshot": {s: fc.predict(qs(R[s])) for s in ("val", "test", "llm")}}
    print("zero-shot done", flush=True)
    for p in m.parameters():
        p.requires_grad = False
    enc = m.encoder
    mods = list(enc.layers[-K:]) + [enc.final_norm, m.head, m.scorer, m.type_emb]
    for mod in mods:
        for p in mod.parameters():
            p.requires_grad = True
    enc_p = [p for mod in mods[:K + 1] for p in mod.parameters()]
    head_p = [p for mod in mods[-3:] for p in mod.parameters()]
    print("trainable params", sum(p.numel() for p in enc_p + head_p), flush=True)
    opt = torch.optim.AdamW([{"params": enc_p, "lr": 2e-5}, {"params": head_p, "lr": 5e-5}], weight_decay=0.01)
    tr_rows = random.Random(0).sample(R["train"], min(NTR, len(R["train"])))
    tr = fc.items(qs(tr_rows))
    for it, r in zip(tr, tr_rows):
        it["target"] = [float(i == r["y"]) for i in range(len(it["markers"]))]
    steps = EPOCHS * ((len(tr) + BS - 1) // BS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 100) * max(0.05, 1 - i / steps))
    m.train()
    t0, run, i = time.time(), [], 0
    for ep in range(EPOCHS):
        random.Random(ep).shuffle(tr)
        for b in range(0, len(tr), BS):
            batch = tr[b:b + BS]
            logits, mm = U.forward(ag, batch, train=True)
            tgt = torch.zeros(len(batch), logits.shape[1], device=logits.device)
            for j, it in enumerate(batch):
                tgt[j, :len(it["target"])] = torch.tensor(it["target"])
            q = torch.softmax(logits.masked_fill(~mm, -1e4), -1)
            qt = torch.tensor([it["qtype"] for it in batch], device=logits.device)
            loss = -proper_reward(q, tgt, qt, mm.float()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_p + head_p, 1.0)
            opt.step(); sched.step(); i += 1
            run.append(loss.item())
            if i % 100 == 0:
                print(json.dumps({"step": i, "of": steps, "loss": round(float(np.mean(run[-100:])), 4),
                                  "min": round((time.time() - t0) / 60, 1),
                                  "gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)
    m.eval()
    preds["ft"] = {s: fc.predict(qs(R[s])) for s in ("val", "test", "llm")}
    T = F.fit_T(preds["ft"]["val"], [r["y"] for r in R["val"]])
    print("val T", T, "train min", round((time.time() - t0) / 60, 1), flush=True)
    os.makedirs("ckpt", exist_ok=True)
    sd = {n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad and "act_head" not in n}
    torch.save({"params": sd, "temp": {"opp": T}, "K": K, "base": "convaiinnovations/laya"}, f"ckpt/laya_negot{TAG}.pt")
    pickle.dump(preds, open(f"data/preds_laya{TAG}.pkl", "wb"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
