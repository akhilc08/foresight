"""Depth-d expectimax over our offers with NO engine: the forecaster's predicted opponent reply is the transition model.
Our node: max(accept standing offer, offers in A).  A = one offer per value level to us (the one giving the opponent the
most items, i.e. any item worth 0 to us is given away), <=10 offers.  Every our-node scores all of A at depth 1
(|A| forecast queries), then re-scores its top-k offers at the remaining depth.  Opponent node: expectation over the
forecast's candidate replies; accept -> our value of x, reject -> 0, counter bucket u -> V(next our-node) for the top-m
counter buckets by probability (child state uses the bucket's representative offer), else u (we can always accept it).
Tree shape (k, m, d) is fixed, so every forecaster gets exactly the same number of forecast queries.  Forecasts are
batched level by level (one forecaster call per depth level)."""
import numpy as np
from env import all_offers, val
from forecast import cands


def our_offers(c, v):
    best = {}
    for g in all_offers(c):
        u = val(v, g)
        if u > 0 and (u not in best or (sum(g), g) < (sum(best[u]), best[u])):
            best[u] = g
    return [best[u] for u in sorted(best, reverse=True)]


def child(obs, x, g):
    return {**obs, "t": obs["t"] + 2, "hist": obs["hist"] + [("me", tuple(x)), ("them", tuple(g))]}


class Node:
    def __init__(self, obs):
        self.obs = obs
        self.standing = val(obs["v"], obs["hist"][-1][1]) if obs["hist"] else None
        self.final = obs["t"] >= obs["N"] - 1
        self.A = [] if self.final else our_offers(obs["c"], obs["v"])
        self.kids = {}  # (offer idx, cand idx) -> Node


class SearchAgent:
    def __init__(self, fc, depth=1, k=3, m=2):
        self.fc, self.d, self.k, self.m = fc, depth, k, m
        self.calls, self.decisions = 0, 0

    def _q(self, n, i, kidval=None):
        cs, p = n.cs[i], n.p[i]
        vals = np.array([val(n.obs["v"], n.A[i]) if c[0] == "accept" else 0.0 if c[0] == "reject" else c[2] for c in cs], float)
        for (ii, j), kid in n.kids.items():
            if ii == i and kidval is not None:
                vals[j] = kidval(kid)
        return float(p @ vals)

    def __call__(self, obs):
        self.decisions += 1
        root = Node(obs)
        level = [root]
        for lev in range(self.d):
            live = [n for n in level if not n.final]
            if not live:
                break
            qs = [(n.obs, x) for n in live for x in n.A]
            lps = self.fc.predict(qs)
            self.calls += len(qs)
            o, nxt = 0, []
            for n in live:
                n.cs = [cands(n.obs, x) for x in n.A]
                n.p = [np.exp(l) for l in lps[o:o + len(n.A)]]
                o += len(n.A)
                n.q1 = np.array([self._q(n, i) for i in range(len(n.A))])
                if lev < self.d - 1:
                    for i in np.argsort(-n.q1, kind="stable")[: self.k]:
                        ctr = [j for j in np.argsort(-n.p[i], kind="stable") if n.cs[i][j][0] == "counter"][: self.m]
                        for j in ctr:
                            n.kids[(i, j)] = kid = Node(child(n.obs, n.A[i], n.cs[i][j][1]))
                            nxt.append(kid)
            level = nxt
        v, best = self._value(root)
        return ("accept",) if best is None else ("offer", tuple(best))

    def _value(self, n):
        if n.final or not hasattr(n, "q1"):
            return float(n.standing or 0), None
        q = n.q1.copy()
        for i in {i for i, _ in n.kids}:
            q[i] = self._q(n, i, lambda kid: self._value(kid)[0])
        i = int(np.argmax(q))
        if n.standing is not None and n.standing >= q[i]:
            return float(n.standing), None
        return float(q[i]), n.A[i]
