"""Decoupled MCTS over poke-engine with the forecaster as the opponent's prior (AlphaZero-style PUCT).

Each tree node is a full turn: we pick our action by UCB1 on our value; the opponent's action is picked by PUCT on
*its* value (1 - ours) with the forecaster's distribution as the prior, so a sharp, accurate forecaster focuses the
search on the replies that matter while visit counts can still override it. Chance (accuracy, damage rolls, crits,
secondary effects) is sampled from the engine's outcome probabilities. Forced switches are resolved inside the turn
as in pe_search. Leaves at `horizon` turns are scored by the FP evaluator (or a learned value).
Forecasts are requested once per newly expanded node (at most one per iteration)."""
import math, os, random, time
import poke_engine as pe
import model as Mo
import pe_state as P
import pe_search as PS


class TNode:
    __slots__ = ("s", "ours", "opp", "prior", "Nn", "Na", "Wa", "Nb", "Wb", "kids", "term", "expanded")

    def __init__(self, s):
        self.s, self.term, self.expanded = s, P.terminal(s), False
        self.ours, self.opp, self.prior = [], [], []
        self.Nn, self.Na, self.Wa, self.Nb, self.Wb, self.kids = 0, [], [], [], [], {}


def _expand(n, mo_root, ev, root_choices=None):
    n.expanded = True
    n.ours = list(root_choices) if root_choices else [e for _, e in P.options(n.s, 0)] or ["none"]
    mo = P.sync(mo_root, n.s)
    acts1 = Mo.actions(mo, 1)
    dist = None
    if acts1:
        pols, _ = ev.run([(mo, 1, acts1, None)], [])
        dist = PS._map_opp(mo, n.s, acts1, pols[0])
    if not dist:
        o1 = P.options(n.s, 1)
        dist = [(e, 1.0 / len(o1)) for _, e in o1] if o1 else [("none", 1.0)]
    n.opp = [e for e, _ in dist]
    n.prior = [p for _, p in dist]
    n.Na, n.Wa = [0] * len(n.ours), [0.0] * len(n.ours)
    n.Nb, n.Wb = [0] * len(n.opp), [0.0] * len(n.opp)


def _pick_ours(n, c):
    for i, k in enumerate(n.Na):
        if k == 0:
            return i
    lnN = math.log(n.Nn)
    return max(range(len(n.ours)), key=lambda i: n.Wa[i] / n.Na[i] + c * math.sqrt(lnN / n.Na[i]))


def _pick_opp(n, c_puct, mode):
    if mode == "sample":  # pure forecast-following opponent (expectimax-like)
        return random.choices(range(len(n.opp)), weights=n.prior)[0]
    sq = math.sqrt(n.Nn + 1)
    return max(range(len(n.opp)), key=lambda j: ((n.Nb[j] - n.Wb[j]) / n.Nb[j] if n.Nb[j] else 0.5)
               + c_puct * n.prior[j] * sq / (1 + n.Nb[j]))


def _step(s, a, b, mo_root):
    """Sample one full-turn outcome (chance sampled by engine probabilities, forced switches settled)."""
    try:
        br = pe.generate_instructions(s, a, b)
    except BaseException:
        return s, None
    r, acc, pick = random.random() * 100.0, 0.0, len(br) - 1
    for i, x in enumerate(br):
        acc += x.percentage
        if r <= acc:
            pick = i
            break
    t = s.apply_instructions(br[pick])
    out = PS._settle(t, 1.0, mo_root, (0.0, 1), 4)
    return out[0][1], pick


def _expand_many(nodes, mo_root, ev, cache=None):
    """Expand several nodes with ONE batched forecaster call. `cache` maps the forecaster's input text to its output,
    so positions that differ only below the text's rounding (e.g. damage rolls) share a forecast."""
    import feats as X
    reqs, owners, hits = [], [], []
    for n in nodes:
        n.expanded = True
        n.ours = [e for _, e in P.options(n.s, 0)] or ["none"]
        mo = P.sync(mo_root, n.s)
        acts1 = Mo.actions(mo, 1)
        if acts1:
            key = X.state_text(mo) + "|" + repr(acts1) if cache is not None else None
            if key is not None and key in cache:
                hits.append((n, mo, acts1, cache[key]))
            else:
                reqs.append((mo, 1, acts1, None)); owners.append((n, mo, acts1, key))
        else:
            o1 = P.options(n.s, 1)
            n.opp = [e for _, e in o1] or ["none"]; n.prior = [1.0 / len(n.opp)] * len(n.opp)
    pols, _ = ev.run(reqs, []) if reqs else ([], [])
    if cache is not None:
        for (n, mo, acts1, key), pol in zip(owners, pols):
            cache[key] = pol
    for (n, mo, acts1, pol) in [(a, b, c, p) for (a, b, c, _), p in zip(owners, pols)] + hits:
        dist = PS._map_opp(mo, n.s, acts1, pol)
        if not dist:
            o1 = P.options(n.s, 1)
            dist = [(e, 1.0 / len(o1)) for _, e in o1] if o1 else [("none", 1.0)]
        n.opp, n.prior = [e for e, _ in dist], [p for _, p in dist]
    for n in nodes:
        n.Na, n.Wa = [0] * len(n.ours), [0.0] * len(n.ours)
        n.Nb, n.Wb = [0] * len(n.opp), [0.0] * len(n.opp)


def mcts(s0, mo_root, root_choices, ev, iters=200, horizon=4, c=0.7, c_puct=1.5, mode="puct", leaf=None, seed=0, batch=16):
    """`batch` simulations per round with a virtual loss; new nodes of a round share one forecaster call."""
    random.seed(seed)
    t0 = time.time()
    leaf = leaf or (lambda s: P.fp_value(s, False))
    root = TNode(s0)
    _expand(root, mo_root, ev, root_choices)
    nf, done, cache, nreq = 1, 0, {}, 0
    expand_at = int(os.environ.get("MCTS_EXPAND", "1"))
    while done < iters:
        sims, pending = [], []
        for _ in range(min(batch, iters - done)):
            path, n, d = [], root, 0
            while True:
                if n.term is not None or d >= horizon or not n.expanded:
                    break
                ai, bi = _pick_ours(n, c), _pick_opp(n, c_puct, mode)
                t, ci = _step(n.s, n.ours[ai], n.opp[bi], mo_root)
                path.append((n, ai, bi))
                # virtual loss: count the visit now (value 0 for us) so parallel sims spread out
                n.Nn += 1; n.Na[ai] += 1; n.Nb[bi] += 1; n.Wb[bi] += 0.0
                key = (ai, bi, ci)
                if key not in n.kids:
                    n.kids[key] = TNode(t)
                n, d = n.kids[key], d + 1
            if n.term is None and d < horizon and not n.expanded and n not in pending:
                n.Nn += 1  # pre-expansion visit counter (reset by expansion)
                if n.Nn >= expand_at:
                    pending.append(n)
            sims.append((path, n, d))
        if pending:
            before = len(cache)
            for n in pending:
                n.Nn = 0
            _expand_many(pending, mo_root, ev, cache)
            nf += len(pending)
            nreq += len(cache) - before
        for path, n, d in sims:
            v = n.term if n.term is not None else leaf(n.s)
            for m, ai, bi in path:  # visits already counted by the virtual loss; add the value
                m.Wa[ai] += v; m.Wb[bi] += v
        done += len(sims)
    best = max(range(len(root.ours)), key=lambda i: root.Na[i])
    stats = {"mcts_iters": iters, "forecasts": nreq + 1, "expanded": nf, "visits": root.Na, "q": [round(4 * w / max(k, 1), 3) for w, k in zip(root.Wa, root.Na)],
             "search_s": round(time.time() - t0, 3), "horizon": horizon, "mode": mode, "batch": batch}
    return best, stats


def search(battle, mo_root, root_choices, ev, fmt_):
    s0 = P.from_battle(battle, fmt_)
    return mcts(s0, mo_root, root_choices, ev, iters=int(os.environ.get("MCTS_ITERS", "200")),
                horizon=int(os.environ.get("MCTS_H", "4")), c=float(os.environ.get("MCTS_C", "0.7")),
                c_puct=float(os.environ.get("MCTS_CPUCT", "1.5")), mode=os.environ.get("MCTS_MODE", "puct"),
                seed=hash((battle.battle_tag, battle.turn)) & 0xffff, batch=int(os.environ.get("MCTS_BATCH", "16")))
