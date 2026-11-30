"""Expectimax over the real battle engine (poke-engine) with forecaster-weighted opponent nodes.

One level = one full turn (both sides choose simultaneously). Forced-switch half-turns (after a KO or a pivot
move) are resolved inside the turn and do not consume depth: the switching side picks by a matchup heuristic
(our side: max over switches; opponent: matchup-softmax). Opponent turn nodes get their action distribution from
the forecaster (Laya / heuristic / uniform) via the abstract model.S text, mapped onto engine choices.

Pruning knobs (all per decision):
  our_k        our actions kept below the root (ranked by the free heuristic prior)
  opp_mass/cap opponent actions kept: smallest prefix reaching `mass`, at most cap (root) / cap_deep (deeper)
  chance       engine outcome branches kept: smallest prefix reaching mass, at most cap
  min_reach    a node whose path probability (opponent x chance) is below this becomes a leaf
Every level issues ONE batched forecaster request."""
import math, os, time
import poke_engine as pe
import model as Mo
import pe_state as P
import search as Se

MINIMAX = float(os.environ.get("MINIMAX", "0"))  # blend of worst-case over kept opponent replies


class N:
    __slots__ = ("s", "mo", "reach", "ours", "opp", "kids", "val", "term")

    def __init__(self, s, reach):
        self.s, self.reach, self.mo, self.ours, self.opp, self.kids, self.val = s, reach, None, [], [], {}, None
        self.term = P.terminal(s)


def _matchup_choice(s, mo_root, i, opts):
    """Forced switch: pick by model.matchup on the synced abstract state. Returns [(engine str, p)]."""
    if not opts:
        return [("none", 1.0)]
    mo = P.sync(mo_root, s)
    sc = [Mo.matchup(mo, i, a[1]) if a[1] < len(mo.sides[i]) else 0.0 for a, _ in opts]
    if i == 0:
        k = max(range(len(sc)), key=lambda j: sc[j])
        return [(opts[k][1], 1.0)]
    k = max(range(len(sc)), key=lambda j: sc[j])
    return [(opts[k][1], 1.0)]


def _chance(s, a, b, mass, cap):
    try:
        br = pe.generate_instructions(s, a, b)
    except BaseException:
        return [(1.0, s)]
    br = sorted(br, key=lambda x: -x.percentage)
    kept, tot = [], 0.0
    for x in br:
        if len(kept) >= cap or (tot >= mass and kept):
            break
        kept.append(x)
        tot += x.percentage / 100.0
    return [(x.percentage / 100.0 / tot, s.apply_instructions(x)) for x in kept]


def resolve(s, a, b, mo_root, chance, depth_guard=4):
    """Play one full turn from s with engine choices a, b, including any forced-switch half-turns.
    Returns [(p, state)] with branches pruned/renormalised."""
    out = []
    for p, t in _chance(s, a, b, *chance):
        out += _settle(t, p, mo_root, chance, depth_guard)
    return out


def _settle(t, p, mo_root, chance, guard):
    if guard <= 0:
        return [(p, t)]
    if not (t.side_one.force_switch or t.side_two.force_switch or P.active(t, 0).hp <= 0 or P.active(t, 1).hp <= 0):
        return [(p, t)]
    if P.terminal(t) is not None:
        return [(p, t)]
    f0, f1 = P.must_switch(t, 0) and P.bench(t, 0), P.must_switch(t, 1) and P.bench(t, 1)
    if not f0 and not f1:
        return [(p, t)]
    c0 = _matchup_choice(t, mo_root, 0, P.options(t, 0)) if f0 else [("none", 1.0)]
    c1 = _matchup_choice(t, mo_root, 1, P.options(t, 1)) if f1 else [("none", 1.0)]
    out = []
    for a, pa in c0:
        for b, pb in c1:
            for q, u in _chance(t, a, b, 0.0, 1):
                out += _settle(u, p * pa * pb * q, mo_root, chance, guard - 1)
    return out


SPLIT = os.environ.get("SPLIT", "0") == "1"


def _split_weights(s, moves, beta=4.0):
    """Share of the forecaster's 'unrevealed move' mass per guessed engine move: softmax over the engine's damage
    estimate (fraction of our active's max HP); status moves get the mean score."""
    me = P.active(s, 0)
    our = next((x.id.lower() for x in me.moves if x.id.lower() != "none"), "none")
    sc = []
    for mv in moves:
        try:
            d = pe.calculate_damage(s, our, mv, False)[1][0] / max(me.maxhp, 1)
        except BaseException:
            d = None
        sc.append(d)
    known = [x for x in sc if x is not None]
    fill = sum(known) / len(known) if known else 0.0
    sc = [min(fill if x is None or x == 0 else x, 1.5) for x in sc]
    m = max(sc)
    e = [math.exp(beta * (x - m)) for x in sc]
    z = sum(e)
    return [x / z for x in e]


def _map_opp(mo, s, acts, dist):
    """Forecaster distribution over abstract opponent actions -> distribution over engine choice strings.
    Probability on unrevealed-move placeholders is spread over the engine moves not explicitly named."""
    opts = P.options(s, 1)
    eng_moves = [e for a, e in opts if a[0] == "m"]
    named, bucket, out = set(), 0.0, {}
    act = mo.active(1)
    for a, p in zip(acts, dist):
        if a[0] == "s":
            e = P.side(s, 1).pokemon[a[1]].id.lower()
            if any(e == x for _, x in opts):
                out[e] = out.get(e, 0.0) + p
            continue
        mid = act.moves[a[1]].id if a[1] < len(act.moves) else ""
        e = P.move_id(mid) if not mid.startswith(("unrevealed", "unknown")) else None
        if e and e in eng_moves:
            out[e] = out.get(e, 0.0) + p
            named.add(e)
        else:
            bucket += p
    rest = [e for e in eng_moves if e not in named] or eng_moves
    if not rest:  # no engine move options (e.g. forced switch): drop the move mass
        bucket, rest = 0.0, []
    w = [] if not rest else _split_weights(s, rest) if (SPLIT and bucket > 0 and len(rest) > 1) else [1.0 / len(rest)] * len(rest)
    for e, wi in zip(rest, w):
        out[e] = out.get(e, 0.0) + bucket * wi
    z = sum(out.values())
    if z <= 0:
        return [(e, 1.0 / len(opts)) for _, e in opts]
    return [(e, p / z) for e, p in out.items() if p > 0]


def search(battle, mo_root, root_choices, depth, ev, fmt_, our_k=2, opp_mass=0.9, opp_cap=3, opp_cap_deep=2,
           chance_root=(0.95, 4), chance_deep=(0.8, 2), min_reach=0.0, leaf="fp"):
    """root_choices: engine strings for our legal root actions (same order as the caller's orders).
    Returns (best index, stats)."""
    worlds = int(os.environ.get("WORLDS", "1"))
    if worlds > 1:
        # determinization: world 0 = most likely sets, worlds 1.. = sampled sets; average root action values
        import random
        rng = random.Random(hash((battle.battle_tag, battle.turn)) & 0xffffffff)
        qs, st0 = None, None
        for w in range(worlds):
            sw = P.from_battle(battle, fmt_, None if w == 0 else rng)
            _, st = search_state(sw, mo_root, root_choices, depth, ev, our_k, opp_mass, opp_cap, opp_cap_deep, chance_root,
                                 chance_deep, min_reach, leaf)
            q = st["q"]
            qs = list(q) if qs is None else [a + b for a, b in zip(qs, q)]
            st0 = st0 or st
            st0["search_s"] = round(st0.get("search_s", 0) + (st["search_s"] if st is not st0 else 0), 3)
        st0["q"] = [round(x / worlds, 3) for x in qs]
        st0["worlds"] = worlds
        return max(range(len(qs)), key=lambda k: qs[k]), st0
    s0 = P.from_battle(battle, fmt_)
    pool = None
    if int(os.environ.get("RESAMPLE", "0")) > 0:  # fresh hidden world per node below the root
        import random
        rng = random.Random(hash((battle.battle_tag, battle.turn)) & 0xffffffff)
        pool = [P.from_battle(battle, fmt_, rng) for _ in range(int(os.environ["RESAMPLE"]))]
    if os.environ.get("PE_DUMP"):
        import pickle
        with open(os.environ["PE_DUMP"], "ab") as f:
            pickle.dump({"s0": s0.to_string(), "mo": mo_root, "choices": list(root_choices), "hist": getattr(ev, "tl", None) and getattr(ev.tl, "hist", None)}, f)
    return search_state(s0, mo_root, root_choices, depth, ev, our_k, opp_mass, opp_cap, opp_cap_deep, chance_root,
                        chance_deep, min_reach, leaf)


def _pokes(st):
    """State string -> (sides, side_two pokemon field lists). Pokemon are the first 6 '='-fields of a side."""
    sides = st.split("/")
    return sides, [x.split(",") for x in sides[1].split("=")[:6]]


def _resample(s, root_mons, world_mons, rng):
    """Swap the opponent's hidden set (ability, item, unrevealed moves) for one drawn from a sampled world, but only
    where the node still holds the root guess (a consumed item or a changed ability is kept)."""
    sides, mons = _pokes(s.to_string())
    w = rng.choice(world_mons)
    for i, m in enumerate(mons):
        r, x = root_mons[i], w[i]
        if m[0] != r[0] or x[0] != r[0]:
            continue
        for f in (8, 9, 10):
            if m[f] == r[f]:
                m[f] = x[f]
        for f in range(22, 26):
            if m[f].split(";")[0] == r[f].split(";")[0]:
                m[f] = x[f].split(";")[0] + m[f][len(m[f].split(";")[0]):]
    rest = sides[1].split("=")[6:]
    sides[1] = "=".join([",".join(m) for m in mons] + rest)
    return pe.State.from_string("/".join(sides))


def search_state(s0, mo_root, root_choices, depth, ev, our_k=2, opp_mass=0.9, opp_cap=3, opp_cap_deep=2,
                 chance_root=(0.95, 4), chance_deep=(0.8, 2), min_reach=0.0, leaf="fp", pool=None):
    t0 = time.time()
    if pool:
        import random
        rng = random.Random(len(pool) * 7919 + hash(s0.to_string()) & 0xffff)
        root_mons = _pokes(s0.to_string())[1]
        world_mons = [_pokes(w.to_string())[1] for w in pool]
    root = N(s0, 1.0)
    leaf_fn = P.fp_value if leaf == "fp" else P.hp_value
    learned = None
    if leaf.startswith("val:"):
        import value_model as VM
        learned = VM.get(leaf[4:])
    stats = {"nodes": 0, "forecasts": 0, "levels": 0, "opp_mass": [], "pruned_reach": 0}
    frontier = [root]
    heur = Se.HeurEval()
    for level in range(depth):
        live = [n for n in frontier if n.term is None and (level == 0 or n.reach >= min_reach)]
        if pool and level > 0:
            for n in live:
                n.s = _resample(n.s, root_mons, world_mons, rng)
        stats["pruned_reach"] += sum(1 for n in frontier if n.term is None and level > 0 and n.reach < min_reach)
        reqs, owners, hreqs, howners = [], [], [], []
        for n in live:
            n.mo = P.sync(mo_root, n.s)
            acts1 = Mo.actions(n.mo, 1)
            if acts1:
                reqs.append((n.mo, 1, acts1, None)); owners.append(n)
            if level > 0:
                acts0 = Mo.actions(n.mo, 0)
                if len(acts0) > our_k:
                    hreqs.append((n.mo, 0, acts0, None)); howners.append(n)
        tf = time.time()
        pols, _ = ev.run(reqs, []) if reqs else ([], [])
        stats["forecast_s"] = round(stats.get("forecast_s", 0) + time.time() - tf, 3)
        stats["forecasts"] += len(reqs)
        opp_d = {id(n): (Mo.actions(n.mo, 1), p) for n, p in zip(owners, pols)}
        hp_, _ = heur.run(hreqs, [])
        our_pri = {id(n): (Mo.actions(n.mo, 0), p) for n, p in zip(howners, hp_)}
        new = []
        for n in live:
            o0 = P.options(n.s, 0)
            if level == 0:
                ours = list(root_choices)
            else:
                ours = [e for _, e in o0]
                if id(n) in our_pri:
                    acts0, p0 = our_pri[id(n)]
                    rank = {}
                    for a, p in zip(acts0, p0):
                        e = (n.s.side_one.pokemon[a[1]].id.lower() if a[0] == "s" else
                             (P.move_id(n.mo.active(0).moves[a[1]].id) if a[1] < len(n.mo.active(0).moves) else None))
                        if e:
                            rank[e] = max(rank.get(e, 0.0), p)
                    ours = sorted(ours, key=lambda e: -rank.get(e, 0.0))[:our_k]
            n.ours = ours or ["none"]
            if id(n) in opp_d:
                acts1, p1 = opp_d[id(n)]
                dist = sorted(_map_opp(n.mo, n.s, acts1, p1), key=lambda t: -t[1])
            else:
                o1 = P.options(n.s, 1)
                dist = [(e, 1.0 / len(o1)) for _, e in o1] if o1 else [("none", 1.0)]
            cap = opp_cap if level == 0 else opp_cap_deep
            kept, tot = [], 0.0
            for e, p in dist:
                if len(kept) >= cap or (tot >= opp_mass and kept):
                    break
                kept.append((e, p)); tot += p
            stats["opp_mass"].append(tot)
            stats.setdefault("opp_kept", []).append(len(kept))
            n.opp = [(e, p / tot) for e, p in kept]
            ch = chance_root if level == 0 else chance_deep
            for ai, a in enumerate(n.ours):
                for bi, (b, pb) in enumerate(n.opp):
                    kids = [(p, N(t, n.reach * pb * p)) for p, t in resolve(n.s, a, b, mo_root, ch)]
                    n.kids[(ai, bi)] = kids
                    new += [c for _, c in kids]
        stats["nodes"] += len(new)
        stats["levels"] = level + 1
        frontier = new

    if learned is not None:
        tl = time.time()
        leaves, seen, stack = [], set(), [root]
        while stack:
            n = stack.pop()
            if id(n) in seen or n.term is not None:
                continue
            seen.add(id(n))
            if not n.kids:
                leaves.append(n)
            else:
                stack += [c for kids in n.kids.values() for _, c in kids]
        vals = learned.predict([n.s for n in leaves]) if leaves else []
        for n, v in zip(leaves, vals):
            n.val = float(v)
        stats["leaf_s"] = round(time.time() - tl, 3)
        stats["n_leaves"] = len(leaves)

    def backup(n):
        if n.term is not None:
            return n.term
        if not n.kids:
            return n.val if n.val is not None else leaf_fn(n.s, False)
        qs = []
        for ai in range(len(n.ours)):
            vb = [(pb, sum(p * backup(c) for p, c in n.kids[(ai, bi)])) for bi, (_, pb) in enumerate(n.opp)]
            ex = sum(pb * v for pb, v in vb)
            qs.append((1 - MINIMAX) * ex + MINIMAX * min(v for _, v in vb) if MINIMAX else ex)
        if n is root:
            stats["q"] = [round(4 * x, 3) for x in qs]
        return max(qs)

    backup(root)
    q = stats["q"]
    stats["opp_mass"] = round(sum(stats["opp_mass"]) / max(len(stats["opp_mass"]), 1), 3)
    ok = stats.pop("opp_kept", [])
    stats["opp_kept"] = round(sum(ok) / max(len(ok), 1), 3)
    stats["search_s"] = round(time.time() - t0, 3)
    stats["choices"] = list(root_choices)
    if os.environ.get("PE_DEBUG"):
        stats["state"] = s0.to_string()
    return max(range(len(q)), key=lambda k: q[k]), stats


def search_native(battle, root_choices, fmt_, algo="mcts", ms=1000):
    """Ceiling check: poke-engine's own search (Foul-Play-style) on the same determinized state.
    algo: 'mcts' (most-visited root move) or 'id' (iterative-deepening expectiminimax, safest move)."""
    t0 = time.time()
    s0 = P.from_battle(battle, fmt_)
    if algo == "mcts":
        r = pe.monte_carlo_tree_search(s0, ms)
        best = max(r.side_one, key=lambda x: x.visits)
        pick = best.move_choice
        q = {x.move_choice: x.visits for x in r.side_one}
    else:
        r = pe.iterative_deepening_expectiminimax(s0, ms)
        pick = r.get_safest_move()
        q = {"depth": r.depth_searched}
    pick = pick.lower().replace("switch ", "").strip()
    k = next((i for i, c in enumerate(root_choices) if c == pick), None)
    stats = {"native": algo, "pick": pick, "search_s": round(time.time() - t0, 3), "q": str(q)[:300]}
    if k is None:
        stats["native_miss"] = True
        k = 0
    return k, stats
