"""Numeric features of a poke-engine State for a learned leaf value P(side one wins).
Material, status, boosts, hazards/screens, plus matchup facts from the engine's own damage calculator."""
import numpy as np
import poke_engine as pe
import pe_state as P

STATUSES = ("burn", "paralyze", "sleep", "freeze", "poison", "toxic")
BOOSTS = ("attack_boost", "defense_boost", "special_attack_boost", "special_defense_boost", "speed_boost")
CONDS = ("stealth_rock", "spikes", "toxic_spikes", "sticky_web", "reflect", "light_screen", "aurora_veil", "tailwind")
BMULT = {i: (2 + i) / 2 if i >= 0 else 2 / (2 - i) for i in range(-6, 7)}


def _moves(m):
    return [x.id.lower() for x in m.moves if x.id.lower() != "none" and x.pp > 0]


def _speed(m, sd):
    v = m.speed * BMULT[max(-6, min(6, sd.speed_boost))]
    if str(m.status).lower() == "paralyze":
        v *= 0.5
    if m.item.lower() == "choicescarf":
        v *= 1.5
    if sd.side_conditions.tailwind:
        v *= 2
    return v


def _best(s, i, mv_i, mv_j):
    """Best expected damage (fraction of defender max HP) side i's active deals to side j's active."""
    if not mv_i:
        return 0.0
    dfn = P.active(s, 1 - i)
    best = 0.0
    other = mv_j[0] if mv_j else "none"
    for mv in mv_i:
        try:
            if i == 0:
                d = pe.calculate_damage(s, mv, other, True)[0]
            else:
                d = pe.calculate_damage(s, other, mv, False)[1]
            best = max(best, d[0] * 0.925)
        except BaseException:
            pass
    return best / max(dfn.maxhp, 1)


def feats(s):
    f = []
    sides = (s.side_one, s.side_two)
    mons = [sd.pokemon for sd in sides]
    for i, sd in enumerate(sides):
        ms = mons[i]
        a = int(sd.active_index)
        alive = [m for m in ms if m.hp > 0]
        real = [m for m in alive if m.id.lower() not in ("none", P.PLACEHOLDER)]
        hpf = [m.hp / max(m.maxhp, 1) for m in alive]
        st = [str(m.status).lower() for m in alive]
        f += [len(alive), sum(hpf), float(np.mean(hpf)) if hpf else 0.0, len(alive) - len(real),
              sum(1 for m in alive if m.item.lower() not in ("none", ""))]
        f += [sum(x == k for x in st) for k in STATUSES]
        act = ms[a]
        f += [act.hp / max(act.maxhp, 1), float(act.hp <= 0)] + [getattr(sd, b) for b in BOOSTS]
        f += [float(str(act.status).lower() == k) for k in STATUSES]
        f += [float("substitute" in {str(v).lower() for v in sd.volatile_statuses}), float(sd.force_switch)]
        f += [getattr(sd.side_conditions, c) for c in CONDS]
    # active matchup
    a0, a1 = P.active(s, 0), P.active(s, 1)
    if a0.hp > 0 and a1.hp > 0:
        m0, m1 = _moves(a0), _moves(a1)
        d0, d1 = _best(s, 0, m0, m1), _best(s, 1, m1, m0)
        h0, h1 = a0.hp / max(a0.maxhp, 1), a1.hp / max(a1.maxhp, 1)
        sp0, sp1 = _speed(a0, s.side_one), _speed(a1, s.side_two)
        if s.trick_room:
            sp0, sp1 = sp1, sp0
        k0 = min(h1 / d0, 9.0) if d0 > 0 else 9.0
        k1 = min(h0 / d1, 9.0) if d1 > 0 else 9.0
        faster = 1.0 if sp0 > sp1 else (-1.0 if sp1 > sp0 else 0.0)
        f += [1.0, d0, d1, min(d0, h1) - min(d1, h0), float(d0 >= h1), float(d1 >= h0), k0, k1,
              faster, float((k0 <= k1 and faster >= 0) or k0 < k1), np.log(max(sp0, 1) / max(sp1, 1))]
    else:
        f += [0.0] * 11
    # bench answers: best (damage dealt - damage taken) of any healthy bench member vs the other active
    for i in (0, 1):
        sd = sides[i]
        a = int(sd.active_index)
        best = -2.0
        opp = P.active(s, 1 - i)
        if opp.hp > 0:
            for k, m in enumerate(mons[i]):
                if k == a or m.hp <= 0 or m.id.lower() in ("none", P.PLACEHOLDER):
                    continue
                best = max(best, _bench_score(m, opp, i))
        f.append(best)
    f += [float(s.trick_room), float(str(s.weather).lower() not in ("none", ""))]
    return f


def _bench_score(m, opp, i):
    """Crude type-aware score of bench mon m vs the opposing active using the engine on a 1v1 state."""
    try:
        sa = pe.Side(pokemon=[m] + [pe.Pokemon.create_fainted() for _ in range(5)])
        sb = pe.Side(pokemon=[opp] + [pe.Pokemon.create_fainted() for _ in range(5)])
        st = pe.State(side_one=sa, side_two=sb)
        mm, mo = _moves(m), _moves(opp)
        d0, d1 = _best(st, 0, mm, mo), _best(st, 1, mo, mm)
        return min(d0, opp.hp / max(opp.maxhp, 1)) - min(d1, m.hp / max(m.maxhp, 1))
    except BaseException:
        return 0.0


N_FEATS = None


def batch(states):
    return np.array([feats(s) for s in states], dtype=np.float32)
