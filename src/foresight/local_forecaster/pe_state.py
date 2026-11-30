"""Build a poke-engine (pmariglia/poke-engine, MIT) State from a poke-env Battle, and sync abstract model.S
states from engine states so the Laya forecaster sees the same text format it was trained on.

Hidden information is filled by determinization: each unrevealed opponent attribute (moves, item, ability) comes
from the most common Showdown random-battle set that agrees with everything revealed so far. The set
distribution is sampled from Showdown's own team generator (engine/gen_randsets.js). Unseen opponent Pokemon
are generic full-HP placeholders, as in model.py (never switched into)."""
import collections, json, os
import poke_engine as pe
import model as Mo

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = {"brn": "burn", "par": "paralyze", "slp": "sleep", "frz": "freeze", "psn": "poison", "tox": "toxic"}
STATUS_BACK = {v: k for k, v in STATUS.items()}
BOOST_KEYS = {"atk": "attack_boost", "def": "defense_boost", "spa": "special_attack_boost",
              "spd": "special_defense_boost", "spe": "speed_boost", "accuracy": "accuracy_boost", "evasion": "evasion_boost"}
SIDE_COND = {"stealth_rock": "stealth_rock", "spikes": "spikes", "toxic_spikes": "toxic_spikes", "sticky_web": "sticky_web",
             "reflect": "reflect", "light_screen": "light_screen", "aurora_veil": "aurora_veil", "tailwind": "tailwind",
             "safeguard": "safeguard", "mist": "mist"}
WEATHER = {"sunnyday": "sun", "raindance": "rain", "sandstorm": "sand", "hail": "hail", "desolateland": "harshsun",
           "primordialsea": "heavyrain", "snow": "snow"}
TERRAIN = {"electric_terrain": "electricterrain", "grassy_terrain": "grassyterrain", "misty_terrain": "mistyterrain",
           "psychic_terrain": "psychicterrain"}
PLACEHOLDER = "unseen"

_SETS = {}
_VALID = {}


def randsets(fmt_):
    if fmt_ not in _SETS:
        p = os.path.join(HERE, "engine", f"randsets_{fmt_}.json")
        _SETS[fmt_] = json.load(open(p)) if os.path.exists(p) else {}
    return _SETS[fmt_]


def move_id(mid):
    if mid.startswith("hiddenpower") and not mid[-1].isdigit():
        mid = mid + ("60" if mid != "hiddenpower" else "")
    if mid not in _VALID:
        try:
            q = pe.Pokemon(id="pikachu", moves=[pe.Move(id=mid)])
            s = pe.State(side_one=pe.Side(pokemon=[q] + [pe.Pokemon.create_fainted() for _ in range(5)]),
                         side_two=pe.Side(pokemon=[q] + [pe.Pokemon.create_fainted() for _ in range(5)]))
            pe.generate_instructions(s, mid, mid)
            _VALID[mid] = True
        except BaseException:
            _VALID[mid] = False
    return mid if _VALID[mid] else None


def guess_set(fmt_, species, level, revealed_moves, ability, item, rng=None):
    """Most common generated set consistent with what is revealed -> (ability, item, moves[4])."""
    sets = randsets(fmt_).get(species) or randsets(fmt_).get(species.rstrip("gmax"), [])
    rm = set(revealed_moves)
    ok = [s for s in sets if rm <= set(s[3]) and (not ability or s[1] == ability) and (not item or s[2] == item)]
    if not ok:
        ok = [s for s in sets if rm <= set(s[3])] or sets
    if not ok:
        return ability or "none", item or "none", list(revealed_moves)
    c = collections.Counter((s[1], s[2], tuple(s[3])) for s in ok)
    if rng is None:
        (ab, it, mv), _ = c.most_common(1)[0]
    else:  # sample a world in proportion to how often the generator produces each consistent set
        keys = list(c)
        (ab, it, mv) = keys[rng.choices(range(len(keys)), weights=[c[k] for k in keys])[0]]
    # keep revealed moves first, then fill from the modal set
    moves = list(revealed_moves) + [m for m in mv if m not in rm]
    return ability or ab, item or it, moves[:4]


def _stat(base, L, hp=False):
    if hp:
        return (2 * base + 31 + 21) * L // 100 + L + 10
    return (2 * base + 31 + 21) * L // 100 + 5


def _types(p):
    ts = [t.name.lower() for t in p.types if t is not None][:2]
    return tuple(ts + ["typeless"] * (2 - len(ts)))


def conv(p, ours, fmt_, active, allowed=None, rng=None):
    """poke-env Pokemon -> poke_engine.Pokemon."""
    L = p.level or 84
    if p.fainted:
        return pe.Pokemon.create_fainted()
    if ours:
        st = p.stats
        maxhp = p.max_hp
        hp = p.current_hp
        stats = (st["atk"], st["def"], st["spa"], st["spd"], st["spe"])
        ab, it = p.ability or "none", p.item or "none"
        moves = [m.id for m in p.moves.values()]
    else:
        b = p.base_stats
        maxhp = _stat(b["hp"], L, True)
        hp = max(1, round(p.current_hp_fraction * maxhp))
        stats = tuple(_stat(b[k], L) for k in ("atk", "def", "spa", "spd", "spe"))
        known_item = p.item if p.item and p.item != "unknown_item" else ("none" if p.item == "" else None)
        ab, it, moves = guess_set(fmt_, p.species, L, [m.id for m in p.moves.values()], p.ability, known_item, rng)
    mvs = []
    for mid in moves[:4]:
        e = move_id(mid)
        if e:
            pp = 16
            mo = p.moves.get(mid)
            if mo is not None and ours:
                pp = max(mo.current_pp, 0)
            dis = allowed is not None and mid not in allowed
            mvs.append(pe.Move(id=e, pp=pp, disabled=dis))
    if not mvs:
        mvs = [pe.Move(id="struggle")]
    ts = _types(p)
    tera = getattr(p, "is_terastallized", False)
    tt = getattr(p, "tera_type", None)
    tera_kw = {}
    if tera and tt is not None:
        ts = (tt.name.lower(), "typeless")
        tera_kw = dict(terastallized=True, tera_type=tt.name.lower())
    return pe.Pokemon(**tera_kw, id=p.species, level=L, types=ts, base_types=ts, hp=int(hp), maxhp=int(maxhp), ability=ab or "none",
                      base_ability=ab or "none", item=it or "none", attack=stats[0], defense=stats[1], special_attack=stats[2],
                      special_defense=stats[3], speed=stats[4],
                      status=STATUS.get(p.status.name.lower(), "none") if p.status else "none",
                      weight_kg=float(p.weight or 50.0), moves=mvs)


def placeholder():
    st = _stat(90, 84)
    return pe.Pokemon(id=PLACEHOLDER, level=84, types=("typeless", "typeless"), base_types=("typeless", "typeless"),
                      hp=_stat(90, 84, True), maxhp=_stat(90, 84, True), attack=st, defense=st, special_attack=st,
                      special_defense=st, speed=st, moves=[pe.Move(id="tackle")])


def _side(mons, active_idx, conds, active_poke):
    sck = {}
    for k, v in conds.items():
        name = SIDE_COND.get(k.name.lower())
        if name:
            sck[name] = int(v) if name in ("spikes", "toxic_spikes") else (1 if name in ("stealth_rock", "sticky_web") else 5)
    kw = dict(pokemon=mons, active_index=pe.PokemonIndex(str(active_idx)), side_conditions=pe.SideConditions(**sck))
    if active_poke is not None:
        for k, attr in BOOST_KEYS.items():
            v = active_poke.boosts.get(k, 0)
            if v:
                kw[attr] = int(v)
        vol = set()
        eff = {e.name.lower() for e in (active_poke.effects or {})}
        if "substitute" in eff:
            vol.add("substitute")
            kw["substitute_health"] = mons[active_idx].maxhp // 4
        if "leech_seed" in eff:
            vol.add("leechseed")
        if "confusion" in eff:
            vol.add("confusion")
        if vol:
            kw["volatile_statuses"] = vol
    return pe.Side(**kw)


def from_battle(b, fmt_, rng=None):
    """Returns (engine State with side_one = us, our team list, opponent team list) in model.from_battle's order."""
    us = list(b.team.values())
    them = list(b.opponent_team.values())
    allowed = None
    if b.available_moves and not b.force_switch:
        allowed = {m.id for m in b.available_moves}  # choice lock / encore / disable / taunt, as Showdown reports it
    m0 = [conv(p, True, fmt_, p.active, allowed if p.active else None) for p in us]
    m1 = [conv(p, False, fmt_, p.active, rng=rng) for p in them] + [placeholder() for _ in range(6 - len(them))]
    m0 += [pe.Pokemon.create_fainted() for _ in range(6 - len(m0))]
    a0 = next((i for i, p in enumerate(us) if p.active), 0)
    a1 = next((i for i, p in enumerate(them) if p.active), 0)
    kw = {}
    for w in (b.weather or {}):
        if WEATHER.get(w.name.lower()):
            kw.update(weather=pe.Weather(WEATHER[w.name.lower()]), weather_turns_remaining=3)
    for f in (b.fields or {}):
        n = f.name.lower()
        if n in TERRAIN:
            kw.update(terrain=pe.Terrain(TERRAIN[n]), terrain_turns_remaining=3)
        if n == "trick_room":
            kw.update(trick_room=True, trick_room_turns_remaining=3)
    s = pe.State(side_one=_side(m0, a0, b.side_conditions, us[a0] if us else None),
                 side_two=_side(m1, a1, b.opponent_side_conditions, them[a1] if them else None), **kw)
    return s


# ---------------- engine helpers ----------------
def side(s, i):
    return s.side_one if i == 0 else s.side_two


def active(s, i):
    sd = side(s, i)
    return sd.pokemon[int(sd.active_index)]


def must_switch(s, i):
    sd = side(s, i)
    return sd.force_switch or sd.pokemon[int(sd.active_index)].hp <= 0


def bench(s, i):
    sd = side(s, i)
    a = int(sd.active_index)
    return [k for k, m in enumerate(sd.pokemon) if k != a and m.hp > 0 and m.id.lower() not in ("none", PLACEHOLDER)]


def alive(s, i):
    return sum(m.hp > 0 for m in side(s, i).pokemon)


def terminal(s):
    b = any(m.hp > 0 for m in s.side_two.pokemon)
    if not b:
        return 1.0
    a = any(m.hp > 0 for m in s.side_one.pokemon)
    a, b = int(a), int(b)
    if b == 0:
        return 1.0
    if a == 0:
        return 0.0
    return None


def options(s, i):
    """Legal engine choices for side i: list of (abstract action, engine string)."""
    sd = side(s, i)
    if must_switch(s, i):
        return [(("s", k), sd.pokemon[k].id.lower()) for k in bench(s, i)]
    act = active(s, i)
    out = [(("m", k), m.id.lower()) for k, m in enumerate(act.moves) if m.id.lower() != "none" and not m.disabled and m.pp > 0]
    if not out:
        out = [(("m", -1), "struggle")]
    if not sd.force_trapped:
        out += [(("s", k), sd.pokemon[k].id.lower()) for k in bench(s, i)]
    return out


def sync(mo_root, s):
    """Abstract model.S for Laya: copy of the root abstract state with dynamic fields taken from engine state s."""
    m = mo_root.copy()
    for i in (0, 1):
        sd = side(s, i)
        for k, mon in enumerate(m.sides[i]):
            if k >= 6 or mon.unseen:
                continue
            em = sd.pokemon[k]
            mon.hp = em.hp / em.maxhp if em.maxhp else 0.0
            mon.status = STATUS_BACK.get(str(em.status).lower(), "")
            mon.boosts = {}
        m.act[i] = int(sd.active_index)
        a = m.sides[i][m.act[i]]
        a.boosts = {k: getattr(sd, attr) for k, attr in BOOST_KEYS.items() if k in Mo.STATS and getattr(sd, attr)}
    return m


# ---------------- leaves ----------------
FP_BOOST_MULT = {6: 3.3, 5: 3.15, 4: 3.0, 3: 2.5, 2: 2.0, 1: 1.0, 0: 0.0, -1: -1.0, -2: -2.0, -3: -2.5, -4: -3.0, -5: -3.15, -6: -3.3}
FP_BOOST_W = {"attack_boost": 30.0, "defense_boost": 15.0, "special_attack_boost": 30.0, "special_defense_boost": 15.0,
              "speed_boost": 30.0}
FP_STATUS = {"freeze": -40.0, "sleep": -25.0, "paralyze": -25.0, "toxic": -30.0, "poison": -10.0}
FP_SIDE = {"stealth_rock": -10.0, "spikes": -7.0, "toxic_spikes": -7.0, "sticky_web": -25.0, "reflect": 20.0,
           "light_screen": 20.0, "aurora_veil": 40.0, "tailwind": 7.0}


def fp_score(s):
    """Port of poke-engine's gen8 evaluate (MIT, pmariglia): HP, alive bonus, status, active boosts, side conditions."""
    tot = 0.0
    for i, sign in ((0, 1.0), (1, -1.0)):
        sd = side(s, i)
        a = int(sd.active_index)
        mons = sd.pokemon
        for k, m in enumerate(mons):
            if m.hp <= 0:
                continue
            v = 100.0 * m.hp / max(m.maxhp, 1)
            st = str(m.status).lower()
            if st == "burn":
                v -= 25.0
            v += FP_STATUS.get(st, 0.0)
            v = max(v, 0.0) + 30.0
            if m.item and m.item != "none":
                v += 10.0
            if k == a:
                v += sum(FP_BOOST_MULT[max(-6, min(6, getattr(sd, attr)))] * w for attr, w in FP_BOOST_W.items())
            tot += sign * v
        sc = sd.side_conditions
        alive_n = sum(m.hp > 0 for m in mons)
        for name, w in FP_SIDE.items():
            n = getattr(sc, name)
            if n:
                tot += sign * w * (n if name in ("spikes", "toxic_spikes") else 1) * (alive_n if w < 0 else 1)
    return tot


def fp_value(s, check=True):
    t = terminal(s) if check else None
    if t is not None:
        return t
    return min(max(0.5 + fp_score(s) / 1560.0, 0.0025), 0.9975)


def hp_value(s, check=True):
    t = terminal(s) if check else None
    if t is not None:
        return t
    d = sum(m.hp / max(m.maxhp, 1) for m in s.side_one.pokemon if m.hp > 0) - \
        sum(m.hp / max(m.maxhp, 1) for m in s.side_two.pokemon if m.hp > 0)
    return 0.5 + d / 12
