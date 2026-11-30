"""Convert human Showdown replays (PokéChamp dataset, milkkarten/pokechamp parquet) into the same per-decision rows
LogMixin writes for bot battles (pos_*.pkl), so build_ds.py / train_laya.py consume them unchanged.

Each replay is parsed twice with poke-env, once from each player's point of view. At every `|turn|` we snapshot our
abstract state (model.from_battle) and the live opponent history (hist_live), exactly what the bot sees at a decision.
Labels are each side's chosen action that turn (hist_live.actions_by_turn). Our own side is filled in with hindsight
(every Pokémon and move our side reveals later in the game), since in real play we know our own team; the opponent
side stays strictly as revealed so far. Turns where either active Pokémon is Dynamaxed, or the action is a Max move,
are dropped (our evaluation has Dynamax off).

usage: replay_ds.py OUT.pkl FMT MIN_ELO PARQUET [PARQUET ...]   (MIN_ELO e.g. 0, 1200, 1400)"""
import logging, os, pickle, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poke_env.battle import Battle
from poke_env.data import to_id_str
import model as Mo
import hist_live as HL

CHAT = {"c", "c:", "j", "J", "l", "L", "n", "N", "inactive", "inactiveoff", "raw", "html", "uhtml", "t:", "chat", "badge",
        "", "rated", "rule", "title", "tier", "gametype", "join", "leave", "name", "bigerror", "error", "message", "hint"}
LOG = logging.getLogger("replay_ds")
LOG.setLevel(logging.CRITICAL)
logging.getLogger("poke-env").setLevel(logging.CRITICAL)
ELO_LO = {"1000-1199": 1000, "1200-1399": 1200, "1400-1599": 1400, "1600-1799": 1600, "1800+": 1800}


def _details(d):
    """The dataset is lowercased; poke-env wants 'L83' and 'F'/'M' in a details string."""
    parts = d.split(", ")
    for i in range(1, len(parts)):
        x = parts[i]
        if x in ("f", "m"):
            parts[i] = x.upper()
        elif re.fullmatch(r"l\d+", x):
            parts[i] = "L" + x[1:]
    return ", ".join(parts)


def _lines(text):
    out = []
    for ln in text.split("\n"):
        if not ln.startswith("|"):
            continue
        ev = ln.split("|")
        if len(ev) < 2 or ev[1] in CHAT:
            continue
        if ev[1] == "player" and (len(ev) < 4 or not ev[3]):  # disconnect notices
            continue
        ev = [x.replace("[from] ability: frisk", "[from] ability: Frisk") for x in ev]
        if ev[1] in ("switch", "drag", "detailschange", "replace", "poke") and len(ev) > 3:
            ev[3] = _details(ev[3])
        out.append(ev)
    return out


def _hindsight(evs):
    """{role: {species: (ident, details, set(move ids))}} for every Pokémon a side sends out."""
    team = {"p1": {}, "p2": {}}
    names = {}
    for ev in evs:
        if ev[1] in ("switch", "drag") and len(ev) > 4:
            role, ident = ev[2][:2], ev[2]
            sp = to_id_str(ev[3].split(",")[0])
            names[(role, ident.split(": ", 1)[-1])] = sp
            team[role].setdefault(sp, [ident[:2] + ": " + ident.split(": ", 1)[-1], ev[3], set()])
        elif ev[1] == "move" and len(ev) > 3 and ev[2][:2] in team:
            if any("[from]" in x for x in ev[4:]):
                continue
            mid = to_id_str(ev[3])
            if mid.startswith(("max", "gmax")):
                continue
            sp = names.get((ev[2][:2], ev[2].split(": ", 1)[-1]))
            if sp in team[ev[2][:2]]:
                team[ev[2][:2]][sp][2].add(mid)
    return team


_SETS = {}


def _randsets(fmt_):
    if fmt_ not in _SETS:
        import json
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine", f"randsets_{fmt_}.json")
        _SETS[fmt_] = json.load(open(p)) if os.path.exists(p) else {}
    return _SETS[fmt_]


def _max_move(a):
    return a is not None and a[0] == "m" and a[1].startswith(("max", "gmax"))


def pov_rows(evs, tag, role, gen, hind, name):
    b = Battle(tag, name, LOG, gen)  # poke-env picks our side by matching this name in the |player| lines
    b._player_role = role
    me = dict(hind[role])
    # pad our side to 6 with plausible random-battle sets (in real play we always know all 6 of ours)
    sets = _randsets(f"gen{gen}randombattle")
    if sets and len(me) < 6:
        import random
        rng = random.Random(tag + role)
        seen = list(hind["p1"]) + list(hind["p2"])
        pool = sorted(sp for sp in sets if not any(sp.startswith(o) or o.startswith(sp) for o in seen))
        for sp in rng.sample(pool, 6 - len(me)):
            lvl, mvs = sets[sp][0][0], sets[sp][0][3]
            me[sp] = [f"{role}: {sp}", f"{sp}, L{lvl}", set(mvs)]
    snaps, rows, bad = {}, [], 0
    for ev in evs:
        if ev[1] == "win":
            continue
        try:
            b.parse_message(ev)
        except Exception:
            bad += 1
            if bad > 3:
                return []
            continue
        if ev[1] != "turn":
            continue
        try:
            # hindsight: make sure our whole (eventually revealed) team and movesets are known
            for sp, (ident, details, mvs) in me.items():
                p = b.get_pokemon(ident, details=details)
                if p._current_hp is None or p._max_hp is None or p._max_hp == 0:
                    p._current_hp, p._max_hp = 100, 100
                for mid in mvs:
                    if mid not in p.moves:
                        p._add_move(mid)
            if b.player_role != role:
                return []
            ours, theirs = b.active_pokemon, b.opponent_active_pokemon
            if ours is None or theirs is None or ours.is_dynamaxed or theirs.is_dynamaxed:
                continue
            s = Mo.from_battle(b)
            for side in s.sides:
                for m in side:
                    m.moves = [x for x in m.moves if not x.id.startswith(("max", "gmax"))] or m.moves
            row = {"turn": b.turn, "forced": False, "state": pickle.dumps(s), "live_hist": HL.live_hist(b, snaps)}
            snaps[b.turn] = s
            rows.append(row)
        except Exception:
            bad += 1
            if bad > 3:
                return []
    abt = HL.actions_by_turn(b)
    for r in rows:
        a = abt.get(r["turn"], {}).get(role)
        r["act"] = None if a is None or _max_move(a) else list(a)
    return rows


def convert(text, tag, gen):
    evs = _lines(text)
    if not any(ev[1] == "turn" for ev in evs):
        return []
    players = {}
    for ev in evs:
        if ev[1] == "player" and len(ev) > 3 and ev[3]:
            players.setdefault(ev[2], ev[3])
    winner = next((ev[2] for ev in evs if ev[1] == "win" and len(ev) > 2), None)
    if winner is None or "p1" not in players or "p2" not in players:
        return []
    hind = _hindsight(evs)
    out = []
    for role in ("p1", "p2"):
        rs = pov_rows(evs, tag, role, gen, hind, players[role])
        won = winner == players[role]
        for r in rs:
            r.update(battle=tag, player=f"{tag}-{role}", won=won, tie=False, cls="Human")
        out.append(rs)
    # build_ds pairs the two sides by (battle, turn): both must be present
    return out if all(out) else []


def main():
    out_path, fmt_, min_elo, files = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    import pyarrow.parquet as pq
    gen = int(re.match(r"gen(\d)", fmt_).group(1))
    lim = int(os.environ.get("MAX_GAMES", "0"))
    n, kept, t0 = 0, 0, time.time()
    with open(out_path, "ab") as f:
        for fn in files:
            t = pq.read_table(fn, columns=["text", "gamemode", "elo", "battle_id"], filters=[("gamemode", "=", fmt_)]).to_pylist()
            for row in t:
                if ELO_LO.get(row["elo"], 0) < min_elo:
                    continue
                n += 1
                try:
                    sides = convert(row["text"], f"h-{row['battle_id']}", gen)
                except Exception:
                    sides = []
                for rs in sides:
                    for r in rs:
                        r["elo"] = row["elo"]
                    pickle.dump(rs, f)
                kept += bool(sides)
                if lim and kept >= lim:
                    break
                if n % 500 == 0:
                    print(f"{fn} games {n} kept {kept} {time.time() - t0:.0f}s", flush=True)
            if lim and kept >= lim:
                break
    print(f"done games {n} kept {kept} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
