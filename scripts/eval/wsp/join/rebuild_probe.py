#!/usr/bin/env python3
"""Fidelity probe for product search in JOIN mode: rebuild the decision point from the client view.

In EDOPro join mode we hold no engine: the only state we have is the client message stream
(`StreamState`/`StreamView`, src/decklight/play/stream.py). The product search (search/play.py,
search/determinize.py) builds its worlds by REPLAYING the game from the true seed + config, which
join mode never sees. The alternative ("rebuild at root", play/snapshot.build_config) builds each
world directly AT the current decision from a puzzle start (`DuelConfig.setup` /
`duel.Placement`): visible cards in place, hidden cards sampled, and the duel started there.

This probe measures how much of the true decision survives that rebuild, on local self-play games
where the true engine is available. At every outer decision of the searcher seat it:

  1. takes ONLY what the client view exposes (`StreamState`, fed the same filtered packet stream
     the host sends a network client -- scripts/eval/audit/client_parity.py proves that view's option
     lists equal the engine's);
  2. rebuilds a world with the TRUE hidden cards filled in (oracle fill, so a mismatch is a
     rebuild error, never a sampling error);
  3. compares the legal option keys (search/determinize.option_key) at the rebuilt root with the
     true decision's, exactly and per decision kind.

Two arms:
  direct  -- the rebuilt world stops at its own first decision (what today's API gives: turn 1,
             DRAW phase; no turn/phase/player/LP API).
  drive   -- the rebuilt world is driven with neutral (pass) answers until it reaches the true
             (turn, phase) with the phase's command prompt. This is the upper bound a
             turn/phase-setting API would unlock for the decisions that do not need a chain,
             a resolving effect or per-turn flags.

Exit codes: 0 report written; 2 ALERT (nothing probed / a probe invariant broke).

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/join/rebuild_probe.py \
        --games data/cache/wsp_qdata/pub --decisions 400 --out runs/wsp-join-probe/report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks import load_ydk  # noqa: E402
from decklight.edopro import filter as F  # noqa: E402
from decklight.edopro import protocol as P  # noqa: E402
from decklight.engine import constants as C  # noqa: E402
from decklight.engine.actions import Kind  # noqa: E402
from decklight.engine.cpp_env import CppEnv  # noqa: E402
from decklight.engine.duel import DuelConfig, Engine, Placement  # noqa: E402
from decklight.engine.env import PyEnv  # noqa: E402
from decklight.play.stream import StreamState  # noqa: E402
from decklight.search.determinize import option_key  # noqa: E402

DECK_DIRS = [ROOT / "decks" / "gauntlet", ROOT / "decks" / "pool", ROOT / "decks" / "newcards"]

# decision kind buckets (brief Q2): the phase command prompts, chain windows, everything else
_KIND_BY_MSG = {
    C.MSG_SELECT_IDLECMD: "idle",
    C.MSG_SELECT_BATTLECMD: "battle",
    C.MSG_SELECT_CHAIN: "chain",
}
CMD_TYPE = {"idle": C.MSG_SELECT_IDLECMD, "battle": C.MSG_SELECT_BATTLECMD}

# neutral answers that advance/no-op a decision without doing anything (order = preference)
_NEUTRAL = (int(Kind.TO_END), int(Kind.FINISH), int(Kind.PASS), int(Kind.NO), int(Kind.CANCEL))
_TO_BATTLE, _TO_MAIN2, _TO_END = int(Kind.TO_BATTLE), int(Kind.TO_MAIN2), int(Kind.TO_END)
# The core's phase values increase through a turn: DRAW 1, STANDBY 2, MAIN1 4, BATTLE_START 8,
# BATTLE_STEP 0x10, DAMAGE 0x20, DAMAGE_CAL 0x40, BATTLE 0x80, MAIN2 0x100, END 0x200
# (constants.PHASE_*). The battle command itself is issued at PHASE_BATTLE_START (8).
_P_MAIN1, _P_BATTLE_START, _P_MAIN2 = 0x4, 0x8, 0x100


def alert(msg: str) -> None:
    print(f"ALERT rebuild_probe: {msg}", flush=True)


# --- deck/name helpers -----------------------------------------------------------------------


def find_deck(name: str, extra: list[Path]) -> list[Path]:
    out = []
    for d in [*extra, *DECK_DIRS]:
        if d.is_dir():
            out += [p for p in d.glob("*.ydk") if p.stem.lower() == name.lower()]
    return out


def card_names(codes: set[int]) -> dict[int, str]:
    """code -> name from data/cards/cards.cdb (examples only; empty when unreadable)."""
    import sqlite3

    paths = [ROOT / "data" / "cards" / "cards.cdb"]
    out: dict[int, str] = {}
    for p in paths:
        if not p.is_file() or not codes:
            continue
        try:
            db = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            ids = sorted(codes)
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                q = f"select id, name from texts where id in ({','.join('?' * len(chunk))})"
                out.update({int(a): str(b) for a, b in db.execute(q, chunk)})
            db.close()
        except Exception:  # noqa: BLE001 -- names are cosmetic
            pass
    return out


def key_str(k: tuple[int, ...], names: dict[int, str]) -> str:
    kind, code, d1, d2, arg, msg, loc, ctrl = k
    try:
        kn = Kind(kind).name
    except ValueError:
        kn = str(kind)
    card = f" {names.get(code, hex(code))}" if code else ""
    return f"{kn}{card}[desc={d1}:{d2} arg={arg} msg={msg} loc={loc} ctrl={ctrl}]"


# --- config resolution -----------------------------------------------------------------------


def resolve_cfg(engine: Engine, rec: dict, extra: list[Path]) -> DuelConfig:
    """The record's DuelConfig, validated by an exact product-mode replay."""
    names = rec["decks"]
    cands = [find_deck(n, extra) for n in names]
    if any(not c for c in cands):
        raise FileNotFoundError(f"deck not found: {names}")
    tried = []
    for p0 in cands[0]:
        for p1 in cands[1]:
            cfg = DuelConfig(load_ydk(p0), load_ydk(p1), seed=int(rec["seed"]))
            tried.append(f"{p0.parent.name}/{p0.stem}+{p1.parent.name}/{p1.stem}")
            env = PyEnv(engine, cfg, auto_single=True)
            try:
                obs = env.reset()
                for c in rec["choices"]:
                    if obs is None:
                        break
                    obs = env.step(int(c))
                actors = [e.actor for e in env.history]
                if obs is None and env.done and env.winner == rec["winner"] and actors == rec["actors"]:
                    return cfg
            except (IndexError, ValueError):
                continue
    raise RuntimeError(f"no deck combo replays game {rec.get('game_idx')}: tried {tried}")


# --- the client-faithful rebuild -------------------------------------------------------------


def _pos(loc: int, pos: int) -> int:
    """A legal placement position for a location (Placement.position, duel.DEFAULT_POSITION)."""
    up = bool(pos & C.POS_FACEUP)
    if loc == C.LOCATION_MZONE:
        if pos & C.POS_FACEUP:
            return C.POS_FACEUP_ATTACK if pos & C.POS_ATTACK else C.POS_FACEUP_DEFENSE
        return C.POS_FACEDOWN_ATTACK if pos & C.POS_ATTACK else C.POS_FACEDOWN_DEFENSE
    if loc in (C.LOCATION_SZONE, C.LOCATION_HAND):
        return C.POS_FACEUP if up else C.POS_FACEDOWN
    return C.POS_FACEUP if (up or not pos) else C.POS_FACEDOWN


class Oracle:
    """The TRUE board (local self-play only): hidden codes for the oracle fill."""

    def __init__(self, duel) -> None:
        self.slots: dict[tuple[int, int], list[int | None]] = {}
        self.lists: dict[tuple[int, int], list[int]] = {}
        for p in (0, 1):
            for loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
                row = duel.query_location(p, loc)
                self.slots[(p, loc)] = [None if c is None else int(c.code) for c in row]
            for loc in (C.LOCATION_HAND, C.LOCATION_GRAVE, C.LOCATION_REMOVED,
                        C.LOCATION_DECK, C.LOCATION_EXTRA):
                self.lists[(p, loc)] = [int(c.code) if c is not None else 0
                                        for c in duel.query_location(p, loc)]

    def slot_code(self, p: int, loc: int, seq: int, fallback: list[int]) -> int:
        row = self.slots.get((p, loc)) or []
        if 0 <= seq < len(row) and row[seq]:
            return row[seq]
        return fallback[0] if fallback else 0

    def list_code(self, p: int, loc: int, seq: int, fallback: list[int]) -> int:
        row = self.lists.get((p, loc)) or []
        if 0 <= seq < len(row) and row[seq]:
            return row[seq]
        return fallback[0] if fallback else 0


class _Deck:
    __slots__ = ("main", "extra")

    def __init__(self, main, extra) -> None:
        self.main, self.extra = list(main), list(extra)


def rebuild_config(state: StreamState, seat: int, cards_db: dict, oracle: Oracle,
                   deck_list: Counter, extra_list: list[int], seed: int) -> tuple[DuelConfig, dict]:
    """A puzzle-start `DuelConfig` built from the client view (+ oracle codes for hidden slots).

    Structure (counts, slots, positions, what is where) comes from `state` alone; a code the
    client never saw is filled from `oracle` (the true card at that slot / the true multiset).
    """
    notes: Counter = Counter()
    places: list[Placement] = []
    used_own = Counter()  # our main-deck cards already placed elsewhere
    opp = 1 - seat
    our_extra = Counter(extra_list)
    # The core always opens with team 0 as the first turn player, and the client knows who went
    # first (StreamState.first_player, from MSG_NEW_TURN turn 1). Give core team 0 that seat, so
    # the rebuilt turn T has the same turn player as the true turn T.
    mirror = 1 if state.first_player == 1 else 0 if state.first_player == 0 else 0
    team = (lambda p: p ^ mirror)
    notes["mirror"] = mirror

    def extra_kind(code: int) -> bool:
        d = cards_db.get(code)
        return bool(d and d.type & (C.TYPE_FUSION | C.TYPE_SYNCHRO | C.TYPE_XYZ | C.TYPE_LINK))

    def take_from_our_lists(code: int, owner: int, loc: int) -> None:
        if owner != seat:
            return
        # an extra-deck card (fusion/synchro/xyz/link) cannot be in the main deck list
        if our_extra[code] > 0 and extra_kind(code):
            our_extra[code] -= 1
        elif deck_list[code] > 0:
            used_own[code] += 1
        elif our_extra[code] > 0:
            our_extra[code] -= 1
        else:
            notes["placed_not_in_lists"] += 1  # a token, or our card the client saw as theirs

    for p in (0, 1):
        for loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
            for seq, c in enumerate(state.slots[(p, loc)]):
                if c is None:
                    continue
                pool = [code for code in (oracle.slots.get((p, loc)) or []) if code]
                code = int(c.code) or oracle.slot_code(p, loc, seq, pool)
                notes["hidden_slot_oracle"] += 0 if c.code else 1
                places.append(Placement(team(p), code, loc, seq, _pos(loc, c.position)))
                take_from_our_lists(code, int(c.owner) if c.owner is not None else p, loc)
        for loc in (C.LOCATION_HAND, C.LOCATION_GRAVE, C.LOCATION_REMOVED):
            for seq, c in enumerate(state.lists[(p, loc)]):
                if c is None or not c.code and not oracle.lists.get((p, loc)):
                    continue
                code = int(c.code)
                if not code:
                    code = oracle.list_code(p, loc, seq, oracle.lists.get((p, loc)) or [])
                    notes["hidden_list_oracle"] += 1
                places.append(Placement(team(p), code, loc, seq, _pos(loc, c.position)))
                take_from_our_lists(code, int(c.owner) if c.owner is not None else p, loc)

    # near-deck pools: our deck list minus placed cards, the opponent's from the oracle
    own_deck = deck_list - used_own
    n_own = int(state.deck_count[seat])
    n_opp = int(state.deck_count[opp])
    if sum(own_deck.values()) != n_own:
        notes["own_deck_count_fix"] += 1
    own_main = [code for code, n in own_deck.items() for _ in range(max(0, n))]
    own_main = own_main[:n_own] + [0] * max(0, n_own - len(own_main))
    own_main = [c if c else (deck_list.most_common(1)[0][0] if deck_list else 0) for c in own_main]
    opp_true = [c for c in (oracle.lists.get((opp, C.LOCATION_DECK)) or []) if c]
    opp_main = opp_true[:n_opp]
    if len(opp_main) != n_opp:
        notes["opp_deck_count_fix"] += 1
        fill = [c for c in (oracle.lists.get((opp, C.LOCATION_DECK)) or []) if c] or [
            c for c in oracle.lists.get((opp, C.LOCATION_HAND)) or [] if c]
        opp_main = (opp_main + (fill or [deck_list.most_common(1)[0][0]]))[:n_opp]

    own_extra = [c for c, n in our_extra.items() for _ in range(max(0, n))]
    for c in state.lists[(seat, C.LOCATION_EXTRA)]:
        if c is not None and c.code and c.code not in own_extra:
            own_extra.append(int(c.code))  # a card the client saw in the extra deck
    opp_extra = [c for c in (oracle.lists.get((opp, C.LOCATION_EXTRA)) or []) if c]
    for c in state.lists[(opp, C.LOCATION_EXTRA)]:
        if c is not None and c.code:
            notes["opp_extra_seen"] += 1

    our_main = own_main if team(seat) == 0 else opp_main
    their_main = opp_main if team(seat) == 0 else own_main
    our_x = own_extra if team(seat) == 0 else opp_extra
    their_x = opp_extra if team(seat) == 0 else own_extra
    cfg = DuelConfig(
        deck0=_Deck(our_main, our_x),
        deck1=_Deck(their_main, their_x),
        seed=seed, lp=max(1, min(int(state.lp[0]), int(state.lp[1]))),
        hand=0, draw=0, setup=tuple(places), shuffle=False,
    )
    notes["lp_split"] = 1 if state.lp[0] != state.lp[1] else 0
    notes["lp"] = [int(state.lp[0]), int(state.lp[1])]
    notes["deck_counts"] = [int(state.deck_count[0]), int(state.deck_count[1])]
    return cfg, dict(notes)


# --- the driver ------------------------------------------------------------------------------


def neutral_index(obs) -> int | None:
    acts, mask = obs["actions"], obs["action_mask"].astype(bool)
    legal = [i for i in range(len(mask)) if mask[i]]
    for kind in _NEUTRAL:
        for i in legal:
            if int(acts[i][0]) == kind:
                return i
    return None


def phase_index(obs, want: int) -> int | None:
    acts, mask = obs["actions"], obs["action_mask"].astype(bool)
    legal = [i for i in range(len(mask)) if mask[i]]
    for i in legal:
        if int(acts[i][0]) == want:
            return i
    return None


def drive_to(env: CppEnv, obs, target_turn: int, target_phase: int,
             trace: list | None = None) -> tuple[object, str | None]:
    """Drive the rebuilt duel to (turn, phase) with the phase's command prompt pending.

    Returns (obs, reason): reason None on arrival, else why it could not get there.
    """
    for _ in range(500):
        if obs is None:
            return None, "ended"
        turn, phase = int(obs["global"][2]), int(obs["global"][3])
        if trace is not None:
            acts, mask = obs["actions"], obs["action_mask"].astype(bool)
            trace.append((turn, phase, int(obs["global"][21]), int(obs["global"][20]),
                          [int(acts[i][0]) for i in range(len(mask)) if mask[i]]))
        if turn > target_turn:
            return obs, "overshoot"
        if turn == target_turn and phase == target_phase:
            return obs, None
        if turn < target_turn:
            i = neutral_index(obs)
        elif phase < target_phase:  # same turn: walk the phases up (values increase through the turn)
            if phase == _P_MAIN1:
                i = phase_index(obs, _TO_BATTLE) if target_phase > _P_MAIN1 else None
            elif _P_BATTLE_START <= phase < _P_MAIN2:
                i = phase_index(obs, _TO_MAIN2) if target_phase >= _P_MAIN2 else phase_index(obs, _TO_END)
            else:
                i = neutral_index(obs)
            if i is None:
                i = neutral_index(obs)
        else:  # past the target phase in the same turn
            return obs, "phase_overshoot"
        if i is None:
            return obs, "no_neutral"
        obs = env.step(i)
    return obs, "timeout"


# --- the probe -------------------------------------------------------------------------------


def decision_keys(obs) -> list[tuple[int, ...]]:
    mask = obs["action_mask"].astype(bool)
    return sorted(option_key(r) for r, m in zip(obs["actions"], mask) if m)


def obs_diff(a: dict, b: dict | None) -> list[str]:
    """Keys of the rebuilding seat's obs that differ from the true one (``priv_code`` skipped)."""
    if b is None:
        return ["<none>"]
    out = []
    for k in a:
        if k == "priv_code":
            continue
        if k not in b:
            out.append(k)
            continue
        va, vb = a[k], b[k]
        try:
            same = va.shape == vb.shape and bool((va == vb).all())
        except AttributeError:
            same = va == vb
        if not same:
            out.append(k)
    return sorted(out)


def diff_cols(a, b) -> list[int]:
    """Columns of two 2-D obs arrays that differ (empty when a row/shape mismatch: use obs_diff)."""
    try:
        if a.shape != b.shape:
            return [-1]
        ne = (a != b)
        return sorted(int(i) for i in range(a.shape[1]) if ne[:, i].any())
    except (AttributeError, IndexError):
        return [-1]


# Option kinds whose presence depends on per-turn state the puzzle start cannot set (normal
# summon/set already used, position already changed, already attacked, special-summon count).
FLAG_KINDS = {int(Kind.SUMMON), int(Kind.MSET), int(Kind.REPOS), int(Kind.ATTACK), int(Kind.SPSUMMON)}


def compare(true_keys: list[tuple[int, ...]], reb_keys: list[tuple[int, ...]]) -> dict:
    t, r = Counter(true_keys), Counter(reb_keys)
    return {
        "match": t == r,
        "missing": sorted((t - r).elements()),
        "extra": sorted((r - t).elements()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", required=True, help="game dir(s) or glob(s) with games-*.jsonl")
    ap.add_argument("--decisions", type=int, default=400, help="cap on probed decisions")
    ap.add_argument("--max-games", type=int, default=40)
    ap.add_argument("--deck-dir", action="append", default=[], help="extra dir for deck names")
    ap.add_argument("--arms", default="direct,drive", help="direct,drive")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "wsp-join-probe" / "report.json")
    ap.add_argument("--examples", type=int, default=6, help="failure examples printed per kind")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", default=None, metavar="GAME:K",
                    help="print the drive trace and key diff for one decision (e.g. 0:149)")
    a = ap.parse_args()

    arms = [x for x in a.arms.split(",") if x.strip()]
    bad_arm = [x for x in arms if x not in ("direct", "drive")]
    if bad_arm:
        alert(f"unknown arm(s) {bad_arm}")
        raise SystemExit(2)
    files: list[str] = []
    for g in a.games.split(","):
        p = Path(g)
        if p.is_dir():
            files += [str(x) for x in sorted(p.glob("games-*.jsonl"))]
        else:
            files += sorted(glob.glob(g))
    if not files:
        alert(f"no games-*.jsonl under {a.games}")
        raise SystemExit(2)
    recs = []
    for f in files:
        recs += [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]
    recs = [r for r in recs if not r.get("truncated")][: a.max_games]
    if not recs:
        alert("no usable records")
        raise SystemExit(2)

    t0 = time.perf_counter()
    engine = Engine()
    names_dbg: dict[int, str] = {}
    extra_dirs = [Path(d) for d in a.deck_dir]
    rows: list[dict] = []
    reasons: Counter = Counter()
    kind_counts: Counter = Counter()
    games_done = 0
    skipped: Counter = Counter()

    for rec in recs:
        if len(rows) >= a.decisions:
            break
        gid = rec.get("game_idx", "?")
        try:
            cfg = resolve_cfg(engine, rec, extra_dirs)
        except (FileNotFoundError, RuntimeError) as e:
            skipped["resolve"] += 1
            print(f"skip game {gid}: {e}", flush=True)
            continue
        seat = int(rec["s_seat"])

        from decklight.edopro.product_bot import product_to_host

        host_choices = product_to_host(engine, cfg, rec["choices"])
        env = PyEnv(engine, cfg, auto_single=False)
        obs = env.reset()
        state = StreamState(list(cfg.deck0.main if seat == 0 else cfg.deck1.main),
                            list(cfg.deck0.extra if seat == 0 else cfg.deck1.extra), engine.cards, seat)
        stream_deck = Counter(cfg.deck0.main if seat == 0 else cfg.deck1.main)
        stream_extra = list(cfg.deck0.extra if seat == 0 else cfg.deck1.extra)
        n0, e0 = len(cfg.deck0.main), len(cfg.deck0.extra)
        n1, e1 = len(cfg.deck1.main), len(cfg.deck1.extra)
        state.feed(P.build_start(cfg.lp, n0, e0, n1, e1, seat))
        for s in (0, 1):
            p = F.refresh_packet(env.duel, ("loc", s, C.LOCATION_EXTRA), seat)
            if p is not None:
                state.feed(p)
        sent = 0
        last_dec = None

        def pump() -> None:
            nonlocal sent
            new = env.duel.trace[sent:]
            sent = len(env.duel.trace)
            for raw in new:
                for ref in F.before_refreshes(raw):
                    p = F.refresh_packet(env.duel, ref, seat)
                    if p is not None:
                        state.feed(p)
                msg = F.filtered_message(raw, seat)
                if msg is not None:
                    state.feed(msg)
                for ref in F.after_refreshes(raw):
                    p = F.refresh_packet(env.duel, ref, seat)
                    if p is not None:
                        state.feed(p)

        i = 0
        while not env.done and len(rows) < a.decisions:
            pump()
            if env.done:
                break
            player, opts = env.player, env.opts
            cur_dec = env.dec
            first = cur_dec is not last_dec
            if player == seat and first and len(opts) > 1:
                turn, phase = env.duel.turn, env.duel.phase
                msg_type = int(env.dec.msg.type)
                kind = _KIND_BY_MSG.get(msg_type, "selection")
                dbg = False
                if a.debug and ":" in a.debug:
                    dg, dk = a.debug.split(":")
                    dbg = str(gid) == dg and i == int(dk)
                true_keys = decision_keys(obs)
                oracle = Oracle(env.duel)
                try:
                    reb, notes = rebuild_config(state, seat, engine.cards, oracle, stream_deck,
                                               stream_extra, seed=1 + i)
                except Exception as e:  # noqa: BLE001 -- a rebuild crash is a failure reason
                    reasons["rebuild_error"] += 1
                    rows.append({"game": gid, "k": i, "kind": kind, "error": f"{type(e).__name__}: {e}"})
                    traceback.print_exc()
                    reb = None
                if reb is not None:
                    if dbg:
                        names_dbg.update(card_names({kk[1] for kk in true_keys}))
                    ev = env.duel.events
                    n_act = sum(1 for e in ev
                                if int(e.turn) == turn and int(e.actor) == env.duel.turn_player)
                    n_act_all = sum(1 for e in ev if int(e.turn) == turn)
                    row = {"game": gid, "k": i, "seat": seat, "kind": kind, "msg_type": msg_type,
                           "n_turn_actions": n_act, "n_turn_events": n_act_all,
                           "turn": turn, "phase": phase, "first_player": env.duel.first_player,
                           "turn_player": env.duel.turn_player, "chain_true": len(state.chain),
                           "n_true": len(true_keys), "true_keys": true_keys, "notes": notes,
                           "parts": {}}  # fmt: skip
                    for arm in arms:
                        t_arm = time.perf_counter()
                        r = CppEnv(engine, reb, True)
                        try:
                            robs = r.reset()
                            arrive = None
                            trace = [] if dbg else None
                            if arm == "drive" and kind in CMD_TYPE:
                                robs, arrive = drive_to(r, robs, turn, phase, trace)
                                # a free-chain window can open in the phase before its command prompt
                                # (e.g. the battle-phase start window): pass it, as the truth did
                                for _ in range(12):
                                    if arrive is not None or robs is None:
                                        break
                                    if int(robs["global"][21]) == CMD_TYPE[kind]:
                                        break
                                    if int(robs["global"][21]) != C.MSG_SELECT_CHAIN:
                                        break
                                    j = neutral_index(robs)
                                    if j is None:
                                        break
                                    robs = r.step(j)
                                    if trace is not None and robs is not None:
                                        trace.append((int(robs["global"][2]), int(robs["global"][3]),
                                                      int(robs["global"][21]), int(robs["global"][20]), None))
                            part = {"turn": None if robs is None else int(robs["global"][2]),
                                    "phase": None if robs is None else int(robs["global"][3]),
                                    "msg_type": None if robs is None else int(robs["global"][21]),
                                    "chain": None if robs is None else int(robs["global"][20]),
                                    "arrive": arrive}
                            if arm == "drive" and kind not in CMD_TYPE:
                                part.update(reachable=False, reason="kind_not_board_prompt")
                            elif robs is None and arrive is None:
                                part.update(reachable=False, reason="ended")
                            else:
                                if arrive is not None:
                                    part.update(reachable=False, reason=arrive)
                                elif int(robs["global"][2]) != turn:
                                    part.update(reachable=False, reason="turn_mismatch")
                                elif int(robs["global"][3]) != phase:
                                    part.update(reachable=False, reason="phase_mismatch")
                                elif int(robs["global"][21]) != CMD_TYPE.get(kind, msg_type):
                                    part.update(reachable=False, reason="prompt_mismatch")
                                else:
                                    rk = decision_keys(robs)
                                    part["reb_keys"] = rk
                                    part.update(reachable=True, **compare(true_keys, rk))
                                    part["obs_diff"] = obs_diff(obs, robs)
                                    part["cards_cols"] = diff_cols(obs["cards"], robs["cards"])
                                    part["global_cols"] = diff_cols(obs["global"].reshape(1, -1),
                                                                    robs["global"].reshape(1, -1))
                                    if not part["match"]:
                                        part["reason"] = ("missing" if part["missing"] and not part["extra"]
                                                          else "extra" if part["extra"] and not part["missing"]
                                                          else "both")
                        except Exception as e:  # noqa: BLE001
                            part = {"reachable": False, "reason": "rebuild_env_error",
                                    "error": f"{type(e).__name__}: {e}"}
                        part["ms"] = round(1000.0 * (time.perf_counter() - t_arm), 1)
                        row["parts"][arm] = part
                        if dbg and trace is not None:
                            print(f"  [debug {gid}:{i}] drive trace (turn, phase, msg, chain, kinds):")
                            for t in trace:
                                print("   ", t)
                        if dbg and robs is not None and "cards" in part.get("obs_diff", []):
                            ca, cb = obs["cards"], robs["cards"]
                            for rr in range(min(len(ca), len(cb))):
                                if (ca[rr] != cb[rr]).any():
                                    print(f"  [debug {gid}:{i}] card row {ca[rr][:8].tolist()} -> "
                                          f"{cb[rr][:8].tolist()} (code loc seq ctrl) "
                                          f"atk {ca[rr][14]}->{cb[rr][14]} def {ca[rr][15]}->{cb[rr][15]} "
                                          f"type {ca[rr][7]}->{cb[rr][7]} status {ca[rr][19]}->{cb[rr][19]}")
                        if dbg:
                            print(f"  [debug {gid}:{i}] arm {arm} -> {part}")
                            print(f"  [debug {gid}:{i}] true keys:")
                            for kk in true_keys:
                                print("    T", key_str(kk, names_dbg))
                            for kk in part.get("reb_keys", []):
                                print("    R", key_str(kk, names_dbg))
                    rows.append(row)
                    kind_counts[kind] += 1
            c = int(host_choices[i]) if i < len(host_choices) else 0
            obs = env.step(c)
            i += 1
            last_dec = cur_dec
        games_done += 1
        print(f"game {gid}: decisions so far {len(rows)} ({time.perf_counter() - t0:.0f}s)", flush=True)
    env = None  # noqa: F841

    if not rows:
        alert("0 decisions probed")
        raise SystemExit(2)

    # ---- aggregate ----
    names = card_names({k[1] for row in rows for k in row.get("true_keys", [])})
    summ: dict = {"games": games_done, "decisions": len(rows), "seconds": round(time.perf_counter() - t0, 1),
                  "kinds": dict(kind_counts), "arms": {}, "skipped": dict(skipped),
                  "reasons": dict(reasons)}  # fmt: skip
    obs_keys_all = ["cards", "card_mask", "card_known", "known_code", "global", "chain", "chain_mask",
                    "actions", "action_mask", "history", "history_mask", "hist_long", "hist_long_mask"]
    for arm in arms:
        agg: dict = {"reachable_total": 0, "match_total": 0, "by_kind": {}, "reasons": Counter(),
                     "pts": Counter(), "extra_kinds": Counter(), "missing_kinds": Counter(),
                     "ms": [], "extra_only": 0, "missing_only": 0, "both": 0, "n_missing": 0, "n_extra": 0,
                     "obs_key_match": Counter(), "obs_rows": 0, "cards_cols": Counter(),
                     "global_cols": Counter(), "flag_only": 0, "acts": []}
        for row in rows:
            part = row.get("parts", {}).get(arm)
            if part is None:
                continue
            k = row["kind"]
            bk = agg["by_kind"].setdefault(k, {"n": 0, "reachable": 0, "match": 0})
            bk["n"] += 1
            if part.get("reachable"):
                agg["reachable_total"] += 1
                bk["reachable"] += 1
                if "obs_diff" in part:
                    agg["obs_rows"] += 1
                    bad = set(part["obs_diff"])
                    for k in obs_keys_all:
                        if k not in bad:
                            agg["obs_key_match"][k] += 1
                    for c in part.get("cards_cols", []):
                        agg["cards_cols"][c] += 1
                    for c in part.get("global_cols", []):
                        agg["global_cols"][c] += 1
                if part.get("match"):
                    agg["match_total"] += 1
                    bk["match"] += 1
                elif part.get("extra") and not part.get("missing") and all(
                        kk[0] in FLAG_KINDS for kk in part["extra"]):
                    agg["flag_only"] += 1
                if not part.get("match"):
                    agg["reasons"][part.get("reason", "?")] += 1
                    miss, extra = part.get("missing", []), part.get("extra", [])
                    agg["n_missing"] += len(miss)
                    agg["n_extra"] += len(extra)
                    for tag, keys in (("missing_kinds", miss), ("extra_kinds", extra)):
                        for kk in keys:
                            try:
                                agg[tag][Kind(kk[0]).name] += 1
                            except ValueError:
                                agg[tag][str(kk[0])] += 1
                    if miss and extra:
                        agg["both"] += 1
                    elif extra:
                        agg["extra_only"] += 1
                    else:
                        agg["missing_only"] += 1
            else:
                agg["reasons"][part.get("reason", "?")] += 1
            if part.get("turn") is not None:
                agg["pts"][f"turn{part['turn']}"] += 1
            if part.get("ms") is not None:
                agg["ms"].append(part["ms"])
            if part.get("reachable") and row.get("n_turn_actions") is not None:
                agg["acts"].append(int(row["n_turn_actions"]))
        ms = agg["ms"]
        agg["ms"] = {"n": len(ms), "mean": round(sum(ms) / len(ms), 2) if ms else 0.0,
                     "p90": round(sorted(ms)[int(0.9 * (len(ms) - 1))], 2) if ms else 0.0,
                     "max": round(max(ms), 1) if ms else 0.0}
        agg["reasons"] = dict(agg["reasons"])
        agg["pts"] = dict(agg["pts"])
        agg["extra_kinds"] = dict(agg["extra_kinds"].most_common())
        agg["missing_kinds"] = dict(agg["missing_kinds"].most_common())
        acts = sorted(agg["acts"])
        agg["acts"] = {"n": len(acts),
                       "median": acts[len(acts) // 2] if acts else 0,
                       "p90": acts[int(0.9 * (len(acts) - 1))] if acts else 0,
                       "max": acts[-1] if acts else 0,
                       "mean": round(sum(acts) / len(acts), 2) if acts else 0.0}
        agg["obs_key_match"] = dict(agg["obs_key_match"])
        agg["cards_cols"] = dict(agg["cards_cols"].most_common())
        agg["global_cols"] = dict(agg["global_cols"].most_common())
        summ["arms"][arm] = agg

    a_out = summ["arms"]

    def rate(x: int, n: int) -> float:
        return round(x / n, 4) if n else 0.0

    print(f"\n{len(rows)} decisions, {games_done} games, {summ['seconds']}s")
    print(f"kinds: {dict(kind_counts)}")
    for arm in arms:
        s = a_out[arm]
        print(f"\narm {arm}: rebuildable {s['reachable_total']}/{len(rows)}, "
              f"exact option-key match {s['match_total']}/{s['reachable_total']} "
              f"({rate(s['match_total'], s['reachable_total'])})")
        for k, bk in sorted(s["by_kind"].items()):
            print(f"  {k:10s} n={bk['n']:4d} rebuildable={bk['reachable']:4d} "
                  f"match={bk['match']:4d} ({rate(bk['match'], bk['reachable'])})")
        print(f"  exact {s['match_total']}, extra-only {s['extra_only']}, missing-only "
              f"{s['missing_only']}, both {s['both']} (missing keys {s['n_missing']}, extra {s['n_extra']})")
        print(f"  non-match / unreachable reasons: {s['reasons']}")
        print(f"  extra option kinds: {s['extra_kinds']}")
        print(f"  missing option kinds: {s['missing_kinds']}")
        print(f"  rebuild+compare ms: mean {s['ms']['mean']} p90 {s['ms']['p90']} max {s['ms']['max']}")
        print(f"  public actions the turn player took this turn (reachable rows): {s['acts']}")
        print(f"  extra-only failures that are per-turn flags only: {s['flag_only']} "
              f"(exact+flag-only = {s['match_total'] + s['flag_only']}/{s['reachable_total']})")
        if s["obs_rows"]:
            print(f"  cards cols that differ (of {s['obs_rows']}): {s['cards_cols']}")
            print(f"  global cols that differ (of {s['obs_rows']}): {s['global_cols']}")
            print("  root obs keys equal to the truth (of "
                  f"{s['obs_rows']} reachable): " + ", ".join(
                      f"{k} {v}/{s['obs_rows']}" for k, v in sorted(s["obs_key_match"].items())))

    # failure examples: the first few per (kind, reason) for the most informative arm
    ex_arm = "drive" if "drive" in arms else arms[0]
    seen: Counter = Counter()
    examples: list[dict] = []
    for row in rows:
        part = row.get("parts", {}).get(ex_arm) or {}
        if not part or part.get("match") or not part.get("reachable"):
            continue
        tag = (row["kind"], part.get("reason", "?"))
        if seen[tag] >= 2:
            continue
        seen[tag] += 1
        examples.append({
            "arm": ex_arm, "game": row["game"], "k": row["k"], "kind": row["kind"],
            "turn": row["turn"], "phase": row["phase"], "chain_true": row["chain_true"],
            "missing": [key_str(k, names) for k in part.get("missing", [])][:6],
            "extra": [key_str(k, names) for k in part.get("extra", [])][:6],
        })
    summ["examples"] = examples
    print(f"\nfailure examples (arm {ex_arm}):")
    for e in examples:
        print(f"  game {e['game']} k {e['k']} {e['kind']} turn {e['turn']} phase {e['phase']}: "
              f"missing={e['missing']} extra={e['extra']}")

    # a compact per-decision table for the report
    slim = []
    for row in rows:
        slim.append({
            "game": row["game"], "k": row["k"], "kind": row["kind"], "turn": row["turn"],
            "phase": row["phase"], "chain_true": row["chain_true"], "n_true": row["n_true"],
            "parts": {arm: {kk: vv for kk, vv in (p or {}).items() if kk != "reb_keys"}
                      for arm, p in row.get("parts", {}).items()},
        })
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summ, "decisions": slim}, indent=1))
    print(f"\nwrote {a.out}")
    if a_out[ex_arm]["reachable_total"] == 0:
        alert(f"arm {ex_arm}: nothing was rebuildable (0 reachable decisions)")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
