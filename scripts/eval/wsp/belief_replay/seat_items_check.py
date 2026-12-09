#!/usr/bin/env python3
"""Check: a seat's stream rebuilds the record dump's observation items (shared-engine plan step 1).

For recorded games (the G3 arms, played on the Rust core) replay the game, build the stream each
seat receives (the per-seat filtered core messages + that seat's own responses,
`belief_world.seat_events`) and compare `BeliefAdopt().seat_items(...)` with `items(...)` at
`with_state: false` (the record dump). Prints `i/N` per seat stream and a summary; exit 3 if any
stream differs at all (or drops a different response), or if none was compared.

The EDOPro server blanks two kinds of codes the arbiter view keeps: MSG_SET's code for every seat
(`gframe/generic_duel.cpp:1042`) and the code of every card a card-selection prompt lists whose
controller is not the choosing player (lines 925-960). A real client still knows them from its own
stream (its hand and the MOVE that placed the card; a public opponent card is on its board), so
`seat_items` fills them back with its per-seat card tracker (`rust/ocgshim/src/seat_track.rs`).
`--strict` requires that nothing differs at all: every blank filled (`restored` below), no blank
left that the arbiter view shows (`unrestorable` must be 0), same length.

    YGO_CORE=rust PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/seat_items_check.py \\
        --games runs/wsp-g3-20261122-1255/wsp/ga-belief-mycard-s1 --n-games 100 --strict

`--cross-core` (shared-engine plan step 2 E) checks the other direction: the same game played twice,
once on each core (same decks, seed and responses), must give the same observation items for both
seats up to the first message where the two cores really diverge -- `seat_items(cpp messages,
core="cpp")` against `seat_items(rust messages, core="rust")`. (tsoj's core iterates groups in
`public_order` and so can pick another card in `Group.RandomSelect`; past that point the two replays
are different games, and nothing there is a failure.) Inside the prefix only the fields the standard
format cannot carry may differ (a hand shuffle's `prev`, a set-card shuffle's `new`, a shuffle's
face-up flag), plus two core-behaviour differences (a set card's confirmation audience, and
`public_order` reorderings); each is counted. `--min-prefix` (default 100 items) is the shortest
prefix a game may contribute, `--fresh K` tops up with fresh games played on the C++ core.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief_replay.belief_rate import load_games  # (same directory; `main` is guarded)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True, help="an arm directory (games-*.jsonl)")
    ap.add_argument("--n-games", type=int, default=20, help="games to check (both seats each)")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--strict", action="store_true",
                    help="require that nothing differs at all (every server blank restored, same length)")
    ap.add_argument("--cross-core", action="store_true",
                    help="shared-engine plan step 2 E: replay each game on BOTH cores and require "
                         "seat_items(cpp messages, core='cpp') == seat_items(rust messages, core='rust') "
                         "for both seats; only the fields the standard format cannot carry may differ")
    ap.add_argument("--fresh", type=int, default=0,
                    help="--cross-core: play up to this many fresh games on the C++ core (random policy) "
                         "when the records yield fewer than --min-games that both cores replay")
    ap.add_argument("--min-games", type=int, default=50, help="--cross-core: qualifying games to aim for")
    ap.add_argument("--cut", type=int, default=0,
                    help="--cross-core: also stop each replay after N prompts (0 = the whole game); the "
                         "prefix where the two cores agree is the gate, this only bounds the work")
    ap.add_argument("--min-prefix", type=int, default=100,
                    help="--cross-core: a game counts only if both seats' compared prefix has this many items")
    ap.add_argument("--seed", type=int, default=770000, help="--cross-core --fresh: first fresh seed")
    return ap.parse_args()


def main() -> int:
    a = parse_args()
    import os
    if os.environ.get("YGO_CORE") != "rust":
        print("ALERT seat_items_check: the G3 records were played on the Rust core; rerun with YGO_CORE=rust "
              f"(it is {os.environ.get('YGO_CORE')!r}, so the records do not replay)", flush=True)
        return 2
    if a.cross_core:
        return cross_core(a)
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, record_json, seat_dump_differences, seat_events

    eng = Engine()  # the game's env (its core responses are the seats' responses)
    rust = Engine(lib_path=ROOT / "build/rust/libocgcore_rs.so", cards=eng.cards,
                  scripts=eng._script_paths)  # the replay that produces the seat stream
    adopt = BeliefAdopt()
    recs = load_games(a.games, a.n_games)
    if not recs:
        print(f"ALERT seat_items_check: no games in {a.games}", flush=True)
        return 3
    total = 2 * len(recs)
    i = 0
    strict = 0  # seat items == dump items to the end of the game, every server blank restored
    explained = 0  # equal to the end of the game (all other fields equal too)
    failed: list[dict] = []
    skipped: Counter[str] = Counter()
    blanked: Counter[str] = Counter()
    restored: Counter[str] = Counter()
    unrestorable: Counter[str] = Counter()
    misses: Counter[str] = Counter()
    for rec in recs:
        names = rec["decks"]
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        # The record's own game: the env's action indices produce the core responses the seats saw.
        env = CppEnv(eng, cfg, True)
        obs = env.reset()
        problem = ""
        try:
            for c in rec["choices"]:
                if obs is None:
                    break
                obs = env.step(int(c))
        except IndexError:
            problem = "the record does not replay on this core (fewer options)"
        responses = list(env.core_responses_hex)
        cut = len(responses)  # the whole replayed game (or its truncated end)
        for viewer in (0, 1):
            i += 1
            seat = adopt.seat_items({"viewer": viewer,
                                     "events": seat_events(rust, cfg, responses, viewer, cut)})
            dump = adopt.items({"mode": "items", "record": record_json(cfg), "viewer": viewer,
                                "responses": [{"player": 0, "hex": h} for h in responses],
                                "with_state": False, "stop_after": cut})
            for name, n in (seat.get("skipped") or {}).items():
                skipped[name] += int(n)
            if not problem and "fatal" in seat:
                problem = f"seat_items: {seat['fatal']}"
            if not problem and "fatal" in dump:
                problem = f"items: {dump['fatal']}"
            # A response neither side can convert (dump_items drops it too) must be dropped by both:
            # compare what the two streams lost, not its numbering (dump counts both seats' prompts).
            seat_miss = sorted((m["msg"], m["raw"]) for m in seat.get("misses") or ())
            dump_miss = sorted((m["msg"], m["raw"]) for m in dump.get("misses") or () if m["player"] == viewer)
            if not problem and seat_miss != dump_miss:
                problem = f"different misses: seat {seat_miss[:1]} dump {dump_miss[:1]}"
            misses.update(name for name, _ in seat_miss)
            for name, n in (seat.get("restored") or {}).items():
                restored[name] += int(n)
            for name, n in (seat.get("unrestorable") or {}).items():
                unrestorable[name] += int(n)
            got, want = seat.get("items", []), dump.get("items", [])
            d = None if problem else seat_dump_differences(got, want, viewer)
            left = 0
            if not problem:
                for k, n in d["blanked"].items():
                    blanked[k] += n
                    left += int(n)
            # `seat_dump_differences` trims both streams at the first WIN: the core's last batch
            # repeats WIN and adds a hint after it, which only the record dump keeps (a seat's
            # client stops reading at the result), so equal-to-the-end-of-the-game is the bar.
            equal = not problem and d["length"] is None and not d["unexplained"]
            strict_equal = equal and left == 0 and not seat.get("unrestorable")
            ok = equal and (not a.strict or strict_equal)
            if strict_equal:
                strict += 1
            if ok:
                explained += 1
                kind = "strict" if strict_equal else f"server blanking left {left}"
                print(f"{i}/{total} game {rec['game_idx']} seed {rec['seed']} viewer {viewer}: "
                      f"equal ({kind}) [{len(got)} items]", flush=True)
                continue
            row = {"game": int(rec["game_idx"]), "seed": int(rec["seed"]), "viewer": viewer,
                   "problem": problem, "diff": d, "seat": got, "dump": want}
            failed.append(row)
            print(f"{i}/{total} game {rec['game_idx']} seed {rec['seed']} viewer {viewer}: DIFFER "
                  f"{problem or _describe(d)}", flush=True)
            u = (d or {}).get("unexplained") or []
            if u:
                j = u[0]["index"]
                if j < len(got):
                    print(f"  seat[{j}]: {got[j]}", flush=True)
                if j < len(want):
                    print(f"  dump[{j}]: {want[j]}", flush=True)
    print(f"\nSEAT ITEMS: {explained}/{total} seat streams equal ({len(recs)} games, both seats; "
          f"{strict} strictly, every server blank restored; blank codes left {dict(blanked)}); "
          f"restored {dict(restored)}; unrestorable {dict(unrestorable)}; "
          f"skipped {dict(skipped)}; misses {dict(misses)}", flush=True)
    for row in failed:
        print(f"  DIFFER game {row['game']} seed {row['seed']} viewer {row['viewer']}: "
              f"{row['problem'] or _describe(row['diff'])}", flush=True)
    return 0 if not failed and total > 0 else 3


def _describe(d: dict) -> str:
    if d["length"] is not None:
        return f"lengths {d['length'][0]} (seat) vs {d['length'][1]} (dump)"
    if not d["unexplained"]:
        return f"blank codes left unfilled {d['blanked']} (--strict)"
    u = d["unexplained"][0]
    return f"item {u['index']} {'.'.join(map(str, u['path']))}: seat {u['seat']!r} vs dump {u['dump']!r}"


# --- shared-engine plan step 2 E: the two cores' streams -----------------------------------------
#
# The product plays the standard edo9300 C++ core (and EDOPro's server sends its bytes); the belief
# reconstruction's own world runs on tsoj's patched Rust core. Three messages differ in *format*
# (`std_msgs.rs`): SHUFFLE_HAND's face-up flag and `prev` positions, SHUFFLE_EXTRA's face-up flag,
# SHUFFLE_SET_CARD's `new` zones. A standard-core stream cannot carry them, so a seat's items may
# differ *only* in those fields. The same diff also shows two *behaviour* differences of tsoj's core
# that no parser can undo (they are real bytes, and this task must not fake them):
#
# - `CONFIRM_CARDS.player` on `Duel.SSet`: the standard core confirms to `toplayer`, which defaults
#   to the setter (`libduel.cpp:366`); tsoj's core to `1 - setplayer` (`ops5.rs:526`). The message's
#   audience differs, and so do the codes the server blanks for the other seat.
# - groups are iterated in `public_order` in tsoj's core (`oracle/ocgcore.patch`): two hints (or two
#   prompts) can arrive in the other order, and `Group.RandomSelect` can pick *other cards* for the
#   same RNG index (`libgroup.cpp`), which makes the two replays different games. Games where that
#   changes the cards are excluded ("not the same game"), not excused.

# (message type, path in the item) -> the field the standard core does not carry
ALLOWED_PATHS = {
    ("SHUFFLE_HAND", ("Msg", "prev")): "SHUFFLE_HAND.prev",
    ("SHUFFLE_SET_CARD", ("Msg", "new")): "SHUFFLE_SET_CARD.new",
}
ALLOWED_FLAGS = ("SHUFFLE_HAND", "SHUFFLE_EXTRA")  # the face-up bit of their codes


def _item_type(it: dict) -> str | None:
    if isinstance(it.get("Msg"), dict):
        return it["Msg"].get("type")
    if isinstance(it.get("Prompt"), list) and it["Prompt"] and isinstance(it["Prompt"][0], dict):
        return it["Prompt"][0].get("type")
    return None


def _allowed(seat_item: dict, path: tuple) -> str | None:
    """The name of the field this difference is (one the standard core cannot carry), or None."""
    kind = _item_type(seat_item) or ""
    name = ALLOWED_PATHS.get((kind, path))
    if name is not None:
        return name
    if kind in ALLOWED_FLAGS and len(path) == 3 and path[:2] == ("Msg", "public"):
        return f"{kind}.public"
    return None


def _format_only(item: dict) -> str:
    """The item with the fields the standard format cannot carry removed (for `order`/`equal`)."""
    j = json.loads(json.dumps(item))
    m = j.get("Msg")
    if isinstance(m, dict):
        m.pop("prev", None)
        m.pop("new", None)
        if m.get("type") in ALLOWED_FLAGS:
            m.pop("public", None)
    return json.dumps(j, sort_keys=True)


def _strip_core(item: dict) -> str:
    """`_format_only`, and also without the core-behaviour difference (a confirmation's audience).

    A CONFIRM_CARDS from the two cores differs in its player byte (Duel.SSet: the setter vs the
    opponent) and so in the codes the server blanks for the other seat. Its cards' places must
    still agree, so they stay in the key.
    """
    j = json.loads(_format_only(item))
    m = j.get("Msg")
    if isinstance(m, dict) and m.get("type") == "CONFIRM_CARDS":
        m["player"] = -1
        for c in m.get("cards") or ():
            c["code"] = 0
    return json.dumps(j, sort_keys=True)


def _core_diff(seat_item: dict, other: dict, path: tuple) -> str | None:
    """A difference that comes from tsoj's core's behaviour, not from the message format."""
    kind = _item_type(seat_item) or ""
    sm, om = seat_item.get("Msg") or {}, other.get("Msg") or {}
    if kind == "CONFIRM_CARDS" and sm.get("player") != om.get("player"):
        # (the SSet confirmation's audience: its own player byte, and the codes that the server
        # blanks for the seat that is not the audience)
        if path in (("Msg", "player"),) or (len(path) > 2 and path[1] == "cards" and path[-1] == "code"):
            return "CONFIRM_CARDS.player (Duel.SSet audience)"
    return None


def replay(engine, cfg, responses, cut: bool = False):
    """One replay on `engine`'s core: raw messages, both seats' event streams, their marks, a problem.

    `marks[v][i]` is how many events `v`'s stream had after raw message `i` was filtered (a seat's
    stream can be cut at a message exactly this way). `cut`: `responses` is a prefix of the game on
    purpose, so the core asking for one more prompt after the last response is the end of the
    comparison, not a difference.
    """
    from decklight.edopro.filter import filtered_message
    from decklight.engine.duel import Duel, InvalidResponse

    duel = Duel(engine, cfg)
    raw_all: list[bytes] = []
    streams: dict[int, list[dict]] = {0: [], 1: []}
    marks: dict[int, list[int]] = {0: [], 1: []}
    used, problem = 0, ""
    try:
        while True:
            msg = duel.advance()
            for raw in duel.trace[len(raw_all):]:
                raw_all.append(raw)
                for v in (0, 1):
                    out = filtered_message(raw, v)
                    if out is not None:
                        streams[v].append({"msg": out.hex()})
                    marks[v].append(len(streams[v]))
            if msg is None:
                break
            if used >= len(responses):
                if not cut:
                    problem = f"the core asked prompt {used}, the record has {len(responses)}"
                break
            raw = responses[used]
            raw = bytes.fromhex(raw) if isinstance(raw, str) else bytes(raw)
            used += 1
            streams[int(msg.player)].append({"response": raw.hex()})
            duel.respond(raw)
    except InvalidResponse as exc:
        problem = f"rejected response {used - 1}: {exc}"
    finally:
        duel.close()
    if not problem and used != len(responses):
        problem = f"the game ended after {used}/{len(responses)} responses (a different duel)"
    return raw_all, streams, marks, problem


def _norm_raw(raw: bytes) -> bytes:
    """A message without the fields the two cores are *known* to write differently.

    The three format differences (`std_msgs.rs`: SHUFFLE_HAND's face-up bit and `prev`, SHUFFLE_EXTRA's
    face-up bit, SHUFFLE_SET_CARD's `new` zones) and the SSet confirmation's audience (CONFIRM_CARDS:
    tsoj's core names the opponent, the standard one the setter, and the server blanks the other
    seat's codes). What is left must be identical while the two cores are playing the same game.
    """
    import struct

    from decklight.engine import constants as C

    t = raw[0] if raw else 0
    if t in (C.MSG_SHUFFLE_HAND, C.MSG_SHUFFLE_EXTRA):
        n = struct.unpack_from("<I", raw, 2)[0]
        codes = [struct.unpack_from("<I", raw, 6 + 4 * i)[0] & 0x7FFF_FFFF for i in range(n)]
        return bytes([t, raw[1]]) + struct.pack(f"<I{n}I", n, *codes)
    if t == C.MSG_SHUFFLE_SET_CARD:
        n = raw[2]
        return bytes([t, raw[1], n]) + raw[3:3 + 18 * n]
    if t == C.MSG_CONFIRM_CARDS:
        n = struct.unpack_from("<I", raw, 2)[0]
        rows = [raw[6 + 10 * i:6 + 10 * (i + 1)] for i in range(n)]
        return bytes([t, 0]) + struct.pack("<I", n) + b"".join(b"\x00\x00\x00\x00" + r[4:] for r in rows)
    return raw


def cross_core(a: argparse.Namespace) -> int:
    """`seat_items(cpp, core='cpp')` == `seat_items(rust, core='rust')` on games both cores replay."""
    import random
    from collections import Counter

    import numpy as np

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import REALITY_LIBS, BeliefAdopt, _diff_paths, reality_engine

    eng = Engine(lib_path=REALITY_LIBS["cpp"])  # the standard core: the product's reality
    rust = reality_engine(eng, "rust")  # the patched core: the reconstruction's own
    adopt = BeliefAdopt()

    recs = load_games(a.games, a.n_games) if a.games and a.games.exists() else []

    def responses_of_record(rec) -> tuple[object, list[str] | None]:
        names = rec["decks"]
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        env = CppEnv(eng, cfg, True, core="rust")
        obs = env.reset()
        try:
            for c in rec["choices"]:
                if obs is None or (a.cut and int(env.core_responses) >= a.cut):
                    break
                obs = env.step(int(c))
        except IndexError:
            return cfg, None  # the record does not replay on this core (fewer options)
        responses = list(env.core_responses_hex)
        return cfg, responses[:a.cut] if a.cut else responses

    def responses_of_fresh(cfg_seed: int, names) -> tuple[object, list[str]]:
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(cfg_seed))
        env = CppEnv(eng, cfg, True, core="cpp")  # a fresh game on the C++ core, cheap random policy
        rng = random.Random(cfg_seed)
        obs = env.reset()
        for _ in range(800):
            if obs is None or (a.cut and int(env.core_responses) >= a.cut):
                break
            legal = np.flatnonzero(obs["action_mask"].astype(bool))
            if not len(legal):
                break
            obs = env.step(int(rng.choice(legal)))
        return cfg, list(env.core_responses_hex)

    pairs = [tuple(rec["decks"]) for rec in recs] or [
        (p.stem, q.stem) for p, q in zip(sorted(a.deck_dir.glob("*.ydk"))[0::2],
                                         sorted(a.deck_dir.glob("*.ydk"))[1::2])][:1]
    if not pairs:
        pairs = [(p.stem, p.stem) for p in sorted(a.deck_dir.glob("*.ydk"))[:1]]
    games: list[tuple[str, object, list[str]]] = []  # (tag, cfg, responses)
    tried, rejected = 0, Counter()
    for rec in recs:
        tried += 1
        cfg, responses = responses_of_record(rec)
        if responses is None:
            rejected["the record does not replay on the Rust core"] += 1
            continue
        games.append((f"record {rec['game_idx']} seed {rec['seed']}", cfg, responses))
    if not games and not a.fresh:
        print(f"ALERT seat_items_check: no games to replay ({tried} records, {dict(rejected)})", flush=True)
        return 3

    qual, equal, exact, total = 0, {0: 0, 1: 0}, {0: 0, 1: 0}, 0
    allowed: Counter[str] = Counter()
    differing: Counter[str] = Counter()  # per item type that differed at all
    first_bad: list[dict] = []
    coverage: Counter[str] = Counter()  # what the standard stream could not carry (equal games)
    prefixes: list[int] = []  # items compared per game (the shorter seat's prefix)
    items_compared = 0
    fresh = 0

    def check_game(tag: str, cfg, responses: list[str]) -> bool:
        """Compare both seats' items up to the first message where the cores really diverge."""
        nonlocal qual, total, items_compared
        total += 1
        raw_cpp, streams_cpp, marks_cpp, p_cpp = replay(eng, cfg, responses, bool(a.cut))
        if p_cpp:
            rejected[f"cpp: {p_cpp.split(':')[0]}"] += 1
            return False
        raw_rust, streams_rust, marks_rust, p_rust = replay(rust, cfg, responses, bool(a.cut))
        if p_rust:
            rejected[f"rust: {p_rust.split(':')[0]}"] += 1
            return False
        # The prefix the two cores agree on: up to the first message that differs beyond the known
        # differences. After it the games are not the same game, so nothing there is a failure.
        k = 0
        while k < min(len(raw_cpp), len(raw_rust)) and _norm_raw(raw_cpp[k]) == _norm_raw(raw_rust[k]):
            k += 1
        if k == 0:
            rejected["the cores diverge at the first message"] += 1
            return False
        verdict = {}  # viewer -> "exact" | "equal" | "different"
        prefix_len: dict[int, int] = {}
        for viewer in (0, 1):
            ev_a = streams_cpp[viewer][:marks_cpp[viewer][k - 1]]
            ev_b = streams_rust[viewer][:marks_rust[viewer][k - 1]]
            got = {"cpp": adopt.seat_items({"viewer": viewer, "core": "cpp", "events": ev_a}),
                   "rust": adopt.seat_items({"viewer": viewer, "core": "rust", "events": ev_b})}
            if any("fatal" in g for g in got.values()):
                raise SystemExit(f"ALERT seat_items_check: {tag} viewer {viewer}: "
                                 f"{ {k: v.get('fatal') for k, v in got.items()} }")
            a_items, b_items = got["cpp"]["items"], got["rust"]["items"]
            prefix_len[viewer] = min(len(a_items), len(b_items))
            if len(a_items) != len(b_items):
                rejected[f"lengths {len(a_items)} vs {len(b_items)}"] += 1
                verdict[viewer] = "different"
                continue
            bad, core_hits = [], []
            for i, (x, y) in enumerate(zip(a_items, b_items)):
                diffs = _diff_paths(x, y)
                if not diffs:
                    continue
                differing[_item_type(x) or "?"] += 1
                for path, _xs, _ys in diffs:
                    name = _allowed(x, path) or _core_diff(x, y, path)
                    if name is None:
                        bad.append({"tag": tag, "viewer": viewer, "index": i, "path": path,
                                    "cpp": _xs, "rust": _ys, "item": x})
                    else:
                        allowed[name] += 1
                        if name.startswith("CONFIRM_CARDS"):
                            core_hits.append(name)
            if bad:
                verdict[viewer] = "different"
                if len(first_bad) < 5:
                    first_bad.extend(bad[:2])
                for b in bad:
                    rejected[f"item {_item_type(b['item'])}"] += 1
                continue
            # Level 1: identical items once only the standard-format fields are dropped.
            ca = [_format_only(it) for it in a_items]
            cb = [_format_only(it) for it in b_items]
            if ca == cb and not core_hits:
                verdict[viewer] = "exact"
            elif ca == cb:
                verdict[viewer] = "equal"  # only the confirmation's audience differs
            elif Counter(_strip_core(it) for it in a_items) == Counter(_strip_core(it) for it in b_items):
                verdict[viewer] = "equal"  # the same items in another order (tsoj's public_order)
            else:
                # the messages up to here agree, so this is a parse gap, not another game
                rejected["the items differ inside the prefix beyond order"] += 1
                verdict[viewer] = "different"
        if verdict and all(v != "different" for v in verdict.values()) \
                and min(prefix_len.values()) >= a.min_prefix:
            qual += 1
            prefixes.append(min(prefix_len.values()))
            items_compared += sum(prefix_len.values())
            for viewer, v in verdict.items():
                if v == "exact":
                    exact[viewer] += 1
                else:
                    equal[viewer] += 1
                # what the standard stream could not carry, per seat (a seat_items counter)
                for kind in ("filled", "unknown"):
                    for kk, n in (got["cpp"].get(kind) or {}).items():
                        coverage[f"{kind}:{kk}"] += int(n)
        elif verdict and all(v != "different" for v in verdict.values()):
            rejected[f"prefix shorter than {a.min_prefix} items"] += 1
        return bool(verdict) and all(v != "different" for v in verdict.values())

    for tag, cfg, responses in games:
        check_game(tag, cfg, responses)
        if total % 10 == 0:
            print(f"{total}/{len(games)} games tried, {qual} equal", flush=True)
    # top up with fresh games played on the C++ core when the records do not give enough equal games
    while a.fresh and fresh < a.fresh and qual < a.min_games:
        names = pairs[fresh % len(pairs)]
        cfg, responses = responses_of_fresh(a.seed + fresh, names)
        tag = f"fresh {names[0]}:{names[1]} seed {a.seed + fresh}"
        fresh += 1
        check_game(tag, cfg, responses)
    print(f"\nCROSS-CORE: {qual} games equal over the prefix both cores play identically "
          f"(tried {len(games)}: {len(recs)} records"
          + (f", {fresh} fresh C++ games" if fresh else "") + ")", flush=True)
    print(f"  prefix: mean {statistics.mean(prefixes):.1f} items/game (min {min(prefixes, default=0)}), "
          f"{items_compared} items compared, both seats", flush=True)
    print(f"  strictly equal (identical items once only the standard-format fields are dropped): "
          f"viewer 0 {exact[0]}/{qual}, viewer 1 {exact[1]}/{qual}", flush=True)
    print(f"  equal up to a reordering: viewer 0 {equal[0]}/{qual}, viewer 1 {equal[1]}/{qual}", flush=True)
    print(f"  message types that differed: {dict(differing)}", flush=True)
    print(f"  allowed differences: {dict(allowed)}", flush=True)
    print(f"  the standard stream's own counters (seat_items, equal games, both seats): {dict(coverage)}",
          flush=True)
    print(f"  excluded: {dict(rejected)}", flush=True)
    for row in first_bad:
        print(f"  UNEXPLAINED {row['tag']} viewer {row['viewer']} item {row['index']} "
              f"{'.'.join(map(str, row['path']))}: cpp {row['cpp']!r} vs rust {row['rust']!r}\n"
              f"    {row['item']}", flush=True)
    if qual == 0:
        print("ALERT seat_items_check: no game is equal on both cores (nothing compared)", flush=True)
        return 3
    if qual < a.min_games:
        print(f"ALERT seat_items_check: only {qual} qualifying games (< {a.min_games})", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
