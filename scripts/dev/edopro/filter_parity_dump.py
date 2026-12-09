#!/usr/bin/env python3
"""Dump filter-parity cases: every raw core message of recorded games, with filter.py's output.

The Rust port `rust/crates/decklight-edopro/src/filter.rs::filtered_message` must match the Python
oracle `src/decklight/edopro/filter.py::filtered_message` byte for byte (None = None) for both
viewers. This script replays recorded games on the Rust core (the core the room client uses),
collects every raw core message and writes one JSON line per message:

    {"game": g, "seed": s, "msg": "<hex>", "out": ["<hex>"|null, "<hex>"|null]}

`rust/crates/decklight-edopro/tests/filter_parity.rs` reads the file and asserts the same outputs.

It also counts, per message type, how many cases exist and how many differ between the two
viewers, and how many cases exercise the two branches the Rust port used to lack (a
DECK/EXTRA confirmation of the viewer's own cards; a hand -> Deck/Extra move as cost/material).
Exit 3 when there are no cases, too few games or no case for a ported branch: a gate that never
sees the branch proves nothing.

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/dev/edopro/filter_parity_dump.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_GAMES = ROOT / "runs/wsp-g3-20261122-1255/wsp/ga-belief-mycard-s1"
DEFAULT_OUT = ROOT / "data/cache/filter_parity/cases.jsonl"
MIN_GAMES = 50


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, default=DEFAULT_GAMES, help="an arm directory (games-*.jsonl)")
    ap.add_argument("--n-games", type=int, default=80, help="games to replay (all complete games are dumped)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="cases JSONL to write")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    return ap.parse_args()


def load_games(arm: Path, n: int) -> list[dict]:
    """The arm's records, spread over the run (every k-th game, not the first n)."""
    files = sorted(arm.glob("games-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    recs.sort(key=lambda r: (int(r["seed"]), int(r["game_idx"])))
    if not recs:
        return []
    step = max(1, len(recs) // max(1, n))
    return recs[::step][:n]


def branch_cases(raw: bytes, viewer: int, out: bytes | None) -> list[str]:
    """The parsed-filter branches this case exercises (only branches the Rust port lacked)."""
    from decklight.engine import constants as C

    t = raw[0]
    if t == C.MSG_CONFIRM_CARDS:
        player = raw[1]
        count = int.from_bytes(raw[2:6], "little")
        if count and raw[11] in (C.LOCATION_DECK, C.LOCATION_EXTRA):
            own = all(raw[10 + 10 * i] == viewer for i in range(count))
            if viewer != player and own and out is not None:
                return ["confirm_own_deck_extra"]
    if t == C.MSG_MOVE:
        con, loc = raw[16], raw[17]
        ploc = raw[6]
        reason = int.from_bytes(raw[25:29], "little") if len(raw) >= 29 else 0
        if (viewer != con and ploc == C.LOCATION_HAND
                and loc & (C.LOCATION_DECK | C.LOCATION_EXTRA)
                and reason & (C.REASON_COST | C.REASON_MATERIAL) and out is not None):
            return ["move_hand_return"]
    return []


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.edopro.filter import filtered_message
    from decklight.engine import constants as C
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import Duel, DuelConfig, Engine

    names = {v: k for k, v in vars(C).items() if k.startswith("MSG_")}
    recs = load_games(a.games, a.n_games)
    if not recs:
        print(f"ALERT filter_parity_dump: no games in {a.games}", flush=True)
        return 3
    base = Engine()  # card data and scripts for the replay engine
    rust = Engine(lib_path=ROOT / "build/rust/libocgcore_rs.so", cards=base.cards,
                  scripts=base._script_paths)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    by_type: Counter[int] = Counter()
    none0: Counter[int] = Counter()
    none1: Counter[int] = Counter()
    differs: Counter[int] = Counter()
    branches: Counter[str] = Counter()
    games = cases = incomplete = failed = 0
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    with tmp.open("w") as fh:
        for i, rec in enumerate(recs, 1):
            names2 = rec["decks"]
            cfg = DuelConfig(load_ydk(a.deck_dir / f"{names2[0]}.ydk"),
                             load_ydk(a.deck_dir / f"{names2[1]}.ydk"), seed=int(rec["seed"]))
            try:
                env = CppEnv(rust, cfg, True)
                obs = env.reset()
                for c in rec["choices"]:
                    if obs is None:
                        break
                    obs = env.step(int(c))
                responses = list(env.core_responses_hex)
            except Exception as e:  # records that do not replay on this core
                failed += 1
                print(f"{i}/{len(recs)} game {rec['game_idx']} seed {rec['seed']}: SKIP replay {e}",
                      flush=True)
                continue
            duel = Duel(rust, cfg)
            used = 0
            try:
                while True:
                    msg = duel.advance()
                    if msg is None:
                        break
                    if used >= len(responses):
                        incomplete += 1
                        break
                    duel.respond(bytes.fromhex(responses[used]))
                    used += 1
            except Exception as e:
                failed += 1
                print(f"{i}/{len(recs)} game {rec['game_idx']} seed {rec['seed']}: SKIP duel {e}",
                      flush=True)
                continue
            if duel.winner is None:
                continue  # cut replay: do not count a partial game
            games += 1
            n = 0
            for raw in duel.trace:
                t = raw[0]
                out = (filtered_message(raw, 0), filtered_message(raw, 1))
                by_type[t] += 1
                n += 1
                if out[0] is None:
                    none0[t] += 1
                if out[1] is None:
                    none1[t] += 1
                if out[0] != out[1]:
                    differs[t] += 1
                for viewer in (0, 1):
                    for name in branch_cases(raw, viewer, out[viewer]):
                        branches[name] += 1
                fh.write(json.dumps({"game": int(rec["game_idx"]), "seed": int(rec["seed"]),
                                     "msg": raw.hex(), "out": [x.hex() if x is not None else None
                                                               for x in out]}) + "\n")
                cases += 1
            print(f"{i}/{len(recs)} game {rec['game_idx']} seed {rec['seed']}: {n} messages, "
                  f"{cases} cases so far", flush=True)
    tmp.replace(a.out)
    print(f"\nFILTER PARITY CASES: {cases} cases from {games} complete games "
          f"({incomplete} cut replays, {failed} games did not replay) -> {a.out}", flush=True)
    print("per message type (count / viewer0 None / viewer1 None / viewers differ):", flush=True)
    for t, n in sorted(by_type.items()):
        print(f"  {t:3d} {names.get(t, '?'):32s} {n:6d} {none0[t]:6d} {none1[t]:6d} {differs[t]:6d}",
              flush=True)
    print(f"ported branches: {dict(branches)}", flush=True)
    problems = []
    if cases == 0:
        problems.append("0 cases")
    if games < MIN_GAMES:
        problems.append(f"only {games} complete games (need {MIN_GAMES})")
    for name in ("confirm_own_deck_extra", "move_hand_return"):
        if not branches[name]:
            problems.append(f"0 cases for branch {name}")
    if problems:
        print("ALERT filter_parity_dump: " + "; ".join(problems), flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
