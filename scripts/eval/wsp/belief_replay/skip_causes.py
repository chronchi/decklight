#!/usr/bin/env python3
"""Root cause of every skipped belief-replay row of a C++-core spread sample (step 2 F, part 1).

For each skipped decision of a `belief_rate.py --stream seat` output, rebuild the same input
(seat stream of a C++-core game -> `seat_items`) and classify where the reconstruction stops:

* `reconstruction` — the reconstruction's own error (`last_raw` of the belief_rate row);
* `corediff` — the first field where the C++ seat's items differ from the Rust-core dump of the
  same record (`BeliefAdopt.items`, the stream the reconstruction replays against: it runs on the
  Rust core). Classified by field:
  `shuffle_prev` (SHUFFLE_HAND.prev, only tsoj's core sends it), `confirm_audience`
  (CONFIRM_CARDS.player: the setter in the standard core, the opponent in tsoj's), `group_order`
  (a MOVE of one group of hidden cards, which the standard core sends in card-id order and tsoj's in
  pile order -- NOTEBOOK 2026-11-22, part G -- or a RANDOM_SELECTED picking another card), `other`.

    YGO_CORE=rust PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/skip_causes.py \\
        --games runs/wsp-g1-20261121-1905/wsp/ga-unk-mycard-s1 --seat-core cpp \\
        --rows runs/wsp-belief-replay/belief-rate-spread-seat-cpp.json \\
        --out runs/wsp-belief-replay/skip-causes-seat-cpp.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief_replay.belief_rate import _env_at, _record, load_games  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True, help="a belief_rate.py output JSON")
    ap.add_argument("--n-games", type=int, default=40)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet")
    ap.add_argument("--seat-core", choices=("rust", "cpp"), default="cpp")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--max-decisions", type=int, default=0, help="only the first N skipped decisions")
    return ap.parse_args()


def strip(items: list) -> list:
    """Items without a prompt's board snapshot (the seat stream has none; the reconstruction
    compares prompt content only) and without the WIN's trailing items."""
    from decklight.search.belief_world import trim_at_win

    out = []
    for it in trim_at_win(items):
        if isinstance(it, dict) and it.get("Prompt") is not None:
            out.append({"Prompt": it["Prompt"][0]})
        else:
            out.append(it)
    return out


def first_diff(a: list, b: list) -> dict | None:
    """The first difference between two item streams (paths from `seat_dump_differences`).

    A prompt's snapshot is stripped first; hint messages come out of hash sets in the core, so a
    run of hints that differ is skipped (the reconstruction accepts any order). All fields that
    differ at that item are returned (`paths`)."""
    from decklight.search.belief_world import _diff_paths

    a, b = strip(a), strip(b)
    for i in range(min(len(a), len(b))):
        diffs = _diff_paths(a[i], b[i])
        if diffs and all(hint_item(a[i]) or hint_item(b[i]) for _ in diffs):
            continue
        if diffs:
            return {"index": i, "path": [list(p) for p, _, _ in diffs],
                    "seat": [x for _, x, _ in diffs], "dump": [y for _, _, y in diffs],
                    "item": a[i], "dump_item": b[i]}
    if len(a) != len(b):
        k = min(len(a), len(b))
        return {"index": k, "path": [["<length>"]], "seat": [len(a)], "dump": [len(b)],
                "item": a[k] if k < len(a) else None}
    return None


def hint_item(it) -> bool:
    msg = it.get("Msg") if isinstance(it, dict) else None
    return bool(msg) and msg.get("type") in ("HINT", "PLAYER_HINT", "CARD_HINT")


def classify(d: dict | None) -> tuple[str, dict | None]:
    """(root cause, difference) of a corediff record."""
    if d is None:
        return "equal", None
    paths = d["path"]
    item = d["item"] or {}
    msg = (item.get("Msg") or {}) if isinstance(item, dict) else {}
    p = item.get("Prompt") if isinstance(item, dict) else None
    t = msg.get("type") or (p[0].get("type") if p else None)
    if p is not None:
        return "other_prompt", d
    if t == "SHUFFLE_HAND":
        rest = [x for x in paths if x[:1] != ["Msg"] or x[1:2] != ["prev"]]
        return ("shuffle_prev" if not rest else "shuffle_hand_other"), d
    if t == "CONFIRM_CARDS" and any(x[:2] == ["Msg", "player"] for x in paths):
        return "confirm_audience", d
    if t in ("MOVE", "RANDOM_SELECTED", "SHUFFLE_SET_CARD"):
        return "group_order", d
    return f"other_{t}", d


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, reality_engine, seat_events

    rows = json.loads(a.rows.read_text())["rows"]
    skipped: dict[tuple[int, int], dict] = {}
    for r in rows:
        if not r["world"]:
            skipped.setdefault((int(r["game"]), int(r["k"])), r)
    order = sorted(skipped)
    if a.max_decisions:
        order = order[:a.max_decisions]
    if not order:
        print("ALERT skip_causes: no skipped decision in the rows", flush=True)
        return 2
    recs = load_games(a.games, a.n_games)
    by_idx = {int(r["game_idx"]): r for r in recs}
    missing = [g for g, _ in order if g not in by_idx]
    if missing:
        print(f"ALERT skip_causes: games {missing[:5]} are not in {a.games}", flush=True)
        return 2

    eng = Engine()
    adopt = BeliefAdopt()
    cpp_engine = reality_engine(eng, a.seat_core)
    out_rows = []
    # one pass per game: the seat stream of every decision of the game is the same duel
    for g in sorted({g for g, _ in order}):
        rec = by_idx[g]
        names, me = rec["decks"], int(rec["s_seat"])
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        env = CppEnv(eng, cfg, True, core=a.seat_core)
        obs = env.reset()
        targets: dict[int, dict] = {}
        prefix: list[int] = []
        want = {k for gg, k in order if gg == g}
        for k, c in enumerate(rec["choices"]):
            if obs is None:
                break
            if k in want:
                targets[k] = {"ordinal": int(env.core_responses), "prefix": list(prefix),
                              "env": _env_at(env, cfg, eng, list(prefix))}
            prefix.append(int(c))
            try:
                obs = env.step(int(c))
            except IndexError:
                break
        for k in sorted(targets):
            t = targets[k]
            row = skipped[(g, k)]
            print(f"game {g} k {k}: {row['last_raw'][:160]}", flush=True)
            ev = seat_events(cpp_engine, cfg, list(t["env"].core_responses_hex), me, stop_after=t["ordinal"])
            got = adopt.seat_items({"viewer": me, "core": a.seat_core, "events": ev})
            if "fatal" in got:
                print(f"ALERT skip_causes: game {g} k {k}: seat_items: {got['fatal']}", flush=True)
                return 2
            items = got["items"]
            # the stream the reconstruction replays against: the same record on the Rust core
            dump = adopt.items({"mode": "items", "record": _record(cfg), "viewer": me,
                                "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                                "stop_after": t["ordinal"]})
            if "fatal" in dump:
                print(f"ALERT skip_causes: game {g} k {k}: items: {dump['fatal']}", flush=True)
                return 2
            d = first_diff(items, dump["items"])
            cause, diff = classify(d)
            out_rows.append({"game": g, "k": k, "ordinal": t["ordinal"], "items": len(items),
                             "dump_items": len(dump["items"]), "corediff": cause,
                             "first_diff": diff,
                             "reconstruction": row["last_raw"]})
            print(f"  items {len(items)}/{len(dump['items'])} first corediff: {cause} "
                  f"{json.dumps(diff['path']) if diff else None} "
                  f"seat={json.dumps(diff['seat'])[:60] if diff else '-'} "
                  f"dump={json.dumps(diff['dump'])[:60] if diff else '-'}", flush=True)
    table = Counter(r["corediff"] for r in out_rows)
    rec_table = Counter((r["reconstruction"].split(":")[1].strip()[:40] if ":" in r["reconstruction"]
                         else r["reconstruction"]) for r in out_rows)
    print("\nSKIP CAUSES (per skipped decision):", flush=True)
    for k, v in table.most_common():
        print(f"  corediff {k:22s} {v}", flush=True)
    for k, v in rec_table.most_common():
        print(f"  recon    {k:60s} {v}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rows": out_rows, "table": dict(table)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
