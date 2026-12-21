#!/usr/bin/env python3
"""Independent reference for the T1 game metrics of `docs/design/analysis-v1.md` §3 and "Key-turn criteria".

Reads the stored decision table of every fixture in `tests/fixtures/records2/` (stdlib + gzip/json only; it does
not import the Rust crate and does not share its code) and writes `/tmp/ga3d-ref.json`: per fixture, the same
numbers `rust/crates/decklight-analysis/src/metrics.rs` reports. The Rust test `tests/metrics.rs` compares the two.

    uv run python scripts/eval/metrics_ref.py [--fixtures DIR] [--out PATH]

Prints `i/N` progress. Exit 3 on no fixtures or an unreadable record.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

CHAIN = 0x10
IDLE = 0xB
BATTLE = 0xA
HAND = 0x2
START_LP = 8000
BRICK_AT = 2
PLAY = ("activate", "summon", "spsummon")
USED = ("activate", "summon", "spsummon", "mset", "sset")


def ok(row):
    v = row.get("valid") or {}
    return bool(v.get("opts", True)) and bool(v.get("board", True)) and bool(v.get("codes", True))


def sid(row):
    return {"turn": row["turn"], "seat": row["seat"], "k": row["k"]}


def first_pick(row):
    pick = row.get("pick", 0)
    if isinstance(pick, list):
        if not pick:
            return None
        pick = pick[0]
    opts = row.get("opts") or []
    if not isinstance(pick, int) or not 0 <= pick < len(opts):
        return None
    return opts[pick]


def is_activate(row):
    return any(o[0] == "activate" for o in row.get("opts") or [])


def kind_of(row):
    o = first_pick(row)
    return o[0] if o else None


def refusal(seat):
    return {
        "refused": f"seat {seat}'s decisions are not in this seat record",
        "action": "import the server .yrpX for this game",
    }


def can_answer(rec, seat):
    return rec.get("kind") != "seat" or rec.get("viewer") == seat


def counted(rows):
    return {"count": len(rows), "steps": [sid(r) for r in rows]}


def turn_player(table):
    for r in table:
        if r["turn"] == 1:
            return r["tp"]
    return None


def t1_gap(rec, tp):
    if tp is None:
        return {
            "refused": "no turn-1 decision rows in this record",
            "action": "import the server .yrpX for this game",
        }
    if not can_answer(rec, tp):
        return refusal(tp)
    return None


def termination(rec):
    end = rec.get("end")
    if end is not None:
        end = {k: end.get(k) for k in ("kind", "winner", "lp", "turn", "reason")}
    quit_game = False
    quitter = None
    if end and end["kind"] == "no_response" and end.get("winner") in (0, 1):
        loser = 1 - end["winner"]
        if end["lp"][loser] > 0:
            quit_game, quitter = True, loser
    return {"end": end, "quit": quit_game, "quitter": quitter}


def t1_length(rec):
    table = [r for r in rec.get("table") or [] if ok(r)]
    tp = turn_player(table)
    gap = t1_gap(rec, tp)

    def seat_count(s):
        if not can_answer(rec, s):
            return refusal(s)
        return counted([r for r in table if r["turn"] == 1 and r["seat"] == s and not r.get("forced")])

    decisions = gap if gap is not None else seat_count(tp)
    return {"turn_player": tp, "decisions": decisions, "by_seat": [seat_count(0), seat_count(1)]}


def t1_plays(rec):
    table = [r for r in rec.get("table") or [] if ok(r)]
    tp = turn_player(table)
    gap = t1_gap(rec, tp)
    if gap is not None:
        return {"turn_player": tp, "plays": gap}
    picks = []
    for r in table:
        if r["turn"] != 1 or r["seat"] != tp or r.get("forced"):
            continue
        o = first_pick(r)
        if o and o[0] in PLAY:
            picks.append({"step": sid(r), "kind": o[0], "code": o[1]})
    return {
        "turn_player": tp,
        "plays": {"plays": len(picks), "bricked": len(picks) <= BRICK_AT, "picks": picks},
    }


def t2_interaction(rec):
    table = [r for r in rec.get("table") or [] if ok(r)]
    tp = turn_player(table)
    gap = t1_gap(rec, tp)
    if gap is not None:
        return {"turn_player": tp, "t2": gap}
    wins = [r for r in table if r["turn"] == 2 and r["seat"] == tp and r["msg"] == CHAIN]
    board, hand = set(), set()
    for r in wins:
        for o in r.get("opts") or []:
            if o[0] == "activate":
                (hand if o[2] == HAND else board).add((o[1], o[2]))
    offered = [r for r in wins if is_activate(r)]
    used = [r for r in offered if kind_of(r) == "activate"]
    first = offered[0] if offered else None
    first_board = (
        len({(o[1], o[2]) for o in first["opts"] if o[0] == "activate" and o[2] != HAND})
        if first is not None
        else 0
    )
    return {
        "turn_player": tp,
        "t2": {
            "windows": len(offered),
            "used": len(used),
            "t2_interruptions": [[c, loc] for c, loc in sorted(board)],
            "t2_handtraps": [[c, loc] for c, loc in sorted(hand)],
            "first_window_interruptions": first_board,
            "steps": [sid(r) for r in offered],
            "used_steps": [sid(r) for r in used],
        },
    }


def interaction(rec):
    out = []
    for seat in (0, 1):
        if not can_answer(rec, seat):
            out.append(refusal(seat))
            continue
        groups = {}
        for r in rec.get("table") or []:
            if not ok(r) or r["seat"] != seat or not is_activate(r):
                continue
            key = (r["turn"], r["window"])
            g = groups.setdefault(key, {"off": [], "use": []})
            g["off"].append(r)
            if kind_of(r) == "activate":
                g["use"].append(r)
        turns = {}
        for (turn, window), g in groups.items():
            turns.setdefault(turn, []).append(
                {
                    "window": window,
                    "offered": len(g["off"]),
                    "used": len(g["use"]),
                    "steps": [sid(r) for r in g["off"]],
                    "used_steps": [sid(r) for r in g["use"]],
                }
            )
        out.append(
            [
                {"turn": t, "windows": sorted(turns[t], key=lambda w: WINDOW_ORDER.index(w["window"]))}
                for t in sorted(turns)
            ]
        )
    return {"by_seat": out}


WINDOW_ORDER = [
    "own_main",
    "battle",
    "own_chain",
    "opp_chain",
    "handtrap",
    "select",
    "yesno",
    "other",
]


def held_unused(rec):
    out = []
    for seat in (0, 1):
        if not can_answer(rec, seat):
            out.append(refusal(seat))
            continue
        held, used, ids = set(), set(), []
        for r in rec.get("table") or []:
            if not ok(r) or r["seat"] != seat or r["tp"] == seat or r["msg"] != CHAIN:
                continue
            hand = {o[1] for o in r["opts"] if o[0] == "activate" and o[2] == HAND}
            if not hand:
                continue
            ids.append(r)
            held |= hand
            o = first_pick(r)
            if o and o[0] == "activate" and o[2] == HAND:
                used.add(o[1])
        out.append(
            {
                "held": sorted(held),
                "used": sorted(used),
                "unused": sorted(held - used),
                "steps": [sid(r) for r in ids],
            }
        )
    return {"by_seat": out}


def ended_with_plays(rec):
    out = []
    for seat in (0, 1):
        if not can_answer(rec, seat):
            out.append(refusal(seat))
            continue
        rows = []
        for r in rec.get("table") or []:
            if not ok(r) or r["seat"] != seat or r["tp"] != seat or r["msg"] != IDLE:
                continue
            kinds = {o[0] for o in r["opts"]}
            if kind_of(r) in ("to_end", "to_battle") and kinds & set(PLAY):
                rows.append(r)
        out.append(counted(rows))
    return {"by_seat": out}


def attack_when_able(rec):
    out = []
    for seat in (0, 1):
        if not can_answer(rec, seat):
            out.append(refusal(seat))
            continue
        rows = [
            r
            for r in rec.get("table") or []
            if ok(r) and r["seat"] == seat and r["tp"] == seat and r["msg"] == BATTLE
            and any(o[0] == "attack" for o in r["opts"])
        ]
        used = [r for r in rows if kind_of(r) == "attack"]
        out.append(
            {
                "opportunities": len(rows),
                "attacks": len(used),
                "steps": [sid(r) for r in rows],
                "attack_steps": [sid(r) for r in used],
            }
        )
    return {"by_seat": out}


def resources(rec):
    by_turn = {}
    for r in rec.get("table") or []:
        if ok(r):
            by_turn.setdefault(r["turn"], []).append(r)
    out = [[], []]
    for turn in sorted(by_turn):
        rows = by_turn[turn]
        first, last = rows[0], rows[-1]
        for seat in (0, 1):
            hand = last["count"][seat][0]
            field = last["count"][seat][5] + last["count"][seat][6]
            before = first["count"][seat][0] + first["count"][seat][5] + first["count"][seat][6]
            after = hand + field
            out[seat].append(
                {
                    "turn": turn,
                    "hand": hand,
                    "field": field,
                    "hand_plus_field": after,
                    "spent": max(0, before - after),
                    "step": sid(last),
                }
            )
    return {"by_seat": out}


def kill_turn(rec):
    end = rec.get("end") or {}
    result = rec.get("result") or {}
    winner = end.get("winner")
    if winner is None:
        winner = result.get("winner")
    loser = 1 - winner if winner in (0, 1) else None
    turn = end.get("turn")
    if turn is None:
        turn = result.get("turns")
    if turn is not None and turn <= 0:
        turn = None
    fell, ids, prev = [], [], START_LP
    if loser is not None:
        for r in rec.get("table") or []:
            if not ok(r):
                continue
            now = r["lp"][loser]
            if now < prev and r["turn"] not in fell:
                fell.append(r["turn"])
                ids.append(sid(r))
            prev = now
    return {"turn": turn, "loser": loser, "lp_fell_turns": fell, "steps": ids}


def cards_used(rec):
    out = []
    for seat in (0, 1):
        if not can_answer(rec, seat):
            out.append(refusal(seat))
            continue
        offered, used = {}, {}
        for r in rec.get("table") or []:
            if not ok(r) or r["seat"] != seat:
                continue
            pick = r.get("pick")
            pick = pick[0] if isinstance(pick, list) and pick else pick
            # `card_use.py` counts one offer per code per window, not one per duplicate option.
            codes = sorted({(o[1], o[0]) for o in r["opts"] if o[0] in USED})
            for code, kind in codes:
                offered.setdefault((code, kind, r["window"]), []).append(r)
            if isinstance(pick, int) and 0 <= pick < len(r["opts"]):
                o = r["opts"][pick]
                if o[0] in USED:
                    used.setdefault((o[1], o[0], r["window"]), []).append(r)
        out.append(
            {
                "used": [
                    {"code": c, "kind": k, "window": w, "steps": [sid(r) for r in rows]}
                    for (c, k, w), rows in sorted(used.items())
                ],
                "offered": [
                    {
                        "code": c,
                        "kind": k,
                        "window": w,
                        "offered": len(rows),
                        "steps": [sid(r) for r in rows],
                    }
                    for (c, k, w), rows in sorted(offered.items())
                ],
            }
        )
    return {"by_seat": out}


def criteria(table, decks, seat):
    """The five key-turn criteria, from the table and deck lists only (no end/result/truth)."""
    rows = [r for r in table if r["seat"] == seat]
    valid = [r for r in rows if ok(r)]
    hits = []

    opp = {}
    for r in valid:
        if r["tp"] != seat:
            opp.setdefault(r["turn"], []).append(r)
    for turn in sorted(opp):
        wins = [r for r in opp[turn] if r["msg"] == CHAIN and is_activate(r)]
        if wins and all(kind_of(r) == "activate" for r in wins):
            hits.append(
                {
                    "criterion": 1,
                    "turn": turn,
                    "steps": [sid(r) for r in wins],
                    "note": "every activation window on the opponent's turn was used",
                    "note_msg": "ask.analysis.criterion.1",
                    "note_args": {},
                }
            )

    last_by_turn = {}
    for r in valid:
        if r["tp"] == seat:
            continue
        if kind_of(r) == "activate":
            last_by_turn[r["turn"]] = r
    for turn in sorted(last_by_turn):
        act = last_by_turn[turn]
        windows = [
            r for r in valid
            if r["turn"] == turn and r["seat"] == seat and r["k"] > act["k"]
            and r["msg"] == CHAIN and not is_activate(r)
        ]
        if not windows:
            continue
        hits.append(
            {
                "criterion": 2,
                "turn": turn,
                "steps": [sid(act)] + [sid(r) for r in windows],
                "note": "the last activation was followed by a chain window that offered no activation",
                "note_msg": "ask.analysis.criterion.2",
                "note_args": {},
            }
        )

    prev = START_LP
    for r in valid:
        now = r["lp"][seat]
        if r["tp"] == seat and now < prev:
            # Steps = the last table row before the drop and the row that shows it (any seat's row, table
            # order): the first step is the damage step the timeline names.
            at = next(i for i, x in enumerate(table) if x is r)
            before = next((x for x in reversed(table[:at]) if ok(x)), None)
            steps = ([sid(before)] if before is not None else []) + [sid(r)]
            hits.append(
                {
                    "criterion": 3,
                    "turn": r["turn"],
                    "steps": steps,
                    "note": f"first own-turn LP loss ({prev} -> {now})",
                    "note_msg": "ask.analysis.criterion.3",
                    "note_args": {"prev": prev, "now": now},
                }
            )
            break
        prev = now

    for r in valid:
        if r["tp"] != seat or r["msg"] != IDLE:
            continue
        hand_activate = any(o[0] == "activate" and o[2] == HAND for o in r["opts"])
        if kind_of(r) in ("to_end", "to_battle") and (
            hand_activate or any(o[0] in ("summon", "spsummon") for o in r["opts"])
        ):
            hits.append(
                {
                    "criterion": 4,
                    "turn": r["turn"],
                    "steps": [sid(r)],
                    "note": "the main phase ended while a summon or a hand activation was legal",
                    "note_msg": "ask.analysis.criterion.4",
                    "note_args": {},
                }
            )

    for r in rows:
        if not ok(r):
            hits.append(
                {
                    "criterion": 5,
                    "turn": r["turn"],
                    "steps": [sid(r)],
                    "note": "the decision is shown, not judged",
                    "note_msg": "ask.analysis.criterion.5",
                    "note_args": {},
                }
            )

    hits.sort(key=lambda h: (h["turn"], h["criterion"], h["steps"][0]["k"] if h["steps"] else 0))
    return {"hits": hits, "invalid_steps": [sid(r) for r in rows if not ok(r)]}


def key_turns(rec):
    table = rec.get("table") or []
    decks = rec.get("decks") or []
    seats = []
    for seat in (0, 1):
        seats.append(criteria(table, decks, seat) if can_answer(rec, seat) else refusal(seat))
    return {"seats": seats}


def all_metrics(rec):
    return {
        "termination": termination(rec),
        "t1_length": t1_length(rec),
        "t1_plays": t1_plays(rec),
        "t2_interaction": t2_interaction(rec),
        "interaction": interaction(rec),
        "held_unused": held_unused(rec),
        "ended_with_plays": ended_with_plays(rec),
        "attack_when_able": attack_when_able(rec),
        "resources": resources(rec),
        "kill_turn": kill_turn(rec),
        "cards_used": cards_used(rec),
        "key_turns": key_turns(rec),
        "invalid_steps": [sid(r) for r in rec.get("table") or [] if not ok(r)],
    }


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixtures", type=Path, default=root / "tests/fixtures/records2")
    ap.add_argument("--out", type=Path, default=Path("/tmp/ga3d-ref.json"))
    a = ap.parse_args()
    files = sorted(a.fixtures.glob("*.json.gz"))
    if not files:
        print(f"ALERT metrics_ref: no fixtures in {a.fixtures} (exit 3)", flush=True)
        return 3
    out = {}
    for i, path in enumerate(files, 1):
        try:
            with gzip.open(path, "rt") as f:
                rec = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"ALERT metrics_ref: {path}: {e} (exit 3)", flush=True)
            return 3
        out[path.name] = all_metrics(rec)
        print(f"{i}/{len(files)} {path.name}", flush=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} ({len(out)} fixtures)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
