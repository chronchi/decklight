#!/usr/bin/env python3
"""Last-turn counts of bot-vs-bot games (explainer human-reference, chapter 2; feedback note vbvy).

Reads the `games-*.jsonl` of a game-arm run (`turns`, `winner` seat, `s_first`, `win` for the tested bot S) and prints,
as JSON, the games by the turn they ended in (1, 2, 3-4, 5-6, 7+, the buckets of `human_turns.py`) with the first
player's wins and S's wins, overall and by S's seat. Seat 0 plays first. Bot games have no surrender: each runs until
the engine declares a winner.

    python3 scripts/eval/audit/bot_turns.py runs/wsp-s3-20261123-0226/wsp/ga-belief-seat

Exit 3: no games, a truncated or cut game, or a winner outside {0, 1}.
"""
import json, pathlib, sys

BUCKETS = ["1", "2", "3-4", "5-6", "7+"]


def bucket(t):
    return "1" if t <= 1 else "2" if t == 2 else "3-4" if t <= 4 else "5-6" if t <= 6 else "7+"


rs = [json.loads(ln) for f in sorted(pathlib.Path(sys.argv[1]).glob("games-*.jsonl")) for ln in open(f)]
for r in rs:  # records before 2026-11-22 carry only s_seat
    r.setdefault("s_first", r["s_seat"] == 0)
    r.setdefault("win", float(r["winner"] == r["s_seat"]))
bad = [r["game_idx"] for r in rs if r["truncated"] or r.get("cut") or r["winner"] not in (0, 1)]
if not rs or bad:
    print(f"bot_turns: {len(rs)} games, unusable {bad[:10]}", file=sys.stderr)
    sys.exit(3)


def count(g):
    sf = [r for r in g if r["s_first"]]
    return {"n": len(g), "first_won": sum(r["winner"] == 0 for r in g), "s_won": int(sum(r["win"] for r in g)),
            "s_first_n": len(sf), "s_first_won": int(sum(r["win"] for r in sf)),
            "s_second_n": len(g) - len(sf), "s_second_won": int(sum(r["win"] for r in g if not r["s_first"]))}


turns = sorted(r["turns"] for r in rs)
print(json.dumps({"all": count(rs), "mean_turns": round(sum(turns) / len(turns), 2), "median_turns": turns[len(turns) // 2],
                  "by_turn": {k: count([r for r in rs if bucket(r["turns"]) == k]) for k in BUCKETS}}, indent=1))
