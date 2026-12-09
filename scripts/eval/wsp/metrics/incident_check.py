#!/usr/bin/env python3
"""Incident check for runs/wsp-metrics/botva-tw40 (shared CardScripts/BabelCDB missing 18:23:00-18:26:30).

Why counts alone cannot settle it: the C++ engine reads a card's Lua lazily and caches it for the process
(`cpp/ygoenv/engine.cpp: Engine::script`); a missing file returns null and the duel runs on **without** that script,
so a game can be silently wrong. Every arm plays the same deck pairs and seed, but normal games already vary 4x in
decision count (X vs the other arms: decisions p5 = 0.40 of the median, min 0.27), so a per-game ratio is not a
valid flag.

What this script checks, in order of strength:
  1. absolute breakage: 0 plays, 0 activations, < 20 decisions, a zero/empty decision list, or end_lp that is not a
     legal result (both sides > 0) -> a broken game, flagged wherever it is;
  2. per-card activation: for every card code, its activation rate inside the window lines vs outside. A script-less
     stretch makes whole cards unactivatable, so a card activated outside the window and never inside it (with a
     decent count of windows) is evidence;
  3. context: the same game's decisions / plays / activations against the other arms' game of the same deck pair and
     seat (median ratio), reported but not used to flag.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/metrics/incident_check.py \
        --arm tw40=runs/wsp-metrics/botva-tw40/logs/tw40.jsonl.gz --window 33 80 \
        --ref X=runs/botva-20261117/logs/X.jsonl.gz --ref Y=... --ref H22k=...

Exit 3: the arm has no game, or a flagged game is inside the window (then the window's games must be dropped or
re-run before the results are used).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PLAYS = {"activate", "summon", "spsummon"}


def load(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def feat(g: dict) -> dict:
    d = g["decisions"]
    plays = acts = 0
    for x in d:
        seat, tp, pick, opts = x[0], x[4], x[3], x[8]
        if pick < len(opts) and seat == tp and opts[pick][0] in PLAYS:
            plays += 1
        if pick < len(opts) and opts[pick][0] == "activate":
            acts += 1
    return {"decisions": len(d), "plays": plays, "activations": acts, "turns": g["turns"]}


def card_windows(g: dict) -> tuple[Counter, Counter]:
    """(offered per card code, activated per card code) for one game."""
    off, act = Counter(), Counter()
    for x in g["decisions"]:
        pick, opts = x[3], x[8]
        for o in opts:
            if o[0] == "activate":
                off[o[1]] += 1
        if pick < len(opts) and opts[pick][0] == "activate":
            act[opts[pick][1]] += 1
    return off, act


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, metavar="LABEL=FILE")
    ap.add_argument("--ref", action="append", default=[], metavar="LABEL=FILE")
    ap.add_argument("--window", nargs=2, type=int, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--min-offers", type=int, default=20, help="card comparison needs this many windows each side")
    a = ap.parse_args()
    lab, _, p = a.arm.partition("=")
    mine = load(Path(p))
    if not mine:
        print(f"ALERT incident_check: {lab} has no game", flush=True)
        return 3
    lo, hi = a.window
    ref = {}
    for spec in a.ref:
        rl, _, rp = spec.partition("=")
        ref[rl] = {g["file"].split("/", 1)[-1]: feat(g) for g in load(Path(rp))}
    print(f"{len(mine)} {lab} games; window = file lines {lo}-{hi} "
          f"({hi - lo + 1} games played while the scripts were missing)", flush=True)

    # 1. absolute breakage and context ratios
    broken = []
    flagged_win = []
    for i, g in enumerate(mine, start=1):
        f = feat(g)
        why = []
        if not g["decisions"] or f["decisions"] < 20:
            why.append(f"{f['decisions']} decisions")
        if f["plays"] == 0:
            why.append("0 plays")
        if f["activations"] == 0:
            why.append("0 activations")
        if min(g["end_lp"]) > 0:
            why.append(f"no LP-0 side: end_lp {g['end_lp']}")
        if not why:
            continue
        key = g["file"].split("/", 1)[-1]
        o = [r[key] for r in ref.values() if key in r]
        ctx = ""
        if o:
            ctx = (f" | reference decisions median {statistics.median(x['decisions'] for x in o):.0f}, "
                   f"plays {statistics.median(x['plays'] for x in o):.0f}")  # fmt: skip
        tag = "IN WINDOW" if lo <= i <= hi else "outside"
        print(f"  BREAKAGE line {i:4d} {tag:10s} {key[:56]:56s} dec {f['decisions']:4d} plays {f['plays']:3d} "
              f"acts {f['activations']:3d}{ctx} -> {'; '.join(why)}", flush=True)
        broken.append(i)
        if lo <= i <= hi:
            flagged_win.append(i)

    # 2. per-card: offered in both halves, activated outside but never inside
    offs = [Counter(), Counter()]
    acts = [Counter(), Counter()]
    for i, g in enumerate(mine, start=1):
        side = 0 if lo <= i <= hi else 1
        o, ac = card_windows(g)
        offs[side].update(o)
        acts[side].update(ac)
    susp = []
    for code in sorted(set(offs[0]) & set(offs[1])):
        if offs[0][code] < a.min_offers or offs[1][code] < a.min_offers:
            continue
        r_in = acts[0][code] / offs[0][code]
        r_out = acts[1][code] / offs[1][code]
        if r_out >= 0.10 and r_in == 0:
            susp.append((code, offs[0][code], acts[0][code], offs[1][code], acts[1][code], r_out))
    print(f"per-card: {len(susp)} cards activated outside the window (>=10% of their windows) and never inside "
          f"(needs >= {a.min_offers} offered windows on each side)", flush=True)
    for code, oi, ai, oo, ao, ro in susp[:20]:
        print(f"  card {code}: in-window {ai}/{oi}, outside {ao}/{oo} ({ro:.0%})", flush=True)

    # 3. context: how the window compares with the rest of the same run
    def agg(idx):
        fs = [feat(mine[i - 1]) for i in idx]
        return (len(fs), statistics.mean(f["decisions"] for f in fs), statistics.mean(f["plays"] for f in fs),
                statistics.mean(f["activations"] for f in fs), statistics.mean(f["turns"] for f in fs))  # fmt: skip

    win_idx = list(range(lo, min(hi, len(mine)) + 1))
    out_idx = [i for i in range(1, len(mine) + 1) if not lo <= i <= hi]
    print(f"mean per game: window {agg(win_idx)[1:]} | rest {agg(out_idx)[1:]} "
          f"(decisions, plays, activations, turns)", flush=True)
    verdict = "no breakage in the window"
    if flagged_win:
        verdict = f"{len(flagged_win)} broken games in the window: drop or re-run them"
    elif susp:
        verdict = f"{len(susp)} cards never activated in the window but activated outside: inspect"
    print(f"VERDICT: {verdict}; {len(broken)} broken games overall ({len(flagged_win)} in the window)",
          flush=True)
    return 3 if flagged_win else 0


if __name__ == "__main__":
    sys.exit(main())
