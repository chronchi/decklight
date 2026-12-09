#!/usr/bin/env python3
"""List candidate decisions for a cell (window, k bucket, tw40 kind -> H22k kind), most informative first, so the
strongest ones can be read in full with `dump_decision.py --game GAME --idx IDX`.

Ranks by min(p_max of tw40's option, p_max of H22k's option) -- both policies confident in *different* options -- and
skips decisions where the human picked neither, so the comparison is about the two options the policies disagree on.
At most one decision per game unless --per-game > 1.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/examples.py --cell "handtrap k=1 pass activate" -n 6
"""

from __future__ import annotations

import argparse
import gzip
import sys
from pathlib import Path

LABEL = {
    "0xB": "0xB",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=Path("runs/wsp-divergence/work/decisions.tsv.gz"))
    ap.add_argument("--cell", required=True, nargs="+", help="window kb tw40kind h22kkind")
    ap.add_argument("-n", type=int, default=6)
    ap.add_argument("--per-game", type=int, default=1)
    ap.add_argument("--min-pmax", type=float, default=0.5)
    a = ap.parse_args()
    if len(a.cell) != 4:
        raise SystemExit("--cell needs 4 values: window kb kind_tw kind_h")
    w, kb, kt, kh = a.cell
    rows = []
    with gzip.open(a.decisions, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True))
            if r["kind_tw"] != kt or r["kind_h"] != kh or r["div"] != "1":
                continue
            if (w != "any" and r["window"] != w) or (kb != "any" and r["kb"] != kb):
                continue
            if r["hum_eq_tw"] != "1" and r["hum_eq_h"] != "1":
                continue
            conf = min(float(r["pm_tw"]), float(r["pm_h"]))
            if conf < a.min_pmax or r["va"] == "":
                continue
            rows.append((conf, r))
    if not rows:
        raise SystemExit(f"ALERT no candidate decisions for cell {w} {kb} {kt}->{kh}")
    rows.sort(key=lambda x: -x[0])
    seen: dict[str, int] = {}
    print(f"cell {w} {kb} {kt} -> {kh}: {len(rows)} candidates (turns 1-8, human on one of the two options, both "
          f"p_max >= {a.min_pmax})")
    out = 0
    for conf, r in rows:
        if seen.get(r["game"], 0) >= a.per_game:
            continue
        seen[r["game"]] = seen.get(r["game"], 0) + 1
        out += 1
        side = "tw40" if r["hum_eq_tw"] == "1" else "h22k"
        print(f"  {r['game']} idx {r['idx']:>4s} turn {r['turn']:>2s} {r['window']} k {r['k']} "
              f"p_tw {r['p_tw']} p_h {r['p_h']} pm {r['pm_tw']}/{r['pm_h']} v {r['v']} VA {r['va']:>7s} "
              f"human took {side} ({r['kind_hum']})")
        if out >= a.n:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
