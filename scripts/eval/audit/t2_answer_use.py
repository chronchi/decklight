#!/usr/bin/env python3
"""Answer use on the opponent's turn 2 going first (NOTEBOOK 2026-11-20 17:24, reported item): per arm of
`bot_behaviour_log.py --vs` logs, the decisions on turn 2 where the arm (seat 0) could activate a card or pass, and how
often it activated, split by games it lost by turn 2 and the rest.

    python3 scripts/eval/audit/t2_answer_use.py runs/<name>/behaviour/s*/*.jsonl.gz
Exit 3: no such decision for some arm.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, nargs="+")
    a = ap.parse_args()
    # arm -> group -> [games, games with a chance, chances, activations]
    st: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for p in a.logs:
        with gzip.open(p, "rt") as fh:
            for line in fh:
                g = json.loads(line)
                if g["pilots"][0] != g["arm"]:
                    continue
                grp = "T2 loss" if g["winner"] == 1 and g["turns"] <= 2 else "other"
                n = act = 0
                for d in g["decisions"]:
                    seat, turn, c, tp, opts = d[0], d[1], d[3], d[4], d[8]
                    if seat != 0 or turn != 2 or tp == 0:
                        continue
                    kinds = [o[0] for o in opts]
                    if "pass" not in kinds or "activate" not in kinds:
                        continue
                    n += 1
                    act += opts[c][0] == "activate"
                for k in (grp, "all"):
                    s = st[g["arm"]][k]
                    s[0] += 1; s[1] += n > 0; s[2] += n; s[3] += act
    if not st:
        print("ALERT t2_answer_use: no game going first", flush=True)
        return 3
    rc = 0
    for arm in sorted(st):
        for k in ("all", "T2 loss", "other"):
            g, gc, n, act = st[arm][k]
            if k == "all" and n == 0:
                print(f"ALERT {arm}: no activate-or-pass decision on turn 2", flush=True); rc = 3
            print(f"{arm:6s} {k:8s} games {g:5d}  with a chance {gc / max(g, 1):6.1%}  chances/game {n / max(g, 1):5.2f}"
                  f"  activated {act / max(n, 1):6.1%}  activations/game {act / max(g, 1):5.2f}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
