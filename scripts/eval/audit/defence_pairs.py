#!/usr/bin/env python3
"""Paired turn-2 defence check (docs/plans/2026-11-19-concession-league.md, step 2): each arm going first vs the --vs
pilot of `bot_behaviour_log.py --vs ... --vs-decks ...` logs, against a base arm on the same deals.

Per arm (the log's "arm"): games going first (pilots[0] == arm), wins, turn-2 losses (the --vs pilot won by turn 2), and,
paired with --base on the same deal (same deck pair and seed: the file name without the arm label), how many turn-2 losses
only the base had and only the arm had (McNemar z = (arm-only - base-only) / sqrt(sum)). The same paired check for going
second (turn-2 wins and wins: the exploiter's metric). Logs may be split over several files per arm (one per seed range).

    python3 scripts/eval/audit/defence_pairs.py --base tw40 runs/<name>/behaviour/s*/*.jsonl.gz
Exit 3: no game going first for some arm, or no deal shared with the base.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def outcomes(paths: list[Path]) -> dict[str, dict[str, dict[str, bool]]]:
    """arm -> {"first": {deal: lost by turn 2}, "first_win": {deal: won}, "second": {deal: won by turn 2},
    "second_win": {deal: won}}."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for p in paths:
        with gzip.open(p, "rt") as fh:
            for line in fh:
                g = json.loads(line)
                arm = g["arm"]
                deal = g["file"].split("/", 1)[1]
                if g["pilots"][0] == arm:
                    out[arm]["first"][deal] = g["winner"] == 1 and g["turns"] <= 2
                    out[arm]["first_win"][deal] = g["winner"] == 0
                elif g["pilots"][1] == arm:
                    out[arm]["second"][deal] = g["winner"] == 1 and g["turns"] <= 2
                    out[arm]["second_win"][deal] = g["winner"] == 1
    return out


def paired(base: dict[str, bool], arm: dict[str, bool]) -> tuple[int, int, int]:
    """(shared deals, base-only events, arm-only events)."""
    ks = base.keys() & arm.keys()
    return len(ks), sum(base[k] and not arm[k] for k in ks), sum(arm[k] and not base[k] for k in ks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, nargs="+")
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    res = outcomes(a.logs)
    if a.base not in res:
        print(f"ALERT defence_pairs: no game of the base arm {a.base}", flush=True)
        return 3
    rc = 0
    for arm in [a.base] + sorted(k for k in res if k != a.base):
        r = res[arm]
        n = len(r["first"])
        if not n:
            print(f"ALERT defence_pairs: {arm} has no game going first", flush=True)
            rc = 3
            continue
        t2 = sum(r["first"].values()) / n
        line = (f"{arm}: going first n {n}, wins {sum(r['first_win'].values()) / n:.1%}, turn-2 losses {t2:.1%} "
                f"± {math.sqrt(t2 * (1 - t2) / n):.1%}")  # fmt: skip
        if arm != a.base:
            m, b, c = paired(res[a.base]["first"], r["first"])
            mw, bw, cw = paired(res[a.base]["first_win"], r["first_win"])
            if not m:
                print(f"ALERT defence_pairs: {arm} shares no deal with {a.base}", flush=True)
                rc = 3
                continue
            line += (f" | paired {m}: {a.base}-only {b}, {arm}-only {c}, diff {(c - b) / m:+.1%}, "
                     f"z {(c - b) / math.sqrt(max(b + c, 1)):+.2f}; wins diff {(cw - bw) / mw:+.1%}, "
                     f"z {(cw - bw) / math.sqrt(max(bw + cw, 1)):+.2f}")  # fmt: skip
        s = r["second"]
        if s:
            line += (f" | going second n {len(s)}, wins {sum(r['second_win'].values()) / len(s):.1%}, "
                     f"turn-2 wins {sum(s.values()) / len(s):.1%}")  # fmt: skip
            if arm != a.base and res[a.base]["second"]:
                m, b, c = paired(res[a.base]["second"], s)
                mw, bw, cw = paired(res[a.base]["second_win"], r["second_win"])
                if m:
                    line += (f", paired {m}: turn-2 wins diff {(c - b) / m:+.1%}, z {(c - b) / math.sqrt(max(b + c, 1)):+.2f}; "
                             f"wins diff {(cw - bw) / mw:+.1%}, z {(cw - bw) / math.sqrt(max(bw + cw, 1)):+.2f}")  # fmt: skip
        print(line, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
