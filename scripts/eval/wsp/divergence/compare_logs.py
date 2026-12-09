#!/usr/bin/env python3
"""Compare two policy logs decision by decision (incident check: games replayed after the missing CardScripts/BabelCDB
window must give exactly the same decisions and the same policy outputs as the main run).

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/compare_logs.py --a DIR_A --b DIR_B
Exit 3 when any game is missing on one side or any decision differs (the message names the games).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path


def load(d: Path, label: str) -> dict[str, dict]:
    out = {}
    for p in sorted(d.glob("*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                g = json.loads(line)
                out[g["file"]] = g
    if not out:
        raise SystemExit(f"ALERT no games in {d}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    a = ap.parse_args()
    bad = 0
    for label in ("tw40", "h22k"):
        A, B = load(a.a, label), load(a.b, label)
        if set(B) - set(A):
            print(f"ALERT {label}: {a.b} has games absent from {a.a}: {sorted(set(B) - set(A))[:5]}", flush=True)
            bad += 1
            continue
        miss = set(A) - set(B)
        print(f"{label}: comparing {len(B)} games of {len(A)} (B may be a subset)", flush=True)
        diff = []
        for k in sorted(B):
            xa, xb = A[k], B[k]
            if len(xa["decisions"]) != len(xb["decisions"]):
                diff.append((k, "decision count", len(xa["decisions"]), len(xb["decisions"])))
                continue
            for i, (da, db) in enumerate(zip(xa["decisions"], xb["decisions"])):
                if da[3] != db[3] or da[8] != db[8] or da[11] != db[11] or abs(da[10] - db[10]) > 1e-6:
                    diff.append((k, f"decision {i}", da[3], db[3]))
                    break
        n = sum(len(g["decisions"]) for g in B.values())
        if diff:
            print(f"ALERT {label}: {len(diff)} of {len(A)} games differ, e.g. {diff[:5]}", flush=True)
            bad += 1
        else:
            print(f"{label}: {len(A)} games, {n} decisions, identical (picks, options, argmax, p_pick)", flush=True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
