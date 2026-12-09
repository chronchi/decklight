#!/usr/bin/env python3
"""Smoke test for join_cluster.py: build a fake h22k log from the 20-game tw40 timing run by moving its argmax
(a different legal option) in every 3rd decision, then run the same join. Checks the alignment asserts, the
contexts, VA cells and bot VA join without touching the real runs.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/test_join.py
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[4]
SRC = ROOT / "runs/wsp-divergence/logs/timing-tw40/timing20.jsonl.gz"
WORK = ROOT / "runs/wsp-divergence/work/smoke"


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    n_flip = n = 0
    with gzip.open(SRC, "rt") as f, gzip.open(WORK / "h22k.jsonl.gz", "wt") as o:
        for line in f:
            g = json.loads(line)
            for x in g["decisions"]:
                n += 1
                opts, pick = x[8], x[3]
                if n % 3 == 0 and len(opts) > 1:
                    alt = next((i for i in range(len(opts)) if i != x[11]), x[11])
                    x[11], x[12] = alt, 0.5
                    n_flip += 1
                if not opts or pick >= len(opts):
                    raise SystemExit(f"ALERT bad option list at decision {n}")
            o.write(json.dumps(g) + "\n")
    print(f"{n} decisions, {n_flip} argmax flipped", flush=True)
    r = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).parents[0] / "join_cluster.py"),
         "--tw40", str(SRC), "--h22k", str(WORK / "h22k.jsonl.gz"), "--out", str(WORK)],  # fmt: skip
        cwd=ROOT, capture_output=True, text=True,
    )
    print(r.stdout, r.stderr, flush=True)
    if r.returncode != 0:
        print("ALERT join_cluster failed on the smoke input", flush=True)
        return 1
    cells = (WORK / "cells.txt").read_text()
    dec = sum(1 for _ in gzip.open(WORK / "decisions.tsv.gz", "rt")) - 1
    if dec < 100 or "n_div" not in cells or "-inf" in cells:
        print(f"ALERT smoke output looks wrong: {dec} rows", flush=True)
        return 1
    print(f"OK {dec} rows, cells and clusters written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
