#!/usr/bin/env python3
"""Sanity checks on the two policy logs before any cluster is trusted (supervisor 2026-11-20).

Per run: decisions per game == the unit's n_picks, games == the unit's rows, agreement(argmax == human pick),
mean/median p_pick, mean p_max, spread of p_pick (a uniform softmax or a wrong-architecture load would show).
Across runs: identical game sets, identical decision counts, identical picks and option lists, and the two argmax
series not identical (identical checkpoints / logs would make every "divergence" an artefact).

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/verify_runs.py \
        --tw40 runs/wsp-divergence/logs/tw40/sel600.jsonl.gz --h22k runs/wsp-divergence/logs/h22k/sel600.jsonl.gz \
        --unit runs/wsp-divergence/units/sel600.tsv
Exit 3 when a check fails (the message says which).
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics as st
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tw40", type=Path, required=True)
    ap.add_argument("--h22k", type=Path, required=True)
    ap.add_argument("--unit", type=Path, required=True)
    a = ap.parse_args()
    unit = {r.split("\t")[0]: int(r.split("\t")[3]) for r in a.unit.read_text().splitlines() if r}
    bad = []

    def load(p: Path) -> dict[str, dict]:
        g = {}
        with gzip.open(p, "rt") as f:
            for line in f:
                x = json.loads(line)
                g[x["file"]] = x
        return g

    runs = {"tw40": load(a.tw40), "h22k": load(a.h22k)}
    for name, g in runs.items():
        if len(g) < 0.9 * len(unit):
            bad.append(f"{name}: only {len(g)} of {len(unit)} games logged")
        short = [k for k, v in g.items() if len(v["decisions"]) != unit.get(k, -1)]
        agree = tot = 0
        pp, pm = [], []
        for v in g.values():
            for x in v["decisions"]:
                if len(x) < 13:
                    bad.append(f"{name}: decisions without p_pick/argmax/p_max ({len(x)} fields)")
                    break
                tot += 1
                agree += x[11] == x[3]
                pp.append(x[10])
                pm.append(x[12])
        if tot == 0:
            bad.append(f"{name}: no decisions")
            continue
        print(f"{name}: games {len(g)}  decisions/game mismatch {len(short)}  decisions {tot}  "
              f"agree(human) {agree / tot:.3f}  mean p_pick {st.mean(pp):.3f} median {st.median(pp):.3f}  "
              f"mean p_max {st.mean(pm):.3f}  p_pick<0.01 {sum(1 for v in pp if v < 0.01) / tot:.3f}  "
              f"p_pick>=0.999 {sum(1 for v in pp if v >= 0.999) / tot:.3f}", flush=True)  # fmt: skip
        if short:
            bad.append(f"{name}: {len(short)} games whose decision count differs from the unit (e.g. {short[:3]})")
        if st.mean(pm) < 0.5:
            bad.append(f"{name}: mean p_max {st.mean(pm):.3f} is near uniform: wrong checkpoint or architecture?")
        if st.mean(pp) < 0.05:
            bad.append(f"{name}: mean p_pick {st.mean(pp):.3f} is near uniform: wrong checkpoint or architecture?")
    T, H = runs["tw40"], runs["h22k"]
    if set(T) != set(H):
        bad.append(f"game sets differ: {len(set(T) ^ set(H))} games only in one run")
    diff_n = [k for k in set(T) & set(H) if len(T[k]["decisions"]) != len(H[k]["decisions"])]
    if diff_n:
        bad.append(f"{len(diff_n)} games with different decision counts (e.g. {diff_n[:3]})")
    n_same = n = 0
    for k in set(T) & set(H):
        for xt, xh in zip(T[k]["decisions"], H[k]["decisions"]):
            n += 1
            n_same += xt[11] == xh[11]
            if xt[3] != xh[3] or xt[8] != xh[8]:
                bad.append(f"{k}: human pick or option list differs between the runs (join is wrong)")
                break
    if n == 0:
        bad.append("no joined decisions")
    else:
        print(f"joined {n} decisions: identical argmax {n_same / n:.3f}", flush=True)
        if n_same / n > 0.99:
            bad.append("the two argmax series agree >99%: same checkpoint or same log twice?")
    if bad:
        for b in bad:
            print(f"ALERT {b}", flush=True)
        return 3
    print("OK: runs are aligned and the policies differ", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
