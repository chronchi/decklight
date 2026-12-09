#!/usr/bin/env python3
"""Marginal profile of the divergences: how the divergence rate and the human-side value gap vary with each
descriptive context (window, k, turn, seat, phase, chain depth, options offered, hand/field options, v bin).

For each slice: n decisions, n divergences, rate, and on the divergent decisions (turns <= 8) the human VA of the
decisions where the human picked tw40's option minus those where the human picked H22k's option, with a game-clustered
SE. A slice whose dVA is positive means: when tw40 differs there, humans who chose like tw40 did better.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/profile.py [--out profile.txt]
"""

from __future__ import annotations

import argparse
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path

PHASE = {1: "draw", 2: "standby", 4: "main1", 8: "battle", 0x10: "main2", 0x20: "end"}


def stats(rows):
    n = len(rows)
    if n < 2:
        return n, float("nan"), float("nan")
    m = sum(x for _, x in rows) / n
    by = defaultdict(float)
    for gid, x in rows:
        by[gid] += x - m
    return n, m, math.sqrt(sum(s * s for s in by.values())) / n


def dstat(a, b):
    return a[1] - b[1], math.sqrt(a[2] ** 2 + b[2] ** 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=Path("runs/wsp-divergence/work/decisions.tsv.gz"))
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work/profile.txt"))
    a = ap.parse_args()
    n_dec: dict[tuple, int] = defaultdict(int)
    n_div: dict[tuple, int] = defaultdict(int)
    side: dict[tuple, list] = defaultdict(list)
    defines = [
        ("window", lambda r: r["window"]),
        ("k", lambda r: r["kb"]),
        ("turn", lambda r: "t1-2" if int(r["turn"]) <= 2 else "t3-4" if int(r["turn"]) <= 4
         else "t5-8" if int(r["turn"]) <= 8 else "t9+"),
        ("seat", lambda r: "first" if r["seat"] == r["first"] else "second"),
        ("phase", lambda r: PHASE.get(int(r["phase"]), f"ph{r['phase']}")),
        ("chain", lambda r: "c0" if int(r["chain"]) == 0 else "c1" if int(r["chain"]) == 1
         else "c2-3" if int(r["chain"]) <= 3 else "c4+"),
        ("n_opts", lambda r: "2" if int(r["n_opts"]) == 2 else "3-4" if int(r["n_opts"]) <= 4 else "5+"),
        ("hand opts", lambda r: "0" if int(r["n_hand"]) == 0 else "1" if int(r["n_hand"]) == 1 else "2+"),
        ("field opts", lambda r: "0" if int(r["n_field"]) == 0 else "1" if int(r["n_field"]) == 1 else "2+"),
        ("v bin", lambda r: r["vbin"]),
        ("human kind", lambda r: r["kind_hum"]),
    ]
    with gzip.open(a.decisions, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True))
            if r["div"] == "1" and r["va"] != "" and int(r["turn"]) <= 8:
                side[("ALL", "ALL", "tw40" if r["hum_eq_tw"] == "1" else
                      "h22k" if r["hum_eq_h"] == "1" else "neither")].append((r["game"], float(r["va"])))
            for name, fn in defines:
                key = (name, fn(r))
                n_dec[key] += 1
                if r["div"] == "1":
                    n_div[key] += 1
                    if r["va"] != "" and int(r["turn"]) <= 8:
                        s = "tw40" if r["hum_eq_tw"] == "1" else "h22k" if r["hum_eq_h"] == "1" else "neither"
                        side[key + (s,)].append((r["game"], float(r["va"])))
    lines = []
    overall = sum(n_dec[(k, v)] for (k, v) in n_dec if k == "window")
    drops = sum(n_div[(k, v)] for (k, v) in n_div if k == "window")
    lines.append(f"decisions {overall}  divergences {drops}  rate {100 * drops / overall:.1f}%")
    for s in ("tw40", "h22k", "neither"):
        c = stats(side[("ALL", "ALL", s)])
        lines.append(f"  human VA | human picked {s:7s} {c[0]:5d} {c[1]:+.4f} +- {c[2]:.4f}")
    o1, o2 = stats(side[("ALL", "ALL", "tw40")]), stats(side[("ALL", "ALL", "h22k")])
    lines.append(f"  dVA(all divergences) {o1[1] - o2[1]:+.4f} +- {math.sqrt(o1[2] ** 2 + o2[2] ** 2):.4f}")
    for name, _ in defines:
        lines.append(f"\n== {name} ==")
        keys = sorted({v for (k, v) in n_dec if k == name})
        for v in keys:
            nd, nv = n_dec[(name, v)], n_div[(name, v)]
            st, sh = stats(side[(name, v, "tw40")]), stats(side[(name, v, "h22k")])
            try:
                d, se = dstat(st, sh)
                dstr = f"{d:+.4f} +- {se:.4f} (n {st[0]}/{sh[0]})"
            except (ValueError, TypeError):
                dstr = "n/a"
            lines.append(f"{v:10s} n {nd:6d}  div {nv:5d} ({100 * nv / nd:4.1f}%)  human-side dVA {dstr}")
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
