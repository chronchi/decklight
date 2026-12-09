#!/usr/bin/env python3
"""Pooled action swaps: every divergent decision grouped by (tw40's option kind -> H22k's option kind), all windows
and k together, to get power on small cells (the window/k cells are in rank_cells.py's cells_rank.tsv).

For each pair with >= --min-div divergences (turns <= 8):
  n_div, human VA of the decisions where the human picked tw40's option vs H22k's option (game-clustered SE),
  bot VA of all bot decisions picking each kind (game-clustered SE).
This is the table the report's top-5 strengths / leaks is ranked from; robustness by window follows.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/pairs.py
"""

from __future__ import annotations

import argparse
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path


def stats(rows):
    n = len(rows)
    if n < 2:
        return n, float("nan"), float("nan")
    m = sum(x for _, x in rows) / n
    by = defaultdict(float)
    for g, x in rows:
        by[g] += x - m
    return n, m, math.sqrt(sum(s * s for s in by.values())) / n


def dstat(a, b):
    return a[1] - b[1], math.sqrt(a[2] ** 2 + b[2] ** 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=Path("runs/wsp-divergence/work/decisions.tsv.gz"))
    ap.add_argument("--bot", type=Path, default=Path("runs/wsp-divergence/work/bot_context.tsv.gz"))
    ap.add_argument("--min-div", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work/pairs.txt"))
    a = ap.parse_args()
    d: dict[tuple, list] = defaultdict(list)
    n_div: dict[tuple, int] = defaultdict(int)
    bywin: dict[tuple, list] = defaultdict(list)
    with gzip.open(a.decisions, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True))
            if r["div"] != "1" or r["va"] == "" or int(r["turn"]) > 8:
                continue
            k = (r["kind_tw"], r["kind_h"])
            s = "tw40" if r["hum_eq_tw"] == "1" else "h22k" if r["hum_eq_h"] == "1" else "neither"
            d[k + (s,)].append((r["game"], float(r["va"])))
            n_div[k] += 1
            bywin[k + (r["window"], s)].append((r["game"], float(r["va"])))
    bot: dict[str, list] = defaultdict(list)
    with gzip.open(a.bot, "rt") as f:
        next(f)
        for line in f:
            g, w, kb, kind, code, t, k, va = line.rstrip("\n").split("\t")
            bot[kind].append((g, float(va)))
    lines = []
    rows = []
    for k in sorted(n_div, key=lambda k: -n_div[k]):
        if n_div[k] < a.min_div:
            continue
        at, ah = stats(d[k + ("tw40",)]), stats(d[k + ("h22k",)])
        if at[0] < 2 or ah[0] < 2:
            continue
        ds, ses = dstat(at, ah)
        if k[0] == k[1]:
            rows.append((k, n_div[k], at, ah, ds, ses, None, None, None, None))
            continue
        bt, bh = stats(bot[k[0]]), stats(bot[k[1]])
        db, seb = dstat(bt, bh)
        rows.append((k, n_div[k], at, ah, ds, ses, bt, bh, db, seb))
    rows.sort(key=lambda r: -(r[4] / r[5] if r[5] and math.isfinite(r[5]) else 0))
    for k, nd, at, ah, ds, ses, bt, bh, db, seb in rows:
        line = (f"{k[0]:9s} -> {k[1]:9s} n_div {nd:5d}  human-side {at[1]:+.4f}/{ah[1]:+.4f} => {ds:+.4f} "
                f"+- {ses:.4f} (n {at[0]}/{ah[0]})")
        if bt is None:
            line += "   [same kind: card/option choice, no bot contrast]"
        else:
            line += (f"  bot {bt[1]:+.4f}/{bh[1]:+.4f} => {db:+.4f} +- {seb:.4f} (n {bt[0]}/{bh[0]})  "
                     f"{'strength' if ds > 0 and db > 0 else 'leak' if ds < 0 and db < 0 else 'disagree'}")
        lines.append(line)
    # per-window localisation for the 6 largest |human-side gap| pairs
    lines.append("\n== by window, the 6 largest |human-side gap| pairs ==")
    top = sorted(rows, key=lambda r: -abs(r[4] / r[5]) if r[5] and math.isfinite(r[5]) else 0)[:6]
    for k, *_ in top:
        lines.append(f"{k[0]} -> {k[1]}:")
        wins = sorted({w for (a1, b1, w, _s) in bywin if (a1, b1) == k})
        for w in wins:
            t, h = stats(bywin[k + (w, "tw40")]), stats(bywin[k + (w, "h22k")])
            if t[0] + h[0] < 10:
                continue
            dd, se = dstat(t, h)
            lines.append(f"  {w:10s} {dd:+.4f} +- {se:.4f} (n {t[0]}/{h[0]})")
    a.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if rows else 3


if __name__ == "__main__":
    sys.exit(main())
