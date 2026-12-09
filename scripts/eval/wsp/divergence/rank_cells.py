#!/usr/bin/env python3
"""Rank the divergence cells (window, k bucket, tw40's option kind -> H22k's option kind) as strengths or leaks.

Evidence per cell (turns <= 8, the range the human value is calibrated on):
  side   human VA of the divergent decisions, split by whether the human picked tw40's option or H22k's option:
         dVA_side = VA(tw40 side) - VA(H22k side). Same decision instances, so the best available contrast; which
         humans choose which side is not random, so it is an upper bound on the value of differing.
  kind   mean VA of all human decisions in the same (window, k) that picked each of the two kinds (kind-level, only
         separates when the kinds differ).
  bot    VA of tw40's own picks in its bot games (paired-t2-20261120-0646), same (window, k, kind).
A cell is an **emergent strength** when tw40 differs and both the human-side and the bot evidence are positive, a
**leak** when both are negative, **disagreeing** otherwise. Ranked by dVA_side.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/rank_cells.py [--min-div 40] [--out cells_rank.tsv]

Exit 3 when there are no cells with enough divergences (the selection or the join is wrong).
"""

from __future__ import annotations

import argparse
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path

TURNB = [("t<=2", 0, 2), ("t3-4", 3, 4), ("t5-8", 5, 8)]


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
    d = a[1] - b[1]
    return d, math.sqrt(a[2] ** 2 + b[2] ** 2)


def load_decisions(p: Path):
    rows = []
    with gzip.open(p, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            rows.append(dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True)))
    if not rows:
        raise SystemExit(f"ALERT empty {p}")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=Path("runs/wsp-divergence/work/decisions.tsv.gz"))
    ap.add_argument("--bot", type=Path, default=Path("runs/wsp-divergence/work/bot_context.tsv.gz"))
    ap.add_argument("--min-div", type=int, default=40, help="a cell needs this many divergences to be ranked")
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work/cells_rank.tsv"))
    a = ap.parse_args()
    dec = load_decisions(a.decisions)
    bot_rows = []
    with gzip.open(a.bot, "rt") as f:
        next(f)
        for line in f:
            g, w, kb, kind, code, t, k, va = line.rstrip("\n").split("\t")
            bot_rows.append((g, w, kb, kind, float(va)))
    if not bot_rows:
        raise SystemExit(f"ALERT empty {a.bot}")
    bot: dict[tuple, list] = defaultdict(list)
    for g, w, kb, kind, va in bot_rows:
        bot[(w, kb, kind)].append((g, va))
    bot_cell: dict[tuple, list] = defaultdict(list)
    for g, w, kb, kind, va in bot_rows:
        bot_cell[(w, kb)].append((g, va))

    # accumulators
    n_dec: dict[tuple, int] = defaultdict(int)
    n_div: dict[tuple, int] = defaultdict(int)
    n_sit: dict[tuple, int] = defaultdict(int)
    n_sit_div: dict[tuple, int] = defaultdict(int)
    side: dict[tuple, list] = defaultdict(list)
    kva: dict[tuple, list] = defaultdict(list)
    sim: dict[tuple, list] = defaultdict(list)      # (window,kb) -> VA of every divergent decision
    sub: dict[tuple, list] = defaultdict(list)      # (window,kb,group,side) -> VA, for robustness splits
    for r in dec:
        if r["va"] == "":
            continue
        w, kb, kt, kh = r["window"], r["kb"], r["kind_tw"], r["kind_h"]
        va = float(r["va"])
        turn = int(r["turn"])
        cell = (w, kb, kt, kh)
        n_dec[cell] += 1
        n_sit[(w, kb)] += 1
        n_sit_div[(w, kb)] += 1 if r["div"] == "1" else 0
        if turn <= 8:
            kva[(w, kb, r["kind_hum"])].append((r["game"], va))
        if r["div"] != "1":
            continue
        n_div[cell] += 1
        if turn > 8:
            continue
        s = "tw40" if r["hum_eq_tw"] == "1" else "h22k" if r["hum_eq_h"] == "1" else "neither"
        side[cell + (s,)].append((r["game"], va))
        sim[(w, kb)].append((r["game"], va))
        tname = next((nm for nm, lo, hi in TURNB if lo <= turn <= hi), None)
        if tname:
            sub[(w, kb, tname, s)].append((r["game"], va))
        seat_grp = "first" if r["seat"] == r["first"] else "second"
        sub[(w, kb, seat_grp, s)].append((r["game"], va))

    rows = []
    for cell in sorted(n_div, key=lambda c: -n_div[c]):
        w, kb, kt, kh = cell
        if n_div[cell] < a.min_div:
            continue
        st, sh = stats(side[cell + ("tw40",)]), stats(side[cell + ("h22k",)])
        ds, ses = dstat(st, sh)
        kt_s, kh_s = stats(kva[(w, kb, kt)]), stats(kva[(w, kb, kh)])
        dk, sek = dstat(kt_s, kh_s) if kt != kh else (float("nan"), float("nan"))
        bt, bh = stats(bot[(w, kb, kt)]), stats(bot[(w, kb, kh)])
        db, seb = dstat(bt, bh) if kt != kh else (float("nan"), float("nan"))
        base = stats(bot_cell[(w, kb)])
        verdict = "?"
        if math.isfinite(ds) and math.isfinite(db):
            verdict = ("strength" if ds > 0 and db > 0 else "leak" if ds < 0 and db < 0 else "disagree")
        elif math.isfinite(ds):
            verdict = "strength?" if ds > 0 else "leak?"
        rows.append({"w": w, "kb": kb, "kt": kt, "kh": kh, "n_sit": n_sit[(w, kb)], "n_sit_div": n_sit_div[(w, kb)],
                     "n_div": n_div[cell], "rate": n_sit_div[(w, kb)] / n_sit[(w, kb)], "ds": ds, "ses": ses, "ns_t": st[0], "ns_h": sh[0],
                     "vs_t": st[1], "vs_h": sh[1], "dk": dk, "sek": sek, "nk_t": kt_s[0], "nk_h": kh_s[0],
                     "db": db, "seb": seb, "nb_t": bt[0], "nb_h": bh[0], "vb_t": bt[1], "vb_h": bh[1],
                     "base": base[1], "z": ds / ses if ses and math.isfinite(ses) and ses > 0 else float("nan"),
                     "verdict": verdict})  # fmt: skip
    if not rows:
        raise SystemExit(f"ALERT no cell with >= {a.min_div} divergences: selection or join is wrong")

    with a.out.open("w") as f:
        cols = list(rows[0])
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")

    def show(r):
        return (f"{r['w']:9s} {r['kb']:6s} {r['kt']:8s}->{r['kh']:8s} n_div {r['n_div']:4d} "
                f"(situation rate {100 * r['rate']:4.1f}% of {r['n_sit']})  human-side {r['vs_t']:+.3f}/{r['vs_h']:+.3f} => {r['ds']:+.4f}"
                f" +- {r['ses']:.4f} (n {r['ns_t']}/{r['ns_h']})  bot {r['vb_t']:+.3f}/{r['vb_h']:+.3f} => "
                f"{r['db']:+.4f} +- {r['seb']:.4f} (n {r['nb_t']}/{r['nb_h']})  {r['verdict']}")

    for tag, sel in (("STRENGTHS", [r for r in rows if r["verdict"].startswith("strength")]),
                     ("LEAKS", [r for r in rows if r["verdict"].startswith("leak")]),
                     ("DISAGREE", [r for r in rows if r["verdict"] == "disagree"])):
        sel.sort(key=lambda r: r["ds"] * (1 if tag == "STRENGTHS" else -1), reverse=True)
        print(f"\n== {tag} (ranked by human-side dVA{' asc' if tag != 'STRENGTHS' else ''}) ==")
        for r in sel:
            print(show(r), flush=True)
    print(f"\nwrote {a.out} ({len(rows)} cells with >= {a.min_div} divergences)", flush=True)

    # robustness: for the 8 largest |z| cells, split by turn bucket and by seat
    top = sorted(rows, key=lambda r: -abs(r["z"]))[:8]
    print("\n== robustness of the 8 largest |z| (human-side dVA by turn bucket / by seat) ==")
    for r in top:
        print(show(r))
        for grp in [nm for nm, _, _ in TURNB] + ["first", "second"]:
            a1 = stats(sub[(r["w"], r["kb"], grp, "tw40")])
            a2 = stats(sub[(r["w"], r["kb"], grp, "h22k")])
            d, se = dstat(a1, a2)
            print(f"   {grp:7s} {d:+.4f} +- {se:.4f} (n {a1[0]}/{a2[0]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
