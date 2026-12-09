#!/usr/bin/env python3
"""wsp E1 readings (the internal preregistration): arms paired by deal (seed, decks, seat of S).

    python scripts/eval/wsp/e1_readings.py --arm leak=runs/wsp-search-20261120-1848/wsp/ga \\
        --arm pub=runs/<e1>/wsp/ga-pub --arm pubv=... --arm guessv=... --arm guessx=... \\
        --pair leak:pub --pair pub:pubv --pair pubv:guessv --pair guessv:guessx --raw 0.423:248

Per arm: n, win rate (truncated games excluded) with a Wilson 95% CI, searched decisions per game, override rate,
accepted worlds per searched decision, skip rate ((skipped) / (searched + skipped); >= 50% -> "mostly raw").
Per pair a:b: deals both arms finished, paired difference a - b with a 95% CI (normal on the per-deal differences),
exact McNemar p on the discordant deals. `--raw p:n`: unpaired difference against the raw policy's rate.
Exit 2 when an arm has no games or two arms hold the same games (a copied directory).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path


def load(d: str) -> dict:
    out = {}
    for f in sorted(glob.glob(str(Path(d) / "games-*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            out[(int(r["seed"]), tuple(r["decks"]), int(r["s_seat"]))] = r
    return out


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="name=dir")
    ap.add_argument("--pair", action="append", default=[], help="a:b")
    ap.add_argument("--raw", default="", help="p:n of the raw policy (unpaired)")
    a = ap.parse_args()
    arms = {}
    for s in a.arm:
        nm, d = s.split("=", 1)
        arms[nm] = load(d)
        if not arms[nm]:
            print(f"ERROR arm {nm}: no games in {d}")
            return 2
    sigs = {}
    for nm, g in arms.items():
        sig = tuple(sorted((k, tuple(r["choices"][:50])) for k, r in g.items()))
        if sig in sigs:
            print(f"ERROR arms {sigs[sig]} and {nm} hold identical games")
            return 2
        sigs[sig] = nm
    rates = {}
    print("arm      n   win   [95% CI]        searched/g override acc/searched skip")
    for nm, g in arms.items():
        fin = [r for r in g.values() if not r.get("truncated")]
        k = sum(int(r["win"]) for r in fin)
        lo, hi = wilson(k, len(fin))
        ns = sum(r["n_searched"] for r in g.values())
        sk = sum(r["det_skipped"] for r in g.values())
        rate = k / max(1, len(fin))
        rates[nm] = (rate, len(fin))
        skip = sk / max(1, ns + sk)
        print(f"{nm:7s} {len(fin):4d} {rate:.3f} [{lo:.3f}, {hi:.3f}] {ns / len(g):10.1f} "
              f"{sum(r['n_override'] for r in g.values()) / max(1, ns):8.3f} "
              f"{sum(r['det_accepted'] for r in g.values()) / max(1, ns):12.2f} {skip:.3f}"
              + ("  MOSTLY RAW" if skip >= 0.5 else ""))
    for s in a.pair:
        x, y = s.split(":")
        common = [k for k in arms[x] if k in arms[y] and not arms[x][k].get("truncated")
                  and not arms[y][k].get("truncated")]
        d = [int(arms[x][k]["win"]) - int(arms[y][k]["win"]) for k in common]
        n = len(d)
        if n == 0:
            print(f"{x} - {y}: no common deals")
            continue
        m = sum(d) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in d) / max(1, n - 1))
        b, c = sum(v == 1 for v in d), sum(v == -1 for v in d)
        print(f"{x} - {y}: n {n} diff {m * 100:+.1f} pp [{(m - 1.96 * sd / math.sqrt(n)) * 100:+.1f}, "
              f"{(m + 1.96 * sd / math.sqrt(n)) * 100:+.1f}] discordant {b}/{c} McNemar p {mcnemar(b, c):.4f}")
    if a.raw:
        p0, n0 = a.raw.split(":")
        p0, n0 = float(p0), int(n0)
        for nm, (p, n) in rates.items():
            se = math.sqrt(p * (1 - p) / max(1, n) + p0 * (1 - p0) / n0)
            print(f"{nm} - raw: {(p - p0) * 100:+.1f} pp [{(p - p0 - 1.96 * se) * 100:+.1f}, "
                  f"{(p - p0 + 1.96 * se) * 100:+.1f}] (unpaired)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
