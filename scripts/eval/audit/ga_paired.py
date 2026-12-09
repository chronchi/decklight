#!/usr/bin/env python3
"""Paired win rates of checkpoints vs ygo-agent on the same gauntlet games (scripts/eval/vast/vast_ga_compare.sh output).

Each <run>/<tag>/games.jsonl row (scripts/eval/gauntlet_games.py --ckpts) is one game of the checkpoint (seat A) against
ygo-agent; games pair across tags by (deck_a, deck_b, seed, a_first). Prints, as JSON, each tag's win rate (all, first,
second) with a Wilson 95% interval, and each tag minus the reference (the first tag) on the shared games, with a 95%
interval from a bootstrap over deck pairs (games of one deck pair share decks, so they are not independent).

    python3 scripts/eval/audit/ga_paired.py runs/<run> ref_tag tag2 [tag3 ...] [--boot 2000]

Exit 3: a tag has no games, or two tags share fewer than 90% of the reference's games.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def wilson(k, n):
    if n == 0:
        return [float("nan")] * 2
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 4), round(c + h, 4)]


def load(run: Path, tag: str) -> dict:
    games = {}
    for raw in (run / tag / "games.jsonl").read_text().splitlines():
        g = json.loads(raw)
        if g.get("matchup") != f"{tag}-ga":
            continue
        games[(g["deck_a"], g["deck_b"], g["seed"], g["a_first"])] = float(g["a_win"])  # 0.5 = draw
    return games


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    data = {t: load(args.run, t) for t in args.tags}
    for t, g in data.items():
        if not g:
            print(f"ALERT ga_paired: {t} has no games", file=sys.stderr)
            sys.exit(3)
    out = {"tags": {}}
    for t, g in data.items():
        w = np.array(list(g.values()))
        first = np.array([v for k, v in g.items() if k[3]])
        second = np.array([v for k, v in g.items() if not k[3]])
        out["tags"][t] = {"n": len(w), "wr": round(float(w.mean()), 4), "ci95": wilson(int(w.sum()), len(w)),
                          "first": round(float(first.mean()), 4), "second": round(float(second.mean()), 4)}
    ref = args.tags[0]
    rng = np.random.default_rng(0)
    out["vs_ref"] = {}
    for t in args.tags[1:]:
        keys = sorted(set(data[ref]) & set(data[t]))
        if len(keys) < 0.9 * len(data[ref]):
            print(f"ALERT ga_paired: {t} shares {len(keys)} of {len(data[ref])} games with {ref}", file=sys.stderr)
            sys.exit(3)
        d = np.array([data[t][k] - data[ref][k] for k in keys], dtype=float)
        pairs = sorted({k[:2] for k in keys})
        idx = {p: i for i, p in enumerate(pairs)}
        cl = np.array([idx[k[:2]] for k in keys])
        sums = np.bincount(cl, weights=d, minlength=len(pairs))
        cnts = np.bincount(cl, minlength=len(pairs)).astype(float)
        bs = []
        for _ in range(args.boot):
            wts = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)))
            bs.append((wts * sums).sum() / (wts * cnts).sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out["vs_ref"][t] = {"n": len(keys), "diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                            "flips": [int((d > 0).sum()), int((d < 0).sum())]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
