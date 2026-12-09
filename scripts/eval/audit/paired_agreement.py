#!/usr/bin/env python3
"""Paired agreement of two BC checkpoints on the same held-out human picks (H22k++ plan 2026-12-04, review B blocker 1).

Inputs are `train_bc.py --epochs 0 --dump-preds` files of the same shard directory (one row per sample: idx, set hit,
exact hit, line, kind, turn). Prints, as JSON, each checkpoint's set and exact agreement and the difference B - A,
overall and by the pick's turn (1, 2-3, 4+) and kind (winner's / loser's picks), with a 95% interval from a bootstrap
over games (the line id is the cluster: picks of one game are not independent).

    python3 scripts/eval/audit/paired_agreement.py A.npz B.npz [--boot 2000] [--seed 0] [--only-games SEL.tsv [--skip N]]

--only-games restricts to the games of a selection TSV (first column = replay file), after skipping its first N rows:
the H22k++ promotion gate also reads the 3,500 held-out games never seen before (human_heldout5k.tsv --skip 1500).

Exit 3: the files do not hold the same samples, or the two hit vectors are identical (the same checkpoint twice).
"""
import argparse
import json
import sys

import numpy as np


def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    order = np.argsort(d["idx"], kind="stable")
    return {k: v[order] for k, v in d.items()}


def turn_bucket(t):
    return np.where(t <= 1, "t1", np.where(t <= 3, "t2-3", "t4+"))


def paired(a_hit, b_hit, game, rng, boot):
    """Agreement of A and B, B - A, and a game-clustered bootstrap 95% interval of B - A."""
    _, g = np.unique(game, return_inverse=True)
    n_g = np.bincount(g)
    d_g = np.bincount(g, weights=b_hit.astype(float) - a_hit.astype(float))
    w = rng.multinomial(len(n_g), np.full(len(n_g), 1 / len(n_g)), size=boot)
    diffs = (w @ d_g) / (w @ n_g)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"n": int(len(a_hit)), "games": int(len(n_g)), "a": round(float(a_hit.mean()), 5),
            "b": round(float(b_hit.mean()), 5), "diff": round(float(b_hit.mean() - a_hit.mean()), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)], "se": round(float(diffs.std()), 5)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-games", default=None)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    if not np.array_equal(A["idx"], B["idx"]) or not np.array_equal(A["line"], B["line"]):
        print("ALERT paired_agreement: the two dumps hold different samples", file=sys.stderr)
        return 3
    if np.array_equal(A["hit"], B["hit"]) and np.array_equal(A["exact"], B["exact"]):
        print("ALERT paired_agreement: identical hit vectors (same checkpoint?)", file=sys.stderr)
        return 3
    rng = np.random.default_rng(args.seed)
    out = {"a": args.a, "b": args.b}
    keep = np.ones(len(A["idx"]), bool)
    if args.only_games:
        rows = open(args.only_games).read().splitlines()[args.skip:]
        keep = np.isin(A["line"], [f"mycard/{r.split(chr(9))[0]}" for r in rows])
        out["only_games"] = {"file": args.only_games, "skip": args.skip, "listed": len(rows),
                             "games_found": int(len(np.unique(A["line"][keep])))}
        if not keep.any():
            print("ALERT paired_agreement: --only-games matched no sample", file=sys.stderr)
            return 3
    groups = {"all": keep}
    if "turn" in A:
        tb = turn_bucket(A["turn"])
        groups |= {f"turn {k}": keep & (tb == k) for k in ("t1", "t2-3", "t4+")}
    if "kind" in A:
        groups |= {f"kind {k}": keep & (A["kind"] == k) for k in sorted(set(A["kind"].tolist()))}
    for name, m in groups.items():
        if m.any():
            out[name] = {metric: paired(A[metric][m], B[metric][m], A["line"][m], rng, args.boot)
                         for metric in ("hit", "exact")}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
