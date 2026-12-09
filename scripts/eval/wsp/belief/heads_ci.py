#!/usr/bin/env python3
"""Deal-bootstrap CIs for the belief-heads gates from train_heads.py's test_preds.npz (prereg
the internal preregistration): B4 recall of decisive overrides at 60% of searches minus each
baseline's, and B3 AUC minus the count baseline's.

    python scripts/eval/wsp/belief/heads_ci.py runs/<job>/heads/test_preds.npz [--boot 2000]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("th", Path(__file__).parents[0] / "train_heads.py")
th = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(th)


def rec60(score: np.ndarray, dec: np.ndarray) -> float:
    return th.recall_at(score, dec)[0]["rec@0.6"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.preds, allow_pickle=False)
    deal = z["deal"]
    m4, m3 = z["y4"] >= 0, z["y3"] >= 0
    rng = np.random.default_rng(a.seed)
    uniq = np.unique(deal)
    by = {d: np.flatnonzero(deal == d) for d in uniq}

    def stats(idx: np.ndarray) -> dict:
        i4, i3 = idx[m4[idx]], idx[m3[idx]]
        dec = z["d4"][i4]
        b = rec60(z["b4"][i4], dec)
        out = {"b4-meta": b - rec60(z["meta"][i4], dec), "b4-conf": b - rec60(-z["conf_top1"][i4], dec)}
        y = z["y3"][i3]
        out["b3-count auc"] = th.auc(z["b3"][i3], y) - th.auc(z["count"][i3], y)
        return out

    point = stats(np.arange(len(deal)))
    boots = {k: [] for k in point}
    for _ in range(a.boot):
        idx = np.concatenate([by[d] for d in rng.choice(uniq, len(uniq))])
        for k, v in stats(idx).items():
            boots[k].append(v)
    print(f"test rows {len(deal)}, deals {len(uniq)}, decisive {int(z['d4'][m4].sum())}")
    for k, v in point.items():
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        print(f"{k}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
