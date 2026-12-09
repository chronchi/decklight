#!/usr/bin/env python3
"""Deal-bootstrap CIs of B2 v2's per-zone BCE ratios (prereg: the internal note).

    python scripts/eval/wsp/belief/b2z_ci.py runs/<name>/b2z/test_preds.npz

Exit 2: no scored entries in a zone.
"""

from __future__ import annotations

import sys

import numpy as np

EPS = 1e-4


def bce(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main() -> int:
    d = np.load(sys.argv[1])
    p, y, base, cand, deal = d["p"], d["y"].astype(np.float64), d["base"], d["cand"], d["deal"]
    uniq, inv = np.unique(deal, return_inverse=True)
    rng = np.random.default_rng(0)
    for z, name in enumerate(("hand", "face-down")):
        m = (cand > 0) & (base[..., z] > 0) & (base[..., z] < 1)
        if not m.any():
            print(f"ALERT b2z_ci: no scored entries for {name}", flush=True)
            return 2
        hb = np.where(m, bce(p[..., z], y[..., z]), 0).sum(1)  # per row
        bb = np.where(m, bce(base[..., z], y[..., z]), 0).sum(1)
        per_h = np.bincount(inv, hb, len(uniq))
        per_b = np.bincount(inv, bb, len(uniq))
        ratio = per_h.sum() / per_b.sum()
        bs = []
        for _ in range(1000):
            k = rng.integers(0, len(uniq), len(uniq))
            bs.append(per_h[k].sum() / per_b[k].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"{name}: ratio {ratio:.4f} [{lo:.4f}, {hi:.4f}] over {int(m.sum())} entries, {len(uniq)} deals",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
