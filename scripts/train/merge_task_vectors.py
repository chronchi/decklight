"""Merge fine-tunes of one base checkpoint by adding their weight deltas (task arithmetic).

    merged = base + sum_i c_i * (model_i - base)

All models must be plain state dicts with the same keys and shapes (e.g. PPO iter-*.pt, fp16). Floating tensors are merged
in fp32 and saved in the base's dtype; non-floating tensors must be identical in every model.

Usage:
    python scripts/train/merge_task_vectors.py --base BASE.pt --model A.pt [--model B.pt ...] [--coef 1 1] --out MERGED.pt

Exit codes: 0 ok; 2 key/shape/dtype mismatch, a non-float tensor differs, a model equals the base, or the merge is
non-finite or equals an input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


def die(msg: str) -> None:
    print(f"ALERT merge_task_vectors: {msg}", flush=True)
    sys.exit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--model", type=Path, action="append", required=True)
    ap.add_argument("--coef", type=float, nargs="+", default=None, help="one per --model (default 1 each)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    coef = a.coef or [1.0] * len(a.model)
    if len(coef) != len(a.model):
        die(f"{len(coef)} coefficients for {len(a.model)} models")
    base = torch.load(a.base, map_location="cpu")
    models = [torch.load(p, map_location="cpu") for p in a.model]
    out = {}
    norms = [0.0] * len(models)
    for k, b in base.items():
        for p, m in zip(a.model, models):
            if k not in m or m[k].shape != b.shape or m[k].dtype != b.dtype:
                die(f"{p}: key {k} missing or shape/dtype differs from the base")
        if not b.is_floating_point():
            for p, m in zip(a.model, models):
                if not torch.equal(m[k], b):
                    die(f"{p}: non-float tensor {k} differs from the base")
            out[k] = b.clone()
            continue
        acc = b.float().clone()
        for i, (c, m) in enumerate(zip(coef, models)):
            d = m[k].float() - b.float()
            norms[i] += float(d.pow(2).sum())
            acc += c * d
        if not torch.isfinite(acc).all():
            die(f"non-finite merged tensor {k}")
        out[k] = acc.to(b.dtype)
    for p, m in zip(a.model, models):
        if set(m) != set(base):
            die(f"{p}: key set differs from the base")
    for p, n in zip(a.model, norms):
        print(f"delta |{p} - base| = {n ** 0.5:.4f}", flush=True)
        if n == 0.0:
            die(f"{p} equals the base")
    for p, m in [(a.base, base), *zip(a.model, models)]:
        if all(torch.equal(out[k], m[k]) for k in out):
            die(f"merge equals {p}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out)
    print(f"wrote {a.out} ({len(out)} tensors, coef {coef})", flush=True)


if __name__ == "__main__":
    main()
