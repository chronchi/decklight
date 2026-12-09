#!/usr/bin/env python3
"""Calibration of value checkpoints on human positions (user, 2026-11-17: "will the value head be accurate here?
Because it's been trained for bot games right?").

Scores each --ckpt on value shards (build_human_shards.py --value-stride; held-out games only for a fair test) with
train_value.py's `evaluate` (MSE, sign accuracy by turn, calibration bins + ECE), split by how the game ended
(src = lp0 / surrender) and in total, plus Brier of p = (v + 1) / 2 and of a constant predictor (the base rate),
which a useful value must beat.

    uv run python scripts/eval/audit/value_human_eval.py --shards runs/<name>/heldout --emb data/cards/emb/qwen3-0.6b-d512.npz \\
        --ckpt p2=data/cache/value_v2/value_p2/best.pt --ckpt human=runs/<name>/value/best.pt --out runs/<name>/value_eval.json
Exit 3: no states, or a checkpoint without a value head.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

_spec = importlib.util.spec_from_file_location("train_value", Path(__file__).parents[2] / "train/train_value.py")
tv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tv)


def load(ckpt: Path, emb: Path, device) -> torch.nn.Module:
    from decklight.model.policy_v3 import make_policy

    a = tv._run_args(ckpt)
    v3 = {k: a[k] for k in ("v3", "desc_strings", "desc_lua") if k in a}
    m = make_policy(emb, {"d": a.get("d", 256), "layers": a.get("layers", 4), "heads": a.get("heads", 4), **v3},
                    value=True).to(device)  # fmt: skip
    st = torch.load(ckpt, map_location="cpu")
    st = st.get("model", st)
    missing, unexpected = m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()},
                                            strict=False)  # fmt: skip
    if missing or unexpected:
        print(
            f"ALERT value_human_eval: {ckpt} does not load as a value net: {missing[:3]} {unexpected[:3]}",
            flush=True,
        )
        sys.exit(3)
    return m.eval()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", required=True, metavar="LABEL=PATH")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=1024)
    a = ap.parse_args()
    data = tv.load_value_shards(a.shards)
    n = len(data["z"])
    if not n:
        print("ALERT value_human_eval: no states", flush=True)
        return 3
    src = np.array([str(x) for x in data["src"]])
    sets = {"all": np.arange(n), **{s: np.flatnonzero(src == s) for s in sorted(set(src))}}
    print(f"{n} states, {len(np.unique(data['game']))} games: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()),
          flush=True)  # fmt: skip
    out = {"n": n}
    for spec in a.ckpt:
        label, _, path = spec.partition("=")
        model = load(Path(path), a.emb, torch.device(a.device))
        res = {}
        for k, idx in sets.items():
            if not len(idx):
                continue
            r = tv.evaluate(model, data, idx, a.batch, torch.device(a.device))
            y = (data["z"][idx] + 1) / 2
            r["base_rate"] = float(y.mean())
            r["brier_const"] = float(((y - y.mean()) ** 2).mean())
            r["brier"] = r["mse"] / 4  # p = (v + 1) / 2, y = (z + 1) / 2
            res[k] = r
            print(f"{label:8s} {k:9s} n={len(idx):7d} brier {r['brier']:.4f} (const {r['brier_const']:.4f}) acc {r.get('acc', float('nan')):.3f}"
                  f" ece {r['cal']['ece']:.3f} turn-acc {r.get('acc_turn', {})}",
                  flush=True)  # fmt: skip
        out[label] = {"ckpt": path, **res}
    a.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
