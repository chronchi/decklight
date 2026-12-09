#!/usr/bin/env python3
"""Cheaper search, offline (docs/plans/2026-11-21-belief-heads.md S1 + S2), from logged searched decisions.

`search_match.py` logs, per searched decision, every candidate's per-world rollout scores (`samples`; world i is the
same world for every candidate, the hold-out rounds add worlds for the pick and the challenger) and the product's
final choice. The product rule (search/honest.decide): override the policy's pick only when the best other candidate's
paired gap >= max(z * se, min_gap), starting from `s0` worlds and adding `step` worlds for the pick and the challenger
while undecided, up to `s_max`.

S2 (fewer rollouts): re-run that rule on a prefix of the logged samples with cheaper settings and count the rollouts
it consumes. Reference = the same rule on all logged samples (must reproduce the logged choice: checked, exit 2 if
< 99%). Per variant: rollouts per decision, agreement with the reference, recall of the reference's overrides (all,
and decisive ones: z >= 3 on the reference's gap), false overrides (variant overrides where the reference keeps).

S1 (fewer searched decisions, a B4 baseline from logged metadata only): cells = (kind, turn bucket, number of
candidates); cell override rates are estimated on half of the games and used to rank the other half's decisions (and
vice versa, cross-fitted by game). Recall of the reference's overrides when only the top x% of decisions are searched.
The policy's confidence is not logged, so this is a floor on what a learned B4 (policy features, B3) can do.

    python -u scripts/eval/wsp/search_budget.py --games data/cache/wsp_qdata/pub data/cache/wsp_qdata/pubv \\
        data/cache/wsp_qdata/guessv --out runs/wsp-budget/budget.json

Exit 2: no searched decisions, or the reference does not reproduce the logged choices.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.search.budget import run_rule


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for d in a.games:
        for f in sorted(glob.glob(str(d / "games-*.jsonl"))):
            with open(f) as fh:
                lines = fh.readlines()
            for line in lines:
                g = json.loads(line)
                gid = f"{d.name}:{g['seed']}:{'|'.join(g['decks'])}:{g['s_seat']}"
                for s in g.get("search", []):
                    if "samples" not in s or len(s["cands"]) < 2:
                        continue
                    rows.append((gid, s))
    print(f"search_budget: {len(rows)} searched decisions from {len(a.games)} arms", flush=True)
    if not rows:
        print("ALERT search_budget: no searched decisions with samples", flush=True)
        return 2
    variants = {
        "ref (s0 4, up to 8)": {"s0": 4, "step": 4, "s_max": 8},
        "s0 2, up to 8": {"s0": 2, "step": 2, "s_max": 8},
        "s0 2, up to 4": {"s0": 2, "step": 2, "s_max": 4},
        "s0 4, no escalation": {"s0": 4, "step": 4, "s_max": 4},
        "s0 2, keep early, override needs >= 4": {"s0": 2, "step": 2, "s_max": 8, "min_n_override": 4},
        "s0 1, keep early, override needs >= 4": {"s0": 1, "step": 1, "s_max": 8, "min_n_override": 4},
        "k2 (top-2 cands), s0 4 up to 8": {"s0": 4, "step": 4, "s_max": 8, "k": 2},
        "k3, s0 2 up to 8": {"s0": 2, "step": 2, "s_max": 8, "k": 3},
    }
    res, ref = {}, []
    mismatch = 0
    for gid, s in rows:
        pick = s["cands"].index(s["played"]) if s["played"] in s["cands"] else 0
        ch, used, st, zz = run_rule(s["samples"], pick, 4, 4, 8)
        ref.append((gid, s, pick, ch, st, zz))
        mismatch += s["cands"][ch] != s["chosen"]
    agree_log = 1 - mismatch / len(rows)
    print(f"reference reproduces the logged choice on {agree_log:.4f} of decisions", flush=True)
    if agree_log < 0.99:
        print("ALERT search_budget: the reference rule does not reproduce the logged choices (< 99%)", flush=True)
        return 2
    n_ov = sum(r[4] == "override" for r in ref)
    n_dec = sum(r[4] == "override" and r[5] >= 3 for r in ref)
    full_used = sum(sum(len(x) for x in s["samples"]) for _, s in rows) / len(rows)
    print(f"reference: override {n_ov / len(rows):.3f} ({n_ov}), decisive z>=3 {n_dec}; logged rollouts/decision "
          f"{full_used:.1f}", flush=True)
    print("variant | rollouts/dec | agree | recall ov | recall decisive | false ov", flush=True)
    for name, v in variants.items():
        k = v.pop("k", None)
        tot = agree = rec = recd = fo = 0
        for gid, s, pick, rch, rst, rz in ref:
            cands = None
            if k is not None:
                cands = list(range(min(k, len(s["cands"]))))
            ch, used, st, _ = run_rule(s["samples"], pick, cands=cands, **v)
            tot += used
            agree += ch == rch
            if rst == "override":
                rec += ch == rch
                recd += ch == rch and rz >= 3
            elif st == "override":
                fo += 1
        res[name] = {"rollouts": tot / len(ref), "agree": agree / len(ref), "recall_ov": rec / max(1, n_ov),
                         "recall_decisive": recd / max(1, n_dec), "false_ov": fo / len(ref)}
        r = res[name]
        print(f"{name} | {r['rollouts']:.1f} | {r['agree']:.3f} | {r['recall_ov']:.3f} | {r['recall_decisive']:.3f} | "
              f"{r['false_ov']:.4f}", flush=True)
    # S1: metadata cells, cross-fitted by game halves
    def cell(s):
        t = int(s.get("turn", 0))
        return (s.get("kind", "?"), "t1-2" if t <= 2 else "t3-4" if t <= 4 else "t5+", min(len(s["cands"]), 4))

    half = {gid: zlib.crc32(gid.encode()) % 2 for gid, *_ in ref}
    stats = [defaultdict(lambda: [0, 0]) for _ in range(2)]
    for gid, s, _, _, st, _ in ref:
        c = stats[half[gid]][cell(s)]
        c[0] += 1
        c[1] += st == "override"
    scored = []
    base = n_ov / len(ref)
    for gid, s, _, _, st, rz in ref:
        other = stats[1 - half[gid]].get(cell(s), [0, 0])
        rate = (other[1] + base * 5) / (other[0] + 5)  # shrunk toward the base rate
        scored.append((rate, st == "override", st == "override" and rz >= 3))
    scored.sort(key=lambda x: -x[0])
    s1 = {}
    for frac in (0.3, 0.5, 0.6, 0.8):
        top = scored[: int(frac * len(scored))]
        s1[frac] = {"recall_ov": sum(x[1] for x in top) / max(1, n_ov),
                        "recall_decisive": sum(x[2] for x in top) / max(1, n_dec)}
        print(f"S1 metadata cells: search top {frac:.0%} -> recall ov {s1[frac]['recall_ov']:.3f}, decisive "
              f"{s1[frac]['recall_decisive']:.3f} (random: {frac:.3f})", flush=True)
    cells = defaultdict(lambda: [0, 0])
    for _, s, _, _, st, _ in ref:
        cells[cell(s)][0] += 1
        cells[cell(s)][1] += st == "override"
    print("cells (kind, turn, cands): n, override rate", flush=True)
    for c, (n, o) in sorted(cells.items(), key=lambda kv: -kv[1][0])[:12]:
        print(f"  {c}: {n}, {o / n:.3f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"n": len(rows), "agree_log": agree_log, "override": n_ov, "decisive": n_dec,
                                 "logged_rollouts": full_used, "variants": res,
                                 "s1": {str(k): v for k, v in s1.items()},
                                 "cells": {str(k): v for k, v in cells.items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
