#!/usr/bin/env python3
"""Paired comparison of world-rate screens (world_rate.py jsonl outputs over the same seeded decisions): per sampler
pair, the skip difference (no accepted world) with an exact sign test on the discordant decisions, and the mean fill.

    python scripts/eval/wsp/belief/world_rate_pairs.py runs/wsp-worldrate-laptop-*/world_rate.jsonl --vs either

Exit 2: a sampler compared on a different set of decisions than its reference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict


def sign_p(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--vs", required=True, help="reference sampler")
    a = ap.parse_args()
    rec = defaultdict(dict)
    for f in a.files:
        for line in open(f):
            r = json.loads(line)
            rec[r["sampler"]][(r["game"], r["k"])] = r
    if a.vs not in rec:
        print(f"no sampler {a.vs}; have {sorted(rec)}")
        return 2
    ref = rec[a.vs]
    print(f"reference {a.vs}: n {len(ref)}, skip {sum(r['worlds'] == 0 for r in ref.values()) / len(ref):.3f}")
    print("sampler | n | skip | skip - ref | ref-only skips / sampler-only skips | sign p | fill (accepted)")
    for name, rs in sorted(rec.items(), key=lambda kv: sum(r["worlds"] == 0 for r in kv[1].values()) / len(kv[1])):
        if set(rs) != set(ref):
            print(f"ALERT {name}: decisions differ from {a.vs}")
            return 2
        sk = {k: r["worlds"] == 0 for k, r in rs.items()}
        rk = {k: r["worlds"] == 0 for k, r in ref.items()}
        only_ref = sum(rk[k] and not sk[k] for k in rs)
        only_me = sum(sk[k] and not rk[k] for k in rs)
        fills = [r["fill"] for r in rs.values() if r["worlds"] > 0 and r.get("fill") is not None]
        s = sum(sk.values()) / len(rs)
        print(f"{name} | {len(rs)} | {s:.3f} | {s - sum(rk.values()) / len(rs):+.3f} | {only_ref} / {only_me} | "
              f"{sign_p(only_ref, only_me):.4f} | {sum(fills) / max(1, len(fills)):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
