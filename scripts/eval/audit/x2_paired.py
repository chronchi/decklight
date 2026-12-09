"""X2: paired V (fresh list) minus T (training list) for P raw, from an internal launcher's two arms.

The arms play different S decks, so paired_sm's (decks, seed, s_seat) key never matches; with --seed-per-pair each
(seed, s_seat) is one pair index of both pair files (same opponent, same seed), so that is the key here. Prints the
overall and per-seat difference (paired_sm.report), then per archetype (V's -vN suffix dropped): n, T and V win rates,
V - T. Exit 2 when fewer than 90% of T's games pair up, a pair's opponent differs between arms, or most
seat twins replay one game. Engine-free.

    python scripts/eval/audit/x2_paired.py runs/x2-<stamp>/t runs/x2-<stamp>/v [--s-first]

--s-first reads records written before search_match's 2026-10-27 record fix (S's deck first, not seat order).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.eval.audit.paired_sm import report
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def games(d: Path, s_first: bool) -> dict:
    out = {}
    for f in sorted(d.glob("games-*.jsonl")):
        for raw in f.read_text().splitlines():
            if raw.strip():
                g = json.loads(raw)
                s = g["s_seat"]
                si = 0 if s_first else s  # --s-first: records of runs before 2026-10-27 (S's deck listed first)
                score = 0.5 if g.get("truncated") else float(g["winner"] == s)
                out[(g["seed"], s)] = (g["decks"][si], g["decks"][1 - si], score, g.get("choices"))
    return out


def main() -> int:
    s_first = "--s-first" in sys.argv
    a = [x for x in sys.argv[1:] if x != "--s-first"]
    t, v = games(Path(a[0]), s_first), games(Path(a[1]), s_first)
    keys = sorted(set(t) & set(v))
    if len(keys) < 0.9 * len(t):
        print(f"ALERT x2_paired: only {len(keys)} of {len(t)} games pair up")
        return 2
    twins = sum(1 for (sd, st), x in t.items() if st == 0 and (sd, 1) in t and x[3] == t[(sd, 1)][3])
    if twins > 0.5 * len(t) / 2:  # the pre-2026-10-27 seat bug: both seats replay one game when S and O are one net
        print(f"ALERT x2_paired: {twins} seat-0/seat-1 games of T are move-identical (S did not change deck with seat)")
        return 2
    bad = [k for k in keys if t[k][1] != v[k][1]]
    if bad:
        print(f"ALERT x2_paired: {len(bad)} pairs have different opponents, e.g. {bad[0]}: {t[bad[0]][:2]} vs {v[bad[0]][:2]}")
        return 2
    print(f"A=T {a[0]} ({sum(x[2] for x in t.values()) / len(t):.3f}, n={len(t)})  "
          f"B=V {a[1]} ({sum(x[2] for x in v.values()) / len(v):.3f}, n={len(v)})")
    print(report("all", [v[k][2] - t[k][2] for k in keys]))
    for seat, label in ((0, "first"), (1, "second")):
        print(report(label, [v[k][2] - t[k][2] for k in keys if k[1] == seat]))
    by: dict[str, list] = {}
    for k in keys:
        by.setdefault(re.sub(r"-v\d+$", "", v[k][0]), []).append(k)
    print("archetype | n | T | V | V-T pp")
    for arch, ks in sorted(by.items()):
        tw, vw = (sum(x[k][2] for k in ks) / len(ks) for x in (t, v))
        print(f"{arch} | {len(ks)} | {tw:.3f} | {vw:.3f} | {(vw - tw) * 100:+.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
