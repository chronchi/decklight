#!/usr/bin/env python3
"""Compare two `search_match` game dirs on the same deals: full budget vs a cheaper `--samples` arm.

Pairs games by `(decks, seed, s_seat)` and searched decisions by `(game, k)`. Reports the win-rate
difference with a McNemar-style paired CI, the search latency (`search_s` per game and per searched
decision), searches/game, override rates, and the decision agreement / decisive-override recall of the
cheap arm against the full arm. Read-only; no games are played.

    PYTHONPATH=src .venv/bin/python scripts/eval/audit/search_speed_compare.py \
        --full runs/wsp-g3-20261122-1255/wsp/ga-belief-mycard-s1 \
        --fast runs/wsp-g3-<name>/wsp/ga-belief-s02 --out runs/model-card-20261129/speed-compare.md

Exit 3: no matched deal, or a dir without `games-*.jsonl`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

Z_DECISIVE = 3.0
MIN_GAP = 0.05


def load(d: Path) -> dict[tuple, dict]:
    out = {}
    files = sorted(glob.glob(str(d / "games-*.jsonl")))
    if not files:
        raise SystemExit(f"ALERT search_speed_compare: no games-*.jsonl in {d}")
    for f in files:
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                key = (tuple(r["decks"]), int(r["seed"]), int(r["s_seat"]))
                if key in out:
                    raise SystemExit(f"ALERT search_speed_compare: duplicate deal {key}")
                out[key] = r
    return out


def winner(r: dict) -> int:
    return int(r["winner"] == r["s_seat"])


def decisive(ho: dict | None) -> bool:
    if not ho or ho.get("status") != "override":
        return False
    gap, se = float(ho.get("gap", 0.0)), float(ho.get("se", math.inf))
    return gap >= max(Z_DECISIVE * se, MIN_GAP)


def ci95(p: float, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    se = math.sqrt(max(p * (1 - p), 0.0) / n)
    return p - 1.96 * se, p + 1.96 * se


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--fast", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    full, fast = load(a.full), load(a.fast)
    keys = sorted(set(full) & set(fast))
    if not keys:
        raise SystemExit("ALERT search_speed_compare: no matched deal")
    print(f"full {len(full)} games, fast {len(fast)} games, matched {len(keys)}", flush=True)

    wf = [winner(full[k]) for k in keys]
    wg = [winner(fast[k]) for k in keys]
    n = len(keys)
    pf, pg = sum(wf) / n, sum(wg) / n
    b = sum(1 for x, y in zip(wf, wg, strict=True) if x and not y)
    c = sum(1 for x, y in zip(wf, wg, strict=True) if not x and y)
    diff = (c - b) / n  # fast - full
    lo, hi = ci95(pg, n)

    def lat(games: dict) -> dict:
        ss = [float(g.get("search_s", 0.0)) for g in games.values()]
        ns = [int(g.get("n_searched", 0)) for g in games.values()]
        over = [int(g.get("n_override", 0)) for g in games.values()]
        return {
            "games": len(games),
            "search_s": sum(ss),
            "s_per_game": sum(ss) / len(ss) if ss else float("nan"),
            "s_per_search": sum(ss) / sum(ns) if sum(ns) else float("nan"),
            "searches_per_game": sum(ns) / len(ns) if ns else float("nan"),
            "override_rate": sum(over) / sum(ns) if sum(ns) else float("nan"),
            "searches": sum(ns),
        }

    lf, lg = lat(full), lat(fast)

    # decision agreement on the paired searched decisions
    pairs = 0
    same = 0
    rec_full = rec_hit = 0
    false_fast = 0
    cand_mismatch = 0
    for k in keys:
        sf = {int(e["k"]): e for e in full[k].get("search", [])}
        sg = {int(e["k"]): e for e in fast[k].get("search", [])}
        for i in sorted(set(sf) & set(sg)):
            ef, eg = sf[i], sg[i]
            pairs += 1
            same += int(ef.get("chosen") == eg.get("chosen"))
            cand_mismatch += int(list(ef.get("cands", [])) != list(eg.get("cands", [])))
            dec = decisive(ef.get("ho"))
            if dec:
                rec_full += 1
                rec_hit += int(eg.get("chosen") == ef.get("chosen"))
            if eg.get("ho", {}).get("status") == "override" and ef.get("ho", {}).get("status") != "override":
                false_fast += 1
    agree = same / pairs if pairs else float("nan")
    recall = rec_hit / rec_full if rec_full else float("nan")

    fmt = lambda x, nd=3: "-" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"
    md = [
        "# Search speed compare: full vs fast",
        "",
        f"- full: `{a.full}` ({lf['games']} games)",
        f"- fast: `{a.fast}` ({lg['games']} games)",
        f"- matched deals: {n}",
        "",
        "## Win rate (paired by deal)",
        "",
        "| arm | win rate | 95% CI |",
        "|---|---:|---:|",
        f"| full | {pf:.1%} | [{ci95(pf, n)[0]:.1%}, {ci95(pf, n)[1]:.1%}] |",
        f"| fast | {pg:.1%} | [{lo:.1%}, {hi:.1%}] |",
        "",
        (
            f"fast − full = **{diff:+.1%}** (discordant {b} full-only / {c} fast-only; "
            f"McNemar exact p = {mcnemar_p(b, c):.3f})"
        ),
        "",
        "## Latency",
        "",
        "| metric | full | fast | fast / full |",
        "|---|---:|---:|---:|",
        (
            f"| search_s / game | {fmt(lf['s_per_game'], 2)} | {fmt(lg['s_per_game'], 2)} | "
            f"{fmt(lg['s_per_game'] / lf['s_per_game'] if lf['s_per_game'] else float('nan'), 2)} |"
        ),
        (
            f"| search_s / searched decision | {fmt(lf['s_per_search'], 3)} | {fmt(lg['s_per_search'], 3)} | "
            f"{fmt(lg['s_per_search'] / lf['s_per_search'] if lf['s_per_search'] else float('nan'), 2)} |"
        ),
        (
            f"| searches / game | {fmt(lf['searches_per_game'], 2)} | {fmt(lg['searches_per_game'], 2)} | "
            f"{fmt(lg['searches_per_game'] / lf['searches_per_game'] if lf['searches_per_game'] else float('nan'), 2)} |"
        ),
        f"| override rate | {lf['override_rate']:.1%} | {lg['override_rate']:.1%} |",
        "",
        "## Decision agreement (paired searched decisions)",
        "",
        f"- paired decisions: **{pairs}**; same `chosen`: **{agree:.1%}**; candidate-list mismatches: {cand_mismatch}",
        f"- full decisive overrides: {rec_full}; recalled by fast: **{recall:.1%}**; "
        f"false fast overrides where full kept: {false_fast} ({false_fast / pairs:.2%} of paired decisions)"
        if pairs
        else "- no paired searched decision",
        "",
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(md))
    print("\n".join(md), flush=True)
    return 0


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b/c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


if __name__ == "__main__":
    sys.exit(main())
