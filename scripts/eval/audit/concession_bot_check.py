#!/usr/bin/env python3
"""Concession bot-game check (docs/plans/2026-11-19-concession-v2.md, "before any reward use"; user 2026-11-20 "Yes").

Bots never concede, so the question is whether the positions the concession model (trained on human surrenders) calls
lost for the opponent are wins for real when the opponent plays on. Input: `bot_behaviour_log.py --conc` games (each
decision = [seat, turn, ..., v, [6 probabilities from the picker's view]]). Per decision, x = P(the opponent concedes
this turn) (other_turn), y = the picker wins the game. Game-level Poisson bootstrap (decisions within a game are not
independent), 1000 draws.

Pre-registered (NOTEBOOK 2026-11-20):
  G1 decisions with x >= 0.5: the picker's win rate, 95% lower bound >= 0.70 (a scared human is a beaten bot);
  G2 win rate by quintile of x: increasing, top - bottom >= 0.30;
  G3 beyond the human value: within deciles of v, decisions above the decile's median x win more than those below
     (n-weighted mean difference), 95% lower bound > 0.
  G1 + G2 = the signal is safe to use as a reward; G3 = it adds something over the human value already in the reward.
Reported: AUC of x and of v for winning, the same on turns 1-2, by pilot, and self_turn >= 0.5 -> the picker's loss rate.

    uv run python scripts/eval/audit/concession_bot_check.py runs/<name>/behaviour/s*/*.jsonl.gz
Exit 3: no decision with concession probabilities.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np

SELF_TURN, OTHER_TURN = 1, 4  # HEADS index (decklight.model.concession)


def load(paths: list[Path]) -> dict[str, np.ndarray]:
    """One row per decision: game id, turn, v, x (other_turn), s (self_turn), win, pilot label."""
    cols: dict[str, list] = {k: [] for k in ("game", "turn", "v", "x", "s", "win", "pilot")}
    g = 0
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                pil = r.get("pilots", [r["arm"], r["arm"]])
                for d in r["decisions"]:
                    if len(d) < 11:
                        continue
                    cols["game"].append(g)
                    cols["turn"].append(d[1])
                    cols["v"].append(d[9])
                    cols["x"].append(d[10][OTHER_TURN])
                    cols["s"].append(d[10][SELF_TURN])
                    cols["win"].append(float(r["winner"] == d[0]))
                    cols["pilot"].append(pil[d[0]])
                g += 1
    return {k: np.asarray(v) for k, v in cols.items()}


def auc(score: np.ndarray, y: np.ndarray) -> float:
    pos, neg = y > 0.5, y <= 0.5
    if not pos.any() or not neg.any():
        return float("nan")
    r = np.argsort(np.argsort(score, kind="mergesort"), kind="mergesort") + 1.0
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def per_game(game: np.ndarray, mask: np.ndarray, val: np.ndarray, n_games: int) -> np.ndarray:
    return np.bincount(game[mask], weights=val[mask], minlength=n_games)


def boot(stat, n_games: int, reps: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """stat(w) with game weights w; point estimate at w = 1 and the 2.5/97.5 percentiles over Poisson(1) weights."""
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.poisson(1.0, n_games).astype(float)) for _ in range(reps)])
    draws = draws[np.isfinite(draws)]
    return stat(np.ones(n_games)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def check(d: dict[str, np.ndarray]) -> tuple[dict, bool]:
    G = int(d["game"].max()) + 1
    one = np.ones(len(d["win"]))
    out: dict = {"games": G, "decisions": len(one)}
    # G1
    hi = d["x"] >= 0.5
    n1, w1 = per_game(d["game"], hi, one, G), per_game(d["game"], hi, d["win"], G)
    out["g1"] = {"n": int(hi.sum()), "games": int((n1 > 0).sum()), "win": boot(lambda w: (w @ w1) / (w @ n1), G)}
    # G2
    edges = np.quantile(d["x"], [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(edges, d["x"], side="right")
    qs = [(per_game(d["game"], q == i, one, G), per_game(d["game"], q == i, d["win"], G)) for i in range(5)]
    rates = [float(w.sum() / n.sum()) for n, w in qs]
    out["g2"] = {"edges": [round(float(e), 3) for e in edges], "win_by_quintile": [round(r, 3) for r in rates],
                 "top_minus_bottom": boot(lambda w: (w @ qs[4][1]) / (w @ qs[4][0]) - (w @ qs[0][1]) / (w @ qs[0][0]), G)}  # fmt: skip
    # G3
    vq = np.searchsorted(np.quantile(d["v"], np.linspace(0.1, 0.9, 9)), d["v"], side="right")
    parts = []
    for b in range(10):
        m = vq == b
        if m.sum() < 2:
            continue
        above = m & (d["x"] > np.median(d["x"][m]))
        below = m & ~above
        if not above.any() or not below.any():
            continue
        parts.append((m.sum(), *(per_game(d["game"], k, val, G) for k in (above, below) for val in (one, d["win"]))))

    def g3(w):
        tot = sum(n for n, *_ in parts)
        return sum(n * ((w @ wa) / (w @ na) - (w @ wb) / (w @ nb)) for n, na, wa, nb, wb in parts) / tot

    out["g3"] = {"strata": len(parts), "diff": boot(g3, G)}
    # reported
    early = d["turn"] <= 2
    out["auc"] = {"x": auc(d["x"], d["win"]), "v": auc(d["v"], d["win"]),
                  "x_t12": auc(d["x"][early], d["win"][early]), "v_t12": auc(d["v"][early], d["win"][early])}  # fmt: skip
    out["by_pilot"] = {}
    for pl in sorted(set(d["pilot"].tolist())):
        m = d["pilot"] == pl
        h = m & hi
        out["by_pilot"][pl] = {"n": int(m.sum()), "x>=0.5": int(h.sum()),
                               "win_x>=0.5": float(d["win"][h].mean()) if h.any() else None,
                               "auc_x": auc(d["x"][m], d["win"][m]), "auc_v": auc(d["v"][m], d["win"][m])}  # fmt: skip
    ls = d["s"] >= 0.5
    out["self_turn>=0.5"] = {"n": int(ls.sum()), "loss": float(1 - d["win"][ls].mean()) if ls.any() else None}
    t2 = early & hi
    out["g1_turn12"] = {"n": int(t2.sum()), "win": float(d["win"][t2].mean()) if t2.any() else None}
    ok = {
        "G1": out["g1"]["n"] > 0 and out["g1"]["win"][1] >= 0.70,
        "G2": all(b > a for a, b in pairwise(rates)) and out["g2"]["top_minus_bottom"][0] >= 0.30,
        "G3": out["g3"]["diff"][1] > 0,
    }
    ok = {k: bool(v) for k, v in ok.items()}
    out["pass"] = ok
    return out, ok["G1"] and ok["G2"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", type=Path)
    a = ap.parse_args()
    d = load(a.logs)
    if not len(d["win"]):
        print("ALERT concession_bot_check: no decision with concession probabilities (run bot_behaviour_log.py --conc)")
        return 3
    out, safe = check(d)
    print(json.dumps(out, indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))
    p = out["pass"]
    print(f"G1 win at P(opp concedes this turn) >= 0.5: {out['g1']['win'][0]:.3f} [{out['g1']['win'][1]:.3f}, "
          f"{out['g1']['win'][2]:.3f}] n {out['g1']['n']} -> {'PASS' if p['G1'] else 'FAIL'}")  # fmt: skip
    print(f"G2 win by quintile {out['g2']['win_by_quintile']}, top - bottom {out['g2']['top_minus_bottom'][0]:+.3f} "
          f"-> {'PASS' if p['G2'] else 'FAIL'}")  # fmt: skip
    print(f"G3 within-v-decile diff {out['g3']['diff'][0]:+.4f} [{out['g3']['diff'][1]:+.4f}, {out['g3']['diff'][2]:+.4f}] "
          f"-> {'PASS' if p['G3'] else 'FAIL'}; reward use: {'safe' if safe else 'NOT safe'}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
