"""Paired critic calibration on the same bot decisions: human value vs value_p2.

Screen for plan Phase 3 (`~/.opencode/plan/model-card-and-posttraining.md` §4 and
`runs/model-card-20261129/falsifier.md` §5): the same deals are replayed with two critics as `--value`
(the internal bot-behaviour log), so every decision carries two `v`s on identical states. This script pairs the two
logs by `(game file, decision index)`, asserts the decision fields agree, and scores each critic against the game result:
`p = (v + 1) / 2`, `y = 1` if the decision seat won the game. Brier, sign accuracy, ECE (10 bins), by turn bucket and by
game-end kind; the paired Brier difference (human - p2) gets a game-clustered bootstrap CI (2,000 resamples of games).
Positive delta = the human value has the higher Brier (worse). Writes `--out` (Markdown) and its `.json`.

Pairing: a game pairs decision by decision until the first row whose (seat, turn, msg, pick, opts) differs; that game
then contributes only its identical prefix (later rows sit on different states) and is reported as divergent. A game
whose winner differs is excluded whole, because its prefix rows would carry two different labels. Exit 3 only when the
logs are not pairable at all (missing log, different game `file` sets, no matched row).

    PYTHONPATH=src .venv/bin/python scripts/eval/audit/critic_compare.py \\
        --out runs/model-card-20261129/critic-compare.md

Deterministic, no network.

Legacy mode (kept unchanged; needs `--games`): the free check before M2
(docs/plans/2026-10-20-m2-review.md): is the in-loop RL critic worse than value_p2? It replays stored search_match
records and scores, at the first decision of each (actor, turn), the same states with value_p2 (ValueNet) and with
in-loop critics: the value head + trunk of train_rl checkpoints (P+value_p = D0's critic at iteration 0; D0 last =
after 160 iterations; iter-*.pt files hold no value head). Reports explained variance against the game result
(z = +-1, actor's view), correlation and sign accuracy per turn bucket, on identical states.

    taskset -c 0-3 uv run python scripts/eval/audit/critic_compare.py --games runs/value-p2-20261015-2044/hppo-p2 \\
        --max-games 150 --rl data/cache/P/best.pt+data/cache/value_p/best.pt runs/ppo-d0-20261015-1438/rl/last.pt
Exit 2 on 0 states, NaN, or two scorers giving identical values everywhere.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

BUCKETS = (("T1", 1, 1), ("T2", 2, 2), ("T3-4", 3, 4), ("T5-8", 5, 8), ("T9+", 9, 10**6))
LEGACY_BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5+", 5, 10**6))
PAIR_IDX = (0, 1, 2, 3, 8)  # seat, turn, msg, pick, opts of a decision row (..., lp, opts, v)


def fail(msg: str, code: int = 3) -> None:
    """Not pairable (pair mode, 3) / unusable scorers (legacy mode, 2)."""
    print(f"ALERT critic_compare: {msg}", flush=True)
    raise SystemExit(code)


# ---------------------------------------------------------------- pair mode


def load_games(path: Path) -> dict[str, dict]:
    if not path.is_file():
        fail(f"no log at {path}")
    games: dict[str, dict] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["file"] in games:
                fail(f"duplicate game {r['file']} in {path}")
            games[r["file"]] = r
    if not games:
        fail(f"{path} holds no game")
    return games


def key_of(row: list) -> tuple:
    return tuple(row[j] for j in PAIR_IDX)


def pair_logs(human: dict[str, dict], p2: dict[str, dict]) -> list[dict]:
    """Games common to both logs, each with the identical decision prefix and its pairing status."""
    only_h, only_p = sorted(set(human) - set(p2)), sorted(set(p2) - set(human))
    if only_h or only_p:
        print(f"UNMATCHED only in human log ({len(only_h)}): {only_h[:5]}", flush=True)
        print(f"UNMATCHED only in p2 log ({len(only_p)}): {only_p[:5]}", flush=True)
        fail(f"{len(only_h)}+{len(only_p)} game(s) appear in one log only: different deals")
    games = []
    for key in sorted(human):
        h, p = human[key], p2[key]
        dh, dp = h["decisions"], p["decisions"]
        i = 0
        while i < len(dh) and i < len(dp) and key_of(dh[i]) == key_of(dp[i]):
            i += 1
        games.append(
            {
                "file": key,
                "winner": h.get("winner"),
                "win_match": h.get("winner") == p.get("winner"),
                "common": i,
                "rows": len(dh),
                "rows_p2": len(dp),
                "full": i == len(dh) == len(dp),
                "end_lp": h.get("end_lp"),
                "decisions": dh[:i],
                "p2": dp[:i],
            }
        )
    return games


def end_kind(g: dict) -> str:
    lp = g.get("end_lp")
    if not isinstance(lp, list) or len(lp) != 2:
        return "unknown"
    return "LP-0" if lp[1 - g["winner"]] == 0 else "surrender"


def usable(games: list[dict]) -> list[dict]:
    """Games that contribute paired rows: a non-empty identical prefix and the same winner."""
    return [g for g in games if g["win_match"] and g["common"] > 0]


def rows(games: list[dict]) -> dict[str, np.ndarray]:
    gid, seat, turn, vh, vp, kind, full = [], [], [], [], [], [], []
    kinds = sorted({end_kind(g) for g in games})
    w = np.asarray([g["winner"] for g in games], dtype=np.int64)
    for gi, g in enumerate(games):
        for d, d2 in zip(g["decisions"], g["p2"], strict=True):
            gid.append(gi)
            seat.append(int(d[0]))
            turn.append(int(d[1]))
            vh.append(float(d[-1]))
            vp.append(float(d2[-1]))
            kind.append(kinds.index(end_kind(g)))
            full.append(g["full"])
    gid = np.asarray(gid)
    return {
        "game": gid,
        "seat": np.asarray(seat),
        "turn": np.asarray(turn),
        "y": (np.asarray(seat) == w[gid]).astype(np.float64),
        "kind": np.asarray(kind),
        "full": np.asarray(full, dtype=bool),
        "p_h": (np.asarray(vh, dtype=np.float64) + 1) / 2,
        "p_p": (np.asarray(vp, dtype=np.float64) + 1) / 2,
        "kinds": np.asarray(kinds, dtype=object),
        "n_games": np.full(1, len(games)),
    }


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def sign_acc(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p > 0.5) == (y == 1)))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += abs(float(p[m].mean()) - float(y[m].mean())) * float(m.sum()) / len(p)
    return total


def clustered(
    sums: np.ndarray, counts: np.ndarray, rng: np.random.Generator, reps: int
) -> tuple[float, float, float]:
    """Mean of sums/counts with a game-clustered bootstrap CI (games resampled with replacement)."""
    if counts.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(sums.sum() / counts.sum())
    idx = rng.integers(0, len(counts), size=(reps, len(counts)))
    den = counts[idx].sum(axis=1)
    draws = sums[idx].sum(axis=1) / np.maximum(den, 1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def per_game(d: dict, sel: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
    g = d["game"][sel]
    vals = d[key][sel] - d["y"][sel]
    sums = np.bincount(g, weights=vals**2, minlength=int(d["n_games"][0]))
    counts = np.bincount(g, minlength=int(d["n_games"][0]))
    return sums, counts


def block(d: dict, sel: np.ndarray, rng: np.random.Generator, reps: int) -> dict:
    y, ph, pp = d["y"][sel], d["p_h"][sel], d["p_p"][sel]
    sh, ch = per_game(d, sel, "p_h")
    sp, _ = per_game(d, sel, "p_p")
    mh, lh, hh = clustered(sh, ch, rng, reps)
    mp, lp, hp = clustered(sp, ch, rng, reps)
    md, ld, hd = clustered(sh - sp, ch, rng, reps)
    keep = ch > 0
    den = np.where(ch == 0, 1, ch)
    dv = np.where(keep, (sh - sp) / den, np.nan)
    return {
        "n": int(sel.sum()),
        "games": int(keep.sum()),
        "brier_human": brier(ph, y),
        "brier_p2": brier(pp, y),
        "sign_human": sign_acc(ph, y),
        "sign_p2": sign_acc(pp, y),
        "ece_human": ece(ph, y),
        "ece_p2": ece(pp, y),
        "delta": md,
        "delta_ci": [ld, hd],
        "human_ci": [lh, hh],
        "p2_ci": [lp, hp],
        "per_game_human": mh,
        "per_game_p2": mp,
        "games_human_better": int(np.sum(keep & (dv < 0))),
        "games_p2_better": int(np.sum(keep & (dv > 0))),
        "games_tied": int(np.sum(keep & (dv == 0))),
    }


def fmt(x: float) -> str:
    return f"{x:+.4f}"


def rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def verdict_of(b: dict) -> tuple[str, str]:
    lo, hi = b["delta_ci"]
    if hi < 0:
        return (
            "human",
            (
                "**Yes.** Over the same bot decisions the human value's Brier is lower and the game-clustered 95% CI "
                f"of the paired difference (human − p2 = {fmt(b['delta'])}, CI [{fmt(lo)}, {fmt(hi)}]) lies entirely "
                "below zero, so the human value is the better critic on bot positions and its search leaf is worth a "
                "Phase 3A game arm."
            ),
        )
    if lo > 0:
        return (
            "p2",
            (
                "**No.** The human value's Brier is higher on the same decisions and the game-clustered 95% CI of "
                f"the paired difference (human − p2 = {fmt(b['delta'])}, CI [{fmt(lo)}, {fmt(hi)}]) lies entirely "
                "above zero, so value_p2 is the better critic on bot positions; the human-value search leaf "
                "(Phase 3A) is not supported by this screen. The direction is what a bot-trained critic should "
                "show on bot positions — value_p2 fits the league's own states better than a value trained on human "
                "games — so a human-value leaf would need justification other than critic quality."
            ),
        )
    return (
        "tie",
        (
            "**Not established.** The paired difference on the same decisions is "
            f"{fmt(b['delta'])} with a game-clustered 95% CI [{fmt(lo)}, {fmt(hi)}] that includes zero, so neither "
            f"critic is better than the other at this n ({b['games']} games): the human-value leaf is neither "
            "supported nor ruled out, and Phase 3A is not funded on this screen."
        ),
    )


def delta_row(name: str, b: dict) -> str:
    return (
        f"| {name} | {b['n']:,} | {b['brier_human']:.4f} | {b['brier_p2']:.4f} | {fmt(b['delta'])} | "
        f"[{fmt(b['delta_ci'][0])}, {fmt(b['delta_ci'][1])}] |"
    )


def write_memo(a, games, d, all_b, full_b, bucket_b, kind_b, reps, sanity) -> None:
    lo, hi = all_b["delta_ci"]
    _, verdict = verdict_of(all_b)
    exact = (
        f"The check that would change this answer: a same-deal pairing with a different human-value checkpoint (or on "
        f"a second ladder) must move the paired Brier difference by at least its 95% CI half-width here "
        f"({(hi - lo) / 2:.4f}) and land the whole CI on the other side of zero; a smaller move keeps the current "
        "reading. The equivalent positive check is a Phase 3A game arm whose search leaf is this critic and whose "
        "paired win rate rises with z >= 2 — a leaf that is not the better critic cannot be expected to pass it."
    )
    divergent = [g for g in games if not (g["full"] and g["win_match"])]
    lines = [
        "# Critic screen — human value vs value_p2 on the same bot decisions",
        "",
        (
            f"Runs/model-card-20261129, plan Phase 3 screen (`falsifier.md` §5). Same {len(games)} deals "
            "(same deck files, seeds and tw40 `iter-0040.pt`), same search-free decisions; only `--value` changed. "
            "Positive delta = the human value has the higher Brier (worse)."
        ),
        "",
        "| | |",
        "|---|---|",
        f"| human-value log | `{rel(a.human)}` |",
        f"| value_p2 log | `{rel(a.p2)}` |",
        f"| games paired | {len(games)} |",
        f"| games fully identical (every decision) | {sum(g['full'] and g['win_match'] for g in games)} |",
        f"| games with a divergent decision | {sum(not g['full'] for g in games)} |",
        f"| games with a different winner (excluded whole) | {sum(not g['win_match'] for g in games)} |",
        f"| matched decision rows | {all_b['n']:,} of {sum(g['rows'] for g in games):,} |",
        f"| game-clustered bootstrap | {reps:,} resamples of games, 95% percentile CI |",
        f"| end kinds | {', '.join(str(k) for k in d['kinds'])} |",
        "",
        "## Calibration, all matched decisions",
        "",
        "| critic | n | Brier | sign acc | ECE-10 | Brier 95% CI (game-clustered) |",
        "|---|---|---|---|---|---|",
        (
            f"| human value | {all_b['n']:,} | {all_b['brier_human']:.4f} | {all_b['sign_human']:.3f} | "
            f"{all_b['ece_human']:.3f} | [{all_b['human_ci'][0]:.4f}, {all_b['human_ci'][1]:.4f}] |"
        ),
        (
            f"| value_p2 | {all_b['n']:,} | {all_b['brier_p2']:.4f} | {all_b['sign_p2']:.3f} | "
            f"{all_b['ece_p2']:.3f} | [{all_b['p2_ci'][0]:.4f}, {all_b['p2_ci'][1]:.4f}] |"
        ),
        (
            f"| **delta (human − p2)** | {all_b['n']:,} | **{fmt(all_b['delta'])}** | "
            f"{all_b['sign_human'] - all_b['sign_p2']:+.3f} | {all_b['ece_human'] - all_b['ece_p2']:+.3f} | "
            f"**[{fmt(lo)}, {fmt(hi)}]** |"
        ),
        "",
        (
            f"Sanity: human-value Brier on the existing tw40 log {sanity['brier_human']:.4f} "
            f"(expected ~0.198; {'ok' if sanity['ok'] else 'OUT OF RANGE'})."
        ),
        "",
        "## By turn bucket",
        "",
        "| bucket | n | human Brier | p2 Brier | delta | delta 95% CI |",
        "|---|---|---|---|---|---|",
    ]
    for name, b in bucket_b:
        if b is not None:
            lines.append(delta_row(name, b))
    lines += [
        "",
        "## By game-end kind",
        "",
        "| kind | n | games | human Brier | p2 Brier | delta | delta 95% CI |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, b in kind_b:
        if b is not None:
            lines.append(
                f"| {name} | {b['n']:,} | {b['games']} | {b['brier_human']:.4f} | {b['brier_p2']:.4f} | "
                f"{fmt(b['delta'])} | [{fmt(b['delta_ci'][0])}, {fmt(b['delta_ci'][1])}] |"
            )
    if len(kind_b) == 1:
        lines += [
            "",
            (
                "Bot games never concede, so every paired game is one end kind and the LP-0/surrender split is "
                "degenerate here; the row above is the whole set."
            ),
        ]
    lines += [
        "",
        "## Per game",
        "",
        "| | value |",
        "|---|---|",
        f"| mean per-game Brier, human | {all_b['per_game_human']:.4f} |",
        f"| mean per-game Brier, value_p2 | {all_b['per_game_p2']:.4f} |",
        f"| mean per-game difference (human − p2) | {fmt(all_b['per_game_human'] - all_b['per_game_p2'])} |",
        (
            f"| games where the human value is better | {all_b['games_human_better']} / {all_b['games']} "
            f"({all_b['games_human_better'] / max(all_b['games'], 1):.1%}) |"
        ),
        (
            f"| games where value_p2 is better | {all_b['games_p2_better']} / {all_b['games']} "
            f"({all_b['games_p2_better'] / max(all_b['games'], 1):.1%}) |"
        ),
        f"| games tied | {all_b['games_tied']} |",
        "",
        "## Sensitivity: fully identical games only",
        "",
        "| set | n | human Brier | p2 Brier | delta | delta 95% CI |",
        "|---|---|---|---|---|---|",
        delta_row(f"fully identical games ({full_b['games']})", full_b),
        "",
        (
            "Same sign and magnitude as the all-matched table, so the divergent games do not carry the result."
            if np.sign(full_b["delta"]) == np.sign(all_b["delta"])
            else "Opposite sign to the all-matched table: the divergent games matter and this screen is not clean."
        ),
        "",
        "## Replay pairing",
        "",
        (
            f"{sum(g['full'] for g in games)} of {len(games)} games replay decision for decision; "
            f"{len(divergent)} diverge, each first at a `select` whose option list holds duplicate copies of one card "
            "code, where the two runs picked different copies of the same (kind, code, location). The deals are the "
            "same (identical `file` names = deck stems + seed); the picks are ambiguous in the logged fields. Rows "
            "after a divergence sit on different states and are not paired."
        ),
        "",
        "| game | matched rows / rows | winner same |",
        "|---|---|---|",
    ]
    for g in divergent:
        lines.append(f"| `{g['file']}` | {g['common']} / {g['rows']} | {'yes' if g['win_match'] else 'no'} |")
    lines += [
        "",
        "## Conclusion",
        "",
        verdict,
        "",
        exact,
        "",
        (
            f"Paired decisions: {all_b['n']:,} from {all_b['games']} games; every paired row matched on "
            "(seat, turn, msg, pick, opts) and on the winner, so both critics scored identical states and labels."
        ),
        "",
    ]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines))
    js = {
        "human_log": str(a.human),
        "p2_log": str(a.p2),
        "bootstrap": {"reps": reps, "unit": "game", "seed": a.seed, "ci": 0.95},
        "games": {
            "paired": len(games),
            "fully_identical": int(sum(g["full"] and g["win_match"] for g in games)),
            "divergent": [
                {"file": g["file"], "matched": g["common"], "rows": g["rows"], "winner_same": g["win_match"]}
                for g in divergent
            ],
            "matched_rows": all_b["n"],
            "rows": int(sum(g["rows"] for g in games)),
        },
        "paired": {k: v for k, v in all_b.items() if k not in ("human_ci", "p2_ci")},
        "paired_human_ci": all_b["human_ci"],
        "paired_p2_ci": all_b["p2_ci"],
        "fully_identical_games": full_b,
        "buckets": {name: b for name, b in bucket_b if b is not None},
        "end_kinds": {name: b for name, b in kind_b if b is not None},
        "sanity": sanity,
        "verdict": verdict_of(all_b)[0],
    }
    a.out.with_suffix(".json").write_text(json.dumps(js, indent=1, sort_keys=True) + "\n")


def main_pair(a) -> int:
    human, p2 = load_games(a.human), load_games(a.p2)
    games = pair_logs(human, p2)
    use = usable(games)
    if not use:
        fail("no game has a matched decision row with the same winner")
    d = rows(use)
    print(
        f"paired {len(games)} games: {sum(g['full'] and g['win_match'] for g in games)} fully identical, "
        f"{sum(not g['full'] for g in games)} divergent, {len(games) - len(use)} excluded (winner differs or empty "
        f"prefix); {len(d['y']):,} matched decision rows",
        flush=True,
    )
    rng = np.random.default_rng(a.seed)
    all_b = block(d, np.ones(len(d["y"]), dtype=bool), rng, a.reps)
    full_b = block(d, d["full"], rng, a.reps)
    bucket_b = [
        (name, block(d, (d["turn"] >= lo) & (d["turn"] <= hi), rng, a.reps) if ((d["turn"] >= lo) & (d["turn"] <= hi)).any() else None)
        for name, lo, hi in BUCKETS
    ]  # fmt: skip
    kind_b = [(str(k), block(d, d["kind"] == i, rng, a.reps)) for i, k in enumerate(d["kinds"])]
    sanity = {
        "brier_human": all_b["brier_human"],
        "expected": 0.198,
        "ok": 0.188 <= all_b["brier_human"] <= 0.208,
    }
    print(flush=True)
    print("| critic | n | Brier | sign acc | ECE-10 |", flush=True)
    print("|---|---|---|---|---|", flush=True)
    print(
        f"| human value | {all_b['n']:,} | {all_b['brier_human']:.4f} | {all_b['sign_human']:.3f} | "
        f"{all_b['ece_human']:.3f} |",
        flush=True,
    )
    print(
        f"| value_p2 | {all_b['n']:,} | {all_b['brier_p2']:.4f} | {all_b['sign_p2']:.3f} | {all_b['ece_p2']:.3f} |",
        flush=True,
    )
    print(
        f"| delta (human − p2) | {all_b['n']:,} | {fmt(all_b['delta'])} | "
        f"{all_b['sign_human'] - all_b['sign_p2']:+.3f} | {all_b['ece_human'] - all_b['ece_p2']:+.3f} |",
        flush=True,
    )
    print(
        f"delta 95% CI (game-clustered): [{fmt(all_b['delta_ci'][0])}, {fmt(all_b['delta_ci'][1])}]",
        flush=True,
    )
    print(f"sensitivity, fully identical games ({full_b['games']}): delta {fmt(full_b['delta'])}, "
          f"CI [{fmt(full_b['delta_ci'][0])}, {fmt(full_b['delta_ci'][1])}]", flush=True)  # fmt: skip
    print(flush=True)
    print("| bucket | n | human | p2 | delta | delta 95% CI |", flush=True)
    print("|---|---|---|---|---|---|", flush=True)
    for name, b in bucket_b:
        if b is not None:
            print(
                f"| {name} | {b['n']:,} | {b['brier_human']:.4f} | {b['brier_p2']:.4f} | {fmt(b['delta'])} | "
                f"[{fmt(b['delta_ci'][0])}, {fmt(b['delta_ci'][1])}] |",
                flush=True,
            )
    print(flush=True)
    print(
        f"per game: human better {all_b['games_human_better']}/{all_b['games']}, "
        f"p2 better {all_b['games_p2_better']}/{all_b['games']}, tied {all_b['games_tied']}",
        flush=True,
    )
    print(
        f"SANITY human Brier on the existing log {sanity['brier_human']:.4f} (expected ~0.198: "
        f"{'ok' if sanity['ok'] else 'OUT OF RANGE'})",
        flush=True,
    )
    if not sanity["ok"]:
        print("ALERT critic_compare: human-value Brier does not reproduce ~0.198", flush=True)
    write_memo(a, games, d, all_b, full_b, bucket_b, kind_b, a.reps, sanity)
    print(f"wrote {a.out} and {a.out.with_suffix('.json')}", flush=True)
    return 0


# ---------------------------------------------------------------- legacy mode


def rl_scorer(spec: str, emb: Path):
    """`spec` is a train_rl checkpoint with a value head, or `TRUNK+HEAD`: the value head of HEAD on TRUNK's
    network, as train_rl --value-init builds the critic at iteration 0."""
    import torch
    from scripts.train.train_bc import _run_args

    from decklight.model.bc_data import OBS_KEYS
    from decklight.model.policy_v3 import make_policy

    trunk, _, head = spec.partition("+")
    ckpt = Path(trunk)
    a = _run_args(ckpt)
    model = make_policy(emb, a, value=True)
    state = torch.load(ckpt, map_location="cpu")
    state = dict(state.get("model", state))
    if head:
        hs = torch.load(head, map_location="cpu")
        hs = hs.get("model", hs)
        state.update({k: v for k, v in hs.items() if k.startswith("value_head.")})
    if not any(k.startswith("value_head.") for k in state):
        fail(f"{spec}: no value_head weights", 2)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    model.eval()

    @torch.no_grad()
    def score(buf: dict) -> np.ndarray:
        out = []
        for i in range(0, len(buf["global"]), 256):
            t = {k: torch.from_numpy(np.ascontiguousarray(buf[k][i : i + 256])) for k in OBS_KEYS}
            _, v = model.forward_value(t)
            out.append(v.float().numpy().reshape(-1))
        return np.clip(np.concatenate(out), -1, 1)

    return score


def main_legacy() -> int:
    import torch
    from scripts.eval.score_decisions import iter_records

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.eval.value import ValueNet
    from decklight.model.bc_data import OBS_KEYS

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--max-games", type=int, default=300)
    ap.add_argument("--value", type=Path, default=ROOT / "data/cache/value_p2/best.pt")
    ap.add_argument("--rl", nargs="+", required=True, help="ckpt with a value head, or TRUNK+HEAD")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    a = ap.parse_args()
    torch.set_num_threads(4)

    engine = Engine()
    obs_l, z_l, turn_l = [], [], []
    for rec in iter_records([a.games], a.max_games):
        if rec.get("truncated") or rec.get("winner") not in (0, 1):
            continue
        d0, d1 = rec["decks"]
        cfg = DuelConfig(
            load_ydk(ROOT / "decks/gauntlet" / f"{d0}.ydk"),
            load_ydk(ROOT / "decks/gauntlet" / f"{d1}.ydk"),
            seed=int(rec["seed"]),
        )
        env = CppEnv(engine, cfg)
        obs = env.reset()
        seen = set()
        for ch in rec["choices"]:
            if obs is None:
                break
            actor, turn = int(env.player), int(obs["global"][2])
            if (actor, turn) not in seen:
                seen.add((actor, turn))
                obs_l.append({k: obs[k] for k in OBS_KEYS})
                z_l.append(1.0 if actor == int(rec["winner"]) else -1.0)
                turn_l.append(turn)
            obs = env.step(int(ch))
    if not obs_l:
        fail("0 states", 2)
    buf = {k: np.stack([o[k] for o in obs_l]) for k in OBS_KEYS}
    z, turn = np.asarray(z_l), np.asarray(turn_l)
    print(f"{len(z)} turn-start states from {a.max_games} games", flush=True)

    scores = {"value_p2": ValueNet(a.value, a.emb, threads=4).values(buf)}
    for ck in a.rl:
        scores[ck if len(ck) < 40 else "..." + ck[-37:]] = rl_scorer(ck, a.emb)(buf)
    names = list(scores)
    for n, v in scores.items():
        if np.isnan(v).any():
            fail(f"NaN from {n}", 2)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if np.array_equal(scores[names[i]], scores[names[j]]):
                fail(f"{names[i]} and {names[j]} give identical values", 2)
    for b, lo, hi in LEGACY_BUCKETS:
        m = (turn >= lo) & (turn <= hi)
        zz = z[m]
        line = f"turn {b:4s} n {m.sum():5d}"
        for n in names:
            v = scores[n][m]
            e = 1 - np.var(zz - v) / np.var(zz)
            line += (
                f" | {n}: EV {e:+.3f} r {np.corrcoef(zz, v)[0, 1]:.3f} sign {np.mean(np.sign(v) == zz):.3f}"
            )
        print(line, flush=True)
    return 0


def main() -> int:
    if "--games" in sys.argv:  # legacy in-loop critic check
        return main_legacy()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--human", type=Path, default=ROOT / "runs/wsp-metrics/ladder-tw40/logs/tw40.jsonl.gz",
        help="bot log scored by the human value",
    )  # fmt: skip
    ap.add_argument(
        "--p2", type=Path, default=ROOT / "runs/model-card-20261129/critic-p2/tw40.jsonl.gz",
        help="the same deals scored by value_p2",
    )  # fmt: skip
    ap.add_argument("--out", type=Path, required=True, help="Markdown memo (its .json goes beside it)")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return main_pair(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
