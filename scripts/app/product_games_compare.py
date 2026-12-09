"""Compare the Python and Rust A3b-1 product-game dumps; exit 2 on any difference (wall times excluded).

    uv run python scripts/app/product_games_compare.py data/cache/app/product_py.jsonl.gz \\
        data/cache/app/product_rs.jsonl.gz

Wall-time fields (`wall_bits`, `lat_*_bits`, `game_wall_bits`) are excluded; every other field, including f64 score
bit patterns and rounded sample bits, must be identical.

`--moves` compares two *game-line* dumps (lines with `"kind": "game"`, any order-preserving subset of the fields)
by the moves they played: `choices`, `actors`, `decision_turns`, `winner`, `turns` must be equal game by game —
that is the EDOPro room host's product seat against `product_games` on the same deal. The search counters
(searched, worlds, skips) are reported and only fail with `--strict` (a 2 s per-world timeout can differ between
two runs on a loaded laptop without the play differing).

    uv run python scripts/app/product_games_compare.py --moves rs.jsonl.gz --host host.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys

WALL_KEYS = {"wall_bits", "lat_raw_bits", "lat_search_bits", "lat_turn_bits", "game_wall_bits"}

# `--moves`: what the two dumps must agree on (the moves played, game by game).
MOVE_KEYS = ("choices", "actors", "decision_turns", "winner", "turns")
# `--moves`: reported, and compared only under `--strict` (worlds search needs the same reconstruction
# sequence; a timeout or a loaded core can change it without changing a move).
COUNTER_KEYS = (
    "n_searched",
    "n_override",
    "n_branches",
    "n_capped",
    "det_proposals",
    "det_accepted",
    "det_fallbacks",
    "det_skipped",
    "n_s1_skipped",
    "search_cut",
)


def open_text(path: str):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")


def game_lines(path: str) -> list[dict]:
    out: list[dict] = []
    with open_text(path) as fp:
        for n, line in enumerate(fp, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"ALERT product_games_compare: {path}: line {n}: {e}", file=sys.stderr)
                raise SystemExit(2)
            if d.get("kind") == "game":
                out.append(d)
    return out


def moves_mode(a: argparse.Namespace) -> int:
    left, right = game_lines(a.py), game_lines(a.host)
    if not left or not right:
        print(
            f"ALERT product_games_compare: no game lines (product_games {len(left)}, host {len(right)})",
            file=sys.stderr,
        )
        return 2
    if len(left) != len(right):
        print(f"ALERT product_games_compare: {len(left)} games vs {len(right)}", file=sys.stderr)
        return 2
    stats = {"decisions": 0, "searched": 0, "moves_mismatches": 0, "counter_diffs": 0}
    strict_fail = False
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        gx, gy = x.get("g"), y.get("g")
        if gx != gy:
            print(f"ALERT product_games_compare: game {i}: g {gx} != {gy} (different deals)", file=sys.stderr)
            return 2
        tag = f"g={gx}"
        for k in MOVE_KEYS:
            d = diff(x.get(k), y.get(k), k)
            if d:
                stats["moves_mismatches"] += 1
                print(f"ALERT product_games_compare: {tag}: game.{d}", file=sys.stderr)
                if stats["moves_mismatches"] >= 8:
                    return 2
        stats["decisions"] += len(x.get("choices") or [])
        stats["searched"] += int(x.get("n_searched", 0))
        for k in COUNTER_KEYS:
            if x.get(k) != y.get(k):
                stats["counter_diffs"] += 1
                print(
                    f"COUNTER product_games_compare: {tag}: {k} product_games={x.get(k)!r} "
                    f"host={y.get(k)!r}",
                    file=sys.stderr,
                )
                strict_fail = True
        print(
            f"product_games_compare: {tag} moves identical ({len(x.get('choices') or [])} decisions, "
            f"searched {x.get('n_searched')}, worlds {x.get('det_accepted')}); host searched "
            f"{y.get('n_searched')}, worlds {y.get('det_accepted')}"
        )
    if stats["moves_mismatches"]:
        return 2
    if strict_fail and a.strict:
        print("ALERT product_games_compare: --strict: the search counters differ", file=sys.stderr)
        return 2
    print(
        "OK: moves identical; games={} decisions={} searched={} move_mismatches=0 counter_diffs={}".format(
            len(left), stats["decisions"], stats["searched"], stats["counter_diffs"]
        )
    )
    return 0


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in WALL_KEYS}


def diff(a, b, path=""):
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        ka, kb = sorted(a.keys()), sorted(b.keys())
        if ka != kb:
            return f"{path}: keys {ka} != {kb}"
        for k in ka:
            d = diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("py", nargs="?", default="data/cache/app/product_py.jsonl.gz")
    ap.add_argument("rs", nargs="?", default="data/cache/app/product_rs.jsonl.gz")
    ap.add_argument("--moves", action="store_true", help="compare game-line dumps by the moves played")
    ap.add_argument("--host", default=None, help="with --moves: the room host's dump (product_host --out)")
    ap.add_argument("--strict", action="store_true", help="with --moves: the search counters must match too")
    a = ap.parse_args(argv)
    if a.moves:
        if not a.host:
            ap.error("--moves needs --host <product_host dump>")
        return moves_mode(a)
    stats = {
        "lines": 0,
        "games": 0,
        "decisions": 0,
        "logs": 0,
        "searched": 0,
        "overrides": 0,
        "det_proposals": 0,
        "det_accepted": 0,
        "det_skipped": 0,
        "s1_skipped": 0,
        "capped": 0,
        "branches": 0,
    }
    n = 0
    with gzip.open(a.py, "rt") as fp, gzip.open(a.rs, "rt") as fr:
        while True:
            lp, lr = fp.readline(), fr.readline()
            if not lp and not lr:
                break
            if not lp or not lr:
                print(f"ALERT product_games_compare: line {n + 1}: one side ended early", file=sys.stderr)
                return 2
            try:
                x, y = json.loads(lp), json.loads(lr)
            except json.JSONDecodeError as e:
                print(f"ALERT product_games_compare: line {n + 1}: {e}", file=sys.stderr)
                return 2
            d = diff(strip(x), strip(y))
            if d:
                print(f"ALERT product_games_compare: line {n + 1}: {d}", file=sys.stderr)
                return 2
            n += 1
            stats["lines"] += 1
            kind = x.get("kind")
            if kind == "decision":
                stats["decisions"] += 1
            elif kind == "log":
                stats["logs"] += 1
            elif kind == "game":
                stats["games"] += 1
                stats["searched"] += int(x.get("n_searched", 0))
                stats["overrides"] += int(x.get("n_override", 0))
                # World counters: the Determinizer's, or the belief source's (same fields) — the belief path's
                # proposals/accepted must be equal on both sides too (the source counts them itself).
                stats["det_proposals"] += int(x.get("det_proposals", 0))
                stats["det_accepted"] += int(x.get("det_accepted", 0))
                stats["det_skipped"] += int(x.get("det_skipped", 0))
                stats["s1_skipped"] += int(x.get("n_s1_skipped", 0))
                stats["capped"] += int(x.get("n_capped", 0))
                stats["branches"] += int(x.get("n_branches", 0))
    print(
        "OK: {lines} lines identical; games={games} decisions={decisions} logs={logs} searched={searched} "
        "overrides={overrides} worlds: proposals={det_proposals} accepted={det_accepted} skipped_decisions="
        "{det_skipped} s1_skipped={s1_skipped} capped={capped} branches={branches}".format(**stats)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
