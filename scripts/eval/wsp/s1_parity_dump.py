#!/usr/bin/env python3
"""S1 parity cases for the Rust port (`rust/crates/decklight-search/src/s1.rs`), the Python oracle's answers on real decisions.

Replays real product decisions from the data the S1 lookup fit used (the four `data/cache/wsp_qdata` arms, the 915 E1
games of `scripts/eval/wsp/lookup_rules.py`; `--games-dir` can point at any arm dirs with `games-*.jsonl`), and for every
decision the product logged a search entry for rebuilds the observation from the logged choices, takes the logged
candidate set and writes the Python oracle's answer: the features, the two cell keys, the score bit pattern and the
take/skip (the table is embedded, so the Rust test is self-contained).

Where the log carries the answer it is checked first: a logged `s1_score` must equal the replayed score exactly and a
logged `searched` flag must equal the oracle's `takes()` — so a drifted table or a wrong tie seed fails here, not in
Rust. The selection guarantees `--cases` cases, `--tie` of them at exactly theta (the tie block) and `--base` of them
with a cell the table never estimated (the base rate).

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/s1_parity_dump.py

Exit 2: no games/cases, a replay desync, a logged score or searched flag the oracle does not reproduce, or fewer
cases / tie cases / base-rate cases than requested (`--cases`, `--tie`, `--base`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.search import s1  # noqa: E402  (the serving module: ONE implementation of the features and cells)

# train_heads.py is imported as a module (like lookup_rules.py) to reuse its audited replay(); it must be in
# sys.modules, otherwise Pool cannot pickle replay().
_spec = importlib.util.spec_from_file_location("train_heads", ROOT / "scripts/eval/wsp/belief/train_heads.py")
th = importlib.util.module_from_spec(_spec)
sys.modules["train_heads"] = th
_spec.loader.exec_module(th)

KEEP = ("global", "actions")  # decision_features reads only these two
ARMS = ("pub", "pubv", "guessv", "guessx")
FORMAT = "s1-parity-1"


def fail(msg: str) -> None:
    print(f"ALERT s1_parity_dump: {msg}", flush=True)
    raise SystemExit(2)


def fbits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)


def spread(items: list, k: int) -> list:
    """`k` items evenly across `items` (deterministic; the whole list when k >= len)."""
    if k >= len(items):
        return list(items)
    if k <= 0:
        return []
    step = len(items) / k
    return [items[int(j * step)] for j in range(k)]


def scored(rec: dict) -> dict[int, dict]:
    """Decision index -> what we reproduce (and, when the log has them, the oracle's expected answers)."""
    out = {}
    for e in rec.get("search", []):
        cands = e.get("cands")
        if cands is None or len(cands) < 2:
            continue
        keep = {"cands": [int(c) for c in cands]}
        for k in ("s1_score", "searched"):
            if k in e:
                keep[k] = e[k]
        out[int(e["k"])] = keep
    return out


def load_games(dirs: list[Path], limit: int) -> list[tuple[tuple[str, int], dict]]:
    """(gid, record) for every game with a usable search entry, sorted by (arm, file, game_idx)."""
    out = []
    for arm in dirs:
        if not arm.is_dir():
            fail(f"games dir {arm} does not exist: point --games-dir at a dir with games-*.jsonl")
        for f in sorted(arm.glob("games-*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if scored(rec):
                    out.append(((f"{arm.name}/{f.name}", int(rec["game_idx"])), rec))
    out.sort(key=lambda x: (x[0][0], x[0][1]))
    return out[:limit] if limit else out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", type=Path, action="append", default=None,
                    help="arm dir(s) of search_match games-*.jsonl (default: the four wsp_qdata arms)")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--table", type=Path, default=ROOT / "config/wsp/s1_lookup.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/cache/s1_parity/cases.json")
    ap.add_argument("--cases", type=int, default=2000, help="cases to write (the Rust test needs >= 2000)")
    ap.add_argument("--tie", type=int, default=200, help="cases at exactly theta to write (the tie block)")
    ap.add_argument("--base", type=int, default=100, help="cases with a cell the table never estimated to write")
    ap.add_argument("--pool", type=int, default=0, help="gather at least this many cases before selecting (default 2x)")
    ap.add_argument("--limit-games", type=int, default=0, help="smoke: first N games only")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)

    if a.cases < 2000:
        fail(f"--cases {a.cases} is below the 2000 the parity gate requires")
    rule = s1.S1Rule.load(a.table)  # raises S1Error with an action on a bad table
    table = json.loads(a.table.read_text())
    table_sha = hashlib.sha256(a.table.read_bytes()).hexdigest()
    dirs = a.games_dir or [ROOT / "data/cache/wsp_qdata" / arm for arm in ARMS]
    games = load_games(dirs, a.limit_games)
    if not games:
        fail(f"no game in {[rel(d) for d in dirs]} has a search entry to score")

    pool_want = a.pool or 2 * a.cases
    t0 = time.time()
    jobs = [(gid, rec, str(a.deck_dir), KEEP, scored(rec), 10**9) for gid, rec in games]
    print(f"replay start: {len(jobs)} games on {a.workers} workers (pool {pool_want}, want {a.cases} cases, "
          f">= {a.tie} at theta, >= {a.base} base-rate)", flush=True)

    cases: list[dict] = []
    n_logged = n_searched = n_checked_score = n_checked_take = 0
    by_gid: dict = {}
    with Pool(a.workers) as pool:
        for n, (gid, got) in enumerate(pool.imap_unordered(th.replay, jobs, chunksize=4), 1):
            if isinstance(got, str):
                fail(f"replay {gid}: {got}")
            by_gid[gid] = got
            if n == 1 or n % max(1, len(jobs) // 10) == 0 or n == len(jobs):
                print(f"replay {n}/{len(jobs)} games ({time.time() - t0:.0f} s)", flush=True)

    for gid, rec in games:
        rows = by_gid[gid]
        seed = int(rec["seed"])
        entries = scored(rec)
        for row in sorted(rows, key=lambda r: r["i"]):
            i = int(row["i"])
            e = entries[i]
            cands = [int(c) for c in e["cands"]]
            ob = row["obs"]
            feats = s1.decision_features(ob, cands)
            keys = rule.cell_keys(feats)
            score = rule.score_features(feats)
            tie_key = f"{seed}:{i}"
            take = rule.takes(score, tie_key=tie_key)
            if "s1_score" in e:
                n_checked_score += 1
                if score != float(e["s1_score"]):
                    fail(f"game {gid} decision {i}: replayed score {score!r} != logged {float(e['s1_score'])!r} "
                         f"(features {feats}, candidates {cands})")
            if "searched" in e:
                n_checked_take += 1
                if take != bool(e["searched"]):
                    fail(f"game {gid} decision {i}: S1 take {take} != logged searched {e['searched']} "
                         f"(score {score!r}, theta {rule.theta!r}, tie_key {tie_key!r})")
            acts = ob["actions"]
            base_keys = [k for k, tab in ((keys[0], rule.kinds), (keys[1], rule.cards))
                         if tab.get(k, rule.base) == rule.base]
            absent = [k for k, tab in ((keys[0], rule.kinds), (keys[1], rule.cards)) if k not in tab]
            cases.append({
                "gid": f"{gid[0]}#{gid[1]}", "i": i, "seed": seed,
                "msg": int(feats["msg"]), "kinds": int(feats["kinds"]), "cards": int(feats["cards"]),
                "global": [int(x) for x in ob["global"]], "cands": cands,
                "rows": [[int(x) for x in acts[c]] for c in cands],
                "keys": [keys[0], keys[1]],
                "score_bits": fbits(score), "at_theta": score == rule.theta,
                "base_keys": base_keys, "absent": bool(absent),
                "tie_key": tie_key, "take": bool(take),
            })
            n_logged += 1
            n_searched += int(bool(take))
        if len(cases) >= pool_want:
            ties = sum(c["at_theta"] for c in cases)
            bases = sum(bool(c["base_keys"]) for c in cases)
            if ties >= 2 * a.tie and bases >= 2 * a.base:
                break

    if not cases:
        fail(f"replay produced no S1 decision in {[rel(d) for d in dirs]}")

    ties = [c for c in cases if c["at_theta"]]
    bases = [c for c in cases if c["base_keys"] and not c["at_theta"]]
    other = [c for c in cases if not c["at_theta"] and not c["base_keys"]]
    n_tie = min(len(ties), max(a.tie, a.cases // 10))
    n_base = min(len(bases), max(a.base, a.cases // 10))
    if n_tie < a.tie or n_base < a.base:
        fail(f"only {len(ties)} tie cases and {len(bases)} base-rate cases in {len(cases)} decisions: replay more "
             f"games (drop --limit-games or raise --pool)")
    # Keep some cells the table does not hold at all (not merely a cell served at the base rate), so the
    # `unwrap_or(base)` path is exercised too.
    absent = [c for c in bases if c["absent"]]
    n_absent = min(len(absent), n_base)
    rest_base = [c for c in bases if not c["absent"]]
    chosen = (spread(ties, n_tie) + spread(absent, n_absent)
              + spread(rest_base, n_base - n_absent)
              + spread(other, min(len(other), a.cases - n_tie - n_base)))
    if len(chosen) < a.cases:  # the other cells were short: top up from everything not taken yet
        seen = {id(c) for c in chosen}
        chosen += spread([c for c in cases if id(c) not in seen], a.cases - len(chosen))
    chosen.sort(key=lambda c: (c["gid"], c["i"]))
    if len(chosen) < a.cases:
        fail(f"only {len(chosen)} cases available, {a.cases} requested: replay more games")

    n_tie_out = sum(c["at_theta"] for c in chosen)
    n_base_out = sum(bool(c["base_keys"]) for c in chosen)
    n_absent_out = sum(c["absent"] for c in chosen)
    if n_tie_out < a.tie or n_base_out < a.base:
        fail(f"selection lost cases: {n_tie_out} ties, {n_base_out} base-rate (need {a.tie}/{a.base})")
    if n_tie_out == 0 or n_base_out == 0:
        fail("selection has no tie or no base-rate case (the gate would not test those paths)")

    chosen_gids = {c["gid"] for c in chosen}
    doc = {
        "format": FORMAT,
        "table": table,
        "table_path": rel(a.table),
        "table_sha256": table_sha,
        "games_dirs": [rel(d) for d in dirs],
        "counts": {
            "decisions": len(cases), "written": len(chosen), "ties": n_tie_out, "base": n_base_out,
            "absent": n_absent_out, "searched": sum(c["take"] for c in chosen), "logged": n_logged,
            "logged_searched": n_searched, "checked_score": n_checked_score, "checked_take": n_checked_take,
            "games_written": len(chosen_gids),
        },
        "cases": chosen,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"s1_parity_dump: {n_logged} real decisions from {len(games)} games ({n_searched} searched; checked "
          f"{n_checked_score} logged scores, {n_checked_take} logged searched flags); wrote {len(chosen)} cases "
          f"(ties {n_tie_out}, base-rate {n_base_out}, of them {n_absent_out} with a cell the table lacks, other "
          f"{len(chosen) - n_tie_out - n_base_out}; {sum(c['take'] for c in chosen)} searched) -> {a.out} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
