#!/usr/bin/env python3
"""Parity dump for the belief world source (`decklight.search.belief_world`, adopt path, stream="seat").

Replays a few recorded `search_match` games on the Rust core, and at each selected searcher decision
runs the production source (`stream="seat"`, MyCard prior completion, stop-first-fail, rehydrate on,
timeout 2 s) with a fixed `random.Random` seed. Writes `data/cache/belief_parity/cases.json`: per
decision the completion, the adopt request (hashes of the whole request, items and init), every
adopt call's outcome, and for an adopted world the viewer book hash and the public root-obs hash.
`rust/crates/decklight-search/tests/belief_world_parity.rs` replays the same decisions and asserts all of
them equal.

    YGO_CORE=rust PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_parity_dump.py --prior data/cache/wsp_prior/public \
        --out data/cache/belief_parity/cases.json

Exit 2 (ALERT) when no game replays or no decision could be measured.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_GAMES = ROOT / "runs/wsp-g3-20261122-1255/wsp/ga-belief-mycard-s1"


def fail(msg: str) -> None:
    print(f"ALERT belief_parity: {msg}", flush=True)
    raise SystemExit(2)


# ---- canonical hashes (mirrored by belief_world::value_sha / obs_public_sha) ----
def vhash(h: "hashlib._Hash", v) -> None:
    if v is None:
        h.update(b"n")
    elif isinstance(v, bool):
        h.update(b"b" + bytes([1 if v else 0]))
    elif isinstance(v, int):
        h.update(b"i" + str(int(v)).encode())
    elif isinstance(v, float):
        h.update(b"f" + struct.pack("<d", v))
    elif isinstance(v, str):
        b = v.encode()
        h.update(b"s" + struct.pack("<I", len(b)) + b)
    elif isinstance(v, (list, tuple)):
        h.update(b"[" + struct.pack("<I", len(v)))
        for x in v:
            vhash(h, x)
    elif isinstance(v, dict):
        keys = sorted(v)
        h.update(b"{" + struct.pack("<I", len(keys)))
        for k in keys:
            kb = str(k).encode()
            h.update(struct.pack("<I", len(kb)) + kb)
            vhash(h, v[k])
    else:
        raise TypeError(f"value_sha: unsupported {type(v).__name__}")


def value_sha(v) -> str:
    h = hashlib.sha256()
    vhash(h, v)
    return h.hexdigest()


OBS_PUBLIC = ["cards", "card_mask", "card_known", "known_code", "global", "chain", "chain_mask",
              "actions", "action_mask", "obs_history", "obs_history_mask"]


def obs_public_sha(obs) -> str:
    import numpy as np

    h = hashlib.sha256()
    for k in OBS_PUBLIC:
        h.update(np.ascontiguousarray(obs[k]).tobytes())
    return h.hexdigest()


def load_games(arm: Path, n: int) -> list[dict]:
    files = sorted(arm.glob("games-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    recs.sort(key=lambda r: (int(r["seed"]), int(r["game_idx"])))
    step = max(1, len(recs) // max(1, n))
    return recs[::step][:n]


def eligible(env, obs, me: int, prev_cr: int) -> bool:
    if obs is None:
        return False
    n_opt = int(obs["action_mask"].sum())
    cr = int(env.core_responses)
    first = cr > prev_cr
    return bool(first and int(env.player) == me and int(env.turn) >= 2 and n_opt >= 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, default=DEFAULT_GAMES)
    ap.add_argument("--max-games", type=int, default=12)
    ap.add_argument("--per-game", type=int, default=10,
                    help="first eligible decisions per game (early decisions are where the reconstruction succeeds)")
    ap.add_argument("--decisions", type=int, default=30, help="stop after this many decisions")
    ap.add_argument("--tries", type=int, default=2, help="proposals per decision (stop-first-fail)")
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior", required=True,
                    help="comma-separated .ydk directories of the prior (no default: pass the unit under test)")
    ap.add_argument("--sampler", default=None,
                    help="build_sampler spec; default `mycard:prior=<--prior>`")
    ap.add_argument("--out", type=Path, default=ROOT / "data/cache/belief_parity/cases.json")
    args = ap.parse_args()
    dirs = [Path(x) for x in args.prior.split(",") if x]
    args.sampler = args.sampler or "mycard:prior=" + args.prior

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, BeliefWorldSource
    from decklight.search.deck_prior import build_sampler
    from decklight.search.determinize import SeenTracker, key_rank_of_choice

    class Recorder(BeliefWorldSource):
        """Records every adopt call's request and, when it produced one, the world's hashes."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.calls: list[dict] = []

        def _adopt_world(self, res):
            out = super()._adopt_world(res)
            rec = self.calls[-1]
            world, reason = out
            rec["world"] = world is not None
            rec["reason"] = reason
            if world is not None:
                env = world[2]
                rec["book_sha"] = hashlib.sha256(env.viewer_book()).hexdigest()
                rec["obs_sha"] = obs_public_sha(env.obs_now())
            return out

    eng = Engine()
    prior = build_sampler(args.sampler, eng.cards)
    if prior is None:
        fail(f"sampler {args.sampler!r} names the true decklist, not a prior")
    recs = load_games(args.games, args.max_games)
    if not recs:
        fail(f"no games in {args.games}")

    games: list[dict] = []
    rows_total = 0
    t_all = time.perf_counter()
    for rec in recs:
        names, me = [str(x) for x in rec["decks"]], int(rec["s_seat"])
        deck_paths = []
        for name in names:
            p = next((d / f"{name}.ydk" for d in dirs if (d / f"{name}.ydk").is_file()), None)
            if p is None:
                p = next((d / f"{name}.ydk" for d in [ROOT / "decks/gauntlet"] if (d / f"{name}.ydk").is_file()), None)
            if p is None:
                fail(f"game {rec['game_idx']}: no .ydk for deck {name!r}")
            deck_paths.append(p)
        cfg = DuelConfig(load_ydk(deck_paths[0]), load_ydk(deck_paths[1]), seed=int(rec["seed"]))
        choices = [int(c) for c in rec["choices"]]

        # Pass 1: eligible decisions (the production gate: first core response of our seat, turn >= 2, 2+ options).
        env = CppEnv(eng, cfg, True, core="rust")
        obs = env.reset()
        prev_cr = -1
        targets: list[int] = []
        for k, c in enumerate(choices):
            if obs is None:
                break
            if eligible(env, obs, me, prev_cr):
                targets.append(k)
            prev_cr = int(env.core_responses)
            try:
                obs = env.step(c)
            except IndexError:
                print(f"  game {rec['game_idx']}: replay diverged at choice {k} (core parity)", flush=True)
                break
        if not targets:
            print(f"  game {rec['game_idx']}: no eligible decisions", flush=True)
            continue
        targets = targets[: args.per_game]
        chosen = set(targets)
        print(f"game {rec['game_idx']} (seed {rec['seed']}, me {me}): {len(targets)} decisions "
              f"at k={targets}", flush=True)

        # Pass 2: replay and run the source at the selected decisions (one SeatStream per game/seat).
        env = CppEnv(eng, cfg, True, core="rust")
        obs = env.reset()
        tr = SeenTracker(me)
        tr.update(env)
        streams: dict = {}
        prefix: list[int] = []
        keys: list = []
        prev_cr = -1
        rows: list[dict] = []
        for k, c in enumerate(choices):
            if obs is None:
                break
            if k in chosen:
                rng_seed = args.seed * 1_000_003 + rows_total
                adopt = BeliefAdopt()
                src = Recorder(
                    eng, cfg, me, env=env, prefix=prefix, seen=set(tr.seen), root_obs=obs,
                    prefix_keys=keys, completion="prior", sampler=prior,
                    prior_exclude=(names[1 - me],), opp_name=names[1 - me], opp_floating=list(tr.floating),
                    timeout=args.timeout, rng=random.Random(rng_seed), adopt=adopt, stream="seat",
                    streams=streams, stop_first_fail=True, rehydrate=True,
                )

                orig_world = adopt.world

                def recording_world(req, _src=src, _orig=orig_world):
                    res = _orig(req)
                    ok = bool(res.get("ok"))
                    _src.calls.append({
                        "request_sha": value_sha(req), "items_sha": value_sha(req["items"]),
                        "init_sha": value_sha(req["init"]), "completion": req["completion"],
                        "init": req["init"], "ok": ok,
                        "error": str(res.get("error") or ""), "stage": str(res.get("stage") or ""),
                        "world": False, "reason": None if ok else "adopt",
                        "book_sha": None, "obs_sha": None,
                    })
                    return res

                adopt.world = recording_world
                t0 = time.perf_counter()
                got = src.sample_many(args.tries)
                dt = time.perf_counter() - t0
                row = {
                    "k": k, "rng_seed": rng_seed, "seen": sorted(int(x) for x in tr.seen),
                    "floating": [int(x) for x in tr.floating],
                    "root_obs_sha": obs_public_sha(obs),
                    "worlds": sum(1 for x in got if x is not None),
                    "reasons": dict(src.reasons), "early_stops": int(src.early_stops),
                    "proposals": int(src.proposals), "accepted": int(src.accepted),
                    "rehydrated": int(src.rehydrated), "stand_ins": int(src.stand_ins_seen),
                    "rehydrate_left": int(src.rehydrate_left),
                    "calls": src.calls,
                }
                rows.append(row)
                rows_total += 1
                states = " ".join(
                    f"{'W' if c2['world'] else ('-' + (c2['reason'] or 'adopt') if not c2['ok'] else '-')}"
                    for c2 in src.calls
                )
                print(f"  k {k:3d} calls {len(src.calls)} [{states}] worlds {row['worlds']} "
                      f"{dt:.2f}s reasons {row['reasons']}", flush=True)
            prev_cr = int(env.core_responses)
            if k in chosen:
                # key_rank_of_choice reads the current obs; append after (the next decision's prefix is longer).
                pass
            keys.append(key_rank_of_choice(obs, int(c)))
            prefix.append(int(c))
            try:
                obs = env.step(c)
            except IndexError:
                break
            tr.update(env)
        if not rows:
            continue
        games.append({
            "game_idx": int(rec["game_idx"]), "seed": int(rec["seed"]), "me": me,
            "decks": names, "choices": choices,
            "config": {
                "main0": list(cfg.main_of(0)), "extra0": list(cfg.deck0.extra),
                "main1": list(cfg.main_of(1)), "extra1": list(cfg.deck1.extra),
                "seed": int(cfg.seed), "flags": int(cfg.flags), "lp": int(cfg.lp),
                "hand": int(cfg.hand), "draw": int(cfg.draw),
            },
            "deck0_main": list(cfg.deck0.main), "deck0_extra": list(cfg.deck0.extra),
            "deck1_main": list(cfg.deck1.main), "deck1_extra": list(cfg.deck1.extra),
            "rows": rows,
        })
        if rows_total >= args.decisions:
            break

    if games:
        rows_total = sum(len(g["rows"]) for g in games)
    if not games:
        fail(f"no decision could be measured from {args.games} (deck names, seed or core parity)")
    calls = [c for g in games for r in g["rows"] for c in r["calls"]]
    worlds = sum(1 for c in calls if c["world"])
    if worlds == 0:
        fail(f"{rows_total} decisions but no adopted world: the book/obs parity cannot be checked "
             f"(try more games: --max-games)")
    doc = {
        "format": "belief-parity-1",
        "sampler": args.sampler,
        "dirs": [str(d) for d in dirs],
        "tries": args.tries,
        "timeout_s": args.timeout,
        "games": games,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc))
    failures: dict[str, int] = {}
    for c in calls:
        if not c["world"]:
            key = c["reason"] or "adopt"
            failures[key] = failures.get(key, 0) + 1
    print(f"\nbelief parity: {rows_total} decisions, {len(calls)} calls, {worlds} worlds, "
          f"{sum(failures.values())} failures {failures} "
          f"({time.perf_counter() - t_all:.1f}s) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
