#!/usr/bin/env python3
"""World rate of the belief-replay source (step 5 of docs/briefs/wsp-belief-search.md).

For searcher decisions of a run's games, build worlds with `BeliefWorldSource` (the MyCard
sampler as the opponent completion, and the true list as the control) and report: world skip
(what fraction of tries produced no world), seconds per world end to end (the decision's stream
dump + the reconstruction + the world), and the reasons. With `--adopt` the reconstruction returns
the duel it built in-process (`docs/briefs/wsp-belief-adopt-report.md`); without it the bridge
exports a recipe our env replays. The Determinizer's skip on the same arm is 0.550 (MyCard prior) /
0.183 (true list), NOTEBOOK 2026-11-21 19:44.

    YGO_CORE=rust PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/belief_rate.py --games runs/wsp-g1-20261121-1905/wsp/ga-unk-mycard-s1 \\
        --n-decisions 60 --adopt --out runs/wsp-belief-replay/belief-rate-adopt.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))


def _env_at(env, cfg, eng, choices: list[int]):
    """The decision's env: a clone on the Rust core, a replay of the same choices on the C++ one.

    `CppEnv.clone` needs the Rust extension, so on the C++ core the env is rebuilt by stepping the
    game's own action indices up to this decision (the same loop that produced it).
    """
    from decklight.engine.cpp_env import CppEnv

    if env.core != "cpp":
        return env.clone()
    new = CppEnv(eng, cfg, True, core="cpp")
    obs = new.reset()
    for c in choices:
        if obs is None:
            raise RuntimeError(f"the C++ env ended after {len(choices)} of the game's choices; "
                               f"the decision is not reachable")
        obs = new.step(int(c))
    return new


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--n-games", type=int, default=40)
    ap.add_argument("--n-decisions", type=int, default=60)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet")
    ap.add_argument("--bridge", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--stop-first-fail", action="store_true", help="skip a decision's other tries after its first fails")
    ap.add_argument("--stream", choices=("record", "seat"), default="record",
                    help="seat: rebuild the items from the seat stream (server-blanked codes; needs --adopt)")
    ap.add_argument("--seat-core", choices=("rust", "cpp"), default="rust",
                    help="--stream seat: the core the real env plays on, whose message formats the seat "
                         "stream carries (shared-engine plan step 2 E): cpp = the standard edo9300 core / "
                         "EDOPro's server, rust = tsoj's patched core (default, the previous behaviour)")
    ap.add_argument("--per-game", type=int, default=0,
                    help="at most this many decisions per game, spread evenly over its eligible ones (0 = all, "
                         "the old behaviour: the first --n-decisions decisions came from a few games' opening plays)")
    ap.add_argument("--tries", type=int, default=8, help="proposals per decision (the Determinizer's det_tries)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adopt", action="store_true",
                    help="in-process reconstruction: adopt the duel it built (no response-trace replay)")
    ap.add_argument("--rehydrate", choices=["both", "on", "off"], default="both",
                    help="adopted worlds: exchange never-identified face-down cards with real list "
                         "cards after the reconstruction (on = production). both runs each decision "
                         "with and without (the STEER 2 comparison)")
    return ap.parse_args()


def load_games(arm: Path, n: int) -> list[dict]:
    files = sorted(arm.glob("games-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    recs.sort(key=lambda r: (int(r["seed"]), int(r["game_idx"])))
    step = max(1, len(recs) // max(1, n))
    return recs[::step][:n]  # spread over the run's matchups (the first n were a few decks' games)


def prompt_cut(items: list, ordinal: int) -> int:
    """Item index of the viewer's `ordinal`-th prompt (0-based) + 1: the stream to reconstruct."""
    n = 0
    for i, it in enumerate(items):
        if isinstance(it, dict) and "Prompt" in it:
            if n == ordinal:
                return i + 1
            n += 1
    raise ValueError(f"the stream has {n} prompts, want the {ordinal}th")


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, BeliefBridge, BeliefWorldSource
    from decklight.search.deck_prior import build_sampler, parse_sampler
    from decklight.search.determinize import SeenTracker, key_rank_of_choice

    eng = Engine()
    _, _ = parse_sampler(a.sampler)
    prior = build_sampler(a.sampler, eng.cards)
    recs = load_games(a.games, a.n_games)
    if not recs:
        print(f"ALERT belief_rate: no games in {a.games}", flush=True)
        return 2
    bridge = BeliefBridge(a.bridge)
    adopt = BeliefAdopt() if a.adopt else None
    seat_engine = [None]  # --stream seat: a ctypes Engine on the reality core (lazy)
    if a.stream == "seat" and adopt is None:
        sys.exit("ALERT belief_rate: --stream seat needs --adopt (seat_items is in-process)")
    rows: list[dict] = []
    seat_ctr: dict[str, int] = {}  # --stream seat: seat_items' restored / filled / unknown counts
    n_done = 0  # decisions measured (two rows each: prior + true)
    diverged = 0  # games whose record does not replay on this core
    try:
        for rec in recs:
            if n_done >= a.n_decisions:
                break
            names, me = rec["decks"], int(rec["s_seat"])
            cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                             seed=int(rec["seed"]))
            opp = 1 - me
            opp_deck = [cfg.deck0, cfg.deck1][opp]
            true_main, true_extra = list(opp_deck.main), list(opp_deck.extra)
            # --stream seat: the real game must run on the core whose stream formats seat_items
            # reads (--seat-core), or the replay would describe another duel.
            env = CppEnv(eng, cfg, True, core=a.seat_core if a.stream == "seat" else None)
            obs = env.reset()
            tr = SeenTracker(me)
            tr.update(env)
            keys: list = []
            prefix: list[int] = []
            targets: list[dict] = []
            prev_cr = -1
            vp = 0
            for k, c in enumerate(rec["choices"]):
                if obs is None:
                    break
                n_opt = int(obs["action_mask"].sum())
                cr = int(env.core_responses)
                first = cr > prev_cr
                prev_cr = cr
                mine = int(env.player) == me
                if first and mine:
                    vp += 1
                if mine and int(env.turn) >= 2 and n_opt >= 2 and first:
                    # The decision's own env: a clone on the Rust core, a replay from the same
                    # responses on the C++ one (its extension has no env clone).
                    targets.append({"k": k, "ordinal": cr, "vp": vp - 1, "prefix": list(prefix), "keys": list(keys),
                                    "seen": set(tr.seen), "floating": list(tr.floating), "obs": obs,
                                    "env": _env_at(env, cfg, eng, list(prefix))})
                keys.append(key_rank_of_choice(obs, int(c)))
                prefix.append(int(c))
                try:
                    obs = env.step(int(c))
                except IndexError:
                    # the record came from another core (G1: C++) and this core offers fewer options here
                    print(f"game {rec['game_idx']}: replay diverged at choice {k} (core parity); "
                          f"keeping its {len(targets)} earlier decisions", flush=True)
                    diverged += 1
                    break
                tr.update(env)
            if not targets:
                continue
            print(f"game {rec['game_idx']} (seed {rec['seed']}, me {me}): {len(targets)} eligible decisions", flush=True)
            if a.per_game and len(targets) > a.per_game:
                step = len(targets) / a.per_game
                targets = [targets[int(i * step)] for i in range(a.per_game)]
            for t in targets:
                if n_done >= a.n_decisions:
                    break
                t0 = time.perf_counter()
                dump = bridge.call({"mode": "items", "record": _record(cfg), "viewer": me,
                                    "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                                    "stop_after": t["ordinal"]})
                dump_s = time.perf_counter() - t0
                if "fatal" in dump:
                    print(f"ALERT belief_rate: game {rec['game_idx']}: items: {dump['fatal']}", flush=True)
                    continue
                items, init = dump["items"], dump["init"]
                if a.stream == "seat":
                    # Shared-engine step 2: the items a room seat can build (server-blanked codes), same cut.
                    from decklight.search.belief_world import reality_engine, seat_events

                    if seat_engine[0] is None:
                        seat_engine[0] = reality_engine(eng, a.seat_core)
                    ev = seat_events(seat_engine[0], cfg, list(t["env"].core_responses_hex), me,
                                     stop_after=t["ordinal"])
                    got = adopt.seat_items({"viewer": me, "core": a.seat_core, "events": ev})
                    if "fatal" in got:
                        sys.exit(f"ALERT belief_rate: game {rec['game_idx']}: seat_items: {got['fatal']}")
                    items = got["items"]
                    for kind in ("restored", "filled", "unknown", "unrestorable"):
                        for k, v in (got.get(kind) or {}).items():
                            seat_ctr[f"{kind}:{k}"] = seat_ctr.get(f"{kind}:{k}", 0) + int(v)
                # The dump stops at the decision's prompt: its last item IS that prompt (the one
                # per-viewer `vp` counting below cannot see hidden prompts, so it drifts).
                cut = len(items)
                arms = []
                want = (True, False) if a.rehydrate == "both" else (a.rehydrate == "on",)
                for completion in ("prior", "true"):
                    for rh in want:
                        if rh and adopt is None:
                            continue  # rehydration only exists for the adopted duel
                        arms.append((completion, rh))
                for completion, rh in arms:
                    rng = random.Random(f"{a.seed}:{rec['seed']}:{rec['game_idx']}:{t['k']}:{completion}:{rh}")
                    src = BeliefWorldSource(
                        eng, cfg, me, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
                        prefix_keys=t["keys"], bridge=bridge, completion=completion, sampler=prior,
                        prior_exclude=(names[1 - me],), opp_name=names[1 - me],
                        opp_true=(true_main, true_extra), opp_floating=t["floating"], timeout=a.timeout,
                        rng=rng, dump=(items, init), cut=cut, adopt=adopt, rehydrate=rh,
                        stop_first_fail=a.stop_first_fail, stream=a.stream)
                    t1 = time.perf_counter()
                    got = src.sample_many(a.tries)
                    dt = time.perf_counter() - t1
                    w = next((x for x in got if x is not None), None)
                    row = {"game": int(rec["game_idx"]), "k": t["k"], "ordinal": t["ordinal"],
                           "completion": completion, "rehydrate": rh, "world": w is not None,
                           "s": round(dt + dump_s, 3),
                           "s_per_world": round((dt + dump_s) / max(1, len(got)), 4), "tries": len(got),
                           "reasons": dict(src.reasons), "last_raw": getattr(src, "last_raw", ""),
                           "turn": int(t["env"].turn), "stand_ins": src.stand_ins_seen,
                           "rehydrated": src.rehydrated, "rehydrate_left": src.rehydrate_left,
                           "rehydrate_problems": src.rehydrate_problems[:3]}
                    rows.append(row)
                    print(f"  k {t['k']:3d} cr {t['ordinal']:3d} {completion:5s} rh {int(rh)}: "
                          f"{'world' if w is not None else 'SKIP '} {dt:6.2f}s {row['reasons']} "
                          f"stand-ins {row['stand_ins']} rehydrated {row['rehydrated']} "
                          f"left {row['rehydrate_left']} {row['last_raw'][:60]}", flush=True)
                n_done += 1
    finally:
        bridge.close()
    out = {"rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nBELIEF WORLDS ({diverged} game(s) diverged on this core):", flush=True)
    if a.stream == "seat":
        print(f"  seat stream on the {a.seat_core} core; seat_items {seat_ctr}", flush=True)
    for completion in ("prior", "true"):
        for rh in (True, False):
            rs = [r for r in rows if r["completion"] == completion and r.get("rehydrate", True) == rh]
            if not rs:
                continue
            skips = sum(not r["world"] for r in rs)
            ss = sorted(r["s_per_world"] for r in rs)
            med = statistics.median(ss)
            p90 = ss[min(len(ss) - 1, int(0.9 * len(ss)))]
            print(f"  {completion:5s} rehydrate {'on ' if rh else 'off'}: n {len(rs):3d} skip {skips / len(rs):.3f} "
                  f"median {med:.2f}s p90 {p90:.2f}s max {ss[-1]:.2f}s "
                  f"stand-ins {sum(r['stand_ins'] for r in rs)} rehydrated {sum(r['rehydrated'] for r in rs)} "
                  f"left {sum(r['rehydrate_left'] for r in rs)}", flush=True)
    return 0


def _record(cfg) -> dict:
    from decklight.engine.duel import seed_words
    from decklight.search.belief_world import core_deck_order

    return {
        "decks": [{"name": "", "main": list(cfg.deck0.main), "extra": list(cfg.deck0.extra)},
                  {"name": "", "main": list(cfg.deck1.main), "extra": list(cfg.deck1.extra)}],
        "seed": int(cfg.seed),
        "core_seed": [int(w) for w in (cfg.seed_state or seed_words(cfg.seed))],
        "deck_orders": [core_deck_order(cfg.main_of(0)), core_deck_order(cfg.main_of(1))],
        "config": {"flags": int(cfg.flags), "start_lp": int(cfg.lp), "start_hand": int(cfg.hand),
                   "draw_per_turn": int(cfg.draw)},
        "responses": [], "result": {}, "agents": [],
    }


if __name__ == "__main__":
    sys.exit(main())
