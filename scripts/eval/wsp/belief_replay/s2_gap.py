#!/usr/bin/env python3
"""Why S2's box skip (0.327) is ~5x the laptop spread sample's (0.067): the gap (part B).

Replays S2's trigger-chosen decisions on this laptop with the spread sample's own pipeline
(`belief_rate.py`'s), under one controlled condition per run:

* `--mode served|s1skip|uniform|all|skipped` — which decisions (the trigger's served ones, the ones
  its S1 table declined, every eligible one = the spread sample's draw, or — with `--triggers`, a
  `s2_skips.py --mode triggers` JSON — the trigger's decisions that got no world, which S2's own
  records do NOT log); `--per-game` of them, spread over the game;
* `--variants rate,fresh,prod` — where the viewer's stream comes from: `rate` = `belief_rate.py`'s
  (a fresh `seat_events` replay per decision + the record dump's `init`), `fresh` = the same items
  with the live loop's own `init`, `prod` = the live loop's (one incremental `SeatStream` per game
  and its `init`). Their events/items/inits are compared per decision;
* `--timeout` / `--timeouts a,b,c` — the reconstruction's budget (S2 ran 2 s), one run per budget;
* `--load N` — N CPU-bound spinners pinned to the same cores, started and killed here;
* `--completion prior|true|both` — the opponent list the world is completed with (S2: prior);
  `--rng rate|prod` — the per-decision sampler seed (`belief_rate.py`'s or `search_match.py`'s).

Each row is one (decision, variant, completion, budget) with world/skip, seconds, item count, the
reason (`last_raw`) and the prior's list hash. Everything is printed as it goes and written to
`--out` (with the box's own skip and s/proposal over the same games, so both sides are comparable).

    YGO_CORE=cpp PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/s2_gap.py \\
        --games runs/wsp-s2-20261122-1958/wsp/ga-belief-seat \\
        --n-games 40 --per-game 3 --mode served --variants rate --timeout 2 \\
        --out runs/wsp-belief-replay/s2-gap/served-clean.json

Measured with it (2026-11-22, outputs in `runs/wsp-belief-replay/s2-gap/`): S2's box skip is the
trigger's decisions, not the box — the laptop gives 0.000 on the 234 served decisions it replays and
0.932 on the 118 of S2's 226 skipped ones it replays (weighted 0.169 vs the box's 0.181 on the same
62 games), and 0.049 on a uniform draw of the same games (the spread sample's method). The time
budget, the incremental stream, the prior's list/rng, the floating codes and stop-first-fail change
nothing: 0 timeouts of 239 decisions between a 2 s and a 10 s budget, and skip 0.000 in all three
stream variants.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief_replay.belief_rate import _env_at, _record, load_games  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True, help="an arm dir (games-*.jsonl, with `search` entries)")
    ap.add_argument("--n-games", type=int, default=40)
    ap.add_argument("--per-game", type=int, default=2, help="decisions per game, spread evenly over the chosen set")
    ap.add_argument("--mode", choices=("served", "s1skip", "uniform", "all", "skipped"), default="served",
                    help="served: the trigger's searched decisions; s1skip: the trigger candidates its S1 table "
                         "declined; uniform: every eligible decision (the spread sample's draw); all: served+s1skip; "
                         "skipped: the trigger's decisions that got no world (needs --triggers)")
    ap.add_argument("--triggers", type=Path, nargs="+", default=None,
                    help="--mode skipped: `s2_skips.py --mode triggers` JSON(s), each game's `skipped` k's "
                         "(the skipped decisions are not in the run's own records); they also fix the games "
                         "of a served/uniform run")
    ap.add_argument("--variants", default="rate,fresh,prod",
                    help="rate = belief_rate's fresh stream + the record dump's init; fresh = the fresh stream "
                         "with the live SeatStream's init; prod = the live loop's incremental SeatStream + init")
    ap.add_argument("--completion", choices=("prior", "true", "both"), default="prior")
    ap.add_argument("--timeout", type=float, default=2.0, help="the reconstruction's budget, seconds")
    ap.add_argument("--timeouts", default="",
                    help="a comma list of budgets to sweep in one pass (e.g. 0.2,0.5,1,2,10); overrides --timeout")
    ap.add_argument("--tries", type=int, default=1,
                    help="proposals per decision (1 == S2's --belief-stop-first-fail: one attempt decides)")
    ap.add_argument("--no-floating", action="store_true",
                    help="condition the prior on the seen codes only (the live loop's world_source passes no "
                         "opp_floating, search_match.py; belief_rate.py passes the tracker's floating codes)")
    ap.add_argument("--load", type=int, default=0, help="CPU-bound spinners pinned to this process's cores")
    ap.add_argument("--no-stop-first-fail", action="store_true")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rng", choices=("rate", "prod"), default="rate",
                    help="the per-decision sampler seed: rate = belief_rate's "
                         "'{seed}:{game_seed}:{game_idx}:{k}:{completion}:{rehydrate}', prod = the live loop's "
                         "'{seed}:{game_seed}:{k}:belief' (search_match.py)")
    ap.add_argument("--stream-core", choices=("cpp", "rust"), default="cpp",
                    help="the core whose messages the seat stream carries (S2's reality core)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def box_timing(recs: list[dict]) -> dict:
    """S2's own reconstruction cost per proposal (the records carry det_s without the skipped moves)."""
    props = sum(int(r.get("det_proposals", 0)) for r in recs)
    ds = sum(float(r.get("det_s", 0.0)) for r in recs)
    searched = sum(int(r.get("n_searched", 0)) for r in recs)
    skipped = sum(int(r.get("det_skipped", 0)) for r in recs)
    per_game = [int(r.get("det_skipped", 0)) / max(1, int(r.get("n_searched", 0)) + int(r.get("det_skipped", 0)))
                for r in recs if int(r.get("n_searched", 0)) + int(r.get("det_skipped", 0)) > 0]
    # the skip by game length (NOTEBOOK S2: it grows with length)
    by_turns: dict[str, dict] = {}
    for lo, hi, tag in ((0, 4, "<5"), (5, 7, "5-7"), (8, 11, "8-11"), (12, 10 ** 9, "12+")):
        sub = [r for r in recs if lo <= int(r.get("turns", 0)) <= hi]
        s = sum(int(r.get("det_skipped", 0)) for r in sub)
        t = sum(int(r.get("n_searched", 0)) + int(r.get("det_skipped", 0)) for r in sub)
        by_turns[tag] = {"games": len(sub), "skip": round(s / max(1, t), 3), "decisions": t}
    # the skip by how far into its game the decision falls (k / the game's own decision count)
    return {"games": len(recs), "proposals": props, "det_s": round(ds, 2), "searched": searched,
            "skipped": skipped, "skip_rate": round(skipped / max(1, searched + skipped), 4),
            "s_per_proposal": round(ds / max(1, props), 4),
            "s_per_search": round(ds / max(1, searched), 3),
            "search_s_per_search": round(sum(float(r.get("search_s", 0.0)) for r in recs) / max(1, searched), 2),
            "skip_rate_median_per_game": round(statistics.median(per_game), 3) if per_game else None,
            "by_turns": by_turns}


def choose(elig: list[dict], wanted: set[int], per_game: int, strict: bool = False) -> list[dict]:
    """`per_game` targets, evenly spread over the chosen eligible ones (by stream position).

    `strict`: `wanted` is the whole set (empty = no target, e.g. a game the trigger never failed in);
    else (the uniform draw) an empty set means every eligible decision.
    """
    if strict:
        sel = [t for t in elig if t["k"] in wanted]
    else:
        sel = list(elig)
    if per_game and len(sel) > per_game:
        step = len(sel) / per_game
        sel = [sel[int(i * step)] for i in range(per_game)]
    return sel


def spinner(cores: str) -> subprocess.Popen:
    return subprocess.Popen(["taskset", "-c", cores, sys.executable, "-c", "while 1: pass"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _loadavg() -> str:
    return Path("/proc/loadavg").read_text().strip()


def _arg(k, v):
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    return v


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import (BeliefAdopt, BeliefWorldSource, SeatStream,
                                               reality_engine, seat_events)
    from decklight.search.deck_prior import build_sampler, parse_sampler
    from decklight.search.determinize import SeenTracker

    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in variants:
        if v not in ("rate", "fresh", "prod"):
            sys.exit(f"ALERT s2_gap: unknown variant {v!r} (rate, fresh, prod)")
    completions = ["prior", "true"] if a.completion == "both" else [a.completion]
    timeouts = sorted(float(x) for x in a.timeouts.split(",") if x.strip()) if a.timeouts else [a.timeout]
    stop_first_fail = not a.no_stop_first_fail
    gens: dict[str, str] = {}

    eng = Engine()
    _, _ = parse_sampler(a.sampler)
    prior = build_sampler(a.sampler, eng.cards)
    adopt = BeliefAdopt()
    seat_engine = reality_engine(eng, a.stream_core)
    all_recs = load_games(a.games, 10 ** 9)
    if not all_recs:
        print(f"ALERT s2_gap: no games in {a.games}", flush=True)
        return 2
    box = box_timing(all_recs)
    print(f"box records: {box}", flush=True)
    recs = load_games(a.games, a.n_games)
    skipped_by_game: dict[int, set[int]] = {}
    if a.triggers is not None:
        for path in a.triggers:
            tj = json.loads(path.read_text())
            for g in tj.get("games") or tj:
                skipped_by_game[int(g["idx"])] = {int(k) for k in g.get("skipped") or []}
        n_sk = sum(len(v) for v in skipped_by_game.values())
        print(f"triggers {[str(p) for p in a.triggers]}: {len(skipped_by_game)} games, "
              f"{n_sk} skipped decisions", flush=True)
        # the same games on both sides of the comparison (skipped and served); a trigger file's `idx` is
        # the record's `game_idx` (s2_skips.py), unique across the run's seeds
        recs = [r for r in recs if int(r["game_idx"]) in skipped_by_game]
        if a.mode == "skipped" and not n_sk:
            print("ALERT s2_gap: the trigger file has no skipped decision", flush=True)
            return 2
    box_sample = box_timing(recs)
    print(f"box on the sampled games: {box_sample}", flush=True)
    cores = "0-1"
    loaders: list[subprocess.Popen] = []
    try:
        if a.load:
            for _ in range(a.load):
                loaders.append(spinner(cores))
            print(f"load: {a.load} spinner(s) on cores {cores} (pid "
                  f"{[p.pid for p in loaders]}), {time.strftime('%H:%M:%S')}", flush=True)
        rows: list[dict] = []
        pairs: list[dict] = []  # per decision: did the variants' items and stream agree?
        n_done = 0
        diverged = 0
        t_start = time.time()
        for gi, rec in enumerate(recs):
            names, me = rec["decks"], int(rec["s_seat"])
            cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                             seed=int(rec["seed"]))
            opp = 1 - me
            opp_deck = [cfg.deck0, cfg.deck1][opp]
            true_main, true_extra = list(opp_deck.main), list(opp_deck.extra)
            env = CppEnv(eng, cfg, True, core=a.stream_core)
            obs = env.reset()
            tr = SeenTracker(me)
            tr.update(env)
            elig: list[dict] = []
            prev_cr = -1
            for k, c in enumerate(rec["choices"]):
                if obs is None:
                    break
                n_opt = int(obs["action_mask"].sum())
                cr = int(env.core_responses)
                first = cr > prev_cr
                prev_cr = cr
                if int(env.player) == me and int(env.turn) >= 2 and n_opt >= 2 and first:
                    elig.append({"k": k, "ordinal": cr, "turn": int(env.turn),
                                 "seen": set(tr.seen), "floating": list(tr.floating)})
                try:
                    obs = env.step(int(c))
                except IndexError:
                    diverged += 1
                    break
                tr.update(env)
            entries = [e for e in rec.get("search", []) if "k" in e]
            served = {int(e["k"]) for e in entries if e.get("searched", True)}
            s1skip = {int(e["k"]) for e in entries if e.get("searched", True) is False}
            wanted = {"served": served, "s1skip": s1skip, "uniform": set(), "all": served | s1skip,
                      "skipped": skipped_by_game.get(int(rec["game_idx"]), set())}[a.mode]
            targets = choose(elig, wanted, a.per_game, strict=a.mode != "uniform")
            if a.mode in ("served", "s1skip", "all", "skipped") and targets:
                missing = len(wanted) - sum(1 for t in elig if t["k"] in wanted)
                if missing:
                    print(f"  (game {rec['game_idx']}: {missing} of the logged {a.mode} decisions are not "
                          f"eligible by belief_rate's test)", flush=True)
            print(f"game {rec['game_idx']} (seed {rec['seed']}, me {me}): {len(elig)} eligible, "
                  f"{len(served)} served, {len(s1skip)} s1-skipped -> {len(targets)} targets "
                  f"[{gi + 1}/{len(recs)} {time.time() - t_start:.0f}s]", flush=True)
            rec_init = adopt.items({"mode": "items", "record": _record(cfg), "viewer": me,
                                    "responses": [], "stop_after": 0})
            if "fatal" in rec_init:
                print(f"ALERT s2_gap: game {rec['game_idx']}: items: {rec_init['fatal']}", flush=True)
                return 2
            init_record = rec_init["init"]
            stream: SeatStream | None = None
            for t in targets:
                t0 = time.perf_counter()
                env_dec = _env_at(SimpleNamespace(core=a.stream_core), cfg, eng, rec["choices"][:t["k"]])
                t_env = time.perf_counter() - t0
                if int(env_dec.core_responses) != t["ordinal"] or int(env_dec.player) != me:
                    print(f"ALERT s2_gap: game {rec['game_idx']} k {t['k']}: the replayed env is at prompt "
                          f"{int(env_dec.core_responses)} of player {int(env_dec.player)}, the record at "
                          f"{t['ordinal']} of player {me}", flush=True)
                    return 2
                responses = list(env_dec.core_responses_hex)
                root_obs = env_dec.obs_now()
                if root_obs is None:
                    print(f"ALERT s2_gap: game {rec['game_idx']} k {t['k']}: no pending decision", flush=True)
                    return 2
                t0 = time.perf_counter()
                ev_fresh = seat_events(seat_engine, cfg, responses, me, stop_after=t["ordinal"]) \
                    if ("rate" in variants or "fresh" in variants) else None
                t_fresh = time.perf_counter() - t0
                t_inc = 0.0
                if "prod" in variants:
                    if stream is None:
                        stream = SeatStream(eng, cfg, me, core=a.stream_core)
                    t0 = time.perf_counter()
                    ev_inc = list(stream.advance(env_dec))
                    t_inc = time.perf_counter() - t0
                dumps: dict[str, tuple[list, dict, str]] = {}
                if ev_fresh is not None:
                    if "fresh" in variants and stream is None:
                        stream = SeatStream(eng, cfg, me, core=a.stream_core)  # its init only
                    got = adopt.seat_items({"viewer": me, "core": a.stream_core, "events": ev_fresh})
                    if "fatal" in got:
                        print(f"ALERT s2_gap: game {rec['game_idx']} k {t['k']}: seat_items: {got['fatal']}",
                              flush=True)
                        return 2
                    if "rate" in variants:
                        dumps["rate"] = (got["items"], init_record, "record")
                    if "fresh" in variants:
                        dumps["fresh"] = (got["items"], stream.init, "seat")
                if "prod" in variants:
                    got_i = adopt.seat_items({"viewer": me, "core": a.stream_core, "events": ev_inc})
                    if "fatal" in got_i:
                        print(f"ALERT s2_gap: game {rec['game_idx']} k {t['k']}: seat_items: {got_i['fatal']}",
                              flush=True)
                        return 2
                    dumps["prod"] = (got_i["items"], stream.init, "seat")
                if ev_fresh is not None and "prod" in variants:
                    diff_types: dict[str, int] = {}
                    if ev_fresh != ev_inc:
                        for x, y in zip(ev_fresh, ev_inc):
                            if x != y:
                                t_x = x.get("msg", "")[:2] or "resp"
                                diff_types[t_x] = diff_types.get(t_x, 0) + 1
                        diff_types["<tail>"] = abs(len(ev_fresh) - len(ev_inc))
                    pairs.append({"game": int(rec["game_idx"]), "k": int(t["k"]),
                                  "events_equal": ev_fresh == ev_inc,
                                  "items_equal": dumps.get("fresh", dumps["rate"])[0] == dumps["prod"][0],
                                  "init_equal": init_record == stream.init,
                                  "items": len(dumps["prod"][0]), "diff_types": diff_types})
                for name, (items, init, init_kind) in dumps.items():
                    cut = len(items)
                    for completion in completions:
                        if a.rng == "prod":
                            seed_s = f"{a.seed}:{rec['seed']}:{t['k']}:belief"
                        else:
                            seed_s = f"{a.seed}:{rec['seed']}:{rec['game_idx']}:{t['k']}:{completion}:1"
                        for budget in timeouts:
                            rng = random.Random(seed_s)
                            src = BeliefWorldSource(
                                eng, cfg, me, env=env_dec, prefix=rec["choices"][:t["k"]], seen=t["seen"],
                                root_obs=root_obs, prefix_keys=[], completion=completion, sampler=prior,
                                prior_exclude=(names[1 - me],), opp_name=names[1 - me],
                                opp_true=(true_main, true_extra),
                                opp_floating=[] if a.no_floating else t["floating"],
                                timeout=budget, rng=rng, dump=(items, init), cut=cut, adopt=adopt,
                                rehydrate=True, stop_first_fail=stop_first_fail, stream="seat")
                            t1 = time.perf_counter()
                            got = src.sample_many(a.tries)
                            dt = time.perf_counter() - t1
                            w = next((x for x in got if x is not None), None)
                            deck = None
                            if completion == "prior":
                                # The list this decision's first accepted proposal drew (the prior's
                                # pick): the same for the box and the laptop only if the rng matches.
                                if gens.get(seed_s) is None:
                                    r2 = random.Random(seed_s)
                                    d = prior.pick(r2, src._opp_known_codes()
                                                   + ([] if a.no_floating else t["floating"]),
                                                   frozenset((names[1 - me],)))
                                    gens[seed_s] = f"{len(d.main)}+{len(d.extra)}:" \
                                                   f"{hash(tuple(sorted(d.main))) & 0xffff:04x}"
                                deck = gens[seed_s]
                            last = getattr(src, "last_raw", "") or ""
                            row = {"game": int(rec["game_idx"]), "k": int(t["k"]),
                                   "ordinal": t["ordinal"], "turn": t["turn"], "variant": name,
                                   "init": init_kind, "completion": completion, "timeout_s": budget,
                                   "world": w is not None, "s": round(dt, 3), "items": cut,
                                   "proposals": len(got), "reasons": dict(src.reasons),
                                   "last_raw": last[:200], "deck": deck, "timeout": "timeout" in last,
                                   "env_replay_s": round(t_env, 3), "stream_s": round(t_fresh + t_inc, 3)}
                            rows.append(row)
                            print(f"  k {t['k']:3d} cr {t['ordinal']:3d} t{t['turn']:2d} items {cut:4d} "
                                  f"{name:5s}/{init_kind:6s} {completion:5s} T{budget:<4g}: "
                                  f"{'world' if w is not None else 'SKIP '} {dt:6.2f}s "
                                  f"deck {deck} {row['reasons']} {last[:70]}", flush=True)
                n_done += 1
                if loaders and n_done % 5 == 0:
                    print(f"  [load {a.load}, loadavg {_loadavg().split()[0]}]", flush=True)
            if stream is not None:
                stream.close()
    finally:
        for p in loaders:
            p.terminate()
        for p in loaders:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    summary: dict[str, dict] = {}
    buckets = ((0, 200), (200, 400), (400, 800), (800, 10 ** 9))
    for name in sorted({r["variant"] for r in rows}):
        for completion in completions:
            for budget in timeouts:
                rs = [r for r in rows if r["variant"] == name and r["completion"] == completion
                      and r["timeout_s"] == budget]
                if not rs:
                    continue
                ss = sorted(r["s"] for r in rs)
                by_items = {}
                for lo, hi in buckets:
                    sub = [r for r in rs if lo <= r["items"] < hi]
                    if sub:
                        by_items[f"{lo}-{hi if hi < 10 ** 9 else '+'}"] = {
                            "n": len(sub), "skip": round(sum(not r["world"] for r in sub) / len(sub), 3),
                            "median_s": round(statistics.median([r["s"] for r in sub]), 3)}
                summary[f"{name}/{completion}/T{budget:g}"] = {
                    "n": len(rs), "skip": round(sum(not r["world"] for r in rs) / len(rs), 3),
                    "timeouts": sum(r["timeout"] for r in rs),
                    "median_s": round(statistics.median(ss), 3),
                    "p90_s": round(ss[min(len(ss) - 1, int(0.9 * len(ss)))], 3),
                    "max_s": ss[-1],
                    "reasons": {k: sum(r["reasons"].get(k, 0) for r in rs) for k in
                                sorted({k for r in rs for k in r["reasons"]})},
                    "by_items": by_items,
                }
    pair_summary = {}
    if pairs:
        pair_summary = {"decisions": len(pairs),
                        "events_equal": sum(p["events_equal"] for p in pairs),
                        "items_equal": sum(p["items_equal"] for p in pairs),
                        "init_equal": sum(p["init_equal"] for p in pairs),
                        "diff_types": {k: sum(p["diff_types"].get(k, 0) for p in pairs)
                                       for k in sorted({k for p in pairs for k in p["diff_types"]})}}
    out = {"args": {k: _arg(k, v) for k, v in vars(a).items()},
           "box": box, "box_sample": box_sample, "summary": summary, "stream_pairs": pair_summary,
           "loadavg": _loadavg(), "rows": rows, "pairs": pairs}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("\nS2 GAP:", flush=True)
    print(f"  box: skip {box['skip_rate']} of {box['searched'] + box['skipped']}, "
          f"{box['s_per_proposal']} s/proposal (records); by turns {box['by_turns']}", flush=True)
    print(f"  box on the sampled games: skip {box_sample['skip_rate']} of "
          f"{box_sample['searched'] + box_sample['skipped']}, {box_sample['s_per_proposal']} s/proposal, "
          f"by turns {box_sample['by_turns']}", flush=True)
    for k, v in summary.items():
        print(f"  {k:24s} n {v['n']:3d} skip {v['skip']:.3f} timeouts {v['timeouts']:2d} "
              f"median {v['median_s']:.2f}s p90 {v['p90_s']:.2f}s {v['reasons']}", flush=True)
        if v["by_items"]:
            print(f"      by items {v['by_items']}", flush=True)
    if pair_summary:
        print(f"  stream pairs: {pair_summary}", flush=True)
    if not rows:
        print("ALERT s2_gap: no decision was measured", flush=True)
        return 3
    print(f"  wall {time.time() - t_start:.0f}s, loadavg {out['loadavg']}, "
          f"{diverged} game(s) whose record does not replay on the {a.stream_core} core", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
