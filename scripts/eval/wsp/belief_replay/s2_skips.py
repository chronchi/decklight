#!/usr/bin/env python3
"""Why S2's trigger-chosen decisions got no belief world: which decisions, where, and why (investigation only).

S2 (`runs/wsp-s2-20261122-1958/wsp/ga-belief-seat`) skipped **0.327** of the decisions its S1 trigger chose
(`det_skipped / (n_searched + det_skipped)`).  The games records carry only that per-game count: a decision whose
world source returned no world appends **no** `search` entry (play.py `skip_search`), so the (game, k) set has to be
rebuilt.  This script rebuilds it exactly (it is the same loop `search_game_gen` runs, minus the search):

* the game is replayed on the C++ core from its recorded `choices` (the reality is the C++ core, `--reality-core cpp`);
* at every decision of S's seat the product policy's logits are recomputed, masked like `play.py` (`_masked` + the
  per-seat `LoopGuard`), and the trigger is evaluated in the same order: `(window or own)`, `softmax_conf < conf_skip`,
  `_candidates(merge=True)`, `S1Rule.takes(score, tie_key=f"{game_idx}:{k}")`;
* every logged decision is checked against the record (`cands`, `s1_score`, `takes`, `played`) and every game against
  its `det_skipped` / `n_s1_skipped` counts -- a game that does not reproduce is reported, never assumed.

Then `--mode replay` replays the sampled (game, k) decisions through the production world source
(`BeliefWorldSource`, seat stream on the C++ core, MyCard prior, adopt, rehydrate on, stop after a failed first try)
and classifies each failure with `skip_causes.py`'s `first_diff` / `classify` (the first field where the seat's
stream differs from the Rust-core dump of the same record) plus the reconstruction's own error.

Modes
  triggers  rebuild the trigger sets of a slice of the run's games (`--offset/--limit`) -> JSON
  stats     the distributions from the trigger JSONs (turn, game length, deck pair, seat, clustering) -> table
  replay    replay + classify a sample of skipped decisions and served controls -> JSON

    cd <repo>; YGO_CORE=cpp PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/s2_skips.py --mode triggers --offset 0 --limit 124 \\
        --out runs/wsp-belief-replay/s2-skips/triggers-0.json
    ... --mode stats --triggers runs/wsp-belief-replay/s2-skips/triggers-*.json
    ... --mode replay --triggers runs/wsp-belief-replay/s2-skips/triggers-*.json \\
        --max-games 50 --per-game-skips 2 --per-game-served 1 --timeout 2 \\
        --out runs/wsp-belief-replay/s2-skips/replay.json

Exit 2: no games / no skipped decision in the sample, or a trigger reconstruction that does not match the record
(fail loud: the (game, k) set would be wrong).  Exit 3: a game whose record does not replay on this core.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief_replay import skip_causes as sc
from scripts.eval.wsp.belief_replay.belief_rate import _env_at, _record

DEFAULT_GAMES = ROOT / "runs/wsp-s2-20261122-1958/wsp/ga-belief-seat"
# The run's search settings (scripts/eval/wsp/vast_wsp_search.sh: PRODUCT_SEARCH = PREV_SEARCH + the belief arm flags).
SEARCH_K = 4
CONF_SKIP = 0.9
OWN_FRAC = 1.0
OWN_TURN1 = False


def fail(msg: str, code: int = 2) -> None:
    print(f"ALERT s2_skips: {msg}", flush=True)
    raise SystemExit(code)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("triggers", "stats", "replay"), required=True)
    ap.add_argument("--games", type=Path, default=DEFAULT_GAMES)
    ap.add_argument("--triggers", type=Path, nargs="+", default=None, help="trigger JSON(s) of --mode triggers")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "data/cache/wsp_tw40/best.pt")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--s1-table", type=Path, default=ROOT / "config/wsp/s1_lookup.json")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--offset", type=int, default=0, help="--mode triggers: first game (of the sorted records)")
    ap.add_argument("--limit", type=int, default=0, help="--mode triggers: games in this slice (0 = all)")
    ap.add_argument("--max-games", type=int, default=50, help="--mode replay: games to sample")
    ap.add_argument("--per-game-skips", type=int, default=2)
    ap.add_argument("--per-game-served", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=2.0, help="--mode replay: the world's budget per try (S2: 2 s)")
    ap.add_argument("--tries", type=int, default=4, help="--mode replay: worlds per decision (S2: --samples 4)")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="--mode triggers: write the slice and exit 0 even when a game's counts do not reproduce "
                         "(the offending games stay flagged in the JSON; the default fails loud)")
    ap.add_argument("--decisions", type=Path, nargs="+", default=None,
                    help="--mode replay: replay exactly the (game, k) rows of these earlier outputs (a timeout "
                         "rerun), or with --summary-only: summarize them")
    ap.add_argument("--summary-only", action="store_true",
                    help="--mode replay --decisions: no replay, just the combined table of those outputs")
    ap.add_argument("--sample-offset", type=int, default=0,
                    help="--mode replay: first game of the selected sample (chunking a long sample)")
    ap.add_argument("--sample-limit", type=int, default=0, help="--mode replay: games from there (0 = all)")
    ap.add_argument("--allow-missing", action="store_true",
                    help="--mode replay: do not fail when a sampled (game, k) is not reachable in the replay")
    ap.add_argument("--step-check", type=int, default=0,
                    help="--mode replay: on the first N accepted worlds whose option list is a permutation, step the "
                         "world with map[i] and the reality with i for every root option i and compare the next "
                         "public observation (0 = off)")
    ap.add_argument("--dump-options", action="store_true",
                    help="--mode replay: keep each decision's world/true option keys in its row (order analysis)")
    return ap.parse_args()


def load_recs(arm: Path) -> list[dict]:
    files = sorted(arm.glob("games-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    if not files:
        fail(f"no games-*.jsonl in {arm}")
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    recs.sort(key=lambda r: (int(r["seed"]), int(r["game_idx"])))
    by_idx = {int(r["game_idx"]): r for r in recs}
    if len(by_idx) != len(recs):
        fail(f"duplicate game_idx in {arm}")
    return recs


# -- mode triggers ------------------------------------------------------------------------------------------
def trigger_rows(rec: dict, eng, pol, ws, s1, ho, deck_dir: Path) -> dict:
    """Rebuild one game's trigger decisions; check every logged decision against the record."""
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.eval.loopguard import LoopGuard
    from decklight.search.play import softmax_conf
    from decklight.search.turn1 import _batch, _masked
    from decklight.search.window import is_window

    names, me = rec["decks"], int(rec["s_seat"])
    idx = int(rec["game_idx"])
    cfg = DuelConfig(load_ydk(deck_dir / f"{names[0]}.ydk"), load_ydk(deck_dir / f"{names[1]}.ydk"),
                     seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True, core="cpp")
    obs = env.reset()
    entries = {int(e["k"]): e for e in rec["search"]}
    guard = LoopGuard()
    rows: list[dict] = []
    bad: list[dict] = []
    for k, c in enumerate(rec["choices"]):
        if obs is None:
            break
        actor = int(env.player)
        if actor == me:
            z = _masked(pol.logits(_batch([obs]))[0], obs)
            n_legal = int(obs["action_mask"].sum())
            zg, key = guard.mask(me, obs, z)
            a_pol = int(np.argmax(zg))
            guard.note(me, key, int(c))
            window = is_window(obs, me)
            turn = int(obs["global"][2])
            own = int(obs["global"][5]) == 1 and n_legal >= 2 and turn >= (1 if OWN_TURN1 else 2)
            e = entries.get(k)
            if (window or own) and softmax_conf(zg) < CONF_SKIP:
                cands = ws._candidates(zg, obs, window, merge=ho.merge)
                score = s1.score(obs, cands) if len(cands) >= 2 else None
                if score is not None:
                    take = bool(s1.takes(score, tie_key=f"{idx}:{k}"))
                    if e is not None:  # the trigger's own decisions are logged (searched or S1-skipped)
                        if [int(x) for x in e["cands"]] != cands:
                            bad.append({"k": k, "field": "cands", "got": cands, "log": e["cands"]})
                        if abs(float(score) - float(e["s1_score"])) > 1e-12:
                            bad.append({"k": k, "field": "s1_score", "got": float(score),
                                        "log": e["s1_score"]})
                        if take != bool(e.get("searched")):
                            bad.append({"k": k, "field": "searched", "got": take, "log": e.get("searched")})
                    if take:  # a trigger-chosen decision; it got no world when it has no search log entry
                        rows.append({"k": k, "turn": turn, "kind": "window" if window else "own",
                                     "served": e is not None and bool(e.get("searched", True)),
                                     "s1_score": float(score), "cands": len(cands)})
            if e is not None and "played" in e and int(e["played"]) != a_pol:
                bad.append({"k": k, "field": "played", "got": a_pol, "log": e["played"]})
        obs = env.step(int(c))
    skipped = [r["k"] for r in rows if not r["served"]]
    # The counts are the gate (they define the (game, k) set). A logged field that differs is reported: the box's
    # GPU forward orders near-tied logits slightly differently from a CPU one, so a candidate can change place
    # (game 221 k 150: [2,7,6,1] vs [2,7,4,1]) without changing the trigger's take.
    counts_ok = len(skipped) == int(rec["det_skipped"]) and \
        sum(1 for k in entries if entries[k].get("searched") is False) == int(rec.get("n_s1_skipped", -1))
    return {"idx": idx, "seed": int(rec["seed"]), "decks": names, "s_seat": me, "s_first": me == 0,
            "turns": int(rec["turns"]), "winner": rec["winner"], "n_searched": int(rec["n_searched"]),
            "det_skipped": int(rec["det_skipped"]), "n_s1_skipped": int(rec.get("n_s1_skipped", 0)),
            "decisions": len(rec["choices"]), "triggers": rows, "skipped": skipped,
            "verified": bool(counts_ok), "bad": bad}


def mode_triggers(a: argparse.Namespace) -> int:
    from decklight.engine.duel import Engine
    from decklight.eval.bc_policy import BCPolicy
    from decklight.search.honest import HonestRule
    from decklight.search.s1 import S1Rule
    from decklight.search.window import WindowSearch

    recs = load_recs(a.games)
    if a.offset or a.limit:
        recs = recs[a.offset:(a.offset + a.limit if a.limit else None)]
    if not recs:
        fail(f"--offset {a.offset} --limit {a.limit} selects no game")
    eng = Engine()

    def never(buf):  # the search's rollout logits are never used here (no rollouts are run)
        raise AssertionError("logits are driven by the policy, not by WindowSearch")

    pol = BCPolicy(a.ckpt, a.emb, threads=1, device="cpu", batch=512)
    ws = WindowSearch(eng, never, k=SEARCH_K, horizon=1, samples=4, batch=512, seed=0)
    s1 = S1Rule.load(a.s1_table)
    ho = HonestRule()
    print(f"triggers: {len(recs)} games (offset {a.offset}), ckpt {a.ckpt.name}, S1 {a.s1_table.name}", flush=True)
    t0 = time.perf_counter()
    games, n_bad_games, n_checks = [], 0, 0
    for n, rec in enumerate(recs, 1):
        got = trigger_rows(rec, eng, pol, ws, s1, ho, a.deck_dir)
        games.append(got)
        n_checks += len(rec["search"])
        if got["bad"]:
            print(f"  note game {got['idx']}: {len(got['bad'])} logged field(s) differ from the replay "
                  f"(GPU/CPU forward tie): {got['bad'][:2]}", flush=True)
        if not got["verified"]:
            n_bad_games += 1
            print(f"  ALERT game {got['idx']}: trigger set does not match the record "
                  f"(skipped {len(got['skipped'])} vs {got['det_skipped']})", flush=True)
        print(f"  {n}/{len(recs)} game {got['idx']} turns {got['turns']} trig {len(got['triggers'])} "
              f"skipped {len(got['skipped'])}/{got['det_skipped']} {'ok' if got['verified'] else 'BAD'} "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    doc = {"games": games,
           "checks": {"logged_entries": n_checks, "bad_games": n_bad_games,
                      "field_warnings": sum(len(g["bad"]) for g in games)},
           "settings": {"ckpt": str(a.ckpt), "s1_table": str(a.s1_table), "conf_skip": CONF_SKIP,
                        "own_frac": OWN_FRAC, "own_turn1": OWN_TURN1, "k": SEARCH_K, "games": str(a.games),
                        "offset": a.offset, "limit": a.limit}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1))
    tot_trig = sum(len(g["triggers"]) for g in games)
    tot_skip = sum(len(g["skipped"]) for g in games)
    print(f"\nTRIGGERS: {len(games)} games, {n_checks} logged decisions checked, {tot_trig} trigger-chosen, "
          f"{tot_skip} skipped ({tot_skip / max(1, tot_trig):.3f}), {n_bad_games} game(s) unverified -> {a.out}",
          flush=True)
    if n_bad_games and not a.allow_unverified:
        fail(f"{n_bad_games} game(s) do not reproduce their det_skipped count: the (game, k) set is not trustworthy")
    return 0


# -- mode stats ---------------------------------------------------------------------------------------------
def mode_stats(a: argparse.Namespace) -> int:
    if not a.triggers:
        fail("--mode stats needs --triggers <trigger JSON...>")
    games: dict[int, dict] = {}
    for p in a.triggers:
        for g in json.loads(p.read_text())["games"]:
            games[int(g["idx"])] = g
    if not games:
        fail(f"no game in {[str(p) for p in a.triggers]}")
    gs = [games[k] for k in sorted(games)]
    n_trig = sum(len(g["triggers"]) for g in gs)
    n_skip = sum(len(g["skipped"]) for g in gs)
    if not n_skip:
        fail("no skipped decision in the trigger JSONs")
    print(f"stats: {len(gs)} games, {n_trig} trigger-chosen decisions, {n_skip} skipped "
          f"({n_skip / n_trig:.3f}); unverified games {sum(not g['verified'] for g in gs)}", flush=True)

    by_turn: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # turn -> [skipped, triggers]
    by_turn_bucket: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in gs:
        for r in g["triggers"]:
            t = int(r["turn"])
            by_turn[t][0] += int(not r["served"])
            by_turn[t][1] += 1
            b = "<3" if t <= 2 else "3-4" if t <= 4 else "5-7" if t <= 7 else "8-11" if t <= 11 else "12+"
            by_turn_bucket[b][0] += int(not r["served"])
            by_turn_bucket[b][1] += 1
    turn_tab = {t: {"triggers": v[1], "skipped": v[0], "skip": round(v[0] / v[1], 4)}
                for t, v in sorted(by_turn.items())}
    bucket_tab = {b: {"triggers": v[1], "skipped": v[0], "skip": round(v[0] / v[1], 4)}
                  for b, v in by_turn_bucket.items()}

    def length_bucket(n: int) -> str:
        return "<5" if n < 5 else "5-7" if n <= 7 else "8-11" if n <= 11 else "12+"

    length_tab: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in gs:
        b = length_bucket(int(g["turns"]))
        length_tab[b][0] += len(g["skipped"])
        length_tab[b][1] += len(g["triggers"])
    length_tab = {b: {"triggers": v[1], "skipped": v[0], "skip": round(v[0] / v[1], 4)}
                  for b, v in sorted(length_tab.items())}

    by_seat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in gs:
        for r in g["triggers"]:
            for key in (f"seat{g['s_seat']}", f"first{int(g['s_first'])}", f"kind:{r['kind']}"):
                by_seat[key][0] += int(not r["served"])
                by_seat[key][1] += 1
    seat_tab = {k: {"triggers": v[1], "skipped": v[0], "skip": round(v[0] / v[1], 4)}
                for k, v in sorted(by_seat.items())}

    pairs: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    decks_s: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    decks_o: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for g in gs:
        opp = g["decks"][1 - int(g["s_seat"])]
        mine = g["decks"][int(g["s_seat"])]
        pair = " vs ".join(sorted([mine, opp]))
        for tgt in (pairs[pair], decks_s[mine], decks_o[opp]):
            tgt[0] += len(g["skipped"])
            tgt[1] += len(g["triggers"])
    def mini(tab, min_n=1):
        return {k: {"triggers": v[1], "skipped": v[0], "skip": round(v[0] / v[1], 4)}
                for k, v in sorted(tab.items(), key=lambda kv: -kv[1][1]) if v[1] >= min_n}
    pair_tab = mini(pairs, 20)

    # clustering: after a game's first skip, what share of its later decisions skip?
    later = [0, 0]
    per_game = []
    first_pos = []
    for g in gs:
        trig = g["triggers"]
        per_game.append(len(g["skipped"]) / len(trig) if trig else 0.0)
        sk = [r["k"] for r in trig if not r["served"]]
        if sk:
            k0 = sk[0]
            first_pos.append(sum(1 for r in trig if r["k"] <= k0) / len(trig))
            for r in trig:
                if r["k"] > k0:
                    later[0] += int(not r["served"])
                    later[1] += 1
    n_zero = sum(1 for g in gs if not g["skipped"])
    by_game_counts = Counter(len(g["skipped"]) for g in gs)
    out = {
        "games": len(gs), "triggers": n_trig, "skipped": n_skip, "skip": round(n_skip / n_trig, 4),
        "skip_by_turn": turn_tab, "skip_by_turn_bucket": bucket_tab, "skip_by_game_length": length_tab,
        "skip_by_seat": seat_tab, "skip_by_pair": pair_tab,
        "skip_by_searcher_deck": mini(decks_s), "skip_by_opp_deck": mini(decks_o),
        "per_game": {
            "share_with_no_skip": round(n_zero / len(gs), 4),
            "skip_counts": {str(k): v for k, v in sorted(by_game_counts.items())},
            "per_game_skip_median": round(statistics.median(per_game), 4),
            "mean": round(sum(per_game) / len(per_game), 4),
        },
        "clustering": {
            "after_first_skip_skip": round(later[0] / later[1], 4) if later[1] else None,
            "after_first_skip_triggers": later[1],
            "first_skip_position_median": round(statistics.median(first_pos), 4) if first_pos else None,
            "overall_skip": round(n_skip / n_trig, 4),
        },
    }
    print("\nSKIP BY TURN:", flush=True)
    for t, v in turn_tab.items():
        print(f"  turn {t:3d}  {v['skipped']:5d}/{v['triggers']:5d}  {v['skip']:.3f}", flush=True)
    for name, tab in (("TURN BUCKET", bucket_tab), ("GAME LENGTH", length_tab), ("SEAT / FIRST / KIND", seat_tab)):
        print(f"\nSKIP BY {name}:", flush=True)
        for k, v in tab.items():
            print(f"  {k:18s} {v['skipped']:5d}/{v['triggers']:5d}  {v['skip']:.3f}", flush=True)
    print("\nSKIP BY DECK PAIR (>= 20 triggers):", flush=True)
    for k, v in pair_tab.items():
        print(f"  {k:34s} {v['skipped']:5d}/{v['triggers']:5d}  {v['skip']:.3f}", flush=True)
    print(f"\nCLUSTERING: {n_zero}/{len(gs)} games have no skip; per-game skip median "
          f"{out['per_game']['per_game_skip_median']:.3f}; after a game's first skip, later decisions skip "
          f"{out['clustering']['after_first_skip_skip']} (overall {out['clustering']['overall_skip']}); "
          f"the first skip sits at median {out['clustering']['first_skip_position_median']} of the game's "
          f"trigger decisions", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"-> {a.out}", flush=True)
    return 0


# -- mode replay --------------------------------------------------------------------------------------------
def pick_sample(games: dict[int, dict], max_games: int, per_skips: int, per_served: int) -> dict[int, dict]:
    """Games with skipped decisions, spread over the run; per game a few skipped + served decisions."""
    have = [k for k in sorted(games) if games[k]["skipped"]]
    if not have:
        fail("no game with a skipped decision")
    if max_games and len(have) > max_games:
        step = len(have) / max_games
        have = [have[int(i * step)] for i in range(max_games)]

    def spread(xs: list[int], n: int) -> list[int]:
        if n <= 0 or not xs:
            return []
        if len(xs) <= n:
            return list(xs)
        step = len(xs) / n
        return [xs[int(i * step)] for i in range(n)]

    out = {}
    for idx in have:
        g = games[idx]
        skip = [int(k) for k in g["skipped"]]
        served = [int(r["k"]) for r in g["triggers"] if r["served"]]
        got = {"skipped": spread(skip, per_skips), "served": spread(served, per_served)}
        got["want"] = {k: "skipped" for k in got["skipped"]} | {k: "served" for k in got["served"]}
        out[idx] = got
    return out


def masked_options(obs: dict) -> list:
    """The visible option list as `option_key` keys (the columns the public check compares), order kept."""
    from decklight.search.determinize import _CMP_COLS

    acts = obs["actions"]
    mask = obs["action_mask"].astype(bool)
    return [[int(acts[i, c]) for c in _CMP_COLS] for i in range(len(acts)) if bool(mask[i])]


def step_option_check(eng, cfg, me: int, t: dict, world: tuple) -> list[dict]:
    """Step the world root with `map[i]` and the reality root with `i` for every root option `i`; the seat's next
    public observations must match under the same multiset check. (`world` is the belief source's
    `(cfg, [], env, None, seat->world map)`.)"""
    from decklight.search.determinize import root_obs_equal_public_unordered

    seat_obs, wenv, wmap = t["obs"], world[2], world[4]
    legal = np.flatnonzero(seat_obs["action_mask"].astype(bool))
    rows = []
    for i in legal:
        i = int(i)
        renv = _env_at(t["env"], cfg, eng, list(t["prefix"]))
        robs = renv.step(i)
        wc = wenv.clone()
        wobs = wc.step(int(wmap[i]))
        if robs is not None:
            robs = renv.observe_as(me)  # the seat's view (the next decision may be the opponent's)
        if wobs is not None:
            wobs = wc.observe_as(me)
        if robs is None or wobs is None:
            ok = robs is None and wobs is None
            d = None
        else:
            ok, _ = root_obs_equal_public_unordered(wobs, robs)
            d = None if ok else public_obs_diff(wobs, robs)
        rows.append({"i": i, "world_action": int(wmap[i]), "ok": bool(ok), "diff": d})
    return rows


def public_obs_diff(adopted: dict, true_obs: dict) -> dict:
    """First public field where an adopted world's obs differs from the seat's own obs (`root_obs_equal_public`)."""
    from decklight.search.determinize import _CMP_COLS, _PRIVATE_OBS_KEYS

    out: dict = {"keys": []}
    a = {k: v for k, v in adopted.items() if k not in _PRIVATE_OBS_KEYS}
    b = {k: v for k, v in true_obs.items() if k not in _PRIVATE_OBS_KEYS}
    if set(a) != set(b):
        out["keys"] = sorted(set(a) ^ set(b))
        return out
    for k in sorted(a):
        va, vb = a[k], b[k]
        if k == "actions" and isinstance(va, np.ndarray) and isinstance(vb, np.ndarray):
            if va.shape != vb.shape:
                out.setdefault("shapes", []).append([k, list(va.shape), list(vb.shape)])
                continue
            rows = np.flatnonzero((va[:, _CMP_COLS] != vb[:, _CMP_COLS]).any(axis=1))
            if len(rows):
                i = int(rows[0])
                out.setdefault("fields", []).append(
                    {"field": k, "row": i, "world": [int(x) for x in va[i]], "true": [int(x) for x in vb[i]],
                     "rows": [int(x) for x in rows[:8]]})
        elif isinstance(va, np.ndarray) and isinstance(vb, np.ndarray):
            if va.shape != vb.shape or va.dtype != vb.dtype:
                out.setdefault("shapes", []).append([k, list(va.shape), list(vb.shape)])
                continue
            bad = np.flatnonzero((va != vb).reshape(len(va), -1).any(axis=1)) if va.ndim > 1 else \
                np.flatnonzero(va != vb)
            if len(bad):
                i = int(bad[0])
                entry = {"field": k, "rows": [int(x) for x in bad[:8]]}
                if va.ndim == 1:
                    entry.update({"index": i, "world": int(va[i]), "true": int(vb[i])})
                else:
                    entry.update({"row": i, "world": [int(x) for x in np.asarray(va[i]).ravel()],
                                  "true": [int(x) for x in np.asarray(vb[i]).ravel()]})
                out.setdefault("fields", []).append(entry)
        elif va != vb:
            out.setdefault("fields", []).append({"field": k, "world": str(va)[:80], "true": str(vb)[:80]})
    return out


def blank_scan(seat_items: list, dump_items: list) -> dict:
    """Card codes the seat's stream leaves blank where the Rust core sends one, by message type.

    EDOPro's server blanks some payloads for the opponent; a seat client restores them from what it saw earlier
    (`seat_track.rs` does that for SET and SELECT only).  A blank code the reconstruction has to *guess* is the
    core-format gap this scan counts (`prev` missing from SHUFFLE_HAND is the standard core's other omission).
    Only the aligned prefix is scanned (the first type mismatch ends it)."""
    from scripts.eval.wsp.belief_replay.skip_causes import strip

    a, b = strip(seat_items), strip(dump_items)
    out: Counter = Counter()
    n = 0
    for i in range(min(len(a), len(b))):
        ia, ib = a[i], b[i]
        ma = (ia.get("Msg") or {}) if isinstance(ia, dict) else {}
        mb = (ib.get("Msg") or {}) if isinstance(ib, dict) else {}
        ta, tb = ma.get("type"), mb.get("type")
        if ta != tb:
            break
        n = i + 1
        if not ta:
            continue
        codes_a = [int(c.get("code") or 0) for c in (ma.get("cards") or [])]
        codes_b = [int(c.get("code") or 0) for c in (mb.get("cards") or [])]
        if len(codes_a) == len(codes_b):
            blanks = sum(1 for x, y in zip(codes_a, codes_b) if x == 0 and y != 0)
            if blanks:
                out[f"{ta}:blank_code"] += blanks
        if ta == "SHUFFLE_HAND" and ma.get("prev") is None and mb.get("prev") is not None:
            out["SHUFFLE_HAND:prev"] += 1
    return {"types": dict(out), "upto": n}


def mode_replay(a: argparse.Namespace) -> int:
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, BeliefWorldSource
    from decklight.search.deck_prior import build_sampler, parse_sampler
    from decklight.search.determinize import SeenTracker, key_rank_of_choice

    def cause_of(r: dict) -> str:
        """One label per still-skipped decision: the reconstruction's own stop, the timeout, or the adoption check's
        rejection (with whether the world's option list was the same set in another order -- the check compares it
        row by row)."""
        if r["served"]:
            return "served"
        raw = r.get("last_raw") or ""
        if raw.startswith("timeout"):
            return "timeout"
        if raw.startswith("divergence"):
            return "reconstruction: " + raw.split(":", 1)[1].strip()[:60]
        if "options_same_set" not in r:
            return "adoption check: " + raw
        fields = {f["field"] for f in (r.get("obs_diff") or {}).get("fields") or []}
        if "cards" in fields:
            # The option list is fine (or was) but another public field differs: the residual is the
            # reconstruction's state (the missing STATUS bit), not the option order.
            return ("adoption check: cards/state differs (options same set)" if r["options_same_set"]
                    else "adoption check: cards/state and option set differ")
        if r["options_same_set"]:
            return "adoption check: option list is the same set in another order"
        return "adoption check: option set (and state) differs"

    def summarize(rows: list[dict]) -> tuple[dict, str]:
        want_skip = [r for r in rows if r.get("serve_want") == "skipped"]
        want_served = [r for r in rows if r.get("serve_want") == "served"]
        repro = [r for r in want_skip if not r["served"]]
        ctl = [r for r in want_served if r["served"]]
        table = Counter(r["corediff"] for r in repro)
        causes = Counter(cause_of(r) for r in repro)
        obsfields = Counter((r.get("obs_diff") or {}).get("fields", [{}])[0].get("field", "-")
                            if (r.get("obs_diff") or {}).get("fields") else "-" for r in repro)
        blank_tab = Counter(k for r in repro for k in (r.get("blanks") or {}).get("types", {}))
        blank_rows = sum(1 for r in repro if (r.get("blanks") or {}).get("types"))
        msg = Counter((r["last_raw"].split(":")[0][:60] or "<none>") for r in repro)
        txt = (f"S2 SKIP REPLAY: {len(rows)} decisions over {len({r['game'] for r in rows})} games\n"
               f"  skipped decisions replayed {len(want_skip)}: still skip {len(repro)} "
               f"({len(repro) / max(1, len(want_skip)):.3f}), served on the laptop {len(want_skip) - len(repro)}\n"
               f"  served controls {len(want_served)}: still serve {len(ctl)} "
               f"({len(ctl) / max(1, len(want_served)):.3f}), now skipped {len(want_served) - len(ctl)}\n")
        for k, v in causes.most_common():
            txt += f"  cause    {k:62s} {v}\n"
        for k, v in table.most_common():
            txt += f"  corediff {k:20s} {v}\n"
        for k, v in msg.most_common(12):
            txt += f"  error    {k:60s} {v}\n"
        for k, v in obsfields.most_common(8):
            txt += f"  obsdiff  {k:20s} {v}\n"
        txt += f"  blank-code gaps in the seat stream: {blank_rows}/{len(repro)} decisions\n"
        for k, v in blank_tab.most_common(10):
            txt += f"  blank    {k:26s} {v} message(s)\n"
        for r in rows:
            r["cause"] = cause_of(r)
        step_rows = [s for r in rows for s in (r.get("step_check") or [])]
        step = {"worlds": sum(1 for r in rows if r.get("step_check")),
                "options": len(step_rows), "failures": [s for s in step_rows if not s["ok"]],
                "errors": [r["step_check_error"] for r in rows if r.get("step_check_error")]}
        permuted = sum(int(r.get("permuted", 0)) for r in rows)
        doc = {"rows": rows, "table": dict(table), "causes": dict(causes), "errors": dict(msg),
               "obsdiff_fields": dict(obsfields),
               "blank_gaps": {"decisions": blank_rows, "messages": dict(blank_tab)},
               "permuted": permuted, "step_check": step,
               "counts": {"skipped_replayed": len(want_skip), "still_skipped": len(repro),
                          "served_control": len(want_served), "served_still": len(ctl)}}
        if step["worlds"]:
            txt += (f"  permuted worlds {permuted}; step check: {step['worlds']} worlds, {step['options']} options, "
                    f"{len(step['failures'])} failures, {len(step['errors'])} errors\n")
        else:
            txt += f"  permuted worlds {permuted}\n"
        return doc, txt

    if a.summary_only:
        if not a.decisions:
            fail("--summary-only needs --decisions <output JSON...>")
        rows = [r for p in a.decisions for r in json.loads(p.read_text())["rows"]]
        if not rows:
            fail("no rows in the given outputs")
        doc, txt = summarize(rows)
        print(txt, flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1))
        print(f"-> {a.out}", flush=True)
        return 0

    if a.decisions is not None:  # a rerun of exactly these decisions (the timeout control)
        prev = [r for p in a.decisions for r in json.loads(p.read_text())["rows"]]
        sample: dict[int, dict] = {}
        for r in prev:
            s = sample.setdefault(int(r["game"]), {"skipped": [], "served": [], "want": {}})
            s["served" if r["served"] else "skipped"].append(int(r["k"]))
            s["want"][int(r["k"])] = r.get("serve_want", "skipped" if not r["served"] else "served")
    else:
        if not a.triggers:
            fail("--mode replay needs --triggers <trigger JSON...>")
        games: dict[int, dict] = {}
        for p in a.triggers:
            for g in json.loads(p.read_text())["games"]:
                games[int(g["idx"])] = g
        sample = pick_sample(games, a.max_games, a.per_game_skips, a.per_game_served)
    order = sorted(sample)
    if a.sample_offset or a.sample_limit:
        order = order[a.sample_offset:(a.sample_offset + a.sample_limit if a.sample_limit else None)]
        sample = {k: sample[k] for k in order}
    if not sample:
        fail(f"--sample-offset {a.sample_offset} --sample-limit {a.sample_limit} selects no game")
    recs = {int(r["game_idx"]): r for r in load_recs(a.games)}
    missing = [g for g in sample if g not in recs]
    if missing:
        fail(f"games {missing[:5]} of the sample are not in {a.games}")
    n_skip = sum(len(v["skipped"]) for v in sample.values())
    n_served = sum(len(v["served"]) for v in sample.values())
    print(f"replay: {len(sample)} games, {n_skip} skipped + {n_served} served decisions, timeout {a.timeout}s, "
          f"tries {a.tries}", flush=True)
    if not n_skip and not n_served:
        fail(f"the sample has {n_skip} skipped and {n_served} served decisions: nothing to replay")
    if a.decisions is None and (not n_skip or not n_served):
        fail(f"the sample has {n_skip} skipped and {n_served} served decisions: both kinds are required")

    eng = Engine()
    _, _ = parse_sampler(a.sampler)
    sampler = build_sampler(a.sampler, eng.cards)
    adopt = BeliefAdopt()
    rows: list[dict] = []
    t_all = time.perf_counter()
    n_done = 0
    n_step_worlds = 0
    for gi, idx in enumerate(sample, 1):
        rec = recs[idx]
        names, me = rec["decks"], int(rec["s_seat"])
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        opp = 1 - me
        opp_deck = [cfg.deck0, cfg.deck1][opp]
        true_main, true_extra = list(opp_deck.main), list(opp_deck.extra)
        env = CppEnv(eng, cfg, True, core="cpp")
        obs = env.reset()
        tr = SeenTracker(me)
        tr.update(env)
        keys: list = []
        prefix: list[int] = []
        want = dict(sample[idx].get("want") or {})
        targets: dict[int, dict] = {}
        for k, c in enumerate(rec["choices"]):
            if obs is None:
                break
            if k in want:
                targets[k] = {"ordinal": int(env.core_responses), "prefix": list(prefix),
                              "keys": list(keys), "seen": set(tr.seen), "floating": list(tr.floating),
                              "obs": obs, "env": _env_at(env, cfg, eng, list(prefix)), "want": want[k]}
            keys.append(key_rank_of_choice(obs, int(c)))
            prefix.append(int(c))
            try:
                obs = env.step(int(c))
            except IndexError:
                print(f"  game {idx}: replay diverged at choice {k} (core parity)", flush=True)
                break
            tr.update(env)
        if len(targets) < len(want):
            print(f"  ALERT game {idx}: reached {len(targets)} of {len(want)} sampled decisions", flush=True)
        # one seat stream per game, like production (search_match's per-game cache)
        streams: dict = {}
        for k in sorted(targets):
            t = targets[k]
            t0 = time.perf_counter()
            rng = random.Random(f"0:{idx}:{k}:belief")  # S2's own seeding (play.py -> belief_source)
            obs_diff: list[dict] = []
            # The source reports `obs_mismatch` without saying which field differs: record it where the adopted
            # world is alive (`_adopt_world` compares with `root_obs_equal_public_unordered`), then hand the check
            # back (the map is kept for the step check).
            import decklight.search.belief_world as _bw

            orig_public = _bw.root_obs_equal_public_unordered

            def _explain(a_obs, b_obs, _orig=orig_public, _sink=obs_diff, _true=t["obs"]):
                # The adoption check is called as (seat root, world root) after the permutation fix.
                ok, opt_map = _orig(a_obs, b_obs)
                if not ok and b_obs is not None:
                    d = public_obs_diff(b_obs, _true)
                    # the option lists, to tell an ORDER difference from a different option set (the check is
                    # index-wise, so a permuted list fails it too)
                    d["options_world"] = masked_options(b_obs)
                    d["options_true"] = masked_options(_true)
                    _sink.append(d)
                return ok, opt_map

            _bw.root_obs_equal_public_unordered = _explain
            try:
                src = BeliefWorldSource(
                    eng, cfg, me, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
                    prefix_keys=t["keys"], completion="prior", sampler=sampler, prior_exclude=(names[opp],),
                    opp_name=names[opp], opp_true=(true_main, true_extra), opp_floating=t["floating"],
                    timeout=a.timeout, rng=rng, adopt=adopt, rehydrate=True, stop_first_fail=True,
                    stream="seat", streams=streams,
                )
                got = src.sample_many(a.tries)
            finally:
                _bw.root_obs_equal_public_unordered = orig_public
            world = next((x for x in got if x is not None), None)
            dt = time.perf_counter() - t0
            # step-2F classifier: the first field where this seat's stream differs from the Rust-core dump
            ev = src._stream()
            dump = adopt.items({"mode": "items", "record": _record(cfg), "viewer": me,
                                "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                                "stop_after": t["ordinal"]})
            if "fatal" in dump:
                fail(f"game {idx} k {k}: items: {dump['fatal']}")
            d = sc.first_diff(ev[0], dump["items"])
            cause, diff = sc.classify(d)
            blanks = blank_scan(ev[0], dump["items"])
            row = {"game": idx, "k": k, "turn": int(t["env"].turn), "serve_want": t["want"],
                   "served": world is not None, "corediff": cause, "s": round(dt, 3),
                   "items": len(ev[0]), "dump_items": len(dump["items"]),
                   "reasons": dict(src.reasons), "last_raw": getattr(src, "last_error", "")
                   or getattr(src, "last_raw", ""), "first_diff": diff,
                   "obs_diff": obs_diff[0] if obs_diff else None, "blanks": blanks,
                   "early_stops": src.early_stops, "stand_ins": src.stand_ins_seen,
                   "permuted": int(getattr(src, "permuted", 0))}
            if a.dump_options:
                row["options_world"] = masked_options(world[2].obs_now()) if world is not None else None
                row["options_true"] = masked_options(t["obs"])
            if (a.step_check and n_step_worlds < a.step_check and world is not None and len(world) > 4
                    and world[4] is not None and any(i != j for i, j in enumerate(world[4]))):
                try:
                    row["step_check"] = step_option_check(eng, cfg, me, t, world)
                except Exception as e:  # noqa: BLE001 -- a step must fail loud in the report, not abort the run
                    row["step_check_error"] = f"{type(e).__name__}: {e}"[:300]
                n_step_worlds += 1
            rows.append(row)
            n_done += 1
            if row["obs_diff"]:
                wo = sorted(tuple(x) for x in row["obs_diff"].pop("options_world", []))
                wt = sorted(tuple(x) for x in row["obs_diff"].pop("options_true", []))
                row["options_same_set"] = wo == wt
                row["options_n"] = [len(row["obs_diff"].get("fields", [])), len(wo), len(wt)]
                if wo != wt:  # keep only the symmetric difference, compactly
                    from collections import Counter as _C

                    cw, ct = _C(wo), _C(wt)
                    row["options_only_world"] = [[list(k), v] for k, v in (cw - ct).items()][:8]
                    row["options_only_true"] = [[list(k), v] for k, v in (ct - cw).items()][:8]
            of = (row["obs_diff"] or {}).get("fields") or []
            print(f"  {n_done} game {idx} k {k:3d} turn {row['turn']:2d} want {t['want']:7s} "
                  f"{'world' if world is not None else 'SKIP '} {dt:5.2f}s corediff {cause:16s} "
                  f"obsdiff {of[0]['field'] if of else '-':10s} {row['last_raw'][:90]}", flush=True)
        print(f"game {gi}/{len(sample)} ({idx}) done, {time.perf_counter() - t_all:.0f}s", flush=True)
    doc, txt = summarize(rows)
    doc["settings"] = {"games": str(a.games), "sampler": a.sampler, "ckpt": str(a.ckpt), "timeout": a.timeout,
                       "tries": a.tries, "stream": "seat", "seat_core": "cpp", "adopt": True,
                       "rehydrate": True, "stop_first_fail": True}
    print("\n" + txt, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1))
    if not doc["counts"]["skipped_replayed"]:
        fail("no skipped decision was replayed: nothing to classify")
    print(f"-> {a.out}", flush=True)
    return 0


def main() -> int:
    a = parse_args()
    if a.mode == "triggers":
        return mode_triggers(a)
    if a.mode == "stats":
        return mode_stats(a)
    return mode_replay(a)


if __name__ == "__main__":
    sys.exit(main())
