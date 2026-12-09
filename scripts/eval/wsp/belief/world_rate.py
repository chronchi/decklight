#!/usr/bin/env python3
"""World replayability of opponent-deck samplers, offline (no search, no policy, no value; NOTEBOOK 2026-11-21 reading x).

E1 showed that what a world sampler needs is not fill (true cards per hidden slot) but worlds the public replay
accepts. The embedding guesser filled more true cards than the MyCard prior, yet skipped 52% of searches against
35%. This harness measures that property directly. Logged games (`search_match.py` games-*.jsonl) are replayed to
the searcher's own decisions (turn >= 2, >= 2 legal options, drawn from the replay itself, not from the search log,
which lacks the skipped decisions; seeded per game, identical for every sampler).
At each one the honest Determinizer (public replay) is asked for `--samples` worlds of `--tries` proposals each,
exactly as the product search does. Per sampler:
- skip: share of decisions with no accepted world (the search would play raw there);
- accept: accepted / proposals;
- fill: in accepted worlds, the share of the opponent's list (main + extra, as a multiset) that matches the true list;
- s/decision: wall time of the world sampling.

    python -u scripts/eval/wsp/belief/world_rate.py --games runs/<e1>/wsp/ga-pubv --n 300 --workers 46 \\
        --sampler true: --sampler mycard:prior=data/cache/wsp_prior/product\\;decks/gauntlet \\
        --sampler guess:guess=data/cache/wsp_guess/final.pt,temp=3 \\
        --sampler mixc2:guess=data/cache/wsp_guess/final.pt,temp=3,knn=data/cache/wsp_guess/knn_pool.npz,mix=cov2 \\
        --sampler pool:lists=data/cache/wsp_guess/knn_pool.npz,weighted=0 \\
        --sampler fullw:lists=data/cache/wsp_guess/corpus_pool.npz,wpow=0.5 \\
        --sampler either:lists=data/cache/wsp_guess/corpus_pool.npz,guess=data/cache/wsp_guess/final.pt,temp=1,share=0.5 \\
        --out runs/<name>/world_rate.jsonl

Exit 2: no decisions selected, or a sampler with 0 proposals (it never ran).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

_STATE: dict = {}


def parse_sampler(spec: str) -> tuple[str, dict]:
    """The syntax and the keys are deck_prior's (ONE parser: search_match --opp-sampler uses the same)."""
    from decklight.search.deck_prior import parse_sampler as _parse

    try:
        return _parse(spec)
    except ValueError as e:
        raise SystemExit(f"world_rate: {e}") from None


def _init(samplers: list, deck_dir: str) -> None:
    from decklight.engine.duel import Engine
    from decklight.search.deck_prior import build_sampler

    eng = Engine()
    priors = {}
    for name, spec in samplers:  # a sampler with no key builds None: the true decklist
        priors[name] = build_sampler(spec, eng.cards)
    _STATE.update(eng=eng, priors=priors, samplers=samplers, deck_dir=Path(deck_dir))


def run_one(job: tuple) -> list[dict]:
    """One game, its chosen decisions: replay once, and at each decision try every sampler."""
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice

    rec, per_game, seed, samples, tries, root_reshuffle = job
    eng, priors, deck_dir = _STATE["eng"], _STATE["priors"], _STATE["deck_dir"]
    names, me = rec["decks"], int(rec["s_seat"])
    cfg = DuelConfig(load_ydk(deck_dir / f"{names[0]}.ydk"), load_ydk(deck_dir / f"{names[1]}.ydk"), seed=int(rec["seed"]))
    true_opp = Counter(list(cfg.main_of(1 - me)) + list((cfg.deck1 if me == 0 else cfg.deck0).extra))
    # pass 1: the searcher's eligible decisions (turn >= 2, >= 2 legal options)
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    elig = []
    for i, c in enumerate(rec["choices"]):
        if obs is None:
            break
        if int(env.player) == me and int(obs["global"][2]) >= 2 and int(obs["action_mask"].sum()) >= 2:
            elig.append(i)
        obs = env.step(int(c))
    ks = sorted(random.Random(f"{seed}:{rec['seed']}:{rec['game_idx']}").sample(elig, min(per_game, len(elig))))
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(me)
    tr.update(env)
    prefix, keys, out, want = [], [], [], set(ks)
    for i, c in enumerate(rec["choices"]):
        if obs is None or not want:
            break
        if i in want:
            want.discard(i)
            for name, _ in _STATE["samplers"]:
                pr = priors[name]
                dk = {"public_replay": True}
                if root_reshuffle:
                    dk["root_reshuffle"] = True
                if pr is not None:
                    dk.update(opp_prior=pr, prior_exclude=frozenset({names[1 - me]}))
                det = Determinizer(eng, cfg, True, me, list(prefix), set(tr.seen), obs,
                                   random.Random(f"{rec['seed']}:{i}:{name}"), prefix_keys=list(keys), tries=tries,
                                   opp_floating=list(tr.floating), **dk)
                t0 = time.perf_counter()
                got = [w for w in det.sample_many(samples) if w is not None]
                fills = []
                for w in got:  # (world[, env][, root seed]): the config is always index 0
                    wd = w[0].deck1 if me == 0 else w[0].deck0
                    wl = Counter(list(wd.main) + list(wd.extra))
                    fills.append(sum((wl & true_opp).values()) / max(1, sum(wl.values())))
                out.append({"sampler": name, "game": int(rec["game_idx"]), "k": i, "worlds": len(got),
                            "proposals": det.proposals, "accepted": det.accepted,
                            "fill": sum(fills) / len(fills) if fills else None,
                            "s": round(time.perf_counter() - t0, 3), "reasons": dict(det.reasons)})
        keys.append(key_rank_of_choice(obs, int(c)))
        prefix.append(int(c))
        obs = env.step(int(c))
        tr.update(env)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--sampler", action="append", required=True, help="name:key=val,... (see the docstring)")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--n", type=int, default=300, help="decisions (spread over games)")
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--tries", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root-reshuffle", action="store_true",
                    help="Determinizer root_reshuffle: accepted worlds get their own deck order and duel RNG")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    samplers = [(parse_sampler(s)[0], s) for s in a.sampler]  # (name, spec): deck_prior.build_sampler takes the spec
    recs = [json.loads(x) for f in sorted(a.games.glob("games-*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    rng = random.Random(a.seed)
    rng.shuffle(recs)
    jobs, n = [], 0
    for r in recs:
        jobs.append((r, a.per_game, a.seed, a.samples, a.tries, a.root_reshuffle))
        n += a.per_game
        if n >= a.n:
            break
    if not jobs:
        print("ALERT world_rate: no decisions selected", flush=True)
        return 2
    print(f"world_rate: <= {n} decisions in {len(jobs)} games, samplers {[s for s, _ in samplers]}, "
          f"{a.samples} worlds x {a.tries} tries, {a.workers} workers, root_reshuffle={a.root_reshuffle}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # build every sampler once here first: a worker whose initializer raises is respawned forever by Pool (a silent
    # hang at full CPU, wsp-worldrate-20261121-0755: no scipy on the box), so a broken sampler must fail loud here
    try:
        _init(samplers, str(a.deck_dir))
    except Exception as e:  # noqa: BLE001
        print(f"ALERT world_rate: sampler setup failed: {type(e).__name__}: {e}", flush=True)
        return 2
    rows = []
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(samplers, str(a.deck_dir))) as pool, a.out.open("w") as f:
        for i, got in enumerate(pool.imap_unordered(run_one, jobs), 1):
            for row in got:
                rows.append(row)
                f.write(json.dumps(row) + "\n")
            # every ~2% (and the first game): a stall shows within a couple of games, not after 10% of the run
            if i == 1 or i % max(1, len(jobs) // 50) == 0 or i == len(jobs):
                print(f"world_rate {i}/{len(jobs)} games ({time.time() - t0:.0f} s)", flush=True)
    rc = 0
    print("sampler   n   skip  accept  fill   s/decision", flush=True)
    for name, _ in samplers:
        rs = [r for r in rows if r["sampler"] == name]
        prop = sum(r["proposals"] for r in rs)
        if not rs or prop == 0:
            print(f"ALERT world_rate: sampler {name} made 0 proposals", flush=True)
            rc = 2
            continue
        fl = [r["fill"] for r in rs if r["fill"] is not None]
        reasons = Counter()
        for r in rs:
            reasons.update(r["reasons"])
        print(f"RATE {name:8s} {len(rs):4d} {sum(r['worlds'] == 0 for r in rs) / len(rs):.3f} "
              f"{sum(r['accepted'] for r in rs) / prop:.3f}  {sum(fl) / max(1, len(fl)):.3f}  "
              f"{sum(r['s'] for r in rs) / len(rs):.2f}  rejections {dict(reasons.most_common(4))}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
