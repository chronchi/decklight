#!/usr/bin/env python3
"""Engine-only smoke for the opponent-deck prior (wsp plan E0): honest worlds per arm on logged searched decisions.

For N searched decisions of a search_match games dir, replay to the decision and draw `--worlds` honest worlds with
each arm: `true` (today: the opponent's true list), `prior` (the --prior dir + gauntlet lists, conditioned on seen cards, the
true list and its name excluded), `mycard` (the --prior dir only, conditioned), `blind` (the --prior dir +
gauntlet, not conditioned). Reports per arm: accepted worlds per decision, rejection reasons, and how far the worlds' opponent lists
are from the true one (share of the opponent's hidden slots whose code differs from the true code). No model is
loaded (laptop-safe). Exit 2 (ALERT) when an arm accepts 0 worlds overall, or a prior arm ever rebuilds the true list.

    taskset -c 0-1 python -u scripts/eval/wsp/prior_smoke.py --games runs/wsp-search-20261120-1848/wsp/ga \
        --prior data/cache/wsp_prior/public --n 10
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks import load_ydk  # noqa: E402
from decklight.engine.cpp_env import CppEnv  # noqa: E402
from decklight.engine.duel import DuelConfig, Engine  # noqa: E402
from decklight.search.deck_prior import DeckPrior  # noqa: E402
from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice  # noqa: E402


def fail(msg: str) -> None:
    print(f"ALERT prior_smoke: {msg}", flush=True)
    raise SystemExit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--tries", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", type=int, default=0, choices=(0, 1), help="mask_hidden_opp on every arm")
    ap.add_argument("--public", type=int, default=0, choices=(0, 1), help="public_replay on every arm")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--prior", type=Path, required=True,
                    help="the .ydk dir of the prior under test (no default: pass the unit)")
    args = ap.parse_args()

    engine = Engine()
    arms = {
        "true": None,
        "prior": DeckPrior.from_dirs([args.prior, args.deck_dir], known=engine.cards),
        "mycard": DeckPrior.from_dirs([args.prior], known=engine.cards),
        "blind": DeckPrior.from_dirs([args.prior, args.deck_dir], known=engine.cards, cond=False),
    }
    for name, p in arms.items():
        if p is not None:
            print(f"arm {name}: {len(p.decks)} lists, {len(p.dropped)} dropped (unknown cards)", flush=True)
    items = []
    for f in sorted(args.games.glob("games-*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            items += [(r, int(e["k"])) for e in r.get("search", []) if int(e["turn"]) >= 2]
    random.Random(args.seed).shuffle(items)
    items = items[: args.n]
    if not items:
        fail(f"no searched decisions in {args.games}")
    stats = {a: {"acc": 0, "props": 0, "reasons": Counter(), "diff": [], "true_rebuilt": 0, "sec": 0.0} for a in arms}
    for i, (rec, k) in enumerate(items):
        names, me = rec["decks"], int(rec["s_seat"])
        cfg = DuelConfig(load_ydk(args.deck_dir / f"{names[0]}.ydk"), load_ydk(args.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        env = CppEnv(engine, cfg, True)
        obs = env.reset()
        tr = SeenTracker(me)
        tr.update(env)
        keys = []
        for c in rec["choices"][:k]:
            keys.append(key_rank_of_choice(obs, int(c)))
            obs = env.step(int(c))
            tr.update(env)
        if obs is None or int(env.player) != me:
            fail(f"game {rec['game_idx']}: replay does not reach S's decision {k}")
        opp = 1 - me
        true_list = sorted(list(cfg.main_of(opp)) + list((cfg.deck0 if opp == 0 else cfg.deck1).extra))
        for arm, prior in arms.items():
            det = Determinizer(engine, cfg, True, me, rec["choices"][:k], tr.seen, obs,
                               random.Random(f"{args.seed}:{rec['game_idx']}:{k}:{arm}"), prefix_keys=keys,
                               tries=args.tries, opp_prior=prior, prior_exclude=frozenset({names[opp]}),
                               mask_hidden_opp=bool(args.mask), public_replay=bool(args.public))
            hidden = det._hidden_slots(opp)
            st = stats[arm]
            for _ in range(args.worlds):
                got = det.sample()
                if got is None:
                    continue
                world = got[0]
                wd = world.deck0 if opp == 0 else world.deck1
                if prior is not None and sorted(list(wd.main) + list(wd.extra)) == true_list:
                    st["true_rebuilt"] += 1
                if hidden:
                    st["diff"].append(sum(wd.main[s] != det.true_main[opp][s] for s in hidden) / len(hidden))
            st["acc"] += det.accepted
            st["props"] += det.proposals
            st["sec"] += det.seconds
            st["reasons"].update({r: n for r, n in det.reasons.items() if n})
        print(f"{i + 1}/{len(items)} game {rec['game_idx']} k {k} turn {obs['global'][2]}: "
              + ", ".join(f"{a} {stats[a]['acc']}" for a in arms), flush=True)
    print("arm      worlds/decision  accept   diff(hidden)  s/world  reasons", flush=True)
    for arm, st in stats.items():
        d = sum(st["diff"]) / len(st["diff"]) if st["diff"] else float("nan")
        print(f"{arm:8s} {st['acc'] / len(items):6.2f}/{args.worlds}   {st['acc'] / max(st['props'], 1):.3f}   "
              f"{d:.3f}        {st['sec'] / max(st['props'], 1):.3f}  {dict(st['reasons'])}", flush=True)
        if st["acc"] == 0:
            fail(f"arm {arm}: 0 worlds accepted")
        if st["true_rebuilt"]:
            fail(f"arm {arm}: rebuilt the opponent's true list {st['true_rebuilt']} times")
    for arm in ("prior", "mycard"):
        print(f"{arm} picks: {arms[arm].picks.most_common(6)}", flush=True)


if __name__ == "__main__":
    main()
