#!/usr/bin/env python3
"""Parity dump for the opponent-deck prior (`decklight.search.deck_prior.DeckPrior`).

Writes `data/cache/prior_parity/cases.json`: the loaded pool (names, codes, exact weight bits), then >= 1000 cases
(seed, seen codes, excluded deck names, excluded lists, public sizes) with the expected unnormalised log posterior of
every deck and the picked deck's name. The Rust port (`rust/crates/decklight-search/src/deck_prior.rs`) must reproduce every
number bit for bit; `rust/crates/decklight-search/tests/deck_prior_parity.rs` reads this file.

The seen-code sets come from real games: the dump replays the records of a `search_match` run (the G3 belief run by
default) exactly like `scripts/eval/wsp/prior_smoke.py`, keeps the codes of the opponent's main/extra cards the viewer can
identify (`SeenTracker.seen`, plus the hand's floating codes the Determinizer also passes), and snapshots them after
every decision. Empty sets and sets with a code no pool deck has are added explicitly. Seeds and modes are cycled so
both `cond` arms and every exclude/near-duplicate branch are covered.

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/prior_parity_dump.py \
        --prior data/cache/wsp_prior/public

Exit 2 (ALERT) when no real game replays, fewer than 1000 cases, or the pool is empty.
"""

from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks import load_ydk  # noqa: E402
from decklight.engine.cpp_env import CppEnv  # noqa: E402
from decklight.engine.duel import DuelConfig, Engine  # noqa: E402
from decklight.search.deck_prior import DeckPrior  # noqa: E402
from decklight.search.determinize import SeenTracker  # noqa: E402

DEFAULT_GAMES = ROOT / "runs/wsp-g3-20261122-1255/wsp/ga-belief-mycard-s1"
NO_DECK_CODE = 99999999  # not in any pool deck: a seen copy every candidate misses


def fail(msg: str) -> None:
    print(f"ALERT prior_parity: {msg}", flush=True)
    raise SystemExit(2)


def bits(x: float) -> int:
    """The f64's exact bit pattern (the parity bar: `to_bits`, not a decimal round trip)."""
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def records(games: Path, max_games: int):
    n = 0
    for f in sorted(games.glob("games-*.jsonl")):
        if n >= max_games:
            return
        for line in f.read_text().splitlines():
            if n >= max_games:
                return
            yield json.loads(line)
            n += 1


def opponent_known(env: CppEnv, tr: SeenTracker, opp: int) -> list[int]:
    """Codes of the opponent's cards the viewer has seen (the Determinizer's `kept` codes, before slot splitting)."""
    cards = env.cards()
    out = []
    for i in range(len(cards["code"])):
        if int(cards["player"][i]) == opp and int(cards["code"][i]) and int(cards["cardid"][i]) in tr.seen:
            out.append(int(cards["code"][i]))
    return out


def collect_seen(args, engine: Engine) -> tuple[list[tuple[list[int], list[int], list[int], str]], int]:
    """(seen codes, true main, true extra, opponent deck name) from real games, one snapshot per decision."""
    name_to_path: dict[str, Path] = {}
    for d in args.dirs:
        for f in sorted(Path(d).glob("*.ydk")):
            name_to_path[f.stem] = f
    out: list[tuple[list[int], list[int], list[int], str]] = []
    skipped = 0
    n_games = 0
    for rec in records(args.games, args.max_games):
        names = [str(x) for x in rec["decks"]]
        me = int(rec["s_seat"])
        opp = 1 - me
        if names[0] not in name_to_path or names[1] not in name_to_path:
            skipped += 1
            continue
        cfg = DuelConfig(load_ydk(name_to_path[names[0]]), load_ydk(name_to_path[names[1]]),
                         seed=int(rec["seed"]))
        env = CppEnv(engine, cfg, True)
        obs = env.reset()
        tr = SeenTracker(me)
        tr.update(env)
        main = list(cfg.main_of(opp))
        extra = list((cfg.deck0 if opp == 0 else cfg.deck1).extra)
        name = names[opp]
        n_games += 1
        # The root snapshot plus one after every step (the seen set is what the next decision's proposal passes).
        out.append((opponent_known(env, tr, opp) + list(tr.floating), main, extra, name))
        for c in rec["choices"]:
            if obs is None:
                break
            try:
                obs = env.step(int(c))
            except Exception as e:  # a replay that diverges is this dump's problem, not the prior's
                print(f"  game {rec['game_idx']}: replay stopped at step {len(out)}: {type(e).__name__}: {e}",
                      flush=True)
                break
            if obs is None:
                break
            tr.update(env)
            out.append((opponent_known(env, tr, opp) + list(tr.floating), main, extra, name))
        if n_games % 10 == 0:
            print(f"  replayed {n_games} games ({len(out)} seen sets)", flush=True)
    return out, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, default=DEFAULT_GAMES)
    ap.add_argument("--max-games", type=int, default=40, help="records to replay (kept small: < 5 min)")
    ap.add_argument("--prior", required=True,
                    help="comma-separated .ydk directories (the pool; no default, so no run silently reads another "
                         "unit's prior)")
    ap.add_argument("--n-cases", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data/cache/prior_parity/cases.json")
    args = ap.parse_args()
    args.dirs = [Path(x) for x in args.prior.split(",") if x]

    if not args.games.is_dir():
        fail(f"games dir {args.games} does not exist; pass --games <search_match games dir>")
    if args.n_cases < 1000:
        fail(f"--n-cases {args.n_cases} < 1000: the gate needs at least 1000 cases")

    print(f"prior_parity: replaying {args.games} (max {args.max_games} records)", flush=True)
    engine = Engine()
    prior = DeckPrior.from_dirs(args.dirs, known=engine.cards, cond=True, eps=0.02)
    if not prior.decks:
        fail("the pool is empty")
    print(f"prior_parity: {len(prior.decks)} decks, {len(prior.dropped)} dropped (unknown cards)", flush=True)

    seen_sets, skipped = collect_seen(args, engine)
    if not seen_sets:
        fail(f"no real game could be replayed from {args.games}; check the deck names and the seed")
    # Deduplicate (many steps repeat a set) but keep the game's true list and opponent name.
    uniq: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], str], None] = {}
    for seen, main, extra, name in seen_sets:
        uniq[(tuple(seen), tuple(main), tuple(extra), name)] = None
    sets = [(list(s), list(m), list(x), n) for (s, m, x, n) in uniq]
    print(f"prior_parity: {len(sets)} distinct seen sets from {len(seen_sets)} snapshots "
          f"({skipped} records skipped: deck not in the pool)", flush=True)

    # Explicit edge sets: empty, no-deck code, and a complete list (match the deck exactly).
    full = prior.decks[0]
    sets.append(([], list(full.main), list(full.extra), full.name))
    sets.append(([NO_DECK_CODE], list(full.main), list(full.extra), full.name))
    sets.append(([NO_DECK_CODE, NO_DECK_CODE + 1, 12345678], [], [], full.name))
    sets.append((list(full.main) + list(full.extra), list(full.main), list(full.extra), full.name))

    names = [d.name for d in prior.decks]
    blind = DeckPrior(prior.decks, cond=False, eps=0.02)  # same pool, the --prior-cond 0 arm
    cases = []
    for i in range(args.n_cases):
        seen, main, extra, name = sets[i % len(sets)]
        seed = args.seed * 1_000_003 + i
        cond = i % 7 != 0  # every 7th case the blind arm
        # Cycle the exclude modes: none, the true deck's name, another deck's name.
        mode = i % 3
        exclude = [] if mode == 0 else [name] if mode == 1 else [names[(i + 1) % len(names)]]
        # Cycle the excluded-list modes: none, the true list (the near-duplicate path), an unrelated list.
        lmode = (i // 3) % 3
        exclude_lists = [] if lmode == 0 else [main + extra] if lmode == 1 else [list(prior.decks[(i + 2) % len(names)].main)
                                                                                  + list(prior.decks[(i + 2) % len(names)].extra)]
        sizes = [len(main), len(extra)]
        p = prior if cond else blind
        lw = p.log_weights(seen, frozenset(exclude), [tuple(x) for x in exclude_lists])
        picked = p.pick(random.Random(seed), seen, frozenset(exclude), [tuple(x) for x in exclude_lists],
                        sizes=(sizes[0], sizes[1]))
        cases.append({
            "seed": seed,
            "cond": cond,
            "seen": seen,
            "exclude": exclude,
            "exclude_lists": exclude_lists,
            "sizes": sizes,
            "log_bits": [bits(x) for x in lw],
            "pick": picked.name,
        })
        if (i + 1) % 200 == 0:
            print(f"  cases {i + 1}/{args.n_cases}", flush=True)

    if len(cases) < 1000:
        fail(f"only {len(cases)} cases: the gate needs at least 1000")
    doc = {
        "dirs": [str(d) for d in args.dirs],
        "eps": 0.02,
        "seen_sets_from_games": len(seen_sets),
        "decks": [{"name": d.name, "main": list(d.main), "extra": list(d.extra), "weight_bits": bits(d.weight)}
                  for d in prior.decks],
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, separators=(",", ":")))
    print(f"prior_parity: wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB): "
          f"decks={len(prior.decks)} cases={len(cases)} seen_sets={len(seen_sets)} "
          f"empty_sets={sum(1 for c in cases if not c['seen'])} blind={sum(1 for c in cases if not c['cond'])} "
          f"excluded_lists={sum(1 for c in cases if c['exclude_lists'])}", flush=True)


if __name__ == "__main__":
    main()
