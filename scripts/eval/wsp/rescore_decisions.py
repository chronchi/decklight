#!/usr/bin/env python3
"""Re-run the live search at logged searched decisions under a named variant (wsp plan E0/E1).

For each selected decision of a `search_match.py` games dir, the game is replayed to decision k (the logged choices,
verbatim) and `search_game_gen` (the live search path, unchanged) searches that one decision with this run's
settings, then stops. With the same settings as the logged run (V0), the result should reproduce the logged choice:
`--summarize` reports the reproduction rate, which is the E0 gate (>= 0.90 of non-tied decisions).

Selection (identical in every proc and every variant, so variants pair on the same decisions): `--n-random` searched
decisions drawn with `--seed`, plus every logged decisive one (ho gap/se >= `--decisive-z`) when `--decisive 1`.

    python -u scripts/eval/wsp/rescore_decisions.py --games runs/wsp-search-20261120-1848/wsp/ga --tag V0 \\
        --ckpt data/cache/wsp_tw40/best.pt --value data/cache/value_p2/best.pt \\
        --honest 1 --det-tries 32 --det-fallback skip --horizon 1 --k 4 --samples 4 --conf-skip 0.9 --ho 1 \\
        --n-random 1500 --decisive 1 --out runs/<name>/rescore/V0.jsonl --nproc 46 --proc 0
    python scripts/eval/wsp/rescore_decisions.py --summarize --out runs/<name>/rescore/V0.jsonl --games <same>

Variants: any search flag below (--k, --samples, --horizon, --value, --honest, --opp-deck-prior, --prior-cond ...).
Exit 2 (ALERT): no decisions selected, 0 decisions re-scored, or a replay that does not reach the logged decision.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))


def fail(msg: str) -> None:
    print(f"ALERT rescore_decisions: {msg}", flush=True)
    raise SystemExit(2)


def load_items(games: Path) -> tuple[dict, list[tuple[int, int]]]:
    recs, items = {}, []
    for f in sorted(games.glob("games-*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            recs[int(r["game_idx"])] = r
            for e in r.get("search", []):
                items.append((int(r["game_idx"]), int(e["k"])))
    return recs, items


def is_decisive(e: dict, z: float) -> bool:
    h = e.get("ho") or {}
    se, gap = h.get("se"), h.get("gap")
    return (int(e["chosen"]) != int(e["played"]) and se is not None and gap is not None and se > 0
            and gap / se >= z)


def select(recs: dict, items: list, n_random: int, decisive: bool, z: float, seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    pool = sorted(items)
    rng.shuffle(pool)
    out = pool[:n_random]
    if decisive:
        have = set(out)
        for gi, k in sorted(items):
            e = next(x for x in recs[gi]["search"] if int(x["k"]) == k)
            if is_decisive(e, z) and (gi, k) not in have:
                out.append((gi, k))
    return out


def summarize(out: Path, games: Path, z: float) -> None:
    rows = [json.loads(x) for f in sorted(out.parent.glob(f"{out.stem}-*.jsonl")) for x in f.read_text().splitlines()]
    if not rows:
        fail(f"no rows in {out.parent}/{out.stem}-*.jsonl")
    recs, _ = load_items(games)
    ok = [r for r in rows if r.get("status") == "searched"]
    same_pick = same_choice = n_cmp = 0
    for r in ok:
        e = next(x for x in recs[r["game_idx"]]["search"] if int(x["k"]) == r["k"])
        n_cmp += 1
        same_pick += int(r["played"]) == int(e["played"])
        same_choice += int(r["chosen"]) == int(e["chosen"])
    stat = {}
    for r in rows:
        stat[r["status"]] = stat.get(r["status"], 0) + 1
    summ = {"tag": rows[0].get("tag"), "rows": len(rows), "status": stat,
            "pick_reproduced": round(same_pick / max(n_cmp, 1), 4),
            "choice_same_as_log": round(same_choice / max(n_cmp, 1), 4),
            "override_rate": round(sum(int(r["chosen"]) != int(r["played"]) for r in ok) / max(len(ok), 1), 4),
            "det_accept_rate": round(sum(r["det_accepted"] for r in rows) / max(sum(r["det_proposals"] for r in rows), 1),
                                     4),
            "sec_per_decision": round(float(np.mean([r["sec"] for r in rows])), 2)}
    out.with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True, help="search_match games dir (games-*.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="V0", help="variant name written into every row")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--n-random", type=int, default=1500)
    ap.add_argument("--decisive", type=int, default=1, choices=(0, 1))
    ap.add_argument("--decisive-z", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N selected decisions (0 = all)")
    ap.add_argument("--seed", type=int, default=0, help="selection seed (not the search seed)")
    ap.add_argument("--search-seed", type=int, default=0, help="WindowSearch seed (the logged run used --seed 0)")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--value", type=Path)
    ap.add_argument("--value-observable", type=int, default=0,
                    help="1: feed --value obs_history instead of the private decision history (wsp review F1)")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--conf-skip", type=float, default=0.9)
    ap.add_argument("--honest", type=int, default=1, choices=(0, 1))
    ap.add_argument("--det-tries", type=int, default=32)
    ap.add_argument("--det-fallback", default="skip", choices=("true", "skip"))
    ap.add_argument("--ho", type=int, default=1, choices=(0, 1))
    ap.add_argument("--ho-z", type=float, default=2.0)
    ap.add_argument("--ho-min-gap", type=float, default=0.05)
    ap.add_argument("--ho-s-max", type=int, default=8)
    ap.add_argument("--ho-step", type=int, default=4)
    ap.add_argument("--opp-deck-prior", default="", help="comma-separated .ydk dirs (see search_match.py)")
    ap.add_argument("--prior-cond", type=int, default=1, choices=(0, 1))
    ap.add_argument("--prior-eps", type=float, default=0.02)
    ap.add_argument("--det-mask-opp", type=int, default=0, choices=(0, 1), help="see search_match.py")
    ap.add_argument("--det-public", type=int, default=0, choices=(0, 1), help="see search_match.py")
    ap.add_argument("--opp-guess-mode", default="ind", choices=("ind", "ar"),
                    help="--opp-guess sampler: independent draws or autoregressive completion")
    ap.add_argument("--opp-guess-knn", default="",
                    help="--opp-guess + corpus kNN mixture: a train_deck_guess.py --dump-knn pool (.npz)")
    ap.add_argument("--opp-guess-mix", default="none", choices=("none", "half", "cov", "cov2"),
                    help="kNN weight in the mixture (cov = coverage of the seen cards by the best list)")
    ap.add_argument("--opp-guess-temp", type=float, default=1.0,
                    help="--opp-guess sampling temperature (weights P^t; t from the guesser run's val-picked GATE line)")
    ap.add_argument("--opp-guess", default="", help="deck guesser checkpoint (see search_match.py)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--proc", type=int, default=0)
    args = ap.parse_args()

    if args.summarize:
        summarize(args.out, args.games, args.decisive_z)
        return
    if args.ckpt is None or args.value is None:
        fail("--ckpt and --value are required")

    recs, items = load_items(args.games)
    sel = select(recs, items, args.n_random, bool(args.decisive), args.decisive_z, args.seed)
    if args.limit:
        sel = sel[: args.limit]
    if not sel:
        fail(f"no searched decisions selected in {args.games}")
    mine = sel[args.proc :: args.nproc]
    print(f"rescore {args.tag}: {len(sel)} decisions selected, {len(mine)} in proc {args.proc}", flush=True)

    from decklight.decks import load_ydk
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.eval.bc_policy import BCPolicy
    from decklight.eval.value import ValueNet
    from decklight.search.honest import HonestRule
    from decklight.search.play import argmax_select, search_game_gen
    from decklight.search.turn1 import _batch, drive_many
    from decklight.search.window import WindowSearch

    engine = Engine()
    prior = None
    if (args.det_public or args.opp_guess) and not args.honest:
        fail("--det-public / --opp-guess need --honest 1")
    if args.opp_guess and args.opp_deck_prior:
        fail("--opp-guess and --opp-deck-prior are exclusive")
    if args.opp_guess:
        from decklight.search.deck_prior import GuesserPrior

        if bool(args.opp_guess_knn) != (args.opp_guess_mix != "none"):
            fail("--opp-guess-knn and --opp-guess-mix go together")
        prior = GuesserPrior.load(args.opp_guess, engine.cards, temp=args.opp_guess_temp, mode=args.opp_guess_mode,
                                  knn=args.opp_guess_knn or None, mix=args.opp_guess_mix)
    if args.opp_deck_prior:
        if not args.honest:
            fail("--opp-deck-prior needs --honest 1")
        from decklight.search.deck_prior import DeckPrior

        prior = DeckPrior.from_dirs([Path(x) for x in args.opp_deck_prior.split(",")], known=engine.cards,
                                    cond=bool(args.prior_cond), eps=args.prior_eps)
        print(f"opp deck prior: {len(prior.decks)} lists ({len(prior.dropped)} dropped), cond {args.prior_cond}",
              flush=True)
    pol = BCPolicy(args.ckpt, args.emb, threads=1, device=args.device, batch=args.batch)
    value = ValueNet(args.value, args.emb, device=args.device, batch=args.batch,
                     observable=bool(args.value_observable)).values
    ho = (HonestRule(z=args.ho_z, min_gap=args.ho_min_gap, s_max=args.ho_s_max, step=args.ho_step)
          if args.ho else None)

    def forward(obs_list):
        return np.concatenate([pol.logits(_batch(obs_list[i : i + args.batch]))
                               for i in range(0, len(obs_list), args.batch)])

    def never(buf):
        raise AssertionError("unused")

    t_start: dict = {}

    def job(gi: int, k: int):
        rec = recs[gi]
        names, s_seat = rec["decks"], int(rec["s_seat"])
        cfg = DuelConfig(load_ydk(args.deck_dir / f"{names[0]}.ydk"), load_ydk(args.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        ws = WindowSearch(engine, never, k=args.k, horizon=args.horizon, samples=args.samples,
                          rollout_temp=args.rollout_temp, batch=args.batch, seed=args.search_seed, value=value)
        dk = {} if prior is None else {"opp_prior": prior, "prior_exclude": frozenset({names[1 - s_seat]})}
        if args.det_mask_opp:
            dk["mask_hidden_opp"] = True
        if args.det_public:
            dk["public_replay"] = True
        t_start[(gi, k)] = time.perf_counter()
        return search_game_gen(engine, cfg, ws, s_seat, argmax_select, game_seed=gi, conf_skip=args.conf_skip,
                               own_frac=1.0, honest=bool(args.honest), det_tries=args.det_tries,
                               det_fallback=args.det_fallback, prefix=[int(c) for c in rec["choices"][:k]],
                               max_decisions=k + 1, guard_mode="per_seat", unguarded_seat=1 - s_seat, ho=ho,
                               det_kwargs=dk or None)

    path = args.out.parent / f"{args.out.stem}-{args.proc}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_done = 0
    with path.open("w") as f:
        for (gi, k), res in drive_many((((gi, k), job(gi, k)) for gi, k in mine), forward, args.width):
            n_done += 1
            row = {"tag": args.tag, "game_idx": gi, "k": k, "det_proposals": res.det_proposals,
                   "det_accepted": res.det_accepted, "sec": round(time.perf_counter() - t_start[(gi, k)], 2)}
            if len(res.choices) != k + 1 and not res.log:
                fail(f"game {gi}: replay stopped at {len(res.choices)} before decision {k}")
            e = next((x for x in res.log if int(x["k"]) == k), None)
            if e is None:
                row["status"] = "skipped" if res.det_skipped else "not_searched"
                row["played"] = row["chosen"] = int(res.choices[k]) if len(res.choices) > k else -1
            else:
                row.update(status="searched", cands=e["cands"], scores=e["scores"], samples=e["samples"],
                           chosen=e["chosen"], played=e["played"], ho=e.get("ho"))
                n_ok += 1
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n_done % 25 == 0 or n_done == len(mine):
                print(f"rescore {args.tag} proc {args.proc}: {n_done}/{len(mine)} ({n_ok} searched)", flush=True)
    if prior is not None:
        print(f"prior picks: {prior.picks.most_common(10)}", flush=True)
    if n_ok == 0:
        fail(f"0 of {len(mine)} decisions re-scored")


if __name__ == "__main__":
    main()
