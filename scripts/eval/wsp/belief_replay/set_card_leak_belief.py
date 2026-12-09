#!/usr/bin/env python3
"""Does a belief-replay world know which card the opponent Set? (step 5, leak audit)

`scripts/eval/audit/set_card_leak.py`'s measurement on `search/belief_world.BeliefWorldSource` instead of
the Determinizer: at decisions where the opponent has a face-down MZONE/SZONE card that `me` once
knew in hand ("once-known") and one it never knew ("control"), how often does a world's card in that
zone carry the true code? The reconstruction sees only `me`'s stream, so a once-known card should be
true; a control zone that comes out true far above chance means something carries the identity that
should not (this audit found the true seed did, for the Determinizer).

    YGO_CORE=rust PYTHONPATH=src .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/set_card_leak_belief.py --games data/cache/wsp_qdata/pub --n 20 --adopt \\
        --completion true --out runs/wsp-belief-replay/set-leak-belief.jsonl

With the true list (the control) a fair fill should hit the true hidden code sometimes, as the
Determinizer's does (0.21-0.33). The reconstruction fills every never-revealed hidden card of a known
kind from `Completion::stand_ins`; the author's default there is effect-less stand-ins (so their
identity can never change the duel), which made the control a structural 0. Production therefore
keeps those stand-ins and *rehydrates* the world after the consistent reconstruction (`--rehydrate
on`, STEER 2): each never-identified face-down card is exchanged with a real card of the
completion's list that fits the same need. `--rehydrate off` measures the stand-ins' structural 0;
`--stand-ins list` (a diagnostic, off by default here) fills with the list *during* the
reconstruction, which makes a once-known game's prefix replay diverge (0 worlds).

Exit 2: no once-known face-down card decision.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from decklight.engine import constants as C  # noqa: E402

HAND, MZONE, SZONE = C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--n", type=int, default=20, help="decisions with a once-known face-down card")
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--completion", choices=["true", "prior"], default="true",
                    help="opponent decklist for the fill: the true list (leak control) or the MyCard prior")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet",
                    help="the prior sampler (with --completion prior)")
    ap.add_argument("--stand-ins", choices=["vanilla", "list"], default="list",
                    help="hidden cards of a known kind: the author's effect-less stand-ins (vanilla) or "
                         "the completion's own cards (list; the audit's chance-level control)")
    ap.add_argument("--rehydrate", choices=["on", "off"], default="on",
                    help="adopted worlds: after the reconstruction, exchange each never-identified "
                         "face-down card with a real card of the completion's list that fits the same "
                         "need (STEER 2; on = production). off = the structural zero of the stand-ins")
    ap.add_argument("--timeout", type=float, default=30.0, help="per reconstruction, seconds")
    ap.add_argument("--bridge", type=Path, default=None)
    ap.add_argument("--adopt", action="store_true",
                    help="in-process reconstruction: adopt the duel it built (no response-trace replay)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.belief_world import BeliefAdopt, BeliefBridge, BeliefWorldSource
    from decklight.search.deck_prior import build_sampler
    from decklight.search.determinize import SeenTracker, key_rank_of_choice

    eng = Engine()
    bridge = BeliefBridge(a.bridge)
    adopt = BeliefAdopt() if a.adopt else None
    prior = build_sampler(a.sampler, eng.cards) if a.completion == "prior" else None
    recs = [json.loads(x) for f in sorted(a.games.glob("games-*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    random.Random(0).shuffle(recs)
    rows: list[dict] = []
    a.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for rec in recs:
            if sum(1 for r in rows if r["worlds"]) >= a.n:
                break
            names, me = rec["decks"], int(rec["s_seat"])
            opp = 1 - me
            print(f"game {int(rec['game_idx'])} (seed {rec['seed']}, me {me}): {len(rec['choices'])} choices",
                  flush=True)
            cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                             seed=int(rec["seed"]))
            env = CppEnv(eng, cfg, True)
            obs = env.reset()
            tr = SeenTracker(me)
            tr.update(env)
            was_known: set[int] = set()
            prefix, keys = [], []
            empty_here = 0
            for i, c in enumerate(rec["choices"]):
                if obs is None or sum(1 for r in rows if r["worlds"]) >= a.n:
                    break
                cs = env.cards()
                floating = set(int(x) for x in env.hand_floating(opp))
                fd = []
                for j in range(len(cs["code"])):
                    p, loc = int(cs["player"][j]), int(cs["location"][j])
                    code, pos = int(cs["code"][j]), int(cs["position"][j])
                    if p == opp and loc == HAND and (bool(cs["known"][j]) or code in floating):
                        was_known.add(int(cs["cardid"][j]))
                    if p == opp and loc in (MZONE, SZONE) and pos & C.POS_FACEDOWN:
                        fd.append((loc, int(cs["sequence"][j]), code, int(cs["cardid"][j]) in was_known))
                if (int(env.player) == me and int(obs["global"][2]) >= 2 and int(obs["action_mask"].sum()) >= 2
                        and any(k for *_, k in fd)):
                    true_deck = cfg.deck1 if me == 0 else cfg.deck0
                    print(f"  k {i} turn {int(obs['global'][2])}: {len(fd)} face-down "
                          f"({sum(1 for *_, k in fd if k)} once-known), {a.samples} worlds", flush=True)
                    src = BeliefWorldSource(
                        eng, cfg, me, env=env, prefix=prefix, seen=set(tr.seen), root_obs=obs,
                        prefix_keys=keys, bridge=bridge, completion=a.completion, sampler=prior,
                        prior_exclude=(names[opp],), opp_name=names[opp],
                        opp_true=(list(true_deck.main), list(true_deck.extra)), opp_floating=tr.floating,
                        rng=random.Random(f"{rec['seed']}:{i}"), adopt=adopt,
                        stand_ins=a.stand_ins, timeout=a.timeout, rehydrate=a.rehydrate == "on")
                    got = [w for w in src.sample_many(a.samples) if w is not None]
                    row = {"game": int(rec["game_idx"]), "k": i, "worlds": len(got), "cards": [],
                           "completion": a.completion, "reasons": dict(src.reasons),
                           "rehydrate": a.rehydrate, "stand_ins": src.stand_ins_seen,
                           "rehydrated": src.rehydrated, "rehydrate_left": src.rehydrate_left,
                           "rehydrate_problems": src.rehydrate_problems[:3]}
                    for loc, seq, code, known in fd:
                        hits = obs_hits = 0
                        for _, _, wenv in got:
                            wc = wenv.cards()
                            m = [int(wc["code"][t]) for t in range(len(wc["code"]))
                                 if int(wc["player"][t]) == opp and int(wc["location"][t]) == loc
                                 and int(wc["sequence"][t]) == seq]
                            hits += bool(m) and m[0] == code
                            # The observation windows as each seat sees them (the leak the adopt
                            # fix closes: a copied private row carrying this code).
                            leaked = False
                            for seat in (me, opp):
                                oo = wenv.observe_as(seat)
                                for win in ("history", "hist_long", "obs_history"):
                                    rows_w = oo[win]
                                    mask = oo[f"{win}_mask"].astype(bool)
                                    if any(int(r[2]) == code for r, mk in zip(rows_w, mask) if mk):
                                        leaked = True
                                if set(int(x) for x in wenv.hand_floating(seat)) & {code}:
                                    leaked = True
                                if set(int(x) for x in wenv.hand_maybe(seat)) & {code}:
                                    leaked = True
                            obs_hits += leaked
                        row["cards"].append({"known": known, "code": code, "hits": hits,
                                             "obs_hits": obs_hits})
                    rows.append(row)
                    empty_here = empty_here + 1 if not got else 0
                    if empty_here >= 2:
                        print(f"  game {row['game']} k {i}: {len(got)}/{a.samples} worlds: skipping the rest "
                              f"of a game whose reconstruction diverges", flush=True)
                        break
                    print(f"  game {row['game']} k {i}: {len(got)}/{a.samples} worlds, "
                          f"once-known {sum(c['hits'] for c in row['cards'] if c['known'])}/"
                          f"{sum(1 for c in row['cards'] if c['known'])}", flush=True)
                keys.append(key_rank_of_choice(obs, int(c)))
                prefix.append(int(c))
                try:
                    obs = env.step(int(c))
                except (IndexError, RuntimeError) as e:  # a record this env cannot follow: skip its game
                    print(f"  game {rec['game_idx']} k {i}: step: {e}: skipping the rest", flush=True)
                    break
                tr.update(env)
    finally:
        bridge.close()
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if not rows:
        print("ALERT set_card_leak_belief: no decision with a once-known face-down card", flush=True)
        return 2
    for known in (True, False):
        cs = [(r["worlds"], c) for r in rows for c in r["cards"] if c["known"] == known]
        # One trial per card per world of its decision (a decision can show several face-down cards).
        trials = sum(w for w, _ in cs)
        h = sum(c["hits"] for _, c in cs)
        oh = sum(c.get("obs_hits", 0) for _, c in cs)
        print(f"RESULT {'once-known' if known else 'control   '}: cards {len(cs)} over {len(rows)} decisions "
              f"({a.completion}, rehydrate {a.rehydrate}, stand-ins {a.stand_ins}), worlds {sum(r['worlds'] for r in rows)}, "
              f"card-worlds {trials}, true code in the zone {h / max(1, trials):.3f}, in an observation "
              f"window {oh / max(1, trials):.3f}", flush=True)
    print(f"REHYDRATE: stand-ins {sum(r.get('stand_ins', 0) for r in rows)} over {len(rows)} decisions, "
          f"rehydrated {sum(r.get('rehydrated', 0) for r in rows)}, left {sum(r.get('rehydrate_left', 0) for r in rows)}, "
          f"problems {sum(len(r.get('rehydrate_problems') or []) for r in rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
