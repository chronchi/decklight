#!/usr/bin/env python3
"""Does a search world know which card the opponent Set? (NOTEBOOK 2026-11-21, determinizer pin audit.)

The pin audit found opponent face-down cards that were once known in the hand at 7.7% of searched decisions. The
product determinizer keeps their true code because `seen` never forgets. This measures, at those decisions, how often
the accepted worlds' card in that zone has the true code, under two `seen` sets:
- product: SeenTracker.seen as the search uses it (once seen, always seen);
- unpinned: what `me` can identify now (public cards, its own non-deck cards); no opponent hand or face-down card.
Control: opponent face-down cards that were never known in hand, under the same two sets.

If the unpinned worlds still put the true code there far above the control, something else carries the identity:
the world reuses the true duel seed (the same hand-shuffle permutations), or a recorded key keeps its code.
Run 1 (old code, 2026-11-21): product 0.931 vs control 0.330; unpinned 0.617 vs 0.232 -> the seed carried it (the
recorded rank of a masked opponent Set is the true hand position). Run 2 checks the fix (client-faithful memory,
SeenTracker recomputed, floating codes placed at random, WILD opponent choices drawn at random: search/determinize.py).

    python -u scripts/eval/audit/set_card_leak.py --games data/cache/wsp_qdata/pub --n 120 --workers 2 \\
        --out runs/wsp-setleak/set_card_leak.jsonl

Exit 2: no decision with a once-known face-down card, or no accepted world under either set.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.engine import constants as C

HAND, MZONE, SZONE = C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE
_STATE: dict = {}


def _init(deck_dir: str) -> None:
    from decklight.engine.duel import Engine

    _STATE.update(eng=Engine(), deck_dir=Path(deck_dir))


def current_seen(env, me: int) -> set[int]:
    """Cardids `me` can identify in the current state, without any opponent hand or face-down knowledge."""
    from decklight.search.determinize import _is_public

    cs = env.cards()
    out = set()
    for i in range(len(cs["code"])):
        p, loc, pos = int(cs["player"][i]), int(cs["location"][i]), int(cs["position"][i])
        cid = int(cs["cardid"][i])
        if p == me:
            if loc in (HAND, MZONE, SZONE, C.LOCATION_GRAVE, C.LOCATION_REMOVED) or (
                    loc == C.LOCATION_EXTRA and pos & C.POS_FACEUP):
                out.add(cid)
        elif loc != HAND and _is_public(loc, pos, bool(cs["is_public"][i])):
            out.add(cid)
    return out


def run_one(job: tuple) -> list[dict]:
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice

    rec, per_game, samples, tries = job
    eng, deck_dir = _STATE["eng"], _STATE["deck_dir"]
    names, me = rec["decks"], int(rec["s_seat"])
    opp = 1 - me
    cfg = DuelConfig(load_ydk(deck_dir / f"{names[0]}.ydk"), load_ydk(deck_dir / f"{names[1]}.ydk"),
                     seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(me)
    tr.update(env)
    was_known: set[int] = set()
    prefix, keys, out = [], [], []
    for i, c in enumerate(rec["choices"]):
        if obs is None or len(out) >= per_game:
            break
        cs = env.cards()
        floating = set(int(x) for x in env.hand_floating(opp)) if hasattr(env, "hand_floating") else set()
        fd = []
        for j in range(len(cs["code"])):
            p, loc = int(cs["player"][j]), int(cs["location"][j])
            if p == opp and loc == HAND and (bool(cs["known"][j]) or int(cs["code"][j]) in floating):
                was_known.add(int(cs["cardid"][j]))  # slot-known, or a copy of a code known to float in the hand
            if p == opp and loc in (MZONE, SZONE) and int(cs["position"][j]) & C.POS_FACEDOWN:
                fd.append((loc, int(cs["sequence"][j]), int(cs["code"][j]), int(cs["cardid"][j]) in was_known))
        if (int(env.player) == me and int(obs["global"][2]) >= 2 and int(obs["action_mask"].sum()) >= 2
                and any(k for *_, k in fd)):
            row = {"game": int(rec["game_idx"]), "k": i, "cards": []}
            for name, seen, fl in (("product", set(tr.seen), list(getattr(tr, "floating", []))),
                                   ("unpinned", current_seen(env, me), [])):
                det = Determinizer(eng, cfg, True, me, list(prefix), seen, obs, random.Random(f"{rec['seed']}:{i}"),
                                   prefix_keys=list(keys), tries=tries, public_replay=True, keep_env=True,
                                   **({"opp_floating": fl} if fl else {}))
                got = [w for w in det.sample_many(samples) if w is not None]
                for loc, seq, code, known in fd:
                    hits = 0
                    for _, _, wenv in got:
                        wc = wenv.cards()
                        m = [int(wc["code"][t]) for t in range(len(wc["code"]))
                             if int(wc["player"][t]) == opp and int(wc["location"][t]) == loc
                             and int(wc["sequence"][t]) == seq]
                        hits += bool(m) and m[0] == code
                    row["cards"].append({"seen": name, "known": known, "worlds": len(got), "hits": hits})
            out.append(row)
        keys.append(key_rank_of_choice(obs, int(c)))
        prefix.append(int(c))
        obs = env.step(int(c))
        tr.update(env)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--n", type=int, default=120, help="decisions")
    ap.add_argument("--per-game", type=int, default=2)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--tries", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    recs = [json.loads(x) for f in sorted(a.games.glob("games-*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
    random.Random(0).shuffle(recs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(str(a.deck_dir),)) as pool, open(a.out, "w") as fo:
        for gi, got in enumerate(pool.imap_unordered(run_one, [(r, a.per_game, a.samples, a.tries) for r in recs]), 1):
            fo.writelines(json.dumps(r) + "\n" for r in got)
            rows += got
            if gi % 10 == 0:
                print(f"set_card_leak {gi}/{len(recs)} games, {len(rows)}/{a.n} decisions", flush=True)
            if len(rows) >= a.n:
                pool.terminate()
                break
    if not rows:
        print("ALERT set_card_leak: no decision with a once-known face-down card", flush=True)
        return 2
    bad = 0
    for seen in ("product", "unpinned"):
        for known in (True, False):
            cs = [c for r in rows for c in r["cards"] if c["seen"] == seen and c["known"] == known]
            w = sum(c["worlds"] for c in cs)
            h = sum(c["hits"] for c in cs)
            dec_w = sum(1 for c in cs if c["worlds"])
            print(f"RESULT seen={seen} {'once-known' if known else 'control   '}: cards {len(cs)} (with worlds "
                  f"{dec_w}), worlds {w}, true code in the zone {h / max(1, w):.3f}", flush=True)
            bad += known and w == 0
    return 2 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
