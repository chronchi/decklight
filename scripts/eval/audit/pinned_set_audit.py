#!/usr/bin/env python3
"""How often does the search's determinizer pin a face-down opponent card because it was once known in the hand?

search/determinize.py adds an opponent hand card to `seen` while the hand memory marks it known, and `seen` never
forgets: after that card is Set, every world keeps its true code there. A client only keeps that knowledge when no hand
shuffle happened between the reveal and the Set (NOTEBOOK 2026-11-21, wsp-visibility). This counts, at every searched
decision of the logged games, opponent face-down field cards that were known in the hand at some earlier step: an
upper bound on the decisions the leak can touch (it includes the client-legitimate no-shuffle cases).

    python scripts/eval/audit/pinned_set_audit.py --games data/cache/wsp_qdata/pub data/cache/wsp_qdata/pubv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.engine import constants as C

HAND, MZONE, SZONE = C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", type=Path, required=True)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    a = ap.parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine

    eng = Engine()
    n_games = n_search = n_hit = n_games_hit = 0
    recs = [json.loads(line) for d in a.games for f in sorted(d.glob("games-*.jsonl")) for line in open(f)]
    for gi, rec in enumerate(recs, 1):
        s = int(rec["s_seat"])
        opp = 1 - s
        want = {int(e["k"]) for e in rec.get("search", [])}
        decks = [load_ydk(a.deck_dir / f"{n}.ydk") for n in rec["decks"]]
        env = CppEnv(eng, DuelConfig(decks[0], decks[1], seed=int(rec["seed"])), True)
        obs = env.reset()
        was_known: set[int] = set()
        hit_game = False
        for i, c in enumerate(rec["choices"]):
            if obs is None:
                break
            cs = env.cards()
            for j in range(len(cs["code"])):
                if int(cs["player"][j]) == opp and int(cs["location"][j]) == HAND and bool(cs["known"][j]):
                    was_known.add(int(cs["cardid"][j]))
            if i in want:
                n_search += 1
                pinned = any(
                    int(cs["player"][j]) == opp and int(cs["location"][j]) in (MZONE, SZONE)
                    and int(cs["position"][j]) & C.POS_FACEDOWN and int(cs["cardid"][j]) in was_known
                    for j in range(len(cs["code"])))  # fmt: skip
                n_hit += pinned
                hit_game |= pinned
            obs = env.step(int(c))
        n_games += 1
        n_games_hit += hit_game
        if gi % max(1, len(recs) // 10) == 0 or gi == len(recs):
            print(f"pinned_set_audit {gi}/{len(recs)} games: searched {n_search}, with a pinned Set card {n_hit}",
                  flush=True)
    print(f"RESULT games {n_games} (with a hit {n_games_hit}); searched decisions {n_search}; with an opponent "
          f"face-down card that was known in hand {n_hit} ({n_hit / max(1, n_search):.2%})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
