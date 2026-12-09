#!/usr/bin/env python3
"""Every list of the MyCard deck corpus (build_deck_corpus.py, trainable games only) as a ListPrior pool (.npz: codes,
offsets, weights = games
the list was played in), unpurged: the product's view of "real decks people play". The true opponent list is still never picked
(ListPrior drops lists holding >= 90% of its copies). Lists with a code the engine lacks are
dropped (counted). NOTEBOOK 2026-11-21 world-rate screen 2.

    python -u scripts/eval/wsp/belief/dump_corpus_pool.py --corpus data/cache/wsp_prior/corpus.json.gz \\
        --out data/cache/wsp_guess/corpus_pool.npz

Exit 2: empty corpus, or more than 5% of the lists dropped (card data out of date).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from decklight.engine.duel import Engine

    cards = Engine().cards
    with gzip.open(a.corpus) as f:
        decks = json.load(f)["decks"]
    if not decks:
        print("ALERT dump_corpus_pool: empty corpus", flush=True)
        return 2
    flat, offs, wts, dropped = [], [0], [], 0
    for i, d in enumerate(decks, 1):
        out = [int(c) for c in list(d["main"]) + list(d.get("extra", []))]
        if any(cards.get(c) is None for c in out):
            out = None
        if out is None:
            dropped += 1
        else:
            flat.extend(out)
            offs.append(len(flat))
            wts.append(float(d.get("n", 1)))
        if i % 25000 == 0:
            print(f"dump_corpus_pool {i}/{len(decks)} lists, {dropped} dropped", flush=True)
    n = len(offs) - 1
    print(f"dump_corpus_pool: {n} lists, {len(flat)} copies, {dropped} dropped ({dropped / len(decks):.2%})", flush=True)
    if dropped > 0.05 * len(decks):
        print("ALERT dump_corpus_pool: > 5% of lists dropped; update the card data (scripts/data/cards_fresh.py)", flush=True)
        return 2
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, codes=np.asarray(flat, np.int64), offsets=np.asarray(offs, np.int64),
             weights=np.asarray(wts, np.float64), purge=np.float64(0.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
