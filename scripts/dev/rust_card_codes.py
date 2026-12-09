#!/usr/bin/env python3
"""Card codes for the Rust core's `YGO_CARDS_ONLY` build filter, and a coverage check against a build.

Prints the space-separated `c<code>` tokens of every card in
`decks/{pool,gauntlet,newcards,holdout,variants,x4b,meta-2026-11,custom,forge}/**/*.ydk` and in the world samplers' list
folders (`data/cache/wsp_prior/product`, when present, plus every folder in `RUST_CARD_DIRS`, space-separated), main +
extra + side, plus each card's alias target from the card DB, deduplicated and sorted.

Private card stores are not named here: a build that must compile the cards of a private store (the cards a joined duel
showed, for instance) passes that store's folder in `RUST_CARD_DIRS`, e.g.
`RUST_CARD_DIRS=<store> scripts/dev/build_rust_core.sh`; without it those cards are left out.

The format matches `third_party/ygopro-core-rust/ygo-cards/build.rs`
(`YGO_CARDS_ONLY="c12345 c67890"`: tokens split on non-digits, so the `c`
prefix is what keeps tokens separate). Used by `scripts/dev/build_rust_core.sh`, which saves the
tokens it built with to `build/rust/cards_only.txt`.

A card left out of the filter has no script in the built core: it plays as an effect-less stand-in.
Search worlds built from a guessed list (2026-11-22: a prior's cards were missing from a build) then
pit the policy against crippled decks, so every job that samples lists checks its folders first:

    scripts/dev/rust_card_codes.py --check data/cache/wsp_prior/product decks/gauntlet   # exit 3 on a gap
"""

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks.ydk import parse_ydk
from decklight.engine.resources import load_cards

DIRS = ("pool", "gauntlet", "newcards", "holdout", "variants", "x4b", "meta-2026-11", "custom", "forge")
LIST_DIRS = ("data/cache/wsp_prior/product",)  # world-sampler lists (search worlds play these cards)
# A private card store (the cards a joined duel showed, say) is never a default: the caller passes its folder in
# `RUST_CARD_DIRS` (list_dirs), so a build without it simply leaves those cards out and `--check` names the gap.
BUILT = ROOT / "build" / "rust" / "cards_only.txt"
TYPE_NORMAL, TYPE_EFFECT = 0x10, 0x20


def deck_codes(paths, side: bool = True) -> set[int]:
    codes: set[int] = set()
    for path in paths:
        deck = parse_ydk(path.read_text(encoding="utf-8"))
        codes.update(deck.main)
        codes.update(deck.extra)
        if side:
            codes.update(deck.side)
    codes.discard(0)
    return codes


def with_aliases(codes: set[int], cards) -> set[int]:
    out = set(codes)
    for code in codes:
        alias = cards[code].alias if code in cards else 0
        if alias:
            out.add(alias)
    return out


def list_dirs() -> list[Path]:
    extra = os.environ.get("RUST_CARD_DIRS", "").split()
    return [ROOT / d for d in (*LIST_DIRS, *extra) if (ROOT / d).is_dir()]


def check(dirs: list[str]) -> int:
    if not BUILT.exists():
        print(f"rust_card_codes --check: {BUILT} missing (build with scripts/dev/build_rust_core.sh; FULL=1 builds "
              "every card and writes 'FULL')", file=sys.stderr)
        return 3
    text = BUILT.read_text().strip()
    if text == "FULL":
        print("rust_card_codes --check: FULL build, every card compiled")
        return 0
    built = {int(t) for t in re.findall(r"\d+", text)}
    cards = load_cards()
    paths = [p for d in dirs for p in sorted(Path(d).rglob("*.ydk"))]
    if not paths:
        print(f"rust_card_codes --check: no .ydk under {dirs}", file=sys.stderr)
        return 3
    missing = []
    for code in sorted(deck_codes(paths, side=False)):  # the side deck is never played
        info = cards.get(code)
        if info is not None and info.type & TYPE_NORMAL and not info.type & TYPE_EFFECT:
            continue  # a normal monster has no script to miss
        if code not in built and (info is None or not info.alias or info.alias not in built):
            missing.append(code)
    if missing:
        print(f"rust_card_codes --check: {len(missing)} card(s) in {len(paths)} lists are not in the Rust build "
              f"(they would play without effects): {missing[:20]} ... rebuild with scripts/dev/build_rust_core.sh "
              "(add the folder to RUST_CARD_DIRS) or FULL=1", file=sys.stderr)
        return 3
    print(f"rust_card_codes --check: {len(paths)} lists, every scripted card is in the build ({len(built)} codes)")
    return 0


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--check":
        sys.exit(check(sys.argv[2:]))
    paths = [p for d in DIRS for p in sorted((ROOT / "decks" / d).rglob("*.ydk"))]
    paths += [p for d in list_dirs() for p in sorted(d.rglob("*.ydk"))]
    codes = with_aliases(deck_codes(paths), load_cards())
    print(" ".join(f"c{c}" for c in sorted(codes)))


if __name__ == "__main__":
    main()
