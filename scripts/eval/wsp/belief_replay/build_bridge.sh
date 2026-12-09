#!/usr/bin/env bash
# Build the belief-replay bridge against OUR Rust core pin (step 1 of
# docs/briefs/wsp-belief-search.md), under the 6 GB build cap (the full card table at opt-level 3
# once took the 15 GB laptop to 0 GB free).
#
#   scripts/eval/wsp/belief_replay/build_bridge.sh
#
# The binary lands in ${CARGO_TARGET_DIR:-../yugioh_ai/ygopro-core-rust/target}/release/belief-bridge;
# `src/decklight/search/belief_world.py` finds it (or set $YGO_BELIEF_BRIDGE).
#
# YGO_CARDS_ONLY: the crate compiles one Rust module per card script (13.7k; the full crate needs
# ~8 GB of rustc). We only replay decklight decks and prior lists, so build the union of every
# decks/**/*.ydk card and data/cache/wsp_prior/product (with alias targets), ~3k cards.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.cargo/bin:$PATH"
CARDS="$(PYTHONPATH=src .venv/bin/python -u - <<'PY'
from pathlib import Path
from decklight.decks.ydk import parse_ydk
from decklight.engine.resources import load_cards
codes = set()
for p in [Path("decks") / d for d in ("pool", "gauntlet", "newcards", "holdout", "variants", "x4b")] + [Path("data/cache/wsp_prior/product")]:
    for f in p.rglob("*.ydk"):
        dk = parse_ydk(f.read_text())
        codes.update(dk.main); codes.update(dk.extra); codes.update(dk.side)
codes.discard(0)
cards = load_cards()
for c in list(codes):
    a = cards[c].alias if c in cards else 0
    if a:
        codes.add(a)
print(" ".join(f"c{c}" for c in sorted(codes)))
PY
)"
export YGO_CARDS_ONLY="$CARDS"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-~/Documents/ygo-projects/yugioh_ai/ygopro-core-rust/target}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"  # HiGHS' cmake build is not cargo-parallel
systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-3 \
    cargo build --release -j 1 --manifest-path scripts/eval/wsp/belief_replay/belief_bridge/Cargo.toml
ls -l "$CARGO_TARGET_DIR/release/belief-bridge"
