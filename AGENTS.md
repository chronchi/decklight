# AGENTS.md

Guidance for automated agents (and anyone scripting this repository) working on decklight.

## What this repository is
decklight is a Yu-Gi-Oh! duel app and a learned duelist. A Python package (`src/decklight/`) holds the training,
evaluation and search code; a Rust workspace (`rust/`) holds the desktop app, the local server, the card and replay
library and the analysis crate; `cpp/` is the C++ training environment, `web/` the plain-JS client, `decks/` the deck
lists and `docs/` the guides and design notes. The duel engine is EDOPro's ygopro-core; card data and scripts come
from Project Ignis. Both are AGPL-3.0 and are git submodules, not redistributed in this repository.

## Build
- Python 3.12+ and [uv](https://docs.astral.sh/uv/): `uv sync`, then run everything with `uv run`.
- The engine the tests need: `scripts/dev/build_core.sh`.
- Desktop app: `rust/app/install_linux.sh` (the WebKitGTK packages are listed in `README.md`); Android:
  `rust/app/build_android.sh`.
- Rust crate only, from `rust/`: `cargo test --release -p decklight-analysis`.

## Test and lint
- `uv run pytest -q` — the default suite; it deselects artifact checks and long runs (`-m artifact`, `-m slow`).
- `uv run ruff check src scripts tests` — style and import order (`line-length = 110`).
- A change to a shipped input (a deck list, a card table, a path in a manifest or a link in a guide) must keep
  `tests/unit/test_export_inputs.py` green in the release export.

## Rules
- Keep artifacts out of git: `data/` and `runs/` are local. Committed fixtures live under `tests/fixtures/`.
- No card art is bundled; the client may fetch it on demand when the reader enables it.
- Licence obligations are in `NOTICE`: the engine and the card data are AGPL-3.0, the vendored markdown-it is MIT.
- One source of truth: do not add a second reader for a card, a deck or a rule the engine already owns.
- A comment explains a decision or a measurement, never the code next to it.
