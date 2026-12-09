# Contributing

## Set up
1. Python 3.12+ and [uv](https://docs.astral.sh/uv/); Rust through [rustup](https://rustup.rs).
2. `git clone --recursive <this repository>`: the duel engine and the card data are submodules. Then `uv sync`.
3. Build the engine the tests use: `scripts/dev/build_core.sh`. System packages for the desktop app are listed in
   `README.md`.

## Check a change
- `uv run pytest -q` (the default suite) and `uv run ruff check src scripts tests`.
- Rust: from `rust/`, `cargo test --release -p decklight-analysis`; the app and the server are separate crates.
- Add a test beside the code it covers; shared fixtures belong in `tests/fixtures/`.
- A change to a shipped input (a deck list, a card table, a manifest path or a guide link) must keep
  `tests/unit/test_export_inputs.py` green in the release export.

## Style
- Lines up to 110 columns; `ruff` decides the rest. Prefer one reader of a format and one place a rule is defined.
- No generated data in git: `data/` and `runs/` are local artifacts.

## Licence
decklight is AGPL-3.0. The duel engine (ygopro-core) and the Project Ignis card data and scripts are AGPL-3.0 as
well; they are submodules and are not redistributed here. Vendored third-party code keeps its own licence beside it
(`web/vendor/`). Contributions are licensed under the same terms as the file they touch; specialist deck packs
distilled into a release are CC BY 4.0 (see `NOTICE`).
