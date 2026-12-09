#!/usr/bin/env bash
# Box setup for the Rust core with tsoj's belief reconstruction (wsp G2): rustup (pinned toolchain), cmake (HiGHS),
# the HiGHS source, then the core shim + the _ygoenv_rs extension, then the card-coverage check of the lists the
# search worlds sample. Runs after scripts/dev/vast/vast_setup.sh in /workspace/ygo-zero; fails loud (exit 3) at the first gap.
#   bash scripts/eval/wsp/vast_rust_setup.sh [list dirs to check ...]
set -euo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
TOOLCHAIN=1.99.1  # the laptop's rustc for the measured build (rustc 1.99.1 58cf8f9c3 2026-10-13)
t0=$(date +%s)
if ! command -v rustup >/dev/null; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain "$TOOLCHAIN" >/dev/null
fi
rustup toolchain install "$TOOLCHAIN" --profile minimal -q >/dev/null && rustup default "$TOOLCHAIN" >/dev/null
command -v cmake >/dev/null || uv tool install -q cmake
export PATH="$HOME/.local/bin:$PATH"
command -v cmake >/dev/null || { echo "ALERT rust setup: no cmake"; exit 3; }
bash scripts/dev/fetch_highs.sh
echo "rust setup: $(rustc --version), $(cmake --version | head -1), $(( $(date +%s) - t0 )) s"
export CARGO_BUILD_JOBS=$(nproc) CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
YGO_CORE=rust bash scripts/dev/build_rust_core.sh > build-rust-core.log 2>&1 || { tail -30 build-rust-core.log; echo "ALERT rust core build failed"; exit 3; }
YGO_CORE=rust bash scripts/dev/build_ext.sh > build-ext-rs.log 2>&1 || { tail -30 build-ext-rs.log; echo "ALERT _ygoenv_rs build failed"; exit 3; }
echo "rust core + ext built, $(( $(date +%s) - t0 )) s"
if [ $# -gt 0 ]; then
  PYTHONPATH=src uv run --no-sync python scripts/dev/rust_card_codes.py --check "$@" || { echo "ALERT card coverage gap"; exit 3; }
fi
YGO_CORE=rust PYTHONPATH=src uv run --no-sync python -c "
from decklight.search.belief_world import BeliefAdopt
BeliefAdopt(); print('belief adopt: ok')" || { echo "ALERT belief adopt unavailable"; exit 3; }
echo "rust setup done, $(( $(date +%s) - t0 )) s"
