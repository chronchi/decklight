#!/usr/bin/env bash
# Run only on the Vast box. Artifacts are pulled from runs/<name> by vast_job.py.
set -uo pipefail
name=${1:?usage: vast_storage_g34.sh <name> <staged-fixtures>}
stage=${2:?missing staged fixture path}
cd /workspace/ygo-zero || exit 3
out="$PWD/runs/$name"
mkdir -p "$out" || exit 3
exec > >(tee -a "$out/stages.log") 2>&1

progress() { echo "PROGRESS $*" | tee -a "$out/PROGRESS"; }
alert() { echo "ALERT $*" | tee -a "$out/ALERT"; }

pytest_exact() {
    local node=$1 log=$2
    uv run pytest -q -s -rA -o addopts='' -p no:xdist --timeout=2400 "$node" |& tee "$log" || return 1
    grep -Fxq -- "PASSED $node" "$log"
}

export PATH="/opt/cargo/bin:$HOME/.local/bin:$PATH"
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup RUST_MIN_STACK=268435456
export PYTHONUNBUFFERED=1
export PLAYWRIGHT_BROWSERS_PATH="$PWD/data/cache/storage-g34/browsers"
export STORAGE_GATE_RUNTIME="$PWD"
export STORAGE_LIVE4_FIXTURE="$PWD/$stage/live4"
export STORAGE_GATE_FIXTURE="$STORAGE_LIVE4_FIXTURE"
export STORAGE_GATE_RECORDS="$out/old-app/records"
export STORAGE_GATE_G0_LOG="$out/g0-live4.log"
export STORAGE_GATE_PREP_LOG="$out/packaged-prepare.log"
export STORAGE_GATE_CORE="$PWD/build/core/libocgcore.so"
export STORAGE_GATE_SERVER="$PWD/data/cache/storage-g34/$name/bin/decklight-serve"
export STORAGE_GATE_PEER="${STORAGE_GATE_SERVER%/*}/edopro-join"
export STORAGE_GATE_ROOM_OUT="$out/g3"
export STORAGE_GATE_HELPER="${STORAGE_GATE_SERVER%/*}/storage_gate"
export STORAGE_GATE_FAULT="${STORAGE_GATE_SERVER%/*}/storage_gate_fault.so"

progress "building compatible server, core and loopback Multirole"
bash scripts/dev/vast/vast_online_g4.sh "$name" --prepare-only ||
  { alert "build or Multirole setup failed; see build.log"; exit 3; }
mkdir -p "${STORAGE_GATE_SERVER%/*}/examples" &&
  install -m 755 rust/target/release/decklight-serve "$STORAGE_GATE_SERVER" &&
  install -m 755 rust/target/release/edopro-join "$STORAGE_GATE_PEER" &&
  install -m 755 rust/target/release/examples/lflist_gate "${STORAGE_GATE_SERVER%/*}/examples/lflist_gate" ||
  { alert "could not stage the built binaries"; exit 3; }

progress "building the storage helper and generating the legacy app fixture"
bash scripts/dev/vast/storage_gate_helper.sh "${STORAGE_GATE_SERVER%/*}" > "$out/storage-helper.log" 2>&1 &&
  python3 scripts/app/storage_gate_fixtures.py "$STORAGE_GATE_RECORDS" ||
  { alert "storage helper build or fixture generation failed; see storage-helper.log"; exit 3; }

progress "installing browser and media dependencies"
(
  uv sync --locked --group web --group onnx &&
  uv pip install --python .venv/bin/python 'playwright==1.57.0' pillow &&
  .venv/bin/python -m playwright install --with-deps chromium
) > "$out/python.log" 2>&1 || { alert "browser or runtime setup failed; see python.log"; exit 3; }
export UV_NO_SYNC=1
ORT_DYLIB_PATH=$(.venv/bin/python -c 'from pathlib import Path; import onnxruntime as ort; print(next((Path(ort.__file__).parent / "capi").glob("libonnxruntime.so.*")))') ||
  { alert "cannot locate ONNX Runtime"; exit 3; }
export ORT_DYLIB_PATH

progress "G0 live4 verification and retained-full failure case"
bash scripts/dev/test-exact.sh decklight-server journal::tests::storage_live4_exact_reconstruction --release \
  > "$STORAGE_GATE_G0_LOG" 2>&1 ||
  { alert "G0 fixture verification failed; see g0-live4.log"; exit 3; }

rc=0
progress "G3 multirole journal"
if STORAGE_GATE_OUT="$STORAGE_GATE_ROOM_OUT" pytest_exact tests/integration/test_storage.py::test_storage_multirole_journal \
    "$out/g3-pytest.log"; then
  progress "G3 passed"
else
  alert "G3 failed; see g3-pytest.log and g3.log"
  rc=3
fi

progress "production packaged preparation cases"
mkdir -p "$out/prepare-scratch"
if ! TMPDIR="$out/prepare-scratch" cargo test --manifest-path rust/Cargo.toml --release -p decklight-storage \
    prep::tests:: -- --test-threads=1 --nocapture > "$STORAGE_GATE_PREP_LOG" 2>&1; then
  alert "packaged preparation tests failed; see packaged-prepare.log"
  rc=3
fi

progress "G4 Settings, Games, Export and packaged-loader cases"
if STORAGE_GATE_OUT="$out/g4" pytest_exact tests/integration/test_storage.py::test_storage_settings_and_export \
    "$out/g4-pytest.log"; then
  progress "G4 passed"
else
  alert "G4 failed; see g4-pytest.log and g4/cases.json"
  rc=3
fi

{
  cat "$out/PROGRESS"
  if [ -s "$out/g3/sizes.json" ]; then
    cat "$out/g3/sizes.json"
  else
    awk '/PROGRESS G0 full [0-9]+ B, slim/ {print}' "$STORAGE_GATE_G0_LOG"
    [ ! -s "$out/g3/summary.json" ] || cat "$out/g3/summary.json"
  fi
  [ ! -s "$out/g4/cases.json" ] || cat "$out/g4/cases.json"
} > "$out/summary.txt"
exit "$rc"
