#!/usr/bin/env bash
# Run `cargo test --release` of the Rust crates that link the core (laptop: `cargo check` only, AGENTS.md) on a vast
# box. Builds the default (pool-card) core with build_rust_core.sh, then tests CRATES (space-separated -p list).
# Output: runs/<name>/{tests.log,summary.txt,rustc.txt}; ALERT lines in runs/<name>/ALERT.
#   CRATES="decklight-server decklight-edopro" bash scripts/dev/vast/vast_rust_tests.sh <name>
set -uo pipefail
NAME=$1
OUT=/workspace/ygo-zero/runs/$NAME
mkdir -p "$OUT"
exec > >(tee -a "$OUT/build.log") 2>&1
alert() { echo "ALERT $*" | tee -a "$OUT/ALERT"; }
echo "PROGRESS start $(date -u +%FT%TZ) nproc $(nproc) mem $(free -g | awk '/Mem/{print $2}') GB"
T0=$(date +%s)
cd /workspace/ygo-zero || exit 3
CRATES=${CRATES:-decklight-rooms decklight-record decklight-analysis decklight-edopro decklight-server}
read -r -a crates <<< "$CRATES"
read -r -a tests <<< "${TESTS:-}"
if [ -n "${TESTS:-}" ]; then
  [ "${#tests[@]}" -gt 0 ] && [[ $TESTS != *$'\n'* ]] ||
    { alert "TESTS must contain space-separated crate:test_path names"; exit 3; }
  for spec in "${tests[@]}"; do
    crate=${spec%%:*}
    test_name=${spec#*:}
    if [[ $spec != *:* || -z $crate || -z $test_name || $test_name == -* ]]; then
      alert "invalid named test $spec (expected crate:test_path)"
      exit 3
    fi
    [[ " ${crates[*]} " == *" $crate "* ]] ||
      { alert "named test $spec is outside CRATES"; exit 3; }
  done
fi
if [ -n "${STORAGE_GATE_FIXTURE:-}" ] && [ ! -s "$STORAGE_GATE_FIXTURE/manifest.json" ]; then
  alert "staged STORAGE_GATE_FIXTURE manifest is missing"
  exit 3
fi
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build >/dev/null) \
  || { alert "apt install failed"; exit 3; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1 >/dev/null \
  || { alert "rustup failed"; exit 3; }
export PATH=$CARGO_HOME/bin:$HOME/.local/bin:$PATH
rustc --version | tee "$OUT/rustc.txt"
echo "PROGRESS 1/3 setup done in $(( $(date +%s) - T0 )) s"
export RUST_MIN_STACK=268435456
CARGO_BUILD_JOBS=$(nproc) bash scripts/dev/build_rust_core.sh > "$OUT/core.log" 2>&1 \
  || { alert "core build failed (core.log)"; tail -20 "$OUT/core.log"; exit 3; }
echo "PROGRESS 2/3 core built in $(( $(date +%s) - T0 )) s"
if [ "${#tests[@]}" -gt 0 ]; then
  run_named() {
    local status result=0
    for spec in "${tests[@]}"; do
      echo "PROGRESS running $spec"
      status=0
      bash scripts/dev/test-exact.sh "${spec%%:*}" "${spec#*:}" --release -j "$(nproc)" || status=$?
      if [ "$status" != 0 ]; then
        alert "named test $spec exited $status (tests.log)"
        result=$status
      fi
    done
    return "$result"
  }
  run_named 2>&1 | tee "$OUT/tests.log" | awk -v progress="$OUT/PROGRESS" '
    { print; fflush() }
    /^PROGRESS / { print >> progress; fflush(progress) }
  '
  statuses=("${PIPESTATUS[@]}")
  rc=${statuses[0]}
  [ "${statuses[1]}" = 0 ] && [ "${statuses[2]}" = 0 ] ||
    { alert "could not relay named-test output"; exit 3; }
else
  args=()
  for crate in "${crates[@]}"; do args+=(-p "$crate"); done
  (cd rust && cargo test --release -j "$(nproc)" "${args[@]}" --no-fail-fast 2>&1) > "$OUT/tests.log"
  rc=$?
fi
grep -E "^test result|^     Running|FAILED|panicked" "$OUT/tests.log" > "$OUT/summary.txt" || true
fails=$(grep -c "^test .* FAILED$" "$OUT/tests.log" || true)
passed=$(grep -oE "^test result: [a-zA-Z]+\. [0-9]+ passed" "$OUT/tests.log" | awk '{s+=$4} END{print s+0}')
echo "PROGRESS 3/3 tests rc=$rc passed=$passed failed=$fails in $(( $(date +%s) - T0 )) s"
[ "$passed" -gt 0 ] || alert "0 tests passed (tests.log)"
[ "$rc" = 0 ] || { alert "cargo test exited $rc, $fails failed"; grep "^test .* FAILED$" "$OUT/tests.log" | head -40 | tee -a "$OUT/ALERT"; }
if [ "${#tests[@]}" -gt 0 ]; then
  [ "$passed" -gt 0 ] || exit 3
  exit "$rc"
fi
exit 0
