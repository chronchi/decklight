#!/usr/bin/env bash
# Succeed only when this exact test runs and passes once.
set -uo pipefail
crate=${1:?usage: test-exact.sh <crate> <test> [cargo-options]}
test_name=${2:?usage: test-exact.sh <crate> <test> [cargo-options]}
shift 2
cd "$(dirname "$0")/../.." || exit 3
mkdir -p rust/target || exit 3
log=$(mktemp rust/target/test-exact.XXXXXXXX) || exit 3
trap 'rm -f -- "$log"' EXIT
cargo test --manifest-path rust/Cargo.toml -p "$crate" "$test_name" "$@" \
  -- --exact --include-ignored --nocapture |& tee "$log"
statuses=("${PIPESTATUS[@]}")
[ "${statuses[0]}" -eq 0 ] || exit "${statuses[0]}"
[ "${statuses[1]}" -eq 0 ] || exit "${statuses[1]}"
if [ "$(grep -Fxc -- "test $test_name ... ok" "$log")" -ne 1 ]; then
  echo "ALERT expected exactly one passing test $crate:$test_name"
  exit 3
fi
