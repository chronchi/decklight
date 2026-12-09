#!/usr/bin/env bash
# Build the Rust core shim as a shared library -> build/rust/libocgcore_rs.so
# (the OCG C API over third_party/ygopro-core-rust, see rust/ocgshim/).
#
# Cross builds (scripts/app/build_android_belief.sh) reuse this script with:
#   TARGET=<triple>        cargo --target (default: the host)
#   OUT_DIR=<dir>          where the library and cards_only.txt land (default build/rust)
#   PROFILE=<name>         cargo profile (default release-belief)
# The desktop defaults and the live-run lock are unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RS="$ROOT/third_party/ygopro-core-rust"
OUT="${OUT_DIR:-$ROOT/build/rust}"
TARGET="${TARGET:-}"
PROFILE="${PROFILE:-release-belief}"
export PATH="$HOME/.cargo/bin:$PATH"

if ! grep -q QUERY_CARDID "$RS/ygo-core/src/constants.rs"; then
    git -C "$RS" apply "$ROOT/third_party/patches/ygopro-core-rust-query-cardid.patch"
fi
# The belief feature reads the viewer's observation stream as JSON (ObsItem: Deserialize).
if ! grep -q "Deserialize added so the belief-replay bridge" "$RS/ygo-arbiter/src/game.rs"; then
    git -C "$RS" apply "$ROOT/third_party/patches/ygopro-core-rust-obsitem-deserialize.patch"
fi
# Card ports and library updates made here (scripts/data/port_cards.py patch; the card-porting guide is internal): new ports,
# ports updated to newer Lua scripts, ygo-cards/SCRIPTS_COMMIT.
if [ ! -f "$RS/ygo-cards/SCRIPTS_COMMIT" ]; then
    git -C "$RS" apply "$ROOT/third_party/patches/ygopro-core-rust-cards.patch"
fi
mkdir -p "$OUT"
# The Linux host library must carry a soname, so the env library records `NEEDED libocgcore_rs.so` (no absolute path)
# and the shipped pair resolves through $ORIGIN (plan §1.6/N1). Appended, never overwritten: the Android cross build
# passes its own RUSTFLAGS (scripts/app/build_android_belief.sh:118) and reuses this script.
if [ -z "$TARGET" ]; then
    export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-soname,libocgcore_rs.so"
fi
# The live-run lock protects build/rust/libocgcore_rs.so: a rebuild replaces the file under a run that has it mapped.
exec 9>"$OUT/.core-in-use.lock"
if ! flock -n -x 9; then
    echo "ERROR build_rust_core.sh: a live run is using $OUT/libocgcore_rs.so (it holds $OUT/.core-in-use.lock," >&2
    echo "  see: fuser -v $OUT/.core-in-use.lock). Stop that run first, or build into another OUT_DIR." >&2
    echo "  (OUT_DIR is the cargo target dir; the desktop default is build/rust.)" >&2
    exit 3
fi
cd "$ROOT"
if [ -z "${YGO_CARDS_ONLY:-}" ] && [ "${FULL:-}" != 1 ]; then
    YGO_CARDS_ONLY="$(uv run --group dev python3 scripts/dev/rust_card_codes.py)"
    export YGO_CARDS_ONLY
fi
mkdir -p "$OUT"
if [ -n "${YGO_CARDS_ONLY:-}" ]; then echo "$YGO_CARDS_ONLY" > "$OUT/cards_only.txt.new"; else echo FULL > "$OUT/cards_only.txt.new"; fi
export CARGO_TARGET_DIR="$OUT"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}"
target_args=()
if [ -n "$TARGET" ]; then target_args=(--target "$TARGET"); fi
# The desktop shim carries tsoj's belief reconstruction (third_party/tsoj-belief) behind the
# `belief` feature and builds it with the release-belief profile (the card-table opt-level 0
# override lives there, so default builds keep the engine's speed). The phone app (rust/ygoenv-sys)
# and any plain `cargo build` never compile it.
cargo build --profile "$PROFILE" --features belief "${target_args[@]}" --manifest-path "$ROOT/rust/ocgshim/Cargo.toml"
built="$OUT${TARGET:+/$TARGET}/$PROFILE/libocgcore_rs.so"
cp "$built" "$OUT/.libocgcore_rs.so.tmp" && mv -f "$OUT/.libocgcore_rs.so.tmp" "$OUT/libocgcore_rs.so"  # rename: never overwrite a mapped .so
mv -f "$OUT/cards_only.txt.new" "$OUT/cards_only.txt"  # the codes this .so was built with (rust_card_codes.py --check)
ls -l "$OUT/libocgcore_rs.so"
