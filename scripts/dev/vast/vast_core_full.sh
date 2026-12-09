#!/usr/bin/env bash
# Build the Rust core with EVERY card port (FULL=1) and the C-ABI env library for Linux x86_64 on a vast box: the full
# ygo-cards crate needs more rustc memory than the laptop has (OOM-killed at 6 and 9 GB, NOTEBOOK 2026-11-23 09:40),
# and the desktop product needs the pair. The two libraries are what the desktop app, `decklight-serve` and the
# decklight-serve release asset ship (plan §1.6).
#
#   launcher kept internally
#
# Built at the NEUTRAL path /build/ygo-zero (not the laptop's home): the shipped libraries must not bake this
# machine's path (plan §1.6/§4.6). The core carries -Wl,-soname,libocgcore_rs.so (build_rust_core.sh, host) and the
# env library is the C-ABI build (-Dcapi_only=true -Docgcore_dir=$BUILD/build/rust, RUNPATH $ORIGIN), so the pulled
# pair resolves from lib/ with no LD_LIBRARY_PATH. Output: runs/<name>/{libocgcore_rs.so,libygoenv_capi_rs.so,
# cards_only.txt,build.log,rustc.txt,SHA256SUMS}.
set -euo pipefail
NAME=$1
OUT=/workspace/ygo-zero/runs/$NAME
mkdir -p "$OUT"
exec > >(tee -a "$OUT/build.log") 2>&1
echo "start $(date -u +%FT%TZ) nproc $(nproc) mem $(free -g | awk '/Mem/{print $2}') GB"
T0=$(date +%s)
BUILD=/build/ygo-zero
mkdir -p "$(dirname "$BUILD")"
rm -rf "$BUILD"
cp -a /workspace/ygo-zero "$BUILD"
rm -rf "$BUILD/runs"
echo "apt: cmake ninja-build"
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build >/dev/null) \
  || { echo "ALERT: apt install failed"; exit 3; }
echo "uv: install"
curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "ALERT: uv install failed"; exit 3; }
echo "rustup: start"
# The toolchain and the crate registry live outside $HOME: cargo writes registry source paths (panic locations, the
# cc-built C files' __FILE__) into the library, and /root/.cargo/registry/src/... failed the home-path gate
# (core-full-android-20261208-1453).
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1
export PATH=$CARGO_HOME/bin:$HOME/.local/bin:$PATH
uv --version || { echo "ALERT: uv not on PATH after install"; exit 3; }
rustc --version | tee "$OUT/rustc.txt"
echo "setup done in $(( $(date +%s) - T0 )) s"
cd "$BUILD"
# The patches build_rust_core.sh would apply are already in the shipped tree (the laptop's working copy).
grep -q QUERY_CARDID third_party/ygopro-core-rust/ygo-core/src/constants.rs || { echo "ALERT: core patches missing"; exit 3; }
# memory per rustc job: the full ygo-cards crate alone needs > 9 GB; one card-crate job, the rest in parallel.
# rustc's LLVM pass overflowed its default stack on the 2026-11-24 card set (SIGSEGV in SelectionDAGISel,
# core-full-20261124-0325); rustc asked for RUST_MIN_STACK.
export RUST_MIN_STACK=268435456
FULL=1 CARGO_BUILD_JOBS=$(nproc) bash scripts/dev/build_rust_core.sh
SO=build/rust/libocgcore_rs.so
[ -s "$SO" ] || { echo "ALERT: no $SO"; exit 3; }
SZ=$(stat -c %s "$SO")
[ "$SZ" -gt 300000000 ] || { echo "ALERT: $SO is only $SZ bytes: not a full build?"; exit 3; }
CORE_SONAME=$(readelf -d "$SO" | sed -n 's/.*SONAME.*\[\(.*\)\].*/\1/p')
[ "$CORE_SONAME" = "libocgcore_rs.so" ] \
  || { echo "ALERT: $SO has no soname libocgcore_rs.so (build_rust_core.sh's host RUSTFLAGS)"; exit 3; }
echo "env library: C-ABI build against $BUILD/build/rust (capi only, RUNPATH \$ORIGIN)"
CAPI_ONLY=1 OCGCORE_DIR="$BUILD/build/rust" bash scripts/dev/build_ext.sh
CAPI=build/rust/libygoenv_capi_rs.so
[ -s "$CAPI" ] || { echo "ALERT: no $CAPI"; exit 3; }
NEEDED=$(readelf -d "$CAPI" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p' | grep ocgcore || true)
[ "$NEEDED" = "libocgcore_rs.so" ] \
  || { echo "ALERT: $CAPI records NEEDED '${NEEDED}', not the bare soname (linked by path?)"; exit 3; }
RP=$(readelf -d "$CAPI" | sed -n 's/.*RUNPATH.*\[\(.*\)\].*/\1/p')
if ! printf '%s' "$RP" | grep -qF '$ORIGIN'; then
  echo "ALERT: $CAPI RUNPATH is '${RP}', not \$ORIGIN"; exit 3
fi
if printf '%s' "$RP" | grep -qF '/build'; then
  echo "ALERT: $CAPI RUNPATH '${RP}' names the build path"; exit 3
fi
case ":$RP:" in
  *":/"*) echo "ALERT: $CAPI RUNPATH '${RP}' has an absolute path"; exit 3 ;;
esac
# No home path and no remote-workdir path in either shipped library (plan §4.6; /build/ygo-zero is neutral and fine).
for f in "$SO" "$CAPI"; do
  if grep -a -qF "$HOME" "$f"; then echo "ALERT: $f carries the box home path ($HOME): $(strings "$f" | grep -F "$HOME" | head -3 | tr "\n" " ")"; exit 3; fi
  if grep -a -qF /workspace "$f"; then echo "ALERT: $f carries /workspace (not built at the neutral path)"; exit 3; fi
done
cp "$SO" "$CAPI" build/rust/cards_only.txt "$OUT/"
sha256sum "$OUT/libocgcore_rs.so" "$OUT/libygoenv_capi_rs.so" | tee "$OUT/SHA256SUMS"
echo "done in $(( $(date +%s) - T0 )) s, core $SZ bytes"
