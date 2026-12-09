#!/usr/bin/env bash
# FULL Rust core (every card port) for Android arm64 on a vast box: the phone's product mode must load any card a
# human deck can hold, and the full ygo-cards crate needs more rustc memory than the laptop has (NOTEBOOK
# 2026-11-23 09:40). Same shape as scripts/dev/vast/vast_core_full.sh, plus the NDK (r30, the laptop's) and the Rust
# aarch64-linux-android target; scripts/app/build_android_belief.sh with FULL=1 CORE_ONLY=1 NO_CALM=1.
#
#   launcher kept internally
#
# Built at the NEUTRAL path /build/ygo-zero (not the laptop's home): the shipped core must not bake this machine's
# path (plan §1.4/§4.6), and a neutral build path needs no --remap-path-prefix. Output: runs/<name>/
# libocgcore_rs.so (stripped, for jniLibs/arm64-v8a), cards_only.txt (= FULL), build.log, rustc.txt, SHA256SUMS.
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
rm -rf "$BUILD/runs" "$BUILD/build/android/rust"
echo "apt: cmake make unzip"
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake make unzip >/dev/null) \
  || { echo "ALERT: apt install failed"; exit 3; }
echo "ndk: download r30"
curl -sSfL -o /tmp/ndk.zip https://dl.google.com/android/repository/android-ndk-r30-linux.zip \
  || { echo "ALERT: NDK download failed"; exit 3; }
[ "$(stat -c %s /tmp/ndk.zip)" = 738633529 ] || { echo "ALERT: NDK zip size $(stat -c %s /tmp/ndk.zip) != 738633529"; exit 3; }
mkdir -p /opt/ndk && unzip -q /tmp/ndk.zip -d /opt/ndk && rm -f /tmp/ndk.zip
export ANDROID_NDK_HOME=$(ls -d /opt/ndk/android-ndk-*)
grep -q "Pkg.Revision = 30.0.16248370" "$ANDROID_NDK_HOME/source.properties" \
  || { echo "ALERT: NDK is not 30.0.16248370 (the laptop's): $(grep Revision "$ANDROID_NDK_HOME/source.properties")"; exit 3; }
echo "rustup: start"
# The toolchain and the crate registry live outside $HOME: cargo writes registry source paths (panic locations, the
# cc-built C files' __FILE__) into the library, and /root/.cargo/registry/src/... failed the home-path gate
# (core-full-android-20261208-1453).
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1 --target aarch64-linux-android
export PATH=$CARGO_HOME/bin:$PATH
rustc --version | tee "$OUT/rustc.txt"
echo "setup done in $(( $(date +%s) - T0 )) s"
cd "$BUILD"
grep -q QUERY_CARDID third_party/ygopro-core-rust/ygo-core/src/constants.rs || { echo "ALERT: core patches missing"; exit 3; }
[ -f third_party/ygopro-core-rust/ygo-cards/SCRIPTS_COMMIT ] || { echo "ALERT: card patch missing"; exit 3; }
export RUST_MIN_STACK=268435456   # rustc's LLVM overflowed its stack on the full card set (core-full-20261124-0325)
FULL=1 ALLOW_FULL=1 CORE_ONLY=1 NO_CALM=1 JOBS=$(nproc) bash scripts/app/build_android_belief.sh
SO=build/android/rust/libocgcore_rs.stripped.so
[ -s "$SO" ] || { echo "ALERT: no $SO"; exit 3; }
SZ=$(stat -c %s "$SO")
[ "$SZ" -gt 100000000 ] || { echo "ALERT: $SO is only $SZ bytes: not a full build? (cards-only is ~46 MB)"; exit 3; }
grep -qx FULL build/android/rust/cards_only.txt || { echo "ALERT: cards_only.txt is not FULL"; exit 3; }
# No home path and no remote-workdir path in the shipped library (plan §4.6; a neutral /build/ygo-zero literal is fine).
if grep -a -qF "$HOME" "$SO"; then echo "ALERT: $SO carries the box home path ($HOME): $(strings "$SO" | grep -F "$HOME" | head -3 | tr "\n" " ")"; exit 3; fi
if grep -a -qF /workspace "$SO"; then echo "ALERT: $SO carries /workspace (not built at the neutral path)"; exit 3; fi
cp "$SO" "$OUT/libocgcore_rs.so"; cp build/android/rust/cards_only.txt "$OUT/"
sha256sum "$OUT/libocgcore_rs.so" | tee "$OUT/SHA256SUMS"
echo "done in $(( $(date +%s) - T0 )) s, $SZ bytes"
