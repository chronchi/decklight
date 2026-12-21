#!/usr/bin/env bash
# Build the decklight Android app (A6): arm64 APK, optimized Rust (profile.dev = release settings, see Cargo.toml).
# Default: the debug APK, debuggable so run-as/logcat work on the test phone. RELEASE=1: the release APK (release
# profile, no --debug, signed by build.gradle.kts from ../keystore.properties) with the path map that keeps this
# machine's paths out of the shipped library (plan §1.4/§4.6). Needs data/cache/app/apk/assets.tar.gz
# (scripts/app/build_app_assets.py) and gen/android/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so
# (onnxruntime-android 1.31.1 AAR, NOTEBOOK 2026-11-02 A6a), plus LiteRT-LM for on-device Gemma
# (scripts/app/fetch_litert.sh).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$(dirname "$0")/src-tauri"
ndk=${NDK_HOME:-$(ls -d "$HOME"/Android/Sdk/ndk/* | sort -V | tail -1)}
bin=$ndk/toolchains/llvm/prebuilt/linux-x86_64/bin
export PATH="$HOME/.cargo/bin:$PATH" ANDROID_HOME=$HOME/Android/Sdk NDK_HOME=$ndk
export JAVA_HOME=${JAVA_HOME:-$HOME/.local/jdk/jdk-21.0.8+9} CARGO_BUILD_JOBS=${JOBS:-3}
# ygoenv-sys builds the C++ engine with the NDK clang it is given (scripts/app/cargo_android.sh, API 30).
export CC_aarch64_linux_android=$bin/aarch64-linux-android30-clang CXX_aarch64_linux_android=$bin/aarch64-linux-android30-clang++
export AR_aarch64_linux_android=$bin/llvm-ar
MODE=debug
TAURI_FLAGS=(--debug)
if [ "${RELEASE:-0}" = 1 ]; then
  MODE=release
  # Release is the Tauri CLI's default (`tauri android build`); dropping --debug is what selects it (the CLI has no
  # --release flag, checked with `android build --help`).
  TAURI_FLAGS=()
  # Neutral build prefixes: neither the Rust paths nor the C++ compiler's __FILE__ may bake this machine's home
  # (plan §1.4/§4.6; T18 removed the compile-time env! fallbacks, so these are the only source paths left).
  # Appended, never overwritten: a caller's own flags stay.
  export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$ROOT=/build/ygo-zero --remap-path-prefix=$HOME=/build"
  export CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$ROOT=/build/ygo-zero -ffile-prefix-map=$HOME=/build"
fi
# Always rebuild the data archive: a stale one ships old web/ files (it is deterministic, so unchanged inputs keep
# the same id and the app does not unpack again). Release builds ship stock card data only: never the lab pin.
ASSET_FLAGS=()
if [ "$MODE" = release ]; then ASSET_FLAGS+=(--release); fi
(cd ../../.. && uv run python scripts/app/build_app_assets.py "${ASSET_FLAGS[@]}")
(cd ../../.. && python3 scripts/app/gen_locales_config.py --check) || { echo "locales_config.xml is stale: run scripts/app/gen_locales_config.py"; exit 3; }
test -f gen/android/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so || { echo "ALERT: no libonnxruntime.so in jniLibs" >&2; exit 2; }
for so in liblitert-lm.so libLiteRtGpuAccelerator.so libLiteRtOpenClAccelerator.so; do
  test -f gen/android/app/src/main/jniLibs/arm64-v8a/$so || { echo "ALERT: no $so in jniLibs: run scripts/app/fetch_litert.sh" >&2; exit 2; }
done
# The product bot's belief search loads these by path at startup (src/lib.rs prepare_belief_paths): a build
# without them installs an app whose mode: product refuses every game.
for so in libocgcore_rs.so libygoenv_capi_rs.so; do
  test -f gen/android/app/src/main/jniLibs/arm64-v8a/$so || { echo "ALERT: no $so in jniLibs: run scripts/app/build_android_belief.sh" >&2; exit 2; }
done
rm -rf gen/android/app/build/outputs
taskset -c "${CORES:-0-3}" npx --yes @tauri-apps/cli@^2 android build "${TAURI_FLAGS[@]}" --apk --target aarch64 --features belief "$@"
ls -la gen/android/app/build/outputs/apk/*/$MODE/*.apk
if [ "$MODE" = release ]; then
  APK=$(ls gen/android/app/build/outputs/apk/*/release/*.apk | head -1)
  case "$APK" in
    *-unsigned*) echo "ALERT: $APK is unsigned: create ../keystore.properties (plan §6.3.3, T7)" >&2; exit 2 ;;
  esac
  echo "build_android: release APK $APK"
fi
