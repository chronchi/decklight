#!/usr/bin/env bash
# Box-side G4b public dogfood. All gate artifacts are under runs/<name>/gate.
set -uo pipefail
NAME=${1:?usage: vast_online_g4b.sh <name>}
cd /workspace/ygo-zero || exit 3
OUT="$PWD/runs/$NAME"
mkdir -p "$OUT" || exit 3
umask 077
exec > >(tee -a "$OUT/build.log") 2>&1
alert() { echo "ALERT $*" | tee -a "$OUT/ALERT"; }
progress() { echo "PROGRESS $*" | tee -a "$OUT/PROGRESS"; }

[ -s data/cards/emb/qwen3-0.6b-d512.npz ] \
  || { alert "embedding vocabulary missing (ship data/cards/emb/qwen3-0.6b-d512.npz)"; exit 3; }
progress "G4b installing build dependencies"
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build pkg-config g++) \
  > "$OUT/setup.log" 2>&1 || { alert "build dependencies failed (setup.log)"; exit 3; }
TOOLS="$PWD/data/cache/g4b-tools"
export CARGO_HOME="$TOOLS/cargo" RUSTUP_HOME="$TOOLS/rustup"
export PATH="$TOOLS/bin:$CARGO_HOME/bin:$PATH"
export UV_CACHE_DIR="$TOOLS/uv-cache"
export RUST_MIN_STACK=268435456
command -v uv >/dev/null || (
  curl -LsSf https://astral.sh/uv/install.sh | UV_UNMANAGED_INSTALL="$TOOLS/bin" sh
) >> "$OUT/setup.log" 2>&1 || { alert "uv install failed (setup.log)"; exit 3; }
curl -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.99.1 \
  >> "$OUT/setup.log" 2>&1 || { alert "rustup failed (setup.log)"; exit 3; }

progress "G4b building the core"
bash scripts/dev/build_core.sh > "$OUT/core.log" 2>&1 \
  || { alert "core build failed (core.log)"; exit 3; }
progress "G4b building decklight-serve and edopro-join"
cargo build --manifest-path rust/Cargo.toml --release -j "$(nproc)" \
  -p decklight-server --bin decklight-serve -p decklight-tools --bin edopro-join \
  > "$OUT/cargo.log" 2>&1 || { alert "cargo build failed (cargo.log)"; exit 3; }
for bin in rust/target/release/{decklight-serve,edopro-join}; do
  [ -x "$bin" ] || { alert "$bin is missing after the build"; exit 3; }
done

# Ship the binaries back so later live runs can go from the laptop without a rebuild (user 2026-12-11).
mkdir -p "$OUT/bin" && cp rust/target/release/{decklight-serve,edopro-join} "$OUT/bin/" \
  && { [ ! -f build/core/libocgcore.so ] || cp build/core/libocgcore.so "$OUT/bin/"; } \
  && (ldd rust/target/release/decklight-serve; ldd rust/target/release/edopro-join) > "$OUT/bin/ldd.txt" 2>&1 \
  || alert "could not copy the binaries to $OUT/bin"
[ "${G4B_BUILD_ONLY:-0}" = 1 ] && { progress "G4b build only: binaries in runs/$NAME/bin"; progress "G4b complete"; echo '{}' > "$OUT/summary.json"; exit 0; }
progress "G4b running loopback legality checks and one public match"
DECKLIGHT_NO_WARM=1 uv run --no-project --with websockets python -u scripts/app/room_gate.py \
  --rust-bin rust/target/release/decklight-serve --vs live --server "EU Central (Casual)" \
  --best-of 3 --match-timeout 2700 --out "$OUT/gate" 2>&1 | tee "$OUT/gate.log" | while IFS= read -r line; do
    printf '%s\n' "$line"
    case "$line" in
      "PROGRESS "*) printf '%s\n' "$line" >> "$OUT/PROGRESS" ;;
      "ALERT "*) printf '%s\n' "$line" >> "$OUT/ALERT" ;;
    esac
  done
rc=${PIPESTATUS[0]}

cp "$OUT/gate/summary.json" "$OUT/summary.json" || { alert "no gate summary (exit $rc)"; exit 3; }
[ "$rc" = 0 ] || { alert "the gate exited $rc"; exit "$rc"; }
[ ! -s "$OUT/ALERT" ] || exit 3
grep -q '^PROGRESS G4b cleanup pass ' "$OUT/PROGRESS" || { alert "public room cleanup was never confirmed"; exit 3; }
progress "G4b complete"
