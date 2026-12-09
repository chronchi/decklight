#!/usr/bin/env bash
# Build the decklight desktop app (with the product bot: `--features belief` + the Linux core the release ships) and
# install it for this user, no sudo: the app, the two belief libraries and its ONNX Runtime go to
# ~/.local/share/decklight/ (DECKLIGHT_HOME to change it), the launcher and a menu entry to that directory and
# ~/.local/share/applications/ (DECKLIGHT_APPS to change it).
# Needs Rust (rustup), uv, the WebKitGTK build packages (README "Install"), the app data
# (scripts/release/fetch_release.sh) and the neutral Linux core in build/rust/ (fetch_release.sh extracts the
# decklight-serve asset's lib/ pair; a core built at this machine's home path is refused, plan §4.6).
# The build cache (rust/app/target/release, ~3 GB) is deleted afterwards; --keep-build keeps it for faster rebuilds.
#     rust/app/install_linux.sh [--keep-build]
# Then start the app from the menu, `$DEST/decklight`, or directly as `$DEST/decklight-app` (the app finds its own
# libraries; no LD_LIBRARY_PATH needed: the two libs use their $ORIGIN rpath).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${DECKLIGHT_HOME:-$HOME/.local/share/decklight}"
APPS="${DECKLIGHT_APPS:-$HOME/.local/share/applications}"
KEEP=0
[ "${1:-}" = "--keep-build" ] && KEEP=1
export PATH="$HOME/.cargo/bin:$PATH"
die() { echo "ALERT install_linux: $*" >&2; exit 1; }

command -v cargo >/dev/null || die "no Rust toolchain: install it from https://rustup.rs, then run this again"
command -v uv >/dev/null || die "no uv: install it from https://docs.astral.sh/uv/, then run this again"
command -v readelf >/dev/null || die "no readelf (binutils): install binutils, then run this again"
pkg-config --exists webkit2gtk-4.1 javascriptcoregtk-4.1 libsoup-3.0 2>/dev/null ||
  die "the WebKitGTK build packages are missing: install them as in the README's Install section, then run this again"

cd "$ROOT"
echo "install_linux: 1/5 the app's data (web client, cards, models)"
uv sync --group onnx --group web
uv run python scripts/app/build_app_assets.py
ORT="$(ls .venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so.* 2>/dev/null | sort -V | tail -1)"
[ -n "$ORT" ] || die "no libonnxruntime.so in .venv: run 'uv sync --group onnx' and check it installs onnxruntime"

echo "install_linux: 2/5 checking the Linux belief libraries (build/rust)"
CORE=build/rust/libocgcore_rs.so
CAPI=build/rust/libygoenv_capi_rs.so
for f in "$CORE" "$CAPI"; do
  [ -f "$f" ] || die "no $f: run scripts/release/fetch_release.sh (the decklight-serve asset carries the Linux core), then run this again"
done
for f in "$CORE" "$CAPI"; do
  if grep -a -qF "$HOME" "$f"; then
    die "$f carries this machine's home path ($HOME): it was not built at a neutral path (plan §4.6); take the pair from the decklight-serve release asset"
  fi
done
NEEDED="$(readelf -d "$CAPI" | sed -n 's/.*NEEDED.*\[\(.*\)\].*/\1/p' | grep ocgcore || true)"
[ "$NEEDED" = "libocgcore_rs.so" ] ||
  die "$CAPI records NEEDED '${NEEDED}', not the bare soname libocgcore_rs.so: it was linked by path (plan §1.6/N1); take the pair from the decklight-serve release asset"
CORE_SONAME="$(readelf -d "$CORE" | sed -n 's/.*SONAME.*\[\(.*\)\].*/\1/p')"
[ "$CORE_SONAME" = "libocgcore_rs.so" ] ||
  die "$CORE has no soname libocgcore_rs.so (plan §1.6/N1); take the pair from the decklight-serve release asset"

echo "install_linux: 3/5 building the app with the product bot (--features belief; the first build takes a while)"
scripts/dev/patch_core.sh
jobs=$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))
(cd rust/app/src-tauri && CARGO_BUILD_JOBS=$jobs cargo build --release --features belief)
BIN=rust/app/target/release/decklight-app
[ -x "$BIN" ] || die "the build finished without $BIN"

echo "install_linux: 4/5 installing to $DEST"
mkdir -p "$DEST" "$APPS"
install -m 755 "$BIN" "$DEST/decklight-app"
install -m 755 "$CORE" "$DEST/libocgcore_rs.so"          # next to the app: own_lib_dir() resolves the exe dir
install -m 755 "$CAPI" "$DEST/libygoenv_capi_rs.so"
install -m 644 "$ORT" "$DEST/libonnxruntime.so"           # the app loads it from its own folder
install -m 644 rust/app/src-tauri/icons/128x128@2x.png "$DEST/decklight.png"
cat > "$DEST/decklight" <<'EOF'
#!/usr/bin/env bash
# decklight launcher: the app exports these itself; setting them here as well makes a shell start work and keeps the
# core resolvable if the binary is started from elsewhere (the two libraries use their $ORIGIN rpath).
set -euo pipefail
DEST="$(cd "$(dirname "$0")" && pwd)"
export YGO_CAPI_RS="$DEST/libygoenv_capi_rs.so"
export YGO_OCGCORE_RS="$DEST/libocgcore_rs.so"
export LD_LIBRARY_PATH="$DEST${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$DEST/decklight-app" "$@"
EOF
chmod 755 "$DEST/decklight"
cat > "$APPS/decklight.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=decklight
Comment=Play and study Yu-Gi-Oh! with a learned duelist
Exec=$DEST/decklight
Icon=$DEST/decklight.png
Terminal=false
Categories=Game;CardGame;
EOF
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS" || true

if [ "$KEEP" = 0 ]; then
  echo "install_linux: 5/5 deleting the build cache (rust/app/target/release)"
  rm -rf rust/app/target/release
else
  echo "install_linux: 5/5 build cache kept (--keep-build)"
fi
echo "install_linux: OK: decklight (with the product bot) is in your app menu; run $DEST/decklight or $DEST/decklight-app"
