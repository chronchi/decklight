#!/usr/bin/env bash
# Build the C++ env extension -> src/decklight/_ygoenv*.so (needs build/core from build_core.sh).
# With YGO_CORE=rust: decklight/_ygoenv_rs*.so against the Rust shim (scripts/dev/build_rust_core.sh).
set -euo pipefail
# Install by rename, never cp over the old file: a running bot has it mmapped, and overwriting the same inode
# segfaults it when it first touches a replaced page (two long jobs exited -11, NOTEBOOK 2026-11-10 14:23).
install_so() { local f; for f in "$@"; do cp "$f" "src/decklight/.$(basename "$f").tmp" && mv -f "src/decklight/.$(basename "$f").tmp" "src/decklight/$(basename "$f")"; done; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# CAPI_ONLY=1: only the plain shared library `libygoenv_capi_rs.so` the Rust bot dlopens, no Python extension and
# nothing installed into src/decklight. That is the shipped desktop env library (plan §1.6/R3-M2): built against the
# neutral Linux core, with `$ORIGIN` as its RUNPATH so the pair resolves from lib/ without LD_LIBRARY_PATH.
if [ "${CAPI_ONLY:-0}" = 1 ]; then
    CAPI_OUT="${CAPI_OUT:-$ROOT/build/ygoenv_capi}"
    OCGCORE_DIR="${OCGCORE_DIR:-$ROOT/build/rust}"
    [ -f "$OCGCORE_DIR/libocgcore_rs.so" ] || {
        echo "ERROR build_ext.sh: no $OCGCORE_DIR/libocgcore_rs.so (build the core first; the C-ABI library links it by soname)" >&2
        exit 3
    }
    if [ ! -f "$CAPI_OUT/build.ninja" ]; then
        uv run --group dev meson setup "$CAPI_OUT" cpp/ygoenv -Dcore=rust -Dbelief=false \
            -Dcapi_only=true -Docgcore_dir="$OCGCORE_DIR" --buildtype=release || { rm -rf "$CAPI_OUT"; exit 1; }
    else
        uv run --group dev meson configure "$CAPI_OUT" -Dcore=rust -Dcapi_only=true \
            -Docgcore_dir="$OCGCORE_DIR" >/dev/null
    fi
    uv run --group dev ninja -C "$CAPI_OUT"
    mkdir -p build/rust
    cp "$CAPI_OUT/libygoenv_capi_rs.so" build/rust/.libygoenv_capi_rs.so.tmp &&
        mv -f build/rust/.libygoenv_capi_rs.so.tmp build/rust/libygoenv_capi_rs.so
    ls -l build/rust/libygoenv_capi_rs.so
    exit 0
fi
if [ "${YGO_CORE:-cpp}" = rust ]; then
    OUT="$ROOT/build/ygoenv_rs"
    [ -f build/rust/libocgcore_rs.so ] || scripts/dev/build_rust_core.sh
    if [ ! -f "$OUT/build.ninja" ]; then
        uv run --group dev meson setup "$OUT" cpp/ygoenv -Dcore=rust -Dbelief=true || { rm -rf "$OUT"; exit 1; }
    else
        # The desktop extension always carries the belief bindings; make sure an older build dir
        # (configured without them) gets them too (cheap; the shim is built with --features belief).
        uv run --group dev meson configure "$OUT" -Dbelief=true >/dev/null
    fi
    uv run --group dev ninja -C "$OUT"
    install_so "$OUT"/_ygoenv_rs*.so
    ls -l src/decklight/_ygoenv_rs*.so
    # YGO_CAPI_RS=1: also the plain shared library the Rust bot dlopens (ygoenv-sys `dyn-rust-core`).
    if [ "${YGO_CAPI_RS:-0}" = 1 ]; then
        cp "$OUT/libygoenv_capi_rs.so" build/rust/.libygoenv_capi_rs.so.tmp
        mv -f build/rust/.libygoenv_capi_rs.so.tmp build/rust/libygoenv_capi_rs.so
        ls -l build/rust/libygoenv_capi_rs.so
    fi
else
    OUT="$ROOT/build/ygoenv"
    [ -f build/core/libocgcore.so ] || scripts/dev/build_core.sh
    if [ ! -f "$OUT/build.ninja" ]; then
        uv run --group dev meson setup "$OUT" cpp/ygoenv || { rm -rf "$OUT"; exit 1; }
    fi
    uv run --group dev ninja -C "$OUT"
    install_so "$OUT"/_ygoenv*.so
    ls -l src/decklight/_ygoenv*.so
fi
