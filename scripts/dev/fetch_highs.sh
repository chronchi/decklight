#!/usr/bin/env bash
# Fetch the HiGHS source the belief reconstruction's flow solver builds (vendored highs/ crate).
#
# HiGHS is third-party C++ source (MIT), so it does not live in this repository: this script
# downloads the exact commit `highs/build.rs` builds and puts it at
# third_party/tsoj-belief/HiGHS (gitignored). Idempotent: an existing checkout of the same commit
# is left alone; anything else is replaced (pass --force to re-fetch anyway).
#
# Only the belief build needs it (scripts/dev/build_rust_core.sh --features belief). A plain build of
# rust/ocgshim never compiles the bot crate, so it never needs HiGHS.
#
#     scripts/dev/fetch_highs.sh [--force]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$ROOT/third_party/tsoj-belief/HiGHS"
MARKER=".ygo-zero-commit"
# HiGHS v1.12.0 (the version scipy 1.18 bundles; the one tsoj's highs/ binding was written for).
COMMIT="755a8e027a99a8d4ecf153a8dde4b2a767cdf384"
URL="https://codeload.github.com/ERGO-Code/HiGHS/tar.gz/$COMMIT"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

if [ "$FORCE" = 0 ] && [ -f "$DEST/CMakeLists.txt" ] && [ -f "$DEST/Version.txt" ] \
   && [ "$(cat "$DEST/$MARKER" 2>/dev/null)" = "$COMMIT" ]; then
    echo "HiGHS already at $DEST ($COMMIT)"
    exit 0
fi
if ! command -v curl >/dev/null || ! command -v tar >/dev/null; then
    echo "fetch_highs: need curl and tar (apt install curl tar), or place HiGHS $COMMIT at $DEST yourself" >&2
    exit 2
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
echo "fetching HiGHS $COMMIT -> $DEST"
if ! curl -fsSL --retry 3 --max-time 600 -o "$TMP/highs.tar.gz" "$URL"; then
    echo "fetch_highs: download failed ($URL): check the network, or place the source at $DEST yourself" >&2
    exit 3
fi
tar -xzf "$TMP/highs.tar.gz" -C "$TMP"
SRC="$TMP/HiGHS-$COMMIT"
if [ ! -d "$SRC" ]; then
    echo "fetch_highs: the tarball has no HiGHS-$COMMIT/ (unexpected layout)" >&2
    exit 4
fi
rm -rf "$DEST"
mkdir -p "$(dirname "$DEST")"
mv "$SRC" "$DEST"
printf '%s' "$COMMIT" > "$DEST/$MARKER"
if ! grep -q '^HIGHS_MAJOR=1$' "$DEST/Version.txt" || ! grep -q '^HIGHS_MINOR=12$' "$DEST/Version.txt"; then
    echo "fetch_highs: $DEST is not HiGHS 1.12 ($(head -3 "$DEST/Version.txt" | tr '\n' ' '))" >&2
    exit 5
fi
echo "HiGHS 1.12.0 ready at $DEST"
