#!/usr/bin/env bash
# Fetch the release assets after cloning: download the model bundle, the card pack and the server/core tarball from the
# GitHub release, verify each sha256, and install them at the repo root (or under --root).
#
# Usage: bash scripts/release/fetch_release.sh [TAG] [options]
#   TAG default v0.4.0.
#   --file PATH        local models tarball (offline / test), instead of the download
#   --pack-file PATH   local card-pack zip (offline / test)
#   --serve-file PATH  local server tarball (offline / test; it carries the Linux core libraries)
#   --root DIR         install into DIR instead of the repo root
#   --pack-root DIR    where the pack's decks/prior/ unit is installed
#                      (default: DIR/data/cache/wsp_prior/public)
#   --no-pack          do not fetch or install the card pack
#   --no-core          do not fetch or install the Linux core libraries
#   --force            overwrite a file whose sha256 differs (the prior unit is always replaced)
#   Per file: an existing destination with the same sha256 is skipped; a different sha is refused without --force.
#   Exits 2 on a checksum mismatch, before extracting any asset. Works from any cwd.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"

TAG="v0.4.0"
FILE=""
PACK_FILE=""
SERVE_FILE=""
DEST="."
PACK_ROOT=""
DO_PACK=1
DO_CORE=1
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --file) FILE="${2:?--file needs a value}"; shift 2;;
    --file=*) FILE="${1#--file=}"; shift;;
    --pack-file) PACK_FILE="${2:?--pack-file needs a value}"; shift 2;;
    --pack-file=*) PACK_FILE="${1#--pack-file=}"; shift;;
    --serve-file) SERVE_FILE="${2:?--serve-file needs a value}"; shift 2;;
    --serve-file=*) SERVE_FILE="${1#--serve-file=}"; shift;;
    --root) DEST="${2:?--root needs a value}"; shift 2;;
    --root=*) DEST="${1#--root=}"; shift;;
    --pack-root) PACK_ROOT="${2:?--pack-root needs a value}"; shift 2;;
    --pack-root=*) PACK_ROOT="${1#--pack-root=}"; shift;;
    --no-pack) DO_PACK=0; shift;;
    --no-core) DO_CORE=0; shift;;
    --force) FORCE=1; shift;;
    -*) echo "fetch_release: unknown flag $1" >&2; exit 1;;
    *) TAG="$1"; shift;;
  esac
done
# --file/--root are relative to the caller's cwd; everything else to the repo root.
if [ -n "$FILE" ]; then FILE="$(realpath -m "$FILE")"; fi
if [ -n "$PACK_FILE" ]; then PACK_FILE="$(realpath -m "$PACK_FILE")"; fi
if [ -n "$SERVE_FILE" ]; then SERVE_FILE="$(realpath -m "$SERVE_FILE")"; fi
if [ "$DEST" != "." ]; then DEST="$(realpath -m "$DEST")"; fi
cd "$HERE"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# fetch NAME SUMFILE LOCAL: verify the checksum first and set ASSET to the local file. `--file` etc. are honored.
fetch() {
  local name="$1" sumfile="$2" local_file="$3" asset
  if [ ! -f "$sumfile" ]; then
    echo "fetch_release: missing $sumfile (the release has no $name asset for $TAG)" >&2
    exit 1
  fi
  local want
  want="$(awk '{print $1}' "$sumfile")"
  if [ -n "$local_file" ]; then
    asset="$local_file"
  else
    asset="$TMP/$name"
    curl -fL -o "$asset" "https://github.com/chronchi/decklight/releases/download/$TAG/$name"
  fi
  if [ ! -f "$asset" ]; then
    echo "fetch_release: asset not found: $asset" >&2
    exit 1
  fi
  local got
  got="$(sha256sum "$asset" | awk '{print $1}')"
  if [ "$got" != "$want" ]; then
    echo "fetch_release: checksum mismatch for $name (want $want, got $got)" >&2
    exit 2
  fi
  ASSET="$asset"
}

# install_member TARBALL MEMBER DESTFILE: skip when the destination has the same sha, refuse a different one.
install_member() {
  local tarball="$1" member="$2" destfile="$3"
  local sha
  sha="$(tar -xOzf "$tarball" "$member" | sha256sum | awk '{print $1}')"
  if [ -e "$destfile" ]; then
    local cur
    cur="$(sha256sum "$destfile" | awk '{print $1}')"
    if [ "$cur" = "$sha" ]; then
      echo "fetch_release: up to date: $destfile"
      return 0
    fi
    if [ "$FORCE" -ne 1 ]; then
      echo "fetch_release: refusing to overwrite $destfile (sha differs; use --force)" >&2
      exit 1
    fi
  fi
  mkdir -p "$(dirname "$destfile")"
  tar -xOzf "$tarball" "$member" > "$destfile"
  echo "fetch_release: installed $destfile"
}

MODELS_NAME="decklight-models-$TAG.tar.gz"
fetch "$MODELS_NAME" "release/MODELS-$TAG.sha256" "$FILE"
MODELS="$ASSET"

PACK_NAME="decklight-cardpack-$TAG.zip"
if [ "$DO_PACK" -eq 1 ]; then
  fetch "$PACK_NAME" "release/CARDPACK-$TAG.sha256" "$PACK_FILE"
  PACK="$ASSET"
fi

SERVE_NAME="decklight-serve-$TAG-linux-x86_64.tar.gz"
if [ "$DO_CORE" -eq 1 ]; then
  fetch "$SERVE_NAME" "release/SERVE-$TAG.sha256" "$SERVE_FILE"
  SERVE="$ASSET"
fi

mkdir -p "$DEST"
while IFS= read -r member; do
  case "$member" in */) continue;; esac
  install_member "$MODELS" "$member" "$DEST/$member"
done < <(tar -tzf "$MODELS")

if [ "$DO_CORE" -eq 1 ]; then
  tar -tzf "$SERVE" > "$TMP/serve.members"
  for lib in libocgcore_rs.so libygoenv_capi_rs.so; do
    member=""
    for candidate in "lib/$lib" "./lib/$lib"; do
      if grep -qxF "$candidate" "$TMP/serve.members"; then member="$candidate"; break; fi
    done
    if [ -z "$member" ]; then
      echo "fetch_release: $SERVE_NAME has no lib/$lib" >&2
      exit 1
    fi
    install_member "$SERVE" "$member" "$DEST/build/rust/$lib"
  done
fi

if [ "$DO_PACK" -eq 1 ]; then
  EXTRACT="$TMP/pack"
  mkdir -p "$EXTRACT"
  unzip -q "$PACK" -d "$EXTRACT"
  if [ ! -f "$EXTRACT/manifest.json" ] || [ ! -d "$EXTRACT/decks/prior" ]; then
    echo "fetch_release: $PACK_NAME has no manifest.json or decks/prior/" >&2
    exit 1
  fi
  if [ -z "$PACK_ROOT" ]; then PACK_ROOT="$DEST/data/cache/wsp_prior/public"; fi
  # Replace, never merge: the pack's prior unit is the whole directory, and a leftover file would be a stray.
  rm -rf "$PACK_ROOT"
  mkdir -p "$(dirname "$PACK_ROOT")"
  cp -a "$EXTRACT/decks/prior" "$PACK_ROOT"
  echo "fetch_release: installed prior unit into $PACK_ROOT"
  M="$(sha256sum "$EXTRACT/manifest.json" | awk '{print $1}')"
  mkdir -p "$DEST/config/app"
  printf '{"url": "https://github.com/chronchi/decklight/releases/download/%s/%s", "manifest_sha256": "%s"}\n' \
    "$TAG" "$PACK_NAME" "$M" > "$DEST/config/app/pack_source.json"
  echo "fetch_release: wrote $DEST/config/app/pack_source.json (manifest $M)"
fi

echo "fetch_release: done"
