#!/usr/bin/env bash
# Fetch the release assets after cloning: download the model bundle and the server/core tarball from the GitHub
# release, verify each sha256, and install them at the repo root (or under --root).
#
# Usage: bash scripts/release/fetch_release.sh [TAG] [options]
#   TAG default v0.4.0.
#   --file PATH        local models tarball (offline / test), instead of the download
#   --serve-file PATH  local server tarball (offline / test; it carries the Linux core libraries, the card-text
#                      tables and the prior)
#   --root DIR         install into DIR instead of the repo root
#   --no-core          do not fetch or install the server tarball: skips the Linux core libraries, the card-text
#                      tables and the opponent-deck prior unit (the release ships no card-data update asset)
#   --force            overwrite a file or prior unit whose content differs
#   Per file: an existing destination with the same sha256 is skipped; a different sha is refused without --force.
#   The prior unit is extracted from the verified serve tarball, validated, and replaces
#   data/cache/wsp_prior/public only when its complete file set differs (refused without --force).
#   Exits 2 on a checksum mismatch, before extracting any asset. Works from any cwd.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"

TAG="v0.4.0"
FILE=""
SERVE_FILE=""
DEST="."
DO_CORE=1
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --file) FILE="${2:?--file needs a value}"; shift 2;;
    --file=*) FILE="${1#--file=}"; shift;;
    --serve-file) SERVE_FILE="${2:?--serve-file needs a value}"; shift 2;;
    --serve-file=*) SERVE_FILE="${1#--serve-file=}"; shift;;
    --root) DEST="${2:?--root needs a value}"; shift 2;;
    --root=*) DEST="${1#--root=}"; shift;;
    --no-core) DO_CORE=0; shift;;
    --force) FORCE=1; shift;;
    -*) echo "fetch_release: unknown flag $1" >&2; exit 1;;
    *) TAG="$1"; shift;;
  esac
done
# --file/--root are relative to the caller's cwd; everything else to the repo root.
if [ -n "$FILE" ]; then FILE="$(realpath -m "$FILE")"; fi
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

  # The locale card-text tables (`data/cache/app/locale/<tag>/texts.cdb`) also ship inside the serve tarball.
  LOCALE_PTBR=0
  while IFS= read -r raw_member; do
    member="${raw_member#./}"
    case "$member" in
      data/cache/app/locale/*/texts.cdb)
        tag="${member#data/cache/app/locale/}"
        tag="${tag%/texts.cdb}"
        if [ -z "$tag" ] || [ "$tag" = "." ] || [ "$tag" = ".." ] || [ "${tag#*/}" != "$tag" ]; then
          continue
        fi
        install_member "$SERVE" "$raw_member" "$DEST/$member"
        if [ "$tag" = "pt-BR" ]; then LOCALE_PTBR=1; fi
        ;;
    esac
  done < "$TMP/serve.members"
  if [ "$LOCALE_PTBR" -ne 1 ]; then
    echo "fetch_release: $SERVE_NAME has no data/cache/app/locale/pt-BR/texts.cdb" >&2
    exit 1
  fi

  # The stock opponent-deck prior ships inside the checksum-verified serve tarball. Extract and validate it
  # into a temporary directory before touching any existing destination.
  PRIOR_PREFIX=""
  for candidate in "./data/cache/wsp_prior/public/" "data/cache/wsp_prior/public/"; do
    if grep -q "^${candidate}" "$TMP/serve.members"; then PRIOR_PREFIX="$candidate"; break; fi
  done
  if [ -z "$PRIOR_PREFIX" ]; then
    echo "fetch_release: $SERVE_NAME has no data/cache/wsp_prior/public" >&2
    exit 1
  fi
  PRIOR_MEMBER="${PRIOR_PREFIX%/}"
  UNPACK="$TMP/serve-prior"
  mkdir -p "$UNPACK"
  tar -xzf "$SERVE" -C "$UNPACK" "$PRIOR_MEMBER"
  PRIOR_SRC="$UNPACK/${PRIOR_MEMBER#./}"
  if [ ! -d "$PRIOR_SRC" ] || [ ! -s "$PRIOR_SRC/catalog.shipped.json" ]; then
    echo "fetch_release: $SERVE_NAME has no valid prior unit (missing catalog.shipped.json)" >&2
    exit 1
  fi
  PRIOR_DEST="$DEST/data/cache/wsp_prior/public"
  if [ -e "$PRIOR_DEST" ]; then
    if diff -qr "$PRIOR_DEST" "$PRIOR_SRC" >/dev/null 2>&1; then
      echo "fetch_release: up to date: $PRIOR_DEST"
    elif [ "$FORCE" -ne 1 ]; then
      echo "fetch_release: refusing to overwrite $PRIOR_DEST (content differs; use --force)" >&2
      exit 1
    else
      rm -rf "$PRIOR_DEST"
      mkdir -p "$(dirname "$PRIOR_DEST")"
      cp -a "$PRIOR_SRC" "$PRIOR_DEST"
      echo "fetch_release: installed prior unit into $PRIOR_DEST"
    fi
  else
    mkdir -p "$(dirname "$PRIOR_DEST")"
    cp -a "$PRIOR_SRC" "$PRIOR_DEST"
    echo "fetch_release: installed prior unit into $PRIOR_DEST"
  fi
fi

echo "fetch_release: done"
