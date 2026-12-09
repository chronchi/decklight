#!/usr/bin/env bash
# Build the MyCard room server (mycard/ygopro `server` branch, YGOPRO_SERVER_MODE) as of a replay date, following
# srvpro/Dockerfile.lite (premake5 5.0.0-beta8, lua 5.4.8, sqlite 3510300, libevent 2.1.12, irrlicht-1.9 headers).
# Sources and objects live in WORK (outside the capped tree); only the stripped binary, the runtime config header and
# provenance.json are copied to data/cache/mycard/src/build-server-<commit8>/.
#
#   bash scripts/data/mycard/build_server.sh [WORK]          # YGOPRO_COMMIT / OCGCORE_COMMIT / IRRLICHT_COMMIT override
#
# As-of choice for the 2026-08-15 cohort: server commit 0bce48f4 (2026-08-13 merge; single_duel.cpp blob 82cecdd3,
# unchanged until the 2026-09-23 merge that re-routes HINT_ZONE to both seats) and the ocgcore it pins (c87afdda).
# The deployed image checks out a floating ocgcore master, so the embedded core is recorded, not claimed equal.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
WORK=${1:-${TMPDIR:-/tmp}/mycard-server-build}
YGOPRO_REPO=https://code.moenext.com/mycard/ygopro.git
YGOPRO_COMMIT=${YGOPRO_COMMIT:-0bce48f4}
OCGCORE_REPO=https://github.com/mycard/ygopro-core.git
OCGCORE_COMMIT=${OCGCORE_COMMIT:-}           # empty = the commit the server tree pins
IRRLICHT_REPO=https://code.moenext.com/mycard/irrlicht-1.9.git
IRRLICHT_COMMIT=${IRRLICHT_COMMIT:-20f86d251624334d53585a1809ea4c7178f72a34}
PREMAKE_URL=https://github.com/premake/premake-core/releases/download/v5.0.0-beta8/premake-5.0.0-beta8-linux.tar.gz
LUA_URL=https://www.lua.org/ftp/lua-5.4.8.tar.gz
SQLITE_URL=https://www.sqlite.org/2026/sqlite-autoconf-3510300.tar.gz
EVENT_URL=https://github.com/libevent/libevent/releases/download/release-2.1.12-stable/libevent-2.1.12-stable.tar.gz
JOBS=${JOBS:-3}

die() { echo "ALERT build_server: $*" >&2; exit 2; }
step() { echo "PROGRESS build_server: $*"; }
mkdir -p "$WORK/dl"
fetch() {  # url -> extracted dir name printed; tarball sha256 recorded
  local url=$1 f="$WORK/dl/$(basename "$1")"
  [ -s "$f" ] || curl -fsSL --retry 3 -o "$f" "$url" || die "download failed: $url"
  echo "$(basename "$f") $(sha256sum "$f" | cut -d' ' -f1)" >> "$WORK/tarballs.sha256"
}
: > "$WORK/tarballs.sha256"

step "1/6 sources"
S=$WORK/ygopro
if [ ! -d "$S/.git" ]; then git clone -q --filter=blob:none --no-checkout "$YGOPRO_REPO" "$S"; fi
git -C "$S" checkout -q --force "$YGOPRO_COMMIT" || die "no commit $YGOPRO_COMMIT"
YGOPRO_FULL=$(git -C "$S" rev-parse HEAD)
TU_BLOB=$(git -C "$S" rev-parse HEAD:gframe/single_duel.cpp)
PIN_CORE=$(git -C "$S" rev-parse HEAD:ocgcore)
OCGCORE_COMMIT=${OCGCORE_COMMIT:-$PIN_CORE}
rm -rf "$S/ocgcore"; git clone -q --filter=blob:none --no-checkout "$OCGCORE_REPO" "$S/ocgcore"
git -C "$S/ocgcore" checkout -q "$OCGCORE_COMMIT" || die "no ocgcore commit $OCGCORE_COMMIT"
if [ ! -d "$S/irrlicht/.git" ]; then rm -rf "$S/irrlicht"; git clone -q "$IRRLICHT_REPO" "$S/irrlicht"; fi
git -C "$S/irrlicht" checkout -q "$IRRLICHT_COMMIT" || die "no irrlicht commit $IRRLICHT_COMMIT"
[ -f "$S/irrlicht/include/irrlicht.h" ] || die "irrlicht tree has no include/irrlicht.h"

step "2/6 dependencies"
for u in "$PREMAKE_URL" "$LUA_URL" "$SQLITE_URL" "$EVENT_URL"; do fetch "$u"; done
mkdir -p "$WORK/bin"; tar -xzf "$WORK/dl/$(basename "$PREMAKE_URL")" -C "$WORK/bin"
PREMAKE=$WORK/bin/premake5; chmod +x "$PREMAKE"; [ -x "$PREMAKE" ] || die "premake5 missing after extract"
cd "$S"
rm -rf lua sqlite3 event
tar -xzf "$WORK/dl/$(basename "$LUA_URL")" && mv lua-5.4.8 lua
tar -xzf "$WORK/dl/$(basename "$SQLITE_URL")" && mv sqlite-autoconf-3510300 sqlite3
tar -xzf "$WORK/dl/$(basename "$EVENT_URL")" && mv libevent-2.1.12-stable event
cp -rf premake/* .

step "3/6 libevent configure"
(cd event && ./configure --disable-openssl --enable-static=yes --enable-shared=no > "$WORK/event-configure.log" 2>&1 \
  && sed -f make-event-config.sed < config.h > ./include/event2/event-config.h) || die "libevent configure failed ($WORK/event-configure.log)"

step "4/6 premake"
BUILD_LUA=1 BUILD_EVENT=1 BUILD_SQLITE=1 BUILD_IRRLICHT=1 USE_SIMD=sse2 "$PREMAKE" gmake > "$WORK/premake.log" 2>&1 \
  || die "premake failed ($WORK/premake.log)"

step "5/6 make (-j$JOBS)"
(cd build && nice make config=release LDFLAGS="-Wl,-z,stack-size=1048576" -j"$JOBS") > "$WORK/make.log" 2>&1 \
  || { tail -30 "$WORK/make.log" >&2; die "make failed ($WORK/make.log)"; }
BIN=$S/bin/release/ygopro; [ -x "$BIN" ] || die "no binary at $BIN"
strip "$BIN"
readelf -W -l "$BIN" | awk '$1 == "GNU_STACK" { ok = ($6 == "0x100000" && $7 == "RW") } END { exit !ok }' \
  || die "GNU_STACK is not 0x100000 RW"

step "6/6 import"
OUT=$ROOT/data/cache/mycard/src/build-server-${YGOPRO_FULL:0:8}
mkdir -p "$OUT/gframe"
cp "$BIN" "$OUT/ygopro"; cp gframe/config.h "$OUT/gframe/config.h"; cp lflist.conf "$OUT/lflist.conf"
python3 - "$OUT" <<PY
import json, sys, hashlib, pathlib
out = pathlib.Path(sys.argv[1])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
doc = {
  "ygopro": {"repo": "$YGOPRO_REPO", "commit": "$YGOPRO_FULL", "single_duel_cpp_blob": "$TU_BLOB"},
  "ocgcore": {"repo": "$OCGCORE_REPO", "commit": "$(git -C "$S/ocgcore" rev-parse HEAD)", "tree_pin": "$PIN_CORE"},
  "irrlicht": {"repo": "$IRRLICHT_REPO", "commit": "$(git -C "$S/irrlicht" rev-parse HEAD)"},
  "tarballs": dict(l.split() for l in open("$WORK/tarballs.sha256") if l.strip()),
  "toolchain": "$(${CXX:-g++} --version | head -1)",
  "flags": "BUILD_LUA=1 BUILD_EVENT=1 BUILD_SQLITE=1 BUILD_IRRLICHT=1 USE_SIMD=sse2; LDFLAGS=-Wl,-z,stack-size=1048576",
  "binary_sha256": sha(out / "ygopro"),
  "config_h_sha256": sha(out / "gframe/config.h"),
}
(out / "provenance.json").write_text(json.dumps(doc, indent=1) + "\n")
print(json.dumps(doc, indent=1))
PY
step "done $OUT"
