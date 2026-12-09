#!/usr/bin/env bash
# Build MyCard's ygopro-core (Fluorohydride fork) for replay diagnostics and for the ADR 0013 stage 1a.0
# instrumentation target.
#
# A replay's date selects its scripts, card DB and pre-release package (make_bundle.py + yrp2_replay.py); it does
# not select a historical core. Four historical core builds did not rescue any tested desync (NOTEBOOK 2026-11-16
# 23:15), so one pinned core is used for traces.
#   scripts/data/mycard/build_core.sh <rev> [extra CXXFLAGS]   # legacy diagnostic build -> src/build-<rev>,
#                                                         # built from the src/mccore history at <rev>
#   scripts/data/mycard/build_core.sh upstream                 # src/core (1f7769c) -> src/build; this is the
#                                                         # 2026-11-09 unpatched oracle and is never overwritten
#   scripts/data/mycard/build_core.sh patched [extra CXXFLAGS] # src/core + the tracked 1a.0 patch -> a separate
#                                                         # src/build-instrumented-<patch sha8> directory
#   scripts/data/mycard/build_core.sh metadata [extra CXXFLAGS] # src/core + the unchanged 1a.0 patch + the tracked
#                                                         # metadata delta -> src/build-metadata-<meta sha8>;
#                                                         # a cached binary is reused only on an exact
#                                                         # provenance match (source rev, both patches,
#                                                         # flags, compiler, command hash, binary hash)
set -euo pipefail
rev=$1; flags=${2:--O2}
root=$(cd "$(dirname "$0")/../../.." && pwd)
src=$root/data/cache/mycard/src
patch_rel=scripts/data/mycard/patches/mycard-core-instrumentation-1a0.patch
patch_file=$root/$patch_rel
metadata_patch_rel=scripts/data/mycard/patches/mycard-core-metadata-v1.patch
metadata_patch_file=$root/$metadata_patch_rel
source_rev=1f7769cd40dbb13fc6ec33de7ac99757425e1f22

write_provenance() {
  local out=$1 target=$2 patch_sha=$3
  python3 - "$out" "$target" "$source_rev" "$patch_rel" "$patch_sha" "$flags" <<'PY'
import hashlib, json, os, platform, subprocess, sys, time
out, target, rev, patch_rel, patch_sha, flags = sys.argv[1:7]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
files = {}
if os.path.exists(os.path.join(out, "libocgcore.so")):
    files["libocgcore.so"] = sha(os.path.join(out, "libocgcore.so"))
cmds = os.path.join(out, "cmds.txt")
try: cxx = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
except Exception: cxx = "unknown"
doc = {"target": target, "source_rev": rev, "patch": patch_rel, "patch_sha256": patch_sha,
       "cxx_flags": flags, "cxx": cxx, "platform": platform.platform(), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "cmds_sha256": sha(cmds) if os.path.exists(cmds) else None, "files": files}
with open(os.path.join(out, "provenance.json"), "w") as f:
    json.dump(doc, f, indent=1, sort_keys=True)
    f.write("\n")
PY
}

# The metadata sibling is cumulative: the unchanged raw patch, then the metadata delta. Provenance
# records the source rev, both patch hashes, flags, compiler, command hash and binary hash; a cached
# binary is reused only when every one of those fields matches exactly.
write_metadata_provenance() {
  local out=$1 raw_rel=$2 raw_sha=$3 meta_rel=$4 meta_sha=$5
  python3 - "$out" "$source_rev" "$raw_rel" "$raw_sha" "$meta_rel" "$meta_sha" "$flags" <<'PY'
import hashlib, json, os, platform, subprocess, sys, time
out, rev, raw_rel, raw_sha, meta_rel, meta_sha, flags = sys.argv[1:8]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
files = {}
if os.path.exists(os.path.join(out, "libocgcore.so")):
    files["libocgcore.so"] = sha(os.path.join(out, "libocgcore.so"))
cmds = os.path.join(out, "cmds.txt")
try: cxx = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
except Exception: cxx = "unknown"
doc = {"target": "metadata", "source_rev": rev,
       "raw_patch": {"path": raw_rel, "sha256": raw_sha},
       "metadata_patch": {"path": meta_rel, "sha256": meta_sha},
       "cxx_flags": flags, "cxx": cxx, "platform": platform.platform(),
       "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "cmds_sha256": sha(cmds) if os.path.exists(cmds) else None, "files": files,
       "metadata_row_limit": 4096, "metadata_symbol": "get_message_with_meta_v1"}
with open(os.path.join(out, "provenance.json"), "w") as f:
    json.dump(doc, f, indent=1, sort_keys=True)
    f.write("\n")
PY
}

verify_metadata_provenance() {
  local out=$1 raw_rel=$2 raw_sha=$3 meta_rel=$4 meta_sha=$5
  python3 - "$out" "$source_rev" "$raw_rel" "$raw_sha" "$meta_rel" "$meta_sha" "$flags" <<'PY'
import hashlib, json, os, subprocess, sys
out, rev, raw_rel, raw_sha, meta_rel, meta_sha, flags = sys.argv[1:8]
def fail(msg):
    print(f"ALERT build_core: cached metadata provenance mismatch: {msg}", file=sys.stderr)
    sys.exit(3)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
prov = os.path.join(out, "provenance.json")
if not os.path.exists(prov):
    fail(f"{prov} is missing")
doc = json.load(open(prov))
if doc.get("target") != "metadata": fail(f"target is {doc.get('target')!r}")
if doc.get("source_rev") != rev: fail(f"source_rev is {doc.get('source_rev')}")
if (doc.get("raw_patch") or {}).get("path") != raw_rel: fail("raw patch path differs")
if (doc.get("raw_patch") or {}).get("sha256") != raw_sha: fail("raw patch hash differs")
if (doc.get("metadata_patch") or {}).get("path") != meta_rel: fail("metadata patch path differs")
if (doc.get("metadata_patch") or {}).get("sha256") != meta_sha: fail("metadata patch hash differs")
if doc.get("cxx_flags") != flags: fail(f"flags {doc.get('cxx_flags')!r} != {flags!r}")
try: cxx = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
except Exception: cxx = "unknown"
if doc.get("cxx") != cxx: fail(f"compiler {doc.get('cxx')!r} != {cxx!r}")
cmds = os.path.join(out, "cmds.txt")
if not os.path.exists(cmds): fail("cmds.txt is missing")
if doc.get("cmds_sha256") != sha(cmds): fail("command hash differs")
so = os.path.join(out, "libocgcore.so")
if not os.path.exists(so): fail("libocgcore.so is missing")
if (doc.get("files") or {}).get("libocgcore.so") != sha(so): fail("binary hash differs")
if doc.get("metadata_row_limit") != 4096: fail("metadata row limit differs")
if doc.get("metadata_symbol") != "get_message_with_meta_v1": fail("metadata symbol differs")
print(f"metadata cache verified: {out}/libocgcore.so sha256 {sha(so)}")
print(f"  raw patch {raw_sha}")
print(f"  metadata patch {meta_sha}")
print(f"  flags {flags}; compiler {cxx}; cmds {doc['cmds_sha256']}")
PY
}

if [ "$rev" = metadata ]; then
  [ -f "$patch_file" ] || { echo "ALERT build_core: missing $patch_rel" >&2; exit 3; }
  [ -f "$metadata_patch_file" ] || { echo "ALERT build_core: missing $metadata_patch_rel" >&2; exit 3; }
  raw_sha=$(sha256sum "$patch_file" | cut -d' ' -f1)
  meta_sha=$(sha256sum "$metadata_patch_file" | cut -d' ' -f1)
  out=$src/build-metadata-${meta_sha:0:8}
  if [ -f "$out/libocgcore.so" ]; then
    verify_metadata_provenance "$out" "$patch_rel" "$raw_sha" "$metadata_patch_rel" "$meta_sha" || exit 3
    exit 0
  fi
  # A directory without a binary is disposable staging from an interrupted build, not evidence.
  if [ -e "$out" ]; then rm -rf "$out"; fi
  if [ "$(git -C "$src/core" rev-parse HEAD)" != "$source_rev" ]; then
    echo "ALERT build_core: src/core is not at $source_rev" >&2; exit 3
  fi
  if [ -n "$(git -C "$src/core" status --porcelain)" ]; then
    echo "ALERT build_core: src/core has local changes; refusing to patch a dirty checkout" >&2; exit 3
  fi
  mkdir -p "$out/core"
  cp "$src"/core/*.cpp "$src"/core/*.h "$out/core/"
  ( cd "$out/core" && patch --batch --forward --fuzz=0 -p1 < "$patch_file" >/dev/null )
  ( cd "$out/core" && patch --batch --forward --fuzz=0 -p1 < "$metadata_patch_file" >/dev/null )
  # The metadata delta changes the raw patch's trailing context in ocgapi.h/ocgapi.cpp, so the raw
  # patch cannot be reverse-applied on top of it. Check its own markers and reverse the metadata
  # delta only (that reverse is exact because both patches were applied with --fuzz=0).
  if ! grep -q 'query_select_info' "$out/core/ocgapi.cpp" || ! grep -q 'query_select_info' "$out/core/ocgapi.h" \
     || ! grep -q 'QUERY_CARDID' "$out/core/common.h" || ! grep -q 'QUERY_STATUS_FULL' "$out/core/common.h"; then
    echo "ALERT build_core: raw patch markers are missing from the metadata build copy" >&2; exit 3
  fi
  if ! patch --batch --dry-run -R --fuzz=0 -p1 -d "$out/core" < "$metadata_patch_file" >/dev/null; then
    echo "ALERT build_core: metadata patch is not present in the metadata build copy" >&2; exit 3
  fi
  cd "$out"
  {
    for f in ../lua-5.4.7/src/*.c; do
      b=$(basename "$f" .c); [[ $b == lua || $b == luac ]] && continue
      echo "g++ -x c++ $flags -fPIC -std=c++17 -DLUA_USE_LINUX -c $f -o lua_$b.o"
    done
    for f in core/*.cpp; do echo "g++ $flags -fPIC -std=c++17 -I../lua-5.4.7/src -c $f -o core_$(basename "$f" .cpp).o"; done
  } > cmds.txt
  xargs -P4 -I{} sh -c '{}' < cmds.txt
  g++ -shared $flags -o libocgcore.so ./*.o
  rm -f ./*.o
  if ! nm -D --defined-only libocgcore.so | grep -q ' query_select_info$'; then
    echo "ALERT build_core: query_select_info is not exported by $out/libocgcore.so" >&2; exit 3
  fi
  if ! nm -D --defined-only libocgcore.so | grep -q ' get_message_with_meta_v1$'; then
    echo "ALERT build_core: get_message_with_meta_v1 is not exported by $out/libocgcore.so" >&2; exit 3
  fi
  write_metadata_provenance "$out" "$patch_rel" "$raw_sha" "$metadata_patch_rel" "$meta_sha"
  echo "built $out/libocgcore.so sha256 $(sha256sum "$out/libocgcore.so" | cut -d' ' -f1)"
  echo "  raw patch $raw_sha"
  echo "  metadata patch $meta_sha"
  echo "  provenance $out/provenance.json"
  exit 0
fi

if [ "$rev" = patched ]; then
  [ -f "$patch_file" ] || { echo "ALERT build_core: missing $patch_rel" >&2; exit 3; }
  patch_sha=$(sha256sum "$patch_file" | cut -d' ' -f1)
  out=$src/build-instrumented-${patch_sha:0:8}
  if [ -f "$out/libocgcore.so" ]; then
    echo "have $out/libocgcore.so"
    write_provenance "$out" patched "$patch_sha"
    exit 0
  fi
  if [ "$(git -C "$src/core" rev-parse HEAD)" != "$source_rev" ]; then
    echo "ALERT build_core: src/core is not at $source_rev" >&2; exit 3
  fi
  if [ -n "$(git -C "$src/core" status --porcelain)" ]; then
    echo "ALERT build_core: src/core has local changes; refusing to patch a dirty checkout" >&2; exit 3
  fi
  mkdir -p "$out/core"
  cp "$src"/core/*.cpp "$src"/core/*.h "$out/core/"
  ( cd "$out/core" && patch --batch --forward -p1 < "$patch_file" >/dev/null )
  if ! patch --batch --dry-run -R -p1 -d "$out/core" < "$patch_file" >/dev/null; then
    echo "ALERT build_core: patch is not present in the build copy" >&2; exit 3
  fi
  write_provenance "$out" patched "$patch_sha"
elif [ "$rev" = upstream ]; then
  out=$src/build
  if [ -f "$out/libocgcore.so" ]; then
    echo "have $out/libocgcore.so"
    exit 0
  fi
  # Do not silently replace the historic oracle on a machine that has it. A vast box without it builds normally.
  mkdir -p "$out/core"
  cp "$src"/core/*.cpp "$src"/core/*.h "$out/core/"
  write_provenance "$out" upstream ""
else
  out=$src/build-$rev
  if [ -f "$out/libocgcore.so" ]; then echo "have $out/libocgcore.so"; exit 0; fi
  mkdir -p "$out/core"
  git -C "$src/mccore" archive "$rev" | tar -x -C "$out/core"
  write_provenance "$out" "$rev" ""
fi
cd "$out"
{
  for f in ../lua-5.4.7/src/*.c; do
    b=$(basename "$f" .c); [[ $b == lua || $b == luac ]] && continue
    echo "g++ -x c++ $flags -fPIC -std=c++17 -DLUA_USE_LINUX -c $f -o lua_$b.o"
  done
  for f in core/*.cpp; do echo "g++ $flags -fPIC -std=c++17 -I../lua-5.4.7/src -c $f -o core_$(basename "$f" .cpp).o"; done
} > cmds.txt
xargs -P4 -I{} sh -c '{}' < cmds.txt
g++ -shared $flags -o libocgcore.so ./*.o
rm -f ./*.o
if [ "$rev" = patched ]; then
  if ! nm -D --defined-only libocgcore.so | grep -q ' query_select_info$'; then
    echo "ALERT build_core: query_select_info is not exported by $out/libocgcore.so" >&2; exit 3
  fi
  patch_sha=$(sha256sum "$patch_file" | cut -d' ' -f1)
  write_provenance "$out" patched "$patch_sha"
fi
echo "built $out/libocgcore.so"
