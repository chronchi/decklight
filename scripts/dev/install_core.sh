#!/usr/bin/env bash
# Install a Rust core built elsewhere (a FULL build pulled from vast: runs/core-full-<date>/) as build/rust/libocgcore_rs.so.
#   bash scripts/dev/install_core.sh runs/core-full-<date>
# The capi and the belief worlds load this exact path (one core copy, NOTEBOOK 2026-11-23 09:40), so it is replaced only
# while no run holds build/rust/.core-in-use.lock (a live product launcher holds it shared): stop the run between games,
# install, relaunch. Exit 3: checksum mismatch, a run holds the lock, or not a full build.
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=${1:?usage: install_core.sh runs/<core build dir>}
SO=$SRC/libocgcore_rs.so
[ -s "$SO" ] || { echo "ALERT install_core: no $SO: pull the vast build first" >&2; exit 3; }
(cd "$SRC" && sha256sum -c --quiet <(sed "s#  .*/#  #" SHA256SUMS)) || { echo "ALERT install_core: $SO does not match $SRC/SHA256SUMS: re-pull it" >&2; exit 3; }
SZ=$(stat -c %s "$SO")
[ "$SZ" -gt 300000000 ] || { echo "ALERT install_core: $SO is $SZ bytes, not a FULL build" >&2; exit 3; }
OUT=build/rust
exec 9>"$OUT/.core-in-use.lock"
flock -n -x 9 || { echo "ALERT install_core: a run is using $OUT/libocgcore_rs.so: stop it between games (runner), then rerun" >&2; exit 3; }
cp "$SO" "$OUT/libocgcore_rs.so.new"
cp "$SRC/cards_only.txt" "$OUT/cards_only.txt.new"
mv -f "$OUT/libocgcore_rs.so.new" "$OUT/libocgcore_rs.so"
mv -f "$OUT/cards_only.txt.new" "$OUT/cards_only.txt"
echo "installed $SO ($SZ bytes, $(sha256sum "$OUT/libocgcore_rs.so" | cut -c1-12)) as $OUT/libocgcore_rs.so"
