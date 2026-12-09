#!/usr/bin/env bash
# Native EDOPro two-seat capture, isolated: the exact command for runs/adr13-v2-edopro-native.
#
#   bash scripts/eval/audit/native_capture.sh
#
# Isolation is *verified*, not requested (native-capture review B7): `unshare -Urn` is denied on this
# box and `systemd-run -p PrivateNetwork=yes` silently keeps the LAN/tailscale interfaces. bwrap with
# `--unshare-net` gives a namespace whose only interface is `lo`; the repo is the only writable
# path, so a write outside it fails with EROFS. The check is done twice: here, and inside the
# driver, which refuses to launch the server unless `ip -o -4 addr show` is exactly `lo`.
#
# The server is the pinned local Multirole binary in `data/cache/multirole`, started in its existing
# launch directory (`data/cache/multirole/run`, which already holds config.json and the cloned card
# repos). Nothing is built: no Rust core, no cargo, no C++, no network service contact (the repos are
# `file://` remotes; the driver never starts SRVPro, whose config points at live analytics).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${OUT:-runs/adr13-v2-edopro-native}"
RUN_NAME="$(basename "$OUT")"

mkdir -p "$OUT"
# A rerun into the same directory keeps the previous attempt's log as a numbered file.
if [ -s "$OUT/ALERT" ] || [ -s "$OUT/PROGRESS" ]; then
  keep="$OUT/attempt-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$keep"
  mv "$OUT/ALERT" "$OUT/PROGRESS" "$keep"/ 2>/dev/null || true
fi
{
  echo "command: bash scripts/eval/audit/native_capture.sh $*"
  date -u "+%Y-%m-%dT%H:%M:%SZ"
  uname -srm
  echo "out: $OUT"
} > "$OUT/command.txt"

# Disk budget before any data/training job (AGENTS: warn 45 GB, refuse 50 GB).
if ! bash scripts/dev/disk_budget.sh > "$OUT/disk.log" 2>&1; then
  echo "ALERT native_capture: disk budget refused; see $OUT/disk.log" | tee -a "$OUT/ALERT" >&2
  exit 3
fi
tail -1 "$OUT/disk.log"

PY="$(uv run python -c 'import sys; print(sys.executable)')"

exec bwrap --unshare-net --unshare-pid --die-with-parent \
  --ro-bind / / --bind "$ROOT" "$ROOT" --tmpfs /tmp --dev /dev --proc /proc \
  --setenv PYTHONDONTWRITEBYTECODE 1 --chdir "$ROOT" \
  -- bash -s -- "$PY" "$OUT" "$RUN_NAME" <<'INNER'
set -euo pipefail
PY="$1"; OUT="$2"; RUN_NAME="$3"

# Independent shell-level assertion: a fresh network namespace with only loopback.
mapfile -t IFACES < <(ip -o -4 addr show | awk '{print $2}')
if [ "${#IFACES[@]}" -ne 1 ] || [ "${IFACES[0]}" != "lo" ]; then
  msg="ALERT native_capture: not isolated: ipv4 interfaces = ${IFACES[*]:-none}"
  echo "$msg" >&2
  printf '%s\n' "$msg" >> "$OUT/ALERT"
  exit 3
fi
if ip -4 route show | grep -q '^default'; then
  msg="ALERT native_capture: not isolated: a default route exists"
  echo "$msg" >&2
  printf '%s\n' "$msg" >> "$OUT/ALERT"
  exit 3
fi
echo "PROGRESS 0/9 isolated: interfaces=${IFACES[*]}, no default route, repo is the only writable path"

exec "$PY" -u scripts/eval/audit/native_capture.py all --out "$OUT"
INNER
