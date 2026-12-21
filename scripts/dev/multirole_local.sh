#!/usr/bin/env bash
# Build and run a local Multirole (the server behind EDOPro's public lobbies) for client tests.
#
#   scripts/dev/multirole_local.sh [WORKDIR] [CARD_DIR...]   # default WORKDIR: data/cache/multirole
#
# Each CARD_DIR is a custom-card git repo laid out like a bundle's `cards` dir (`*.cdb` + `script/*.lua`),
# e.g. ZedjaCustomCards: it becomes one more Multirole repo, observed by the script and card-data providers.
#   uv run python scripts/eval/audit/multirole_check.py --games 3 --bot raw-blueeyes
#
# Build tools (meson, ninja) come from uv. Multirole's C++ libraries (Boost >= 1.78, libgit2,
# OpenSSL, SQLite, fmt) are not Python packages; without root (no apt) they come from a conda
# env inside WORKDIR. With root (a vast box), MULTIROLE_DEPS=apt uses the system packages the
# caller installed (they must already be there: this script never calls apt). With podman or
# docker, Multirole's own Dockerfile is the alternative.
# The server clones its card repos from local git repos (our third_party/CardScripts and
# BabelCDB, the app's vendored banlists, our built libocgcore.so), so its card set is ours: nothing big
# is downloaded. Ports: 7911 rooms, 7922 room listing (JSON). Stop it with `kill $(cat WORKDIR/run/multirole.pid)`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
W="$(mkdir -p "${1:-$ROOT/data/cache/multirole}" && cd "${1:-$ROOT/data/cache/multirole}" && pwd)"
shift || true
CARD_DIRS=()
for d in "$@"; do CARD_DIRS+=("$(cd "$d" && pwd)"); done
CONDA="${CONDA:-conda}"
DEPS="${MULTIROLE_DEPS:-conda}"
cd "$W"

[[ -d Multirole ]] || git clone --depth 1 https://github.com/ProjectIgnis/Multirole.git
E="$W/env"
if [[ "$DEPS" == apt ]]; then
  # The box's own packages: Boost >= 1.78 is the one that cannot come from an old distro, so name it loudly.
  for pkg in libboost-dev libgit2-dev libssl-dev libsqlite3-dev libfmt-dev pkg-config; do
    dpkg -s "$pkg" >/dev/null 2>&1 \
      || { echo "$pkg is not installed; install it first (MULTIROLE_DEPS=apt uses the system packages)" >&2; exit 1; }
  done
  echo "multirole deps: apt (boost $(dpkg-query -W -f='${Version}' libboost-dev))"
  E=""
else
  [[ -d env ]] || "$CONDA" create -y -q -p ./env -c conda-forge "libboost-devel>=1.78" libgit2 openssl sqlite "fmt>=8" \
      "gxx_linux-64=13" pkg-config
  echo "multirole deps: conda ($W/env)"
fi
[[ -d tools ]] || { uv venv -q tools && uv pip install -q -p tools/bin/python meson ninja; }

if [[ ! -x Multirole/build/multirole ]]; then
  if [[ "$DEPS" == apt ]]; then
    (cd Multirole && PATH="$W/tools/bin:$PATH" CC="${CC:-gcc}" CXX="${CXX:-g++}" \
       bash -c 'meson setup build -Doptimization=2 -Duse_tcmalloc=disabled && taskset -c 0-3 meson compile -C build -j 3')
  else
    (cd Multirole && PATH="$W/tools/bin:$PATH" PKG_CONFIG_PATH="$E/lib/pkgconfig:$E/share/pkgconfig" \
       BOOST_INCLUDEDIR="$E/include" BOOST_LIBRARYDIR="$E/lib" \
       CC="$E/bin/x86_64-conda-linux-gnu-gcc" CXX="$E/bin/x86_64-conda-linux-gnu-g++" \
       LDFLAGS="-Wl,-rpath,$E/lib -L$E/lib" CPPFLAGS="-I$E/include" \
       bash -c 'meson setup build -Doptimization=2 -Duse_tcmalloc=disabled && taskset -c 0-3 meson compile -C build -j 3')
  fi
fi

[[ -f "$ROOT/build/core/libocgcore.so" ]] || { echo "build the core first (build/core/libocgcore.so)" >&2; exit 1; }
mkdir -p repos run
for n in banlists bin; do
  rm -rf "repos/$n"; mkdir "repos/$n"; git -C "repos/$n" init -q
done
printf '#[No limit]\n!No limit\n' > repos/banlists/nolimit.lflist.conf
shopt -s nullglob
BANLISTS=("$ROOT"/config/app/lflists/*.conf)
shopt -u nullglob
(( ${#BANLISTS[@]} )) || { echo "no vendored lflists in $ROOT/config/app/lflists" >&2; exit 1; }
cp "${BANLISTS[@]}" repos/banlists/
cp "$ROOT/build/core/libocgcore.so" repos/bin/
for n in banlists bin; do
  git -C "repos/$n" add -A && git -C "repos/$n" -c user.name=local -c user.email=local@localhost commit -qm init
done

python3 - "$ROOT" "$W" "${CARD_DIRS[@]}" <<'PY'
import json, sys
root, w, *card_dirs = sys.argv[1:]
c = json.load(open(f"{w}/Multirole/etc/config.json"))
src = {"scripts": f"{root}/third_party/CardScripts", "databases": f"{root}/third_party/BabelCDB",
       "banlists": f"{w}/repos/banlists", "bin": f"{w}/repos/bin"}
for r in c["repos"]:
    r["remote"] = "file://" + src[r["name"]]
    r["webhookToken"] = "local-test"
c["lobbyMaxConnections"] = 16
c["banlistProvider"]["fileRegex"] = r".*\.conf"
for i, d in enumerate(card_dirs):  # custom cards: scripts + cdbs from the same repo
    name = f"custom{i}"
    c["repos"].append({"name": name, "remote": "file://" + d, "path": f"./sync/{name}/",
                       "webhookPort": 51000 + i, "webhookToken": "local-test"})
    c["scriptProvider"]["observedRepos"].append(name)
    c["dataProvider"]["observedRepos"].append(name)
json.dump(c, open(f"{w}/run/config.json", "w"), indent=1)
PY

cd run
rm -rf sync tmp
cp ../Multirole/build/multirole ../Multirole/build/hornet .
taskset -c 0-3 ./multirole > multirole.log 2>&1 &
echo $! > multirole.pid
for _ in $(seq 1 90); do
  if ss -ltn | grep -q ":7911 "; then echo "multirole up (pid $(cat multirole.pid)): rooms :7911, listing :7922"; exit 0; fi
  sleep 2
done
echo "multirole did not open :7911 in 180 s; see $W/run/multirole.log" >&2
exit 1
