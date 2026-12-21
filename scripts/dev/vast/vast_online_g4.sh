#!/usr/bin/env bash
# G2 and G4 end-to-end gates on a vast box (plan §13): the core, `decklight-serve` and `edopro-join` (release), a local
# Multirole on 7911/7922, then `scripts/app/room_gate.py --vs multirole --best-of 3` (the main Bo3 match, the two
# error arms and the journal arms). Multirole's C++ libraries come from conda-forge on the box (apt Boost is too old), not
# conda; `multirole_local.sh` still defaults to the conda path.
# Output: runs/<name>/{build.log,core.log,cargo.log,multirole.log,gate.log,summary.json,ALERT}; the gate's own files
# (frames, journals, records, the peer's record) stay under runs/<name>/gate/.
#   bash scripts/dev/vast/vast_online_g4.sh <name>
set -uo pipefail
NAME=${1:?usage: vast_online_g4.sh <name>}
OUT=/workspace/ygo-zero/runs/$NAME
mkdir -p "$OUT"
exec > >(tee -a "$OUT/build.log") 2>&1
alert() { echo "ALERT $*" | tee -a "$OUT/ALERT"; }
echo "PROGRESS start $(date -u +%FT%TZ) nproc $(nproc) mem $(free -g | awk '/Mem/{print $2}') GB"
T0=$(date +%s)
cd /workspace/ygo-zero || { echo "ALERT no /workspace/ygo-zero"; exit 3; }

# Multirole's C++ deps (Boost >= 1.78, libgit2, OpenSSL, SQLite, fmt) come from conda-forge (multirole_local.sh's
# default path): the image's apt Boost is 1.74 (meson: "Dependency boost not found", online-g4-g4a-20261211-1357).
# apt supplies only the build tools. Without conda on the image, a static micromamba stands in.
DEPS="conda"
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build pkg-config g++ bzip2 iproute2) \
  >/dev/null || { alert "apt install failed (build tools)"; exit 3; }
if command -v conda >/dev/null; then export CONDA=conda; else
  mkdir -p /opt/micromamba && curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xvj -C /opt/micromamba bin/micromamba >/dev/null || { alert "micromamba download failed"; exit 3; }
  export CONDA=/opt/micromamba/bin/micromamba MAMBA_ROOT_PREFIX=/opt/micromamba
fi
echo "PROGRESS multirole deps: conda-forge via $CONDA"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export CARGO_HOME=/opt/cargo RUSTUP_HOME=/opt/rustup
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.99.1 >/dev/null \
  || { alert "rustup failed"; exit 3; }
export PATH=$CARGO_HOME/bin:$HOME/.local/bin:$PATH
export RUST_MIN_STACK=268435456
rustc --version | tee "$OUT/rustc.txt"
echo "PROGRESS 1/5 setup done in $(( $(date +%s) - T0 )) s"

# The shared C++ core Multirole dlopens (`build/core/libocgcore.so`); it also applies the third_party patches the
# Rust crates' build script asserts. (`build_rust_core.sh` is the Rust shim for the belief product path, not needed
# here.)
bash scripts/dev/build_core.sh > "$OUT/core.log" 2>&1 \
  || { alert "core build failed (core.log)"; tail -20 "$OUT/core.log"; exit 3; }
echo "PROGRESS 2/5 core built in $(( $(date +%s) - T0 )) s"

(cd rust && cargo build --release -j "$(nproc)" -p decklight-server -p decklight-tools) > "$OUT/cargo.log" 2>&1 \
  || { alert "cargo build failed (cargo.log)"; tail -30 "$OUT/cargo.log"; exit 3; }
(cd rust && cargo build --release -j "$(nproc)" -p decklight-rooms --example lflist_gate) >> "$OUT/cargo.log" 2>&1 \
  || { alert "lflist_gate build failed (cargo.log)"; tail -30 "$OUT/cargo.log"; exit 3; }
for bin in rust/target/release/decklight-serve rust/target/release/edopro-join rust/target/release/examples/lflist_gate; do
  [ -x "$bin" ] || { alert "$bin is missing after the build"; exit 3; }
done
echo "PROGRESS 3/5 binaries built in $(( $(date +%s) - T0 )) s"

# Multirole clones its card repos from local git repos (multirole_local.sh:74). The box receives the submodules as
# plain files with a dangling .git pointer ("could not find repository", online-g4-g4c-20261211-1418): make each one
# a local repository first.
# The pushed tree is owned by another uid: git (and Multirole's libgit2) refuse it as "dubious ownership".
git config --global --add safe.directory '*'
chown -R "$(id -u):$(id -g)" third_party/CardScripts third_party/BabelCDB
for d in third_party/CardScripts third_party/BabelCDB; do
  git -C "$d" rev-parse --show-toplevel 2>/dev/null | grep -qx "$PWD/$d" && continue
  rm -rf "$d/.git"
  { git -C "$d" init -q && git -C "$d" add -A \
    && git -C "$d" -c user.name=box -c user.email=box@localhost commit -qm snapshot; } >> "$OUT/git.log" 2>&1 \
    || { alert "could not make $d a git repo (git.log)"; tail -5 "$OUT/git.log"; exit 3; }
done
echo "PROGRESS card repos: $(git -C third_party/CardScripts rev-list --count HEAD) + $(git -C third_party/BabelCDB rev-list --count HEAD) commits"
MULTIROLE_DEPS=$DEPS bash scripts/dev/multirole_local.sh > "$OUT/multirole.log" 2>&1 \
  || { alert "multirole build/start failed (multirole.log, multirole-run.log)"; cp data/cache/multirole/run/multirole.log "$OUT/multirole-run.log" 2>/dev/null; tail -30 "$OUT/multirole.log"; exit 3; }
if ! ss -ltn | grep -q ":7911 "; then
  alert "multirole is not listening on :7911 after multirole_local.sh"
  exit 3
fi
echo "PROGRESS 4/5 multirole up in $(( $(date +%s) - T0 )) s"

# The server's deck legality is the embedding pack's vocabulary (`App::emb_codes`); without it every room deck is
# "unknown card". It is under data/ (not in git), so the launcher ships it with `--data`.
[ -f data/cards/emb/qwen3-0.6b-d512.npz ] \
  || { alert "data/cards/emb/qwen3-0.6b-d512.npz is missing; launch with --data data/cards/emb/qwen3-0.6b-d512.npz"; exit 3; }

# Storage gates use the same binaries and loopback Multirole, with their own acceptance command.
[ "${2:-}" != "--prepare-only" ] || exit 0

# `websockets` is the gate's only third-party import; `--no-project` keeps the box independent of the project venv.
uv run --no-project --with websockets python scripts/app/room_gate.py \
  --rust-bin rust/target/release/decklight-serve --vs multirole --best-of 3 --out "runs/$NAME/gate" 2>&1 \
  | tee "$OUT/gate.log"
rc=${PIPESTATUS[0]}
echo "PROGRESS 5/5 gate rc=$rc in $(( $(date +%s) - T0 )) s"

cp "runs/$NAME/gate/summary.json" "$OUT/summary.json" 2>/dev/null \
  || { alert "the gate wrote no runs/$NAME/gate/summary.json (rc $rc)"; exit 3; }
grep -E "^PROGRESS G[24] " "$OUT/gate.log" > "$OUT/arms.txt" 2>/dev/null || true
[ "$rc" = 0 ] || alert "the gate exited $rc"
for gate in G2 G4; do
  grep -q "^PROGRESS $gate " "$OUT/arms.txt" || { alert "the gate printed no PROGRESS $gate arm lines"; exit 3; }
done
exit "$rc"
