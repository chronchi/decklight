#!/usr/bin/env bash
# Enforce the delegates' hard limits (user 2026-11-25: "these agents cannot be writing in the home directory like
# that, that's unacceptable"). Usage: scripts/dev/delegate_guard.sh <tag>... (from ygo-zero/). For each running delegate
# data/cache/briefs/<tag>.pid it checks its process tree and the home directory; on a breach it prints
# "BREACH <tag>: <what>", kills that delegate's whole tree and exits 1. Exit 0 = all clean. Meant to run every
# poll of the reviewer's watcher, so a breach stops within one poll, not at the next 20-minute review. DRY=1 only prints.
# Only what the delegate's own process tree does is a breach; files other programs write in the home directory are not.
set -u
REPO=$(pwd)
B=data/cache/briefs
bad=0

tree() {  # pid and all descendants
  local p=$1
  echo "$p"
  for c in $(ps -o pid= --ppid "$p" 2>/dev/null); do tree "$c"; done
}

for tag in "$@"; do
  pidf=$B/$tag.pid
  [ -f "$pidf" ] || continue
  root=$(cat "$pidf")
  kill -0 "$root" 2>/dev/null || continue
  why=""
  for p in $(tree "$root"); do
    [ -r /proc/$p/environ ] || continue
    td=$(tr '\0' '\n' < /proc/$p/environ 2>/dev/null | sed -n 's/^CARGO_TARGET_DIR=//p')
    if [ -n "$td" ] && [ "$(realpath -m "$td")" != "$REPO/rust/target" ]; then why="CARGO_TARGET_DIR=$td (pid $p)"; break; fi
    args=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
    case "$args" in
      *"--crate-name ygo_cards"*) why="building the Rust core ygo_cards (pid $p)"; break ;;
      *"cp -al "*|*"cp -r "*rust/target*|*"cp -a "*rust/target*) why="copying a build dir: ${args:0:120} (pid $p)"; break ;;
    esac
    cwd=$(readlink /proc/$p/cwd 2>/dev/null)
    # cargo compiles registry crates (rustc, build scripts) with their cwd in the read-only registry source;
    # their output goes to rust/target, which the CARGO_TARGET_DIR check above covers.
    exe=$(readlink /proc/$p/exe 2>/dev/null)
    case "$cwd|$exe" in
      "$HOME/.cargo/registry/src/"*"|"*/rustc|"$HOME/.cargo/registry/src/"*"|$REPO/"*/target/*/build-script-*) continue ;;
      # a build script's C compiler (libsqlite3-sys: cc, cc1, as) also runs there (rel-s5-implB, 2026-12-08)
      "$HOME/.cargo/registry/src/"*"|"/usr/bin/*|"$HOME/.cargo/registry/src/"*"|"/usr/lib/gcc/*|"$HOME/.cargo/registry/src/"*"|"/usr/libexec/gcc/*) continue ;;
    esac
    case "$cwd" in
      "$REPO"*|/tmp*|"") ;;
      *) why="working directory outside the repository: $cwd (pid $p)"; break ;;
    esac
  done
  if [ -z "$why" ]; then
    # files under the home directory that the delegate's own processes hold open for writing, outside the
    # repository, /tmp and the tools' own state (opencode, cargo, uv, caches). Attributed, so other agents' files
    # (~/.codex, a browser's downloads) never stop a delegate (2026-11-26: a Codex reviewer's models_cache.json did).
    for p in $(tree "$root"); do
      for fd in /proc/$p/fd/*; do
        f=$(readlink "$fd" 2>/dev/null) || continue
        case "$f" in "$HOME"/*) ;; *) continue ;; esac
        case "$f" in "$REPO"/*|"$HOME"/.cache/*|"$HOME"/.local/*|"$HOME"/.config/opencode*|"$HOME"/.opencode/*|"$HOME"/.codex/*|"$HOME"/.cargo/*|"$HOME"/.rustup/*|"$HOME"/.npm/*|"$HOME"/.bun/*) continue ;; esac
        flags=$(sed -n 's/^flags:[[:space:]]*//p' /proc/$p/fdinfo/${fd##*/} 2>/dev/null)
        [ -n "$flags" ] && [ $(( 8#$flags & 3 )) -ne 0 ] && { why="writing $f (pid $p)"; break 2; }
      done
    done
  fi
  if [ -n "$why" ]; then
    echo "BREACH $tag: $why"
    [ "${DRY:-0}" = 1 ] && { bad=1; continue; }
    for p in $(tree "$root" | tac); do kill "$p" 2>/dev/null; done
    bad=1
  fi
done
# new top-level entries in the home directory (born since the oldest live delegate started): printed, never killed,
# because the guard cannot tell who made them (the reviewer looks; a delegate's build dir is caught above by env/cmdline)
oldest=$(for tag in "$@"; do f=$B/$tag.pid; [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && echo "$f"; done | xargs -r ls -tr 2>/dev/null | head -1)
[ -n "$oldest" ] && find "$HOME" -mindepth 1 -maxdepth 1 -not -name '.*' -newerBm "$oldest" 2>/dev/null | head -3 | while read -r n; do echo "WARN new in home: $n (check who made it)"; done

# a test binary of this repository running > 20 min is hung (the whole suite budget is 10 min), even when the delegate
# that started it has exited (ga-step3e3 left one spinning 71 min at 100% CPU, 2026-11-25)
ps -eo pid=,etimes=,args= | awk -v t="$REPO/rust/target/" '$2 > 1200 && index($3, t) == 1 && $3 ~ /\/deps\// {print $1, $2, $3}' |
  while read -r p s exe; do
    echo "HUNG TEST: $exe running $((s / 60)) min (pid $p)"
    [ "${DRY:-0}" = 1 ] || kill "$p" 2>/dev/null
  done
exit $bad
