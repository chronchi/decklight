#!/usr/bin/env bash
# Run an OpenCode agent on a brief in the background, with a swappable model, and log the run for benchmarking.
#   scripts/dev/delegate.sh <brief.md> [model] [tag]
#   model: full opencode id (default $YGO_AGENT_MODEL or opencode-go/deepseek-v4.1-flash), or codex/<model>
#          (codex/gpt-6.2-astra for reviews, codex/gpt-6.2-sol for implementation)
#   tag:   run name (default: brief basename + model short name); DELEGATE_CORES (default 0-3) pins the cores
# Steer a running agent by writing data/cache/briefs/<tag>.steer (printed at the top of its next shell command's output, logged in .steer.ack).
# Writes data/cache/briefs/<tag>.{log,pid}; on exit appends a row to data/cache/briefs/runs.tsv:
#   tag  model  brief  start  end  seconds  exit  status(from the "## RESULT" block)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
brief=$1
model=${2:-${YGO_AGENT_MODEL:-opencode-go/deepseek-v4.1-flash}}
short=${model##*/}
tag=${3:-$(basename "$brief" .md).$short}
dir=data/cache/briefs
runs=$dir/runs.tsv
if [ -f "$dir/$tag.pid" ] && kill -0 "$(cat "$dir/$tag.pid")" 2>/dev/null; then
  echo "refusing: $tag is already running (pid $(cat "$dir/$tag.pid"))" >&2; exit 1
fi
[ -f "$runs" ] || printf 'tag\tmodel\tbrief\tstart\tend\tseconds\texit\tstatus\n' > "$runs"
(
  t0=$(date +%s)
  set +e
  steer_note=" Your reviewer may steer you while you work: a block between '=== STEER FROM THE REVIEWER' and '=== END STEER' at the top of a shell command's output is written by the reviewer (delivered by scripts/dev/steer_env.sh, not by the command). Follow it; it overrides the brief where they differ, and say in your report which steers you followed."
  # Hard limits for every delegate (user 2026-11-25: "these agents cannot be writing in the home directory like that").
  # scripts/dev/delegate_guard.sh checks them while the agent runs and kills it on a breach.
  limits_note=" Hard limits that override any brief: write only inside $(pwd) (the repository; logs may go to /tmp/<file> as the brief says), never in the home directory or any other place; never set CARGO_TARGET_DIR or copy rust/target or build/ anywhere (use rust/target and wait for the cargo lock); never build the Rust core (ygo_cards, scripts/dev/build_rust_core.sh) on this laptop. A breach stops your run."
  msg="Do the task in the attached brief.$limits_note$steer_note"
  # reviewer steering: scripts/dev/steer_env.sh (BASH_ENV) prints this file at the top of the agent's next shell command
  # whenever it changes; --standalone gives the run its own server so the agent's shells inherit this environment
  export DELEGATE_STEER="$PWD/$dir/$tag.steer" BASH_ENV="$PWD/scripts/dev/steer_env.sh"
  [ -f "$DELEGATE_STEER" ] && stat -c %Y.%s "$DELEGATE_STEER" > "$DELEGATE_STEER.seen"  # an old steer is not news
  : > "$dir/$tag.log"
  for try in 1 2 3 4; do
    if [[ $model == codex/* ]]; then
      # Codex (ChatGPT account): codex/gpt-6.2-astra reviews, codex/gpt-6.2-sol implements; the workspace-write sandbox
      # confines writes to the repository on top of the guard
      taskset -c "${DELEGATE_CORES:-0-3}" codex exec --skip-git-repo-check -s workspace-write -C "$PWD" \
        -m "${model#codex/}" "$msg Brief ($brief):
$(cat "$brief")" >> "$dir/$tag.log" 2>&1
    else
      taskset -c "${DELEGATE_CORES:-0-3}" opencode run --standalone --auto -m "$model" "$msg" -f "$brief" >> "$dir/$tag.log" 2>&1
    fi
    rc=$?
    # transient API errors end the run without a RESULT block: resume (state on disk survives) after a pause
    tail -c 400 "$dir/$tag.log" | grep -qiE 'overloaded|rate limit|ECONNRESET|503|502' || break
    grep -q '^## RESULT' "$dir/$tag.log" && break
    echo "[delegate] transient error, resume attempt $((try + 1)) after $((60 * try))s" >> "$dir/$tag.log"
    sleep $((60 * try))
    msg="Resume the task in the attached brief: a previous attempt was cut off by an API error. Work already done is on disk (for a game: the duel state is saved; run show first and continue; never run new). Finish the task.$limits_note$steer_note"
  done
  t1=$(date +%s)
  status=$(grep -A2 '^## RESULT' "$dir/$tag.log" | grep -o 'status: *[a-z]*' | tail -1 | sed 's/status: *//')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$tag" "$model" "$brief" "$(date -d @"$t0" +%FT%T)" \
    "$(date -d @"$t1" +%FT%T)" "$((t1 - t0))" "$rc" "${status:-none}" >> "$runs"
) < /dev/null > /dev/null 2>&1 &
echo $! > "$dir/$tag.pid"
echo "$tag pid $(cat "$dir/$tag.pid") model $model log $dir/$tag.log"
