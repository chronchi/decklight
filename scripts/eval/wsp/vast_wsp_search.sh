#!/usr/bin/env bash
# wsp A3 payload (the internal preregistration): tw40 + value_p2 with the product search, every searched
# decision's per-candidate scores logged, then an override replication pass. Runs as a guest on another job's box
# (the PPO agent's paired-t2 gate, EXTRA_SH in an internal launcher): the host has already set up uv, CUDA
# torch and the data; this script only uses the cores it is given and writes only under runs/<host run>/wsp/.
# A problem here never fails the host: every error is an "ALERT wsp ..." line in runs/<host>/wsp/ALERT and exit != 0.
#   bash scripts/eval/wsp/vast_wsp_search.sh <host run name> <cores>
# Own box: scripts/eval/wsp/vast_wsp_own.sh (setup, then this script on every core with START_DELAY=0).
# Env (optional): STAGES (default "ga h repl"), GA_ARMS (E1: one GA stage per arm, see below), CPU_PROCS (1: also run CPU procs on the cores the GPU cannot feed), GA_SEEDS (default 2 -> ~496 games vs ygo-agent), H_GAMES (default 240 vs H22k raw),
#   DEAL_SEED0 (GA deals: first duel seed, default 9000 = the E1 deals), GA_CAP / H_CAP / REPL_CAP (per stage caps, default 45m / 25m / 15m), REPL_N (default 400), GPU_MARGIN (1.5).
# Data the host must ship (--data): data/cache/wsp_tw40 data/cache/wsp_h22k data/cache/value_p2 decks data/cards/emb
#   data/models (ygo-agent 0546 tflite).
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HOST="${1:?usage: vast_wsp_search.sh <host run> <cores>}"; CORES="${2:?cores}"
OUT="runs/$HOST/wsp"; mkdir -p "$OUT"
alert() { echo "ALERT wsp $*" | tee -a "$OUT/ALERT"; }
prog() { echo "$(date +%T) $*" | tee -a "$OUT/PROGRESS"; }
CKPT=data/cache/wsp_tw40/best.pt; OPP=data/cache/wsp_h22k/best.pt; VALUE=data/cache/value_p2/best.pt
EMB=data/cards/emb/qwen3-0.6b-d512.npz
for f in "$CKPT" data/cache/wsp_tw40/metrics.jsonl "$OPP" data/cache/wsp_h22k/metrics.jsonl "$VALUE" "$EMB" \
         data/models/0546_26550M.tflite decks/gauntlet; do
  [ -e "$f" ] || { alert "missing $f (host --data)"; exit 3; }
done
case "$CORES" in ''|*[!0-9]*|0) alert "cores must be a positive integer, got '$CORES'"; exit 3;; esac
. scripts/app/product.sh
# wsp E1/G1-G3 arms are registered as the Y-era product search + arm flags: keep that base (PREV_SEARCH) so they re-run
# as registered after the product moved to tw40-belief (2026-11-22)
PRODUCT_SEARCH=$PREV_SEARCH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONFAULTHANDLER=1
# the host's own procs ramp up in the first minutes; measure free GPU/RAM only after they have (shared box)
sleep "${START_DELAY:-150}"
prog "start: cores $CORES, ckpt $(md5sum "$CKPT" | cut -c1-12), search '$PRODUCT_SEARCH'"
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') $(cut -d' ' -f1 /proc/loadavg) $(free -g | awk '/Mem/{print $3}')G"; sleep 30; done ) > "$OUT/usage.txt" 2>&1 &
USAGE_PID=$!
trap 'kill $USAGE_PID 2>/dev/null' EXIT

# GA_OPP_ARGS replaces the opponent and schedule of every GA stage (launch-wsp-h22k.sh: H22k raw on the GA deck pairs)
GA_ARGS=${GA_OPP_ARGS:-"--opp ygoagent --ga-seeds ${GA_SEEDS:-2} --deal-seed0 ${DEAL_SEED0:-9000}"}
H_ARGS="--opp ckpt --opp-ckpt $OPP --deal-mode train --games ${H_GAMES:-240} --seed-base 520000"
COMMON="--ckpt $CKPT --value $VALUE --emb $EMB $PRODUCT_SEARCH --claim 1"
dev() { [ "$1" -lt "$NPG" ] && echo cuda || echo cpu; }

# sizing probe: one process for 120 s; its peak GPU memory (the host's procs share the GPU) and RSS set the pool
# shellcheck disable=SC2086
uv run --no-sync python -u scripts/eval/search_match.py $COMMON --device cuda $GA_ARGS --out "$OUT/probe" --nproc 1000 --proc 0 \
  > "$OUT/probe.txt" 2>&1 &
PP=$!; GMB=0; RMB=0
for i in $(seq 12); do
  sleep 10
  r=$(ps -o rss= --ppid $PP 2>/dev/null | sort -n | tail -1)
  [ "${r:-0}" -gt 0 ] && [ $(( r / 1024 )) -gt "$RMB" ] && RMB=$(( r / 1024 ))
  kill -0 $PP 2>/dev/null || { alert "probe died: $(tail -2 "$OUT/probe.txt" | tr '\n' ' ')"; exit 3; }
done
# per-proc GPU: the probe's own process (child of uv) from nvidia-smi
CH=$(ps -o pid= --ppid $PP | head -1 | tr -d ' ')
GMB=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v c="$CH" '$1==c{print $2}')
kill $PP 2>/dev/null; sleep 2; [ -n "$CH" ] && kill "$CH" 2>/dev/null
grep -q "Traceback\|^ALERT" "$OUT/probe.txt" && { alert "probe error: $(grep -m1 'Error\|ALERT' "$OUT/probe.txt")"; exit 3; }
GFREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
RFREE=$(free -m | awk '/Mem/{print $7}')
[ "${GMB:-0}" -gt 0 ] || GMB=800   # not visible (container pid namespace): assume the worst seen (2026-10-27: 270-800 MB)
[ "$RMB" -gt 0 ] || RMB=2000
# GPU procs fill the GPU; the remaining cores run the same search on CPU (CPU_PROCS=0 disables), all from one claim
# queue so no proc idles at the tail (user rule: every rented box at full capacity)
NPG=$(python3 -c "print(max(1, min($CORES, int($GFREE*0.85/($GMB*${GPU_MARGIN:-1.5})), int($RFREE*0.8/($RMB*1.3)))))")
NPC=$(python3 -c "print(max(0, min($CORES - $NPG, int($RFREE*0.8/($RMB*1.3)) - $NPG)))")
[ "${CPU_PROCS:-1}" = 0 ] && NPC=0
NP=$(( NPG + NPC ))
prog "sizing: probe gpu ${GMB}MB rss ${RMB}MB per proc; free gpu ${GFREE}MB ram ${RFREE}MB -> $NPG gpu + $NPC cpu procs on $CORES cores"

run_stage() {  # tag cap args...
  local tag=$1 cap=$2; shift 2; local d="$OUT/$tag"; mkdir -p "$d"; local PIDS=()
  prog "stage $tag: $NP procs, cap $cap"
  for ((p = 0; p < NP; p++)); do
    # shellcheck disable=SC2086
    YGO_FLIGHT_DIR="$d/flight" timeout -s KILL "$cap" uv run --no-sync python -u scripts/eval/search_match.py $COMMON --device "$(dev $p)" "$@" \
      --out "$d" --nproc "$NP" --proc "$p" > "$d/proc-$p.txt" 2>&1 &
    PIDS+=($!)
  done
  # progress: finished games every 2 min (first milestone check by the supervisor reads these lines)
  ( while sleep 120; do prog "$tag games $(cat "$d"/games-*.jsonl 2>/dev/null | wc -l)"; done ) & local TP=$!
  # Optional first-milestone check (G1 launcher): once the stage has MILESTONE_GAMES games, run the check command
  # with `--stage <tag> --dir <dir>` once; its ALERT lines are relayed like any other. Unset: no change.
  local MP=""
  if [ -n "${MILESTONE_CHECK:-}" ]; then
    ( while sleep 60; do
        n=$(cat "$d"/games-*.jsonl 2>/dev/null | wc -l)
        if [ "$n" -ge "${MILESTONE_GAMES:-40}" ] && [ ! -f "$d/.milestone-checked" ]; then
          : > "$d/.milestone-checked"
          # shellcheck disable=SC2086
          $MILESTONE_CHECK --stage "$tag" --dir "$d" --milestone > "$OUT/$tag.milestone.txt" 2>&1
          cat "$OUT/$tag.milestone.txt" | sed 's/^/wsp /' >> "$OUT/PROGRESS"
        fi
      done ) & MP=$!
  fi
  local rc_any=0
  for pid in "${PIDS[@]}"; do wait "$pid"; rc=$?; [ $rc -ne 0 ] && [ $rc -ne 137 ] && { alert "$tag proc exit $rc"; rc_any=1; }; done
  kill $TP 2>/dev/null; [ -n "$MP" ] && kill $MP 2>/dev/null
  grep -h "^ALERT\|Traceback" "$d"/proc-*.txt 2>/dev/null | sed 's/^/wsp /' >> "$OUT/ALERT" || true
  # Optional stage check (G1 launcher): the prereg's checks over the finished arm; its failures are ALERT lines.
  if [ -n "${STAGE_CHECK:-}" ]; then
    # shellcheck disable=SC2086
    $STAGE_CHECK --stage "$tag" --dir "$d" | sed 's/^/wsp /' >> "$OUT/PROGRESS"
  fi
  if uv run --no-sync python scripts/eval/search_match.py --summarize "$d" > "$d/summary.txt" 2>&1; then
    prog "$tag $(head -1 "$d/summary.txt")"
  else
    alert "$tag summarize failed: $(tail -1 "$d/summary.txt")"; return 1
  fi
  local n; n=$(cat "$d"/games-*.jsonl 2>/dev/null | wc -l)
  [ "$n" -gt 0 ] || { alert "$tag: 0 games"; return 1; }
  return $rc_any
}

STAGES=${STAGES:-ga h repl}
if [ -n "${GA_ARMS:-}" ]; then
  # E1 (the internal preregistration): one GA stage per arm, same deals; GA_ARMS="name:flags;name:flags",
  # flags with '+' for spaces (e.g. "pub:--det-public+1;guess:--det-public+1+--opp-guess+data/cache/wsp_guess/final.pt")
  IFS=';' read -ra ARMS <<< "$GA_ARMS"
  for arm in "${ARMS[@]}"; do
    name=${arm%%:*}; flags=${arm#*:}; flags=${flags//+/ }
    # shellcheck disable=SC2086
    run_stage "ga-$name" "${GA_CAP:-45m}" $GA_ARGS $flags || alert "stage ga-$name had errors; continuing"
  done
elif [[ " $STAGES " == *" ga "* ]]; then
  run_stage ga "${GA_CAP:-45m}" $GA_ARGS || alert "stage ga had errors (see above); continuing with what finished"
fi
[[ " $STAGES " == *" h "* ]] && { run_stage h "${H_CAP:-25m}" $H_ARGS || alert "stage h had errors; continuing"; }

# replication: a random sample of the GA overrides re-searched on 32 fresh honest worlds (paired), NP procs
if [[ " $STAGES " == *" repl "* ]] && compgen -G "$OUT/ga/games-*.jsonl" > /dev/null; then
  prog "stage repl: n ${REPL_N:-400}, $NP procs, cap ${REPL_CAP:-15m}"
  mkdir -p "$OUT/repl"; PIDS=()
  for ((p = 0; p < NP; p++)); do
    timeout -s KILL "${REPL_CAP:-15m}" uv run --no-sync python -u scripts/eval/audit/replicate_overrides.py --games "$OUT/ga" \
      --n "${REPL_N:-400}" --samples 32 --ckpt "$CKPT" --value "$VALUE" --emb "$EMB" --deck-dir decks/gauntlet \
      --device "$(dev $p)" --nproc "$NP" --proc "$p" --out "$OUT/repl/repl.jsonl" > "$OUT/repl-proc-$p.txt" 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait "$pid" || alert "repl proc exit $?"; done
  uv run --no-sync python scripts/eval/audit/replicate_overrides.py --games "$OUT/ga" --ckpt "$CKPT" --value "$VALUE" \
    --out "$OUT/repl/repl.jsonl" --summarize > "$OUT/repl/summary.txt" 2>&1 \
    && prog "repl $(head -3 "$OUT/repl/summary.txt" | tr '\n' ' ')" || alert "repl summarize failed: $(tail -1 "$OUT/repl/summary.txt")"
fi
prog "done"
echo done > "$OUT/DONE"
