#!/usr/bin/env bash
# wsp deck guesser (NOTEBOOK 2026-11-21): train + evaluate the unknown-deck guesser variants in parallel on one box.
# Launcher kept internally.   bash scripts/eval/wsp/belief/vast_guess.sh <name>
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
N=${1:?name}; OUT=runs/$N; mkdir -p "$OUT"
alert() { echo "ALERT wsp-guess $*" | tee -a "$OUT/ALERT"; }
uv sync --group dev --group ml -q --inexact --no-install-package torch || { alert "uv sync failed"; exit 3; }
uv run --no-sync python -c "import torch, scipy; assert torch.cuda.is_available()" || { alert "no CUDA torch / scipy"; exit 3; }
for f in data/cache/wsp_prior/corpus.json.gz data/cards/emb/qwen3-0.6b-d512.npz decks/gauntlet; do
  [ -e "$f" ] || { alert "missing $f"; exit 3; }
done
( while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ') $(cut -d' ' -f1 /proc/loadavg) $(free -g | awk '/Mem/{print $3}')G"; sleep 30; done ) > "$OUT/usage.txt" 2>&1 &
UP=$!
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${EVAL:-}" ]; then  # EVAL='name:ckpt ...': sampling-temperature eval + gate of trained guessers, no training
  pids=()
  for e in $EVAL; do
    name=${e%%:*}; ck=${e#*:}
    [ -s "$ck" ] || { alert "missing $ck"; continue; }
    uv run --no-sync python -u scripts/eval/wsp/belief/train_deck_guess.py --corpus data/cache/wsp_prior/corpus.json.gz \
      --emb data/cards/emb/qwen3-0.6b-d512.npz --out "$OUT/$name" --eval-only "$ck" > "$OUT/$name.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  kill $UP 2>/dev/null
  for e in $EVAL; do name=${e%%:*}; grep -q "^GATE mix0.5" "$OUT/$name.log" || alert "$name eval did not finish: $(tail -2 "$OUT/$name.log" | tr '\n' ' ')"; done
  grep -h "^GATE" "$OUT"/*.log > "$OUT/PROGRESS"
  echo done > "$OUT/DONE"
  exit $rc
fi
pids=()
for v in ${VARIANTS:-emb:0 resid:5}; do
  IFS=: read -r name rmin dd ss <<< "$v"   # name:resid_min[:d[:struct]]
  uv run --no-sync python -u scripts/eval/wsp/belief/train_deck_guess.py --corpus data/cache/wsp_prior/corpus.json.gz \
    --emb data/cards/emb/qwen3-0.6b-d512.npz --out "$OUT/$name" --steps "${STEPS:-20000}" --resid-min "$rmin" --d "${dd:-128}" --struct "${ss:-0}" \
    > "$OUT/$name.log" 2>&1 &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
kill $UP 2>/dev/null
for v in ${VARIANTS:-emb:0 resid:5}; do
  name=${v%%:*}; grep -q "^done in" "$OUT/$name.log" || alert "$name did not finish: $(tail -2 "$OUT/$name.log" | tr '\n' ' ')"
  [ -f "$OUT/$name/ALERT" ] && sed "s/^/$name: /" "$OUT/$name/ALERT" >> "$OUT/ALERT"
  rm -f "$OUT/$name/best.pt"   # final.pt (fp16) is kept; best.pt duplicates it at fp32
done
grep -h "^EVAL" "$OUT"/*.log | tail -24 > "$OUT/PROGRESS"
echo done > "$OUT/DONE"
exit $rc
