#!/usr/bin/env bash
# wsp A3 on its own box (the shared gate box found no offer, 2026-11-20 18:45): set up, then the guest payload
# scripts/eval/wsp/vast_wsp_search.sh on every core of the box. Launcher kept internally.
#   bash scripts/eval/wsp/vast_wsp_own.sh <name>
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
N=${1:?name}; mkdir -p "runs/$N"
uv sync --group dev --group ml --group gauntlet -q --inexact --no-install-package torch \
  || { echo "ALERT uv sync failed" | tee -a "runs/$N/ALERT"; exit 3; }
uv run --no-sync python -c "import torch; assert torch.cuda.is_available()" || { echo "ALERT no CUDA torch" | tee -a "runs/$N/ALERT"; exit 3; }
. scripts/dev/cores.sh
START_DELAY=0 bash scripts/eval/wsp/vast_wsp_search.sh "$N" "$(box_cores)"
rc=$?
cp -r "runs/$N/wsp/PROGRESS" "runs/$N/PROGRESS" 2>/dev/null; [ -f "runs/$N/wsp/ALERT" ] && cat "runs/$N/wsp/ALERT" >> "runs/$N/ALERT"
echo done > "runs/$N/DONE"
exit $rc
