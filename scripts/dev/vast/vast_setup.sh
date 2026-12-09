#!/usr/bin/env bash
# Instance setup (run by the launcher in /workspace/ygo-zero): uv, Python deps, core + C++ env.
set -euo pipefail
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; }
export PATH="$HOME/.local/bin:$PATH"
command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq g++ >/dev/null; }
echo "cpus $(nproc), $(free -g | awk '/Mem/{print $2}') GiB RAM, $(g++ --version | head -1)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "no GPU"
# Preinstalled CUDA torch (vastai/pytorch images, `vast_job.py --image torch`; user 2026-11-17: "we don't want to
# waste much time installing things if they are pre installed already in an image"): the venv sees the image's torch
# through system site packages and uv skips torch; otherwise uv installs the laptop's CPU torch and GPU job scripts put
# the CUDA wheel over it.
IMG_PY=""
for c in /venv/main/bin/python /opt/conda/bin/python $(command -v python3); do
  [ -x "$c" ] && "$c" -c "import sys, torch; assert sys.version_info[:2] == (3, 12) and torch.version.cuda" 2>/dev/null && { IMG_PY=$c; break; }
done
if [ -n "$IMG_PY" ]; then
  echo "torch from image: $IMG_PY $($IMG_PY -c 'import torch; print(torch.__version__)')"
  [ -d .venv ] || uv venv -q --python "$IMG_PY" --system-site-packages .venv
  uv sync --group dev -q --inexact --no-install-package torch
else
  uv sync --group dev -q
fi
# quiet on success, loud on failure (G2's first box died here with no message: ninja errors go to stdout)
scripts/dev/build_core.sh > build-core.log 2>&1 || { tail -40 build-core.log; echo "ALERT build_core.sh failed"; exit 3; }
scripts/dev/build_ext.sh > build-ext.log 2>&1 || { tail -40 build-ext.log; echo "ALERT build_ext.sh failed"; exit 3; }
echo "setup done"
