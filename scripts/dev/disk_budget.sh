#!/usr/bin/env bash
# The project's disk use against its 55 GB cap (AGENTS.md: warn at 45 GB, refuse new data/training jobs at 50 GB).
# Counts the main checkout AND every git worktree (each worktree has its own rust/target, often 10+ GB: on
# 2026-11-23 ygo-zero/ was 46 GB but ygo-zero-wsp/ added 25 GB, and the drive was at 98%). Symlinked runs/ build/
# .venv are counted once (du -x does not follow them). Also prints the free space left on the drive.
#   bash scripts/dev/disk_budget.sh          # exit 3 at >= 50 GB (refuse), 0 otherwise (prints a warning at >= 45 GB)
set -u
SELF=$(readlink -f "$0")
ROOT=$(git -C "$(dirname "$SELF")/../.." rev-parse --path-format=absolute --git-common-dir | xargs dirname)
total=0
while read -r wt; do
    mb=$(du -xsm "$wt" 2>/dev/null | cut -f1)
    printf '%6d MB  %s\n' "${mb:-0}" "$wt"
    total=$((total + ${mb:-0}))
done < <(git -C "$ROOT" worktree list --porcelain | sed -n 's/^worktree //p')
free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
echo "total ${total} MB (cap 55 GB, warn 45, refuse 50); drive free ${free_gb} GB"
[ "$total" -ge 50000 ] && { echo "REFUSE: project disk ${total} MB >= 50 GB: prune runs/ or a worktree's rust/target"; exit 3; }
[ "$total" -ge 45000 ] && echo "WARNING: project disk ${total} MB >= 45 GB"
exit 0
