"""Run one capped job on vast.ai and pull runs/<name>/ back (see decklight.infra.vast).

uv run python scripts/dev/vast_job.py --name smoke --hours 0.4 --cmd 'bash scripts/dev/vast/vast_smoke.sh smoke'
uv run python scripts/dev/vast_job.py --cleanup        # destroy any leftover ygo-zero instance
"""

import argparse
import os
import signal
import sys
from pathlib import Path

# This checkout's src first: worktrees share one .venv whose editable decklight can point at another checkout, and
# vast.ROOT (the tree push_code ships) would follow it (NOTEBOOK 2026-11-24 13:10: two boxes got the wsp tree).
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from decklight.infra import vast  # noqa: E402

if Path(vast.ROOT).resolve() != REPO:
    sys.exit(f"ALERT vast_job: decklight resolves to {vast.ROOT}, not this checkout {REPO}; the box would get that "
             "tree. Run from the checkout you mean to ship (its src is put first on sys.path).")


def main() -> None:
    # SIGTERM (driver timeout) must run run_job's `finally`, which destroys the box; Python's default handler skips it
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--cmd")
    ap.add_argument("--hours", type=float, default=0.5)
    ap.add_argument("--reserve", type=float, default=0.05, help="credit kept untouched by the worst case (USD)")
    ap.add_argument("--max-dph", type=float, default=0.15)
    ap.add_argument("--max-hosts", type=int, default=5, help="maximum number of rented hosts if startup fails")
    ap.add_argument("--min-cpus", type=int, default=8)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--num-gpus", type=int, default=1, help="GPUs per box (offer query num_gpus=N)")
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--data", nargs="*", default=[], help="repo paths under data/ to ship with the code")
    ap.add_argument("--code-paths", nargs="+", default=["."], help="repo-relative code paths to ship (default: repo root)")
    ap.add_argument("--dry-run", action="store_true", help="print the code tar command (excludes included) and exit")
    ap.add_argument("--extra-query", default="", help='extra vast offer filter, e.g. "compute_cap>=800"')
    ap.add_argument("--min-gpu-ram", type=float, default=6)
    ap.add_argument("--max-inet-cost", type=float, default=0.02, help="max host download billing ($/GB)")
    ap.add_argument("--image", default=None,
                    help=f"docker image; 'torch' = {vast.TORCH_IMAGE} (CUDA torch preinstalled, used by vast's PyTorch "
                    "template so often cached; GPU jobs should use it)")
    ap.add_argument("--setup", default=None, help="replace the box setup (default: scripts/dev/vast/vast_setup.sh)")
    ap.add_argument("--min-compute-cap", type=int, default=750, help="0 = any GPU (CPU-only work on a GPU box)")
    args = ap.parse_args()
    if args.max_hosts < 1:
        ap.error("--max-hosts must be positive")
    for name in args.code_paths:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not (REPO / path).exists():
            ap.error(f"invalid code path: {name}")
    if args.cleanup:
        print("destroyed:", vast.destroy_strays())
        return
    if args.dry_run:
        # What push_code will ship: a named path under `lab`/`data`/... drops that exclude and is logged, so the
        # caller can see the private code a box would hold before renting it.
        command, private = vast.code_tar_command(tuple(args.code_paths), os.environ.get("VAST_DEREF") == "1")
        for path in private:
            print(f"PROGRESS private-code {path}", flush=True)
        print(command)
        for path in args.data:
            print(f"tar czf - -C {vast.ROOT} {path}")
        return
    spec = vast.JobSpec(
        args.name,
        args.cmd,
        args.hours,
        args.max_dph,
        args.min_cpus,
        gpu=not args.no_gpu,
        num_gpus=args.num_gpus,
        data_paths=tuple(args.data),
        extra_query=args.extra_query,
        min_gpu_ram_gb=args.min_gpu_ram,
        max_inet_down_cost=args.max_inet_cost,
        min_compute_cap=args.min_compute_cap,
        code_paths=tuple(args.code_paths),
    )
    if args.image is not None:
        spec.image = vast.TORCH_IMAGE if args.image == "torch" else args.image
        spec.disk_gb = max(spec.disk_gb, 45)  # the torch image is ~12 GB
    if args.setup is not None:
        spec.setup = args.setup
    # the box plays with the laptop's card data (shipped submodules): record which, and say when it is behind upstream
    from decklight.engine import card_freshness as F

    print("card data: " + ", ".join(f"{n} {F.state(n).local[:8]}" for n in F.REPOS), flush=True)
    for line in F.check():
        print(f"ALERT vast_job: {line}", flush=True)
    res = vast.run_job(spec, reserve=args.reserve, max_hosts=args.max_hosts)
    print(res)


if __name__ == "__main__":
    main()
