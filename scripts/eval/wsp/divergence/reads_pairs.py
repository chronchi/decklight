#!/usr/bin/env python3
"""Read the top strength/leak action pairs in full: for each (tw40 kind -> H22k kind) pair, take up to
`--per-pair` decisions from different games (both policies confident, the human on one of the two options) and run
dump_decision.py on each, writing runs/wsp-divergence/work/reads/pair-<tw>-<h>-<game>-<idx>.txt.

The pairs are the pooled action swaps of work/decisions.tsv.gz (any window, any k), ranked by the human-side VA gap;
this is the list the report's "top strengths / top leaks" is built from (see work/pairs.txt for the numbers).

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/reads_pairs.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

STRENGTHS = [("activate", "pass"), ("sset", "to_end"), ("spsummon", "activate"), ("summon", "activate"),
             ("select", "finish")]
LEAKS = [("sset", "activate"), ("sset", "spsummon"), ("activate", "spsummon"), ("pass", "activate"),
         ("option", "option")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work/reads"))
    ap.add_argument("--per-pair", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    used: dict[str, int] = {}
    n = 0
    here = Path(__file__).parent
    for tag, pairs in (("strength", STRENGTHS), ("leak", LEAKS)):
        for kt, kh in pairs:
            got = subprocess.run([sys.executable, "-u", str(here / "examples.py"), "--cell", "any", "any", kt, kh,
                                  "-n", str(3 * a.per_pair), "--min-pmax", "0.6"],
                                 capture_output=True, text=True, check=False)  # fmt: skip
            if got.returncode != 0:
                print(f"ALERT no examples for {kt}->{kh}", flush=True)
                continue
            taken = []
            for line in got.stdout.splitlines()[1:]:
                game, idx = line.split()[0], line.split()[2]
                if used.get(game, 0) or len(taken) >= a.per_pair:
                    continue
                run = subprocess.run([sys.executable, "-u", str(here / "dump_decision.py"), "--game", game,
                                      "--idx", idx, "--next", "5"],
                                     capture_output=True, text=True, check=False)  # fmt: skip
                if run.returncode != 0:
                    print(f"ALERT dump failed {game} {idx}: {run.stderr.strip()[-200:]}", flush=True)
                    continue
                used[game] = 1
                taken.append(game)
                (a.out / f"{tag}-{kt}-{kh}-{game}-{idx}.txt").write_text(run.stdout)
                n += 1
            print(f"{tag} {kt}->{kh}: read {len(taken)}", flush=True)
    print(f"{n} decisions read -> {a.out}", flush=True)
    return 0 if n else 3


if __name__ == "__main__":
    sys.exit(main())
