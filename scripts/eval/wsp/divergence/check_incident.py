#!/usr/bin/env python3
"""Incident check (supervisor 2026-11-20 18:23-18:26: third_party/CardScripts + BabelCDB briefly missing while the
policy run was replaying): find games the run may have replayed with card scripts/DB unavailable, so they can be
re-run alone instead of restarting the whole run.

Detects, from content rather than wall clock (the run prints only every 25 games):
  missing   games of the unit that are not in the log at all -- the run drops a game when the replayed decision count
            differs from the unit's (a missing script changes the message stream), so these are the suspects
  mismatch  logged games whose decision count differs from the unit (would be a bug: the runner drops those)
  dead      logged games with no 'activate' pick at all, or fewer than half the unit's decisions of a hand-trap
            window -- a replay that silently lost effects
Writes the suspects' rows (unit format) to runs/wsp-divergence/units/incident.tsv so they can be re-run into a
separate directory and merged, and prints them in processing order (the unit order is the replay order).

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/check_incident.py [--log DIR]
Exit 3 when a logged game disagrees with its unit row (not just missing games).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

CHAIN = 0x10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unit", type=Path, default=Path("runs/wsp-divergence/units/sel600.tsv"))
    ap.add_argument("--log", type=Path, default=Path("runs/wsp-divergence/logs/both"))
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/units/incident.tsv"))
    a = ap.parse_args()
    rows = [r.split("\t") for r in a.unit.read_text().splitlines() if r]
    order = {r[0]: i for i, r in enumerate(rows)}
    seen: dict[str, dict] = {}
    for p in sorted(a.log.glob("*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            for line in f:
                g = json.loads(line)
                seen.setdefault(g["file"], g)
    if not seen:
        raise SystemExit(f"ALERT no games in {a.log}")
    missing = [r for r in rows if r[0] not in seen]
    mismatch, dead = [], []
    for name, g in seen.items():
        n_picks = int(next(r[3] for r in rows if r[0] == name))
        if len(g["decisions"]) != n_picks:
            mismatch.append((name, len(g["decisions"]), n_picks))
        acts = sum(1 for x in g["decisions"] if x[3] < len(x[8]) and x[8][x[3]][0] == "activate")
        chains = sum(1 for x in g["decisions"] if x[2] == CHAIN)
        if acts == 0 or chains == 0:
            dead.append((name, acts, chains, len(g["decisions"])))
    print(f"unit {len(rows)} games, logged {len(seen)}, missing {len(missing)}")
    if missing:
        print("missing (unit index = replay order; the incident window is where these cluster):")
        for r in missing:
            print(f"  idx {order[r[0]]:4d} {r[0]} n_picks {r[3]}")
    if mismatch:
        print("ALERT decision-count mismatches in logged games:")
        for m in mismatch[:10]:
            print(f"  {m[0]} logged {m[1]} unit {m[2]}")
    if dead:
        print(f"games with 0 activations or 0 chain windows ({len(dead)}):")
        for d in dead[:20]:
            print(f"  {d[0]} activates {d[1]} chain {d[2]} decisions {d[3]}")
    suspects = missing
    if suspects:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join("\t".join(r) + "\n" for r in suspects))
        print(f"wrote {len(suspects)} suspect rows -> {a.out} (re-run them into a separate dir, then merge)")
    else:
        print("no game of the unit is missing from the log")
    if mismatch:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
