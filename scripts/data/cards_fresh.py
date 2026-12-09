"""Check (or --update) our card data against ProjectIgnis upstream (decklight.engine.card_freshness).

    uv run python scripts/data/cards_fresh.py [--update]
Exit 2: behind upstream or upstream unreadable (the printed line says what to do).
"""

from __future__ import annotations

import argparse
import sys

from decklight.engine import card_freshness as F


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="check out the upstream heads, then re-check")
    a = ap.parse_args()
    if a.update:
        for line in F.update():
            print(line, flush=True)
    problems = F.check()
    for p in problems:
        print(f"ALERT cards_fresh: {p}", flush=True)
    if not problems:
        print("card data current: " + ", ".join(f"{n} {F.state(n).local[:8]}" for n in F.REPOS))
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
