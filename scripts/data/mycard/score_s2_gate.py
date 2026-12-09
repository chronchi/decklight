#!/usr/bin/env python3
"""Score the recorded-seed S2 gate from eval_starts.py shards and the frozen eval file."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from decklight.mycard.s2_eval import score_games


def json_rows(paths):
    for path in paths:
        with path.open() as source:
            yield from map(json.loads, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", required=True, type=Path)
    parser.add_argument("--games", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = score_games(list(json_rows([args.starts])), json_rows(args.games))
    except (KeyError, ValueError) as error:
        parser.exit(3, f"ALERT S2 gate: {error}\n")
    report = json.dumps(result, indent=2, allow_nan=False)
    args.out.write_text(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
