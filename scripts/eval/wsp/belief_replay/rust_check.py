#!/usr/bin/env python3
"""Step 1 of docs/briefs/wsp-belief-search.md: replay our G1 records on OUR Rust core.

The G1 arm was generated with the C++ core (`build/ygoenv`). This replays the same records on
`decklight._ygoenv_rs` (`YGOENV_RUST=1`) and prints, per game, the prompts/turns/winner, so they
can be compared with the bridge's replay of the same record (`belief-bridge job.json`, which now
links our third_party/ygopro-core-rust pin). Game-wise identical = same winner, turn count and
decision count (the record's own `choices` all replay without a RETRY/error).

    YGO_CORE=rust PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/rust_check.py --jobs /tmp/claude-1000/wsp-belief/jobs --out /tmp/claude-1000/wsp-belief/rust_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True, help="job JSONs written by probe.py")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine import cpp_env

    from decklight.engine.duel import DuelConfig, Engine

    mod = cpp_env._ygoenv
    print(f"env module {mod.__name__}: {getattr(mod, '__file__', '?')}", flush=True)
    eng = Engine()
    rows = []
    for jf in sorted(a.jobs.glob("game-*.json"), key=lambda p: int(p.stem.split("-")[1])):
        job = json.loads(jf.read_text())
        rec = job["record"]
        names = [d["name"] for d in rec["decks"]]
        # our record's choices (the C++ arm's option indices): the job's response bytes are the same game
        arm = Path("runs/wsp-g1-20261121-1905/wsp/ga-unk-mycard-s1")
        recs = [json.loads(x) for f in sorted(arm.glob("games-*.jsonl")) for x in f.read_text().splitlines() if x.strip()]
        gi = int(jf.stem.split("-")[1])
        g = next(r for r in recs if int(r["game_idx"]) == gi)
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"),
                         seed=int(rec["seed"]))
        env = CppEnv(eng, cfg, True)
        obs = env.reset()
        n = 0
        err = None
        try:
            for c in g["choices"]:
                if obs is None:
                    err = f"ended at choice {n}"
                    break
                obs = env.step(int(c))
                n += 1
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:200]
        row = {"game": gi, "seed": int(rec["seed"]), "choices": len(g["choices"]), "replayed": n,
               "record_winner": g.get("winner"), "record_turns": g.get("turns"),
               "winner": None if obs is not None else int(env.winner), "turns": int(env.turn),
               "decisions": int(env.decisions), "ended": obs is None,
               "same": (obs is None and n == len(g["choices"]) and int(env.winner) == g.get("winner")
                        and int(env.turn) == g.get("turns")),
               "error": err}
        rows.append(row)
        print(json.dumps(row), flush=True)
    same = sum(r["same"] for r in rows)
    print(f"RESULT {same}/{len(rows)} games identical on the Rust core", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1))
    return 0 if same == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
