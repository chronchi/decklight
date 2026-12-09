#!/usr/bin/env python3
"""Diagnostic (wsp-belief-bridge): replay one of our game records on our core and dump the prompt
stream (ordinal, message type, player) with the messages that led to each prompt, so it can be
lined up against tsoj's engine's prompt stream (belief_bridge prints the same in `debug`).

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/belief_replay/dump_ours.py \
        --games runs/wsp-g1-20261121-1905/wsp/ga-unk-mycard-s1 --game-idx 4 --seed 9002 \
        --from 85 --to 105 --out /tmp/claude-1000/wsp-belief/ours-4.json

New code only (spike rules: no tracked file edits).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

# message type -> short name (the ones that matter for a divergence window)
import struct

from decklight.engine import constants as C
from decklight.engine import messages as M

NAMES = {
    getattr(C, n): n.removeprefix("MSG_")
    for n in dir(C)
    if n.startswith("MSG_") and isinstance(getattr(C, n), int)
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True)
    ap.add_argument("--game-idx", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--from", dest="lo", type=int, default=0)
    ap.add_argument("--to", dest="hi", type=int, default=10**9)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def load_record(a: argparse.Namespace) -> dict:
    for f in sorted(a.games.glob("games-*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r["game_idx"]) == a.game_idx and int(r["seed"]) == a.seed:
                return r
    raise SystemExit(f"no game {a.game_idx} seed {a.seed} in {a.games}")


def words(raw: bytes, n: int = 8) -> list[int]:
    """The first `n` little-endian u32s of a message payload (after the type byte)."""
    out = []
    for i in range(1, min(len(raw), 1 + 4 * n), 4):
        if i + 4 <= len(raw):
            out.append(struct.unpack_from("<i", raw, i)[0])
    return out


def name_and_code(raw: bytes) -> str:
    t = raw[0]
    nm = NAMES.get(t, f"0x{t:02x}")
    w = words(raw)
    # MOVE: code, from(con,loc,seq,pos), to(con,loc,seq,pos); SPSUMMONING/CHAINING: code at 1
    if t in (C.MSG_CHAINING, C.MSG_CHAINED, C.MSG_SPSUMMONING, C.MSG_SPSUMMONED) and len(w) >= 1:
        return f"{nm}({w[0]})"
    if t == C.MSG_MOVE and len(w) >= 1:
        return f"{nm}({w[0]})"
    return nm


class DumpEnv:
    """PyEnv subclass that records, per core prompt, the messages that produced it."""

    @staticmethod
    def make(engine, cfg):
        from decklight.engine.env import PyEnv

        class _E(PyEnv):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.prompts: list[dict] = []  # one per core prompt (response)
                self._trace_at = 0
                self._pend: dict | None = None

            def _take(self, index, record):
                dec = self.dec
                if self._pend is None:
                    m = dec.msg
                    refs = getattr(m, "cards", None) or getattr(m, "selectable", None) or []
                    self._pend = {
                        "ord": len(self.prompts),
                        "type": NAMES.get(dec.msg.type, hex(dec.msg.type)),
                        "player": int(dec.msg.player),
                        "turn": int(self.duel.turn),
                        "phase": int(self.duel.phase),
                        "n_options": len(self.opts),
                        "min": getattr(m, "min", None),
                        "max": getattr(m, "max", None),
                        "codes": [(int(c.code), int(c.controller), int(c.location), int(c.sequence)) for c in refs],
                        "chains": [(int(c.card.code), int(c.card.controller), int(c.card.location), int(c.card.sequence), int(c.description)) for c in getattr(m, "chains", [])],
                        "msgs": [name_and_code(r) for r in self.duel.trace[self._trace_at:]],
                        "steps": 0,
                    }
                    self._trace_at = len(self.duel.trace)
                self._pend["steps"] += 1
                resp = dec.choose(index)
                if resp is not None:
                    self._pend["hex"] = resp.hex()
                    self._pend["choice"] = int(index)
                    self.prompts.append(self._pend)
                    self._pend = None
                    self.duel.respond(resp)
                    self._next_decision()

        return _E(engine, cfg)


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.duel import DuelConfig, Engine

    rec = load_record(a)
    eng = Engine()
    names = rec["decks"]
    cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"), seed=int(rec["seed"]))
    env = DumpEnv.make(eng, cfg)
    env.reset()
    for i, c in enumerate(rec["choices"]):
        env.step(int(c))
    out = {"game": rec["game_idx"], "seed": rec["seed"], "winner": env.winner, "turns": env.duel.turn,
           "n_prompts": len(env.prompts), "n_choices": len(rec["choices"]), "prompts": env.prompts}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"game {rec['game_idx']} seed {rec['seed']}: {len(env.prompts)} prompts, {len(rec['choices'])} choices, "
          f"winner {env.winner}, turns {env.duel.turn} -> {a.out}", flush=True)
    for p in env.prompts:
        if a.lo <= p["ord"] <= a.hi:
            print(f"{p['ord']:4d} {p['type']:20s} p{p['player']} turn {p['turn']} phase {p['phase']} "
                  f"opts {p['n_options']} min {p['min']} max {p['max']} steps {p['steps']} choice {p.get('choice')} hex {p.get('hex')}", flush=True)
            print(f"     cards {p['codes']} chains {p['chains']}", flush=True)
            print(f"     {' '.join(p['msgs'][-14:])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
