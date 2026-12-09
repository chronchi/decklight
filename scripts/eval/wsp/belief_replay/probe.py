#!/usr/bin/env python3
"""Belief-replay probe (spike 2026-11-21, docs/briefs/wsp-belief-replay.md): take decisions of our own
G1 games, replay the game on tsoj's engine (via belief_bridge), and run his belief reconstruction on
the searcher's own observation stream, with (i) the opponent's true list as the deck completion and
(ii) a list our MyCard prior proposed. Also measures, on the same decisions, our honest
determinizer's world skip (world_rate.py's harness) with the true list and the same prior.

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/belief_replay/probe.py \
        --games runs/wsp-g1-20261121-1905/wsp/ga-unk-mycard-s1 --n-games 10 --per-game 3 \
        --sampler mycard:prior=data/cache/wsp_prior/product;decks/gauntlet \
        --bridge scripts/eval/wsp/belief_replay/belief_bridge/target/release/belief-bridge \
        --out runs/wsp-belief-replay/probe.json

Exit 2: no eligible decisions, or every game failed to replay on tsoj's engine (a core gap, not a
reconstruction result).
"""

from __future__ import annotations

import os

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

KNOWN_DIRS = ("data/cache/wsp_prior",)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=Path, required=True, help="a run arm directory with games-*.jsonl")
    ap.add_argument("--n-games", type=int, default=10)
    ap.add_argument("--per-game", type=int, default=3)
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--sampler", default="mycard:prior=data/cache/wsp_prior/product;decks/gauntlet")
    ap.add_argument("--bridge", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/tmp/claude-1000/wsp-belief/jobs"))
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-our-rate", action="store_true", help="skip our determinizer's skip measurement")
    ap.add_argument("--ygo-root", type=Path, default=Path("/tmp/claude-1000/wsp-belief/ygo_root"))
    return ap.parse_args()


def load_games(arm: Path, n: int) -> list[dict]:
    files = sorted(arm.glob("games-*.jsonl"), key=lambda p: int(p.stem.split("-")[1]))
    recs = [json.loads(x) for f in files for x in f.read_text().splitlines() if x.strip()]
    return recs[:n]


class TraceEnv:
    """PyEnv with the submissions (core response bytes) and the first-pick decisions recorded."""

    @staticmethod
    def make(engine, cfg):
        from decklight.engine.env import PyEnv

        class _T(PyEnv):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.subs: list[dict] = []
                self.picks: list[dict] = []
                self._last_dec = object()
                self._cur: dict | None = None

            def _take(self, index: int, record: bool) -> None:
                from decklight.engine import obs as O

                dec, opt = self.dec, self.opts[index]
                if dec is not self._last_dec:
                    self._last_dec = dec
                    self._cur = {"type": dec.msg.type, "player": int(dec.msg.player), "turn": int(self.duel.turn),
                                 "phase": int(self.duel.phase), "n_options": len(self.opts), "first": True,
                                 "agent": bool(record), "ci": len(self.choices) - 1 if record else None}
                    self.picks.append(self._cur)
                else:
                    self._cur["first"] = False
                if record:
                    self.history.append(O.history_entry(self.board, opt, dec.msg.type, dec.step, self.duel.turn, self.duel.phase))
                    if len(self.opts) > 1:
                        self.ohistory.append((self.history[-1], False))
                self.decisions += 1
                resp = dec.choose(index)
                if resp is not None:
                    self._cur["hex"] = resp.hex()
                    self._cur["ordinal"] = len(self.subs)
                    self.subs.append(self._cur)
                    self.duel.respond(resp)
                    self._next_decision()

        return _T(engine, cfg)


def replay_game(engine, cfg, choices: list[int]):
    env = TraceEnv.make(engine, cfg)
    obs = env.reset()
    i = 0
    while obs is not None:
        if i >= len(choices):
            raise RuntimeError(f"game continues past its {len(choices)} recorded choices")
        obs = env.step(int(choices[i]))
        i += 1
    agent_picks = [p for p in env.picks if p["agent"] and p["first"]]
    return env, env.subs, agent_picks


def our_rate(eng, cfg, rec: dict, me: int, picks: list[dict], prior, sampler_name: str, samples: int, tries: int) -> list[dict]:
    """Our honest determinizer on the same decisions (world_rate.py's harness): worlds accepted per
    sampler, with the true list (no prior) and with the sampler's prior."""
    from decklight.engine.cpp_env import CppEnv
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice

    want = {p["ci"]: p for p in picks if p["ci"] is not None}
    names = rec["decks"]
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(me)
    tr.update(env)
    prefix, keys, out = [], [], []
    for i, c in enumerate(rec["choices"]):
        if obs is None:
            break
        if i in want:
            p = want[i]
            for name, pr in (("true", None), (sampler_name, prior)):
                dk = {"public_replay": True}
                if pr is not None:
                    dk.update(opp_prior=pr, prior_exclude=frozenset({names[1 - me]}))
                det = Determinizer(eng, cfg, True, me, list(prefix), set(tr.seen), obs,
                                   random.Random(f"{rec['seed']}:{i}:{name}"), prefix_keys=list(keys), tries=tries,
                                   opp_floating=list(tr.floating), **dk)
                t0 = time.perf_counter()
                got = [w for w in det.sample_many(samples) if w is not None]
                out.append({"sampler": name, "game": int(rec["game_idx"]), "k": i, "worlds": len(got),
                            "proposals": det.proposals, "s": round(time.perf_counter() - t0, 3),
                            "reasons": dict(det.reasons)})
        keys.append(key_rank_of_choice(obs, int(c)))
        prefix.append(int(c))
        obs = env.step(int(c))
        tr.update(env)
    return out


def record_json(cfg, names: list[str]) -> dict:
    from decklight.engine.duel import seed_words
    from decklight.search.belief_world import core_deck_order

    return {
        "decks": [{"name": names[0], "main": list(cfg.deck0.main), "extra": list(cfg.deck0.extra)},
                  {"name": names[1], "main": list(cfg.deck1.main), "extra": list(cfg.deck1.extra)}],
        "seed": int(cfg.seed),
        "core_seed": [int(w) for w in seed_words(cfg.seed)],
        "deck_orders": [core_deck_order(cfg.main_of(0)), core_deck_order(cfg.main_of(1))],
        "config": {"flags": int(cfg.flags), "start_lp": int(cfg.lp), "start_hand": int(cfg.hand), "draw_per_turn": int(cfg.draw)},
        "responses": [],
        "result": {},
        "agents": [],
    }


def main() -> int:
    a = parse_args()
    from decklight.decks import load_ydk
    from decklight.engine.duel import DuelConfig, Engine

    eng = Engine()
    recs = load_games(a.games, a.n_games)
    if not recs:
        print(f"ALERT probe: no games in {a.games}", flush=True)
        return 2
    from decklight.search.deck_prior import build_sampler, parse_sampler

    sname, _ = parse_sampler(a.sampler)
    prior = build_sampler(a.sampler, eng.cards)
    a.work.mkdir(parents=True, exist_ok=True)
    our_rows, belief_rows, job_checks = [], [], {}
    jobs = []
    for rec in recs:
        names, me = rec["decks"], int(rec["s_seat"])
        cfg = DuelConfig(load_ydk(a.deck_dir / f"{names[0]}.ydk"), load_ydk(a.deck_dir / f"{names[1]}.ydk"), seed=int(rec["seed"]))
        t0 = time.perf_counter()
        env, subs, picks = replay_game(eng, cfg, rec["choices"])
        rt = time.perf_counter() - t0
        opp_deck = cfg.deck1 if me == 0 else cfg.deck0
        true_main, true_extra = list(opp_deck.main), list(opp_deck.extra)
        # eligible first-pick agent decisions: the searcher's turn >= 2, >= 2 options
        elig = [p for p in picks if p["player"] == me and p["turn"] >= 2 and p["n_options"] >= 2]
        ks = sorted(random.Random(f"{a.seed}:{rec['seed']}:{rec['game_idx']}").sample(elig, min(a.per_game, len(elig))),
                    key=lambda p: p["ordinal"])
        if not ks:
            continue
        # a sampled list per decision (the MyCard prior; the true list is excluded by name, as the
        # Determinizer's prior_exclude does). The prior is conditioned on nothing seen: the honest
        # "unknown list" proposal, the same pool the search samples from.
        checks = []
        for p in ks:
            sample = prior.pick(random.Random(f"{a.seed}:{rec['seed']}:{p['ordinal']}"), [],
                                frozenset({names[1 - me]}))
            checks.append({"viewer": me, "prompt_ordinal": p["ordinal"], "completion": "fixed",
                           "main": true_main, "extra": true_extra, "timeout_s": a.timeout, "label": "true"})
            checks.append({"viewer": me, "prompt_ordinal": p["ordinal"], "completion": "fixed",
                           "main": list(sample.main), "extra": list(sample.extra), "timeout_s": a.timeout,
                           "label": f"sampled:{sample.name}"})
        job = {"record": record_json(cfg, names),
               "responses": [{"player": s["player"], "hex": s["hex"]} for s in subs],
               "expect": {"winner": rec.get("winner"), "turns": rec.get("turns"), "prompts": len(subs)},
               "checks": checks}
        jf = a.work / f"game-{rec['game_idx']}-s{rec['seed']}.json"
        jf.write_text(json.dumps(job))
        job_checks[jf] = checks
        jobs.append((rec, cfg, jf, ks, names, me, subs, rt))
        print(f"game {rec['game_idx']} (seed {rec['seed']}): {len(subs)} prompts, {len(picks)} decisions, "
              f"{len(ks)} checks, replay {rt:.1f}s, job {jf}", flush=True)
        if not a.no_our_rate:
            our_rows += our_rate(eng, cfg, rec, me, ks, prior, sname, 4, 32)
    if not jobs:
        print("ALERT probe: no eligible decisions", flush=True)
        return 2
    if our_rows:
        print("OUR RATE (determinizer, 4 x 32 tries):", flush=True)
        for name in ("true", sname):
            rs = [r for r in our_rows if r["sampler"] == name]
            if rs:
                print(f"  RATE {name:8s} n {len(rs):3d} skip {sum(r['worlds'] == 0 for r in rs) / len(rs):.3f} "
                      f"s/decision {sum(r['s'] for r in rs) / len(rs):.2f}", flush=True)
    n_fatal = 0
    for rec, cfg, jf, ks, names, me, subs, rt in jobs:
        t0 = time.perf_counter()
        p = subprocess.run([str(a.bridge), str(jf)], capture_output=True, text=True,
                          env={**__import__("os").environ, "YGO_ROOT": str(a.ygo_root)}, timeout=3600)
        try:
            out = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            print(f"ALERT probe: game {rec['game_idx']}: bridge said {p.stdout[-400:]!r} {p.stderr[-400:]!r}", flush=True)
            n_fatal += 1
            continue
        out["game"] = rec["game_idx"]
        out["our_replay_s"] = rt
        out["bridge_s"] = round(time.perf_counter() - t0, 2)
        out["searcher"] = me
        labels = [c["label"] for c in job_checks[jf]]
        for c, label in zip(out.get("checks") or [], labels, strict=False):
            c["label"] = label
        print(f"game {rec['game_idx']}: prompts {out.get('prompts')}/{out.get('responses')}, turns {out.get('turns')} "
              f"(ours {rec.get('turns')}), winner {out.get('winner')} (ours {rec.get('winner')}), "
              f"retries {out.get('retries')}, bad {len(out.get('bad') or [])}", flush=True)
        for c in out.get("checks") or []:
            print(f"  {c.get('label'):22s} ord {c.get('prompt_ordinal')}: ok {c.get('ok')} "
                  f"{('(read-guided)' if 'read-guided' in (c.get('error') or '') else '')} {c.get('seconds', 0):.2f}s "
                  f"{'' if c.get('ok') else (c.get('error') or '')[:150]}", flush=True)
        belief_rows.append(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"our_rate": our_rows, "belief": belief_rows}, indent=1))
    n_ok = Counter()
    n_all = Counter()
    secs: dict[str, list[float]] = {}
    for j in belief_rows:
        for c in j.get("checks") or []:
            lab = c.get("label", "?")
            n_all[lab] += 1
            if c.get("ok") or "read-guided" in (c.get("error") or ""):
                n_ok[lab] += 1
            secs.setdefault(lab, []).append(float(c.get("seconds") or 0.0))
    print("HIS RECONSTRUCTION (consistent worlds):", flush=True)
    for lab in sorted(n_all):
        s = sorted(secs[lab])
        print(f"  {lab:22s} {n_ok[lab]}/{n_all[lab]} = {n_ok[lab] / n_all[lab]:.3f}  "
              f"median {s[len(s) // 2]:.2f}s p90 {s[min(len(s) - 1, int(0.9 * len(s)))]:.2f}s", flush=True)
    if n_fatal == len(jobs):
        print("ALERT probe: every game failed to replay on tsoj's engine", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
