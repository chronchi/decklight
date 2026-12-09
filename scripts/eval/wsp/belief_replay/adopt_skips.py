#!/usr/bin/env python3
"""Why a belief world's reconstruction refused (`reasons["adopt"]`): replay the decision and keep the error.

`adopt` is counted where the in-process reconstruction returns `ok: false` (Python
`belief_world.BeliefWorldSource.sample_many`, Rust `belief_world.rs`): the error/stage of that
call is not in the game record (the record has only the counts), so this script replays the
decision on the C++ core, calls the production world source (seat stream, MyCard prior, adopt,
rehydrate, stop-first-fail) and writes every proposal's `ok/error/stage` plus the seat items
around a `divergence at item N`.

Modes
  replay   replay records and log one row per target decision
  summary  combine replay JSONs: cause table, adopt share, and adopt by deck pair

Targets
  --triggers <json...>   the skipped (game, k) sets of `s2_skips.py --mode triggers` (S2); with
                         --first-skip only the first skipped decision of each game
  --all-decisions        every decision of the searcher's seat (no trigger JSONs needed)
  --stop-game-on-adopt   after a game's first adopt, mark its later targets adopt without calling the
                         reconstruction (the failure is in the shared history; validated on 2 games)

Records
  S2 records  (`runs/.../ga-belief-seat/games-*.jsonl`) carry decks/seat/seed/game_idx/choices.
  A `product_games_py` dump carries `kind:"game"` lines with pair/seat/seed/choices.
  A `product_host --out` dump has the same game lines but no pair: pass --decks a:b (deck0:deck1).

    cd <repo>; YGO_CORE=cpp PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u \\
        scripts/eval/wsp/belief_replay/adopt_skips.py --mode replay \\
        --games runs/wsp-s2-20261122-1958/wsp/ga-belief-seat \\
        --triggers runs/wsp-belief-replay/s2-skips/triggers-*.json --first-skip \\
        --deck-dir decks/gauntlet --out runs/wsp-belief-replay/adopt-skips/s2-first-0.json

    ... --mode replay --games /tmp/opencode/ph/gate1.jsonl --decks labrynth:blue-eyes \\
        --all-decisions --deck-dir decks/pool --out .../host-game4.json

    ... --mode summary --replays runs/wsp-belief-replay/adopt-skips/s2-first-*.json \\
        --out .../s2-first-summary.json

Exit 2: no target decision in the input, or an S2 game's target is not reachable in the replay.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief_replay.belief_rate import _record  # noqa: E402  (the Rust-core dump of a record, for a first_diff)

DECK_DIR = ROOT / "decks/gauntlet"
SAMPLER = "mycard:prior=data/cache/wsp_prior/product;decks/gauntlet"


def fail(msg: str, code: int = 2) -> None:
    print(f"ALERT adopt_skips: {msg}", flush=True)
    raise SystemExit(code)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("replay", "summary"), required=True)
    ap.add_argument("--games", type=Path, nargs="+", default=None,
                    help="records: S2 games-*.jsonl (or their directory), product_games_py dump, host dump")
    ap.add_argument("--triggers", type=Path, nargs="+", default=None,
                    help="s2_skips trigger JSONs: target their skipped (game, k) rows")
    ap.add_argument("--replays", type=Path, nargs="+", default=None, help="--mode summary: replay JSONs")
    ap.add_argument("--deck-dir", type=Path, default=DECK_DIR)
    ap.add_argument("--decks", default=None, help="a host dump has no pair: deck0:deck1 (stems in --deck-dir)")
    ap.add_argument("--seed", type=int, default=None, help="select one game by its deal seed (host/product dumps)")
    ap.add_argument("--first-skip", action="store_true", help="--triggers: only the first skipped decision per game")
    ap.add_argument("--all-decisions", action="store_true", help="target every decision of the searcher's seat")
    ap.add_argument("--offset", type=int, default=0, help="first game of the selected records")
    ap.add_argument("--max-games", type=int, default=0, help="games from --offset (0 = all)")
    ap.add_argument("--sample-offset", type=int, default=0, help="first game of the target set (chunking)")
    ap.add_argument("--sample-limit", type=int, default=0, help="games from --sample-offset (0 = all)")
    ap.add_argument("--timeout", type=float, default=2.0, help="seconds per reconstruction (S2: 2)")
    ap.add_argument("--tries", type=int, default=1, help="proposals per decision (S2's stop-first-fail: 1 is the cause)")
    ap.add_argument("--rng-format", choices=("auto", "s2", "product"), default="auto",
                    help="belief RNG seed: S2 f'0:{idx}:{k}:belief', product f'{seed}:{game_seed}:{k}:belief'")
    ap.add_argument("--explain", type=int, default=25,
                    help="adopt failures whose seat items and first_diff are dumped (0 = none)")
    ap.add_argument("--stop-game-on-adopt", action="store_true",
                    help="after a game's first adopt failure, mark its later skipped decisions adopt without "
                         "re-running them (the failure is in the shared history; every later reconstruction of "
                         "the same seat stream fails the same way)")
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


# -- records ---------------------------------------------------------------------------------------------
def expand_games(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(p.glob("games-*.jsonl"), key=lambda x: int(x.stem.split("-")[1])))
            if not any(p.glob("games-*.jsonl")):
                out.extend(sorted(p.glob("*.jsonl")))
        else:
            out.append(p)
    return out


def load_games(paths: list[Path]) -> list[dict]:
    recs: list[dict] = []
    for p in expand_games(paths):
        op = (lambda: __import__("gzip").open(p, "rt")) if p.suffix == ".gz" else (lambda: open(p, "rt"))
        with op() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                if d.get("kind") == "game":
                    recs.append(d)
                elif "choices" in d:
                    recs.append(d)
    if not recs:
        fail(f"no game record in {[str(p) for p in paths]}")
    return recs


def game_key(rec: dict, i: int) -> int:
    for k in ("game_idx", "g"):
        if k in rec:
            try:
                return int(rec[k])
            except (TypeError, ValueError):
                pass
    return i


def game_decks(rec: dict, a: argparse.Namespace) -> tuple[str, str]:
    if isinstance(rec.get("decks"), list) and len(rec["decks"]) == 2:
        return str(rec["decks"][0]), str(rec["decks"][1])
    if rec.get("pair"):
        x, _, y = str(rec["pair"]).partition(":")
        if x and y:
            return x, y
    if a.decks:
        x, _, y = a.decks.partition(":")
        if x and y:
            return x, y
    fail(f"game {game_key(rec, -1)} has no pair/decks: pass --decks a:b")


def load_triggers(paths: list[Path] | None) -> dict[int, list[int]]:
    if not paths:
        return {}
    out: dict[int, list[int]] = {}
    for p in paths:
        d = json.loads(p.read_text())
        for g in d.get("games") or ():
            out[int(g["idx"])] = [int(x) for x in g.get("skipped") or ()]
    return out


# -- replay ----------------------------------------------------------------------------------------------
class LoggingAdopt:
    """Delegates `BeliefAdopt`; keeps every `world` reply (ok/error/stage/seconds)."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.calls: list[dict] = []

    def world(self, req: dict) -> dict:
        t0 = time.perf_counter()
        res = self.inner.world(req)
        self.calls.append({
            "ok": bool(res.get("ok")),
            "error": str(res.get("error") or "")[:500],
            "stage": str(res.get("stage") or ""),
            "seconds": round(float(res.get("seconds") or (time.perf_counter() - t0)), 3),
            "cut": int(req.get("cut") or 0),
            "viewer": int(req.get("viewer") or 0),
            "completion_main": list((req.get("completion") or {}).get("main") or []),
            "last_items": (req.get("items") or [])[-3:],
        })
        return res

    def __getattr__(self, name):
        return getattr(self.inner, name)


def item_at(items: list, n: int) -> dict:
    if 0 <= n < len(items):
        return items[n]
    return {}


def explain_adopt(src, cfg, a: argparse.Namespace) -> dict:
    """Seat items around the error and the first difference from the Rust-core dump (adopt only)."""
    out: dict = {}
    try:
        items, _init = src._stream()  # noqa: SLF001 (same package's own dump)
    except Exception as e:  # noqa: BLE001 (the dump is diagnostic)
        return {"dump_error": f"{type(e).__name__}: {e}"}
    err = getattr(src, "last_error", "") or ""
    if err.startswith("divergence at item "):
        try:
            n = int(err.split("item ", 1)[1].split(":", 1)[0])
        except ValueError:
            n = -1
        if n >= 0:
            out["divergence_item"] = n
            out["items"] = [{"i": i, "item": item_at(items, i)} for i in range(max(0, n - 2), n + 3)]
    try:
        dump = src.adopt.items({"mode": "items", "record": _record(cfg), "viewer": int(src.me),
                                "responses": [{"player": 0, "hex": h} for h in src.env.core_responses_hex],
                                "stop_after": int(src.env.core_responses)})
        if "fatal" in dump:
            out["dump_fatal"] = dump["fatal"]
        else:
            from scripts.eval.wsp.belief_replay import skip_causes as sc

            out["first_diff"] = sc.first_diff(items, dump["items"])
    except Exception as e:  # noqa: BLE001 (diagnostic only)
        out["first_diff_error"] = f"{type(e).__name__}: {e}"
    return out


def replay_one(rec: dict, me: int, targets: list[int], a: argparse.Namespace, eng, sampler, adopt) -> dict:
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.belief_world import BeliefWorldSource
    from decklight.search.determinize import SeenTracker, key_rank_of_choice

    name_a, name_b = game_decks(rec, a)
    seed = int(rec["seed"])
    cfg = DuelConfig(load_ydk(a.deck_dir / f"{name_a}.ydk"), load_ydk(a.deck_dir / f"{name_b}.ydk"), seed=seed)
    opp = 1 - me
    opp_name = (name_b, name_a)[opp]
    game_guess = rec.get("game_seed", game_key(rec, 0))
    rng_fmt = a.rng_format
    if rng_fmt == "auto":
        rng_fmt = "s2" if "game_idx" in rec else "product"
    env = CppEnv(eng, cfg, True, core="cpp")
    obs = env.reset()
    tr = SeenTracker(me)
    tr.update(env)
    streams: dict = {}
    keys: list = []
    prefix: list[int] = []
    want = set(int(k) for k in targets)
    rows: list[dict] = []
    reached: set[int] = set()
    for k, c in enumerate(rec["choices"]):
        if obs is None:
            break
        if k in want and int(env.player) == me:
            reached.add(k)
            t0 = time.perf_counter()
            rng_seed = f"0:{game_key(rec, 0)}:{k}:belief" if rng_fmt == "s2" else \
                f"{seed}:{game_guess}:{k}:belief"
            log_adopt = LoggingAdopt(adopt)
            src = BeliefWorldSource(
                eng, cfg, me, env=env, prefix=list(prefix), seen=set(tr.seen), root_obs=obs,
                prefix_keys=list(keys), completion="prior", sampler=sampler,
                prior_exclude=(opp_name,), opp_name=opp_name, opp_floating=list(tr.floating),
                timeout=a.timeout, rng=random.Random(rng_seed), adopt=log_adopt, rehydrate=True,
                stop_first_fail=True, stream="seat", streams=streams,
            )
            got = src.sample_many(a.tries)
            dt = time.perf_counter() - t0
            reasons = {kk: vv for kk, vv in src.reasons.items() if vv}
            row = {"game": game_key(rec, 0), "seed": seed, "decks": [name_a, name_b], "s_seat": me,
                   "s_first": me == 0, "k": k, "turn": int(env.turn), "searched": got[0] is not None,
                   "reasons": reasons, "s": round(dt, 3),
                   "last_error": getattr(src, "last_error", ""),
                   "adopt_calls": log_adopt.calls,
                   "proposals": int(src.proposals), "accepted": int(src.accepted),
                   "early_stops": int(src.early_stops), "permuted": int(getattr(src, "permuted", 0)),
                   "stream_items": None}
            if reasons.get("adopt") and a.explain and sum(1 for r in rows if r["reasons"].get("adopt")) < a.explain:
                row["explain"] = explain_adopt(src, cfg, a)
            if reasons.get("adopt"):
                try:
                    row["stream_items"] = len(src._stream()[0])
                except Exception:  # noqa: BLE001
                    pass
            rows.append(row)
            print(f"  game {row['game']} k {k:3d} turn {row['turn']:2d} "
                  f"{'world' if row['searched'] else 'SKIP '} {dt:5.2f}s {reasons} "
                  f"{(row['last_error'] or '')[:100]}", flush=True)
            if a.stop_game_on_adopt and not a.all_decisions and reasons.get("adopt") and got[0] is None:
                # The reconstruction's failure is in the shared history: every later attempt on this seat
                # stream fails the same way (host game 4: 73/73; swordsoul:eldlich: 45/45 searcher
                # decisions after k=99). Mark the remaining targets so the decision-level share stays
                # complete, and stop paying 2 s per timeout.
                rest = sorted(set(want) - reached)
                for kk in rest:
                    reached.add(kk)
                    rows.append({"game": game_key(rec, 0), "seed": seed, "decks": [name_a, name_b],
                                 "s_seat": me, "s_first": me == 0, "k": kk, "turn": None,
                                 "searched": False, "reasons": {"adopt": 1}, "s": 0.0,
                                 "last_error": "inferred: the game's earlier decision failed adopt "
                                               "(shared history)", "adopt_calls": [],
                                 "proposals": 0, "accepted": 0, "early_stops": 0, "permuted": 0,
                                 "inferred": True})
                print(f"  game {row['game']}: stop after the first adopt; "
                      f"{len(rest)} later target(s) marked inferred adopt", flush=True)
                break
        keys.append(key_rank_of_choice(obs, int(c)))
        prefix.append(int(c))
        try:
            obs = env.step(int(c))
        except IndexError:
            print(f"  ALERT game {game_key(rec, 0)}: replay diverged at choice {k}", flush=True)
            break
        tr.update(env)
    # --all-decisions targets both seats' rows; only the searcher's are evaluable, so they are not "missing".
    missing = [] if a.all_decisions else sorted(want - reached)
    return {"game": game_key(rec, 0), "seed": seed, "decks": [name_a, name_b], "s_seat": me,
            "n_choices": len(rec["choices"]), "targets": sorted(want), "reached": sorted(reached),
            "missing": missing, "rows": rows}


def mode_replay(a: argparse.Namespace) -> int:
    from decklight.engine.duel import Engine
    from decklight.search.belief_world import BeliefAdopt
    from decklight.search.deck_prior import build_sampler

    if not a.games:
        fail("--mode replay needs --games")
    recs = load_games(a.games)
    if a.seed is not None:
        recs = [r for r in recs if int(r.get("seed", -1)) == int(a.seed)]
        if not recs:
            fail(f"no game with seed {a.seed}")
    if a.offset or a.max_games:
        recs = recs[a.offset:(a.offset + a.max_games if a.max_games else None)]
    if not recs:
        fail(f"--offset {a.offset} --max-games {a.max_games} selects no game")

    triggers = load_triggers(a.triggers)
    if not a.all_decisions and not triggers:
        fail("targets: pass --triggers (S2 skipped decisions) or --all-decisions")
    targets_by_game: dict[int, list[int]] = {}
    for i, rec in enumerate(recs):
        gid = game_key(rec, i)
        if a.all_decisions:
            targets_by_game[gid] = list(range(len(rec["choices"])))
        else:
            ks = triggers.get(gid)
            if ks is None:
                continue
            if a.first_skip:
                ks = ks[:1]
            if ks:
                targets_by_game[gid] = ks
    if not targets_by_game:
        fail("no target decision: the trigger JSONs name no game of this selection")
    order = [i for i, rec in enumerate(recs) if game_key(rec, i) in targets_by_game]
    if a.sample_offset or a.sample_limit:
        order = order[a.sample_offset:(a.sample_offset + a.sample_limit if a.sample_limit else None)]
    if not order:
        fail(f"--sample-offset {a.sample_offset} --sample-limit {a.sample_limit} selects no game")

    eng = Engine()
    sampler = build_sampler(SAMPLER, eng.cards)
    adopt = BeliefAdopt()
    print(f"replay: {len(order)} games, {sum(len(targets_by_game[game_key(recs[i], i)]) for i in order)} "
          f"target decisions, timeout {a.timeout}s, tries {a.tries}, deck-dir {a.deck_dir}", flush=True)
    t_all = time.perf_counter()
    games: list[dict] = []
    for n, i in enumerate(order, 1):
        rec = recs[i]
        me = int(rec["s_seat"])
        got = replay_one(rec, me, targets_by_game[game_key(rec, i)], a, eng, sampler, adopt)
        games.append(got)
        if got["missing"]:
            print(f"  ALERT game {got['game']}: {len(got['missing'])} target(s) not reached: "
                  f"{got['missing'][:8]}", flush=True)
        print(f"  {n}/{len(order)} game {got['game']} done, {time.perf_counter() - t_all:.0f}s", flush=True)
    rows = [r for g in games for r in g["rows"]]
    doc = {"rows": rows, "games": games, "settings":
           {"games": [str(p) for p in a.games], "triggers": [str(p) for p in (a.triggers or [])],
            "first_skip": bool(a.first_skip), "all_decisions": bool(a.all_decisions),
            "deck_dir": str(a.deck_dir), "timeout": a.timeout, "tries": a.tries,
            "sampler": SAMPLER, "rng_format": a.rng_format}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1))
    print(f"\nROWS: {len(rows)} decisions over {len(games)} games, "
          f"{sum(1 for r in rows if r['reasons'].get('adopt'))} adopt, "
          f"{sum(1 for r in rows if r['searched'])} served -> {a.out}", flush=True)
    if not rows:
        fail("no decision was replayed: nothing to classify")
    return 0


# -- summary ---------------------------------------------------------------------------------------------
def error_class(err: str) -> str:
    """The reconstruction's failure kind, without its item number."""
    e = err or "<no error>"
    if e == "timeout":
        return "timeout"
    if "message mismatch [MOVE vs MOVE]" in e:
        return "message mismatch: MOVE vs MOVE (identical cards, other order)"
    if "message mismatch [HINT vs HINT]" in e:
        return "message mismatch: HINT vs HINT"
    if "expected the viewer's response" in e:
        return "divergence: expected the viewer's response"
    if "prompt mismatch" in e:
        return "divergence: prompt mismatch"
    if "too many restarts" in e:
        return "too many restarts: " + e.split("last: ", 1)[-1][:60]
    return e.split(":", 1)[0][:70]


def stream_diff_class(explain: dict) -> str:
    """The seat stream's first difference from the Rust dump (what the reconstruction had to guess)."""
    d = (explain or {}).get("first_diff")
    if d is None:
        return "no stream diff (reconstruction-only)"
    path = d.get("path") or []
    flat = ".".join(str(x) for part in path for x in (part if isinstance(part, list) else [part]))
    if "prev" in flat:
        return "stream: missing SHUFFLE_HAND.prev"
    if "code" in flat:
        return "stream: blank card code"
    if "player" in flat:
        return "stream: CONFIRM_CARDS player"
    if "seq" in flat:
        return "stream: card order (seq)"
    return "stream: " + flat[:60]


def mode_summary(a: argparse.Namespace) -> int:
    if not a.replays:
        fail("--mode summary needs --replays <replay JSON...>")
    rows: list[dict] = []
    for p in a.replays:
        d = json.loads(p.read_text())
        rows.extend(d.get("rows") or ())
    if not rows:
        fail(f"no rows in {[str(p) for p in a.replays]}")
    causes = Counter()
    for r in rows:
        if r["searched"]:
            causes["served"] += 1
        elif r["reasons"].get("adopt"):
            causes["adopt: " + error_class(r.get("last_error") or "")] += 1
        else:
            causes["other: " + ",".join(sorted(r["reasons"]) or ["<none>"])] += 1
    adopt = [r for r in rows if r["reasons"].get("adopt") and not r["searched"]]
    by_pair: dict[str, dict] = {}
    for r in rows:
        pair = " vs ".join(sorted(r["decks"]))
        t = by_pair.setdefault(pair, {"decisions": 0, "served": 0, "adopt": 0, "obs_mismatch": 0,
                                      "other": 0, "errors": Counter(), "games": set(), "affected": set()})
        t["decisions"] += 1
        t["served"] += int(bool(r["searched"]))
        gkey = (r["game"], r["seed"])
        t["games"].add(gkey)
        if r["reasons"].get("adopt") and not r["searched"]:
            t["adopt"] += 1
            t["affected"].add(gkey)
            t["errors"][error_class(r.get("last_error") or "")] += 1
        elif r["reasons"].get("obs_mismatch"):
            t["obs_mismatch"] += 1
        elif not r["searched"]:
            t["other"] += 1
    for t in by_pair.values():
        t["errors"] = dict(t["errors"])
        t["adopt_share"] = round(t["adopt"] / t["decisions"], 4) if t["decisions"] else None
        t["n_games"] = len(t.pop("games"))
        t["affected_games"] = len(t.pop("affected"))
    pairs = {k: v for k, v in sorted(by_pair.items(), key=lambda kv: -kv[1]["adopt"]) if v["adopt"]}
    games = len({(r["game"], r["seed"]) for r in rows})
    adopt_games = len({(r["game"], r["seed"]) for r in adopt})
    adopt_measured = [r for r in adopt if not r.get("inferred")]
    adopt_classes = Counter(error_class(r.get("last_error") or "") for r in adopt_measured)
    stream_classes = Counter(stream_diff_class(r.get("explain") or {}) for r in adopt_measured)
    n_served = sum(1 for r in rows if r["searched"])
    out = {"decisions": len(rows), "games": games, "served": n_served,
           "adopt": len(adopt), "adopt_measured": len(adopt_measured),
           "adopt_inferred": len(adopt) - len(adopt_measured),
           "adopt_share_of_decisions": round(len(adopt) / len(rows), 4),
           "adopt_share_of_still_skipped": round(len(adopt) / max(1, len(rows) - n_served), 4),
           "adopt_games": adopt_games, "causes": dict(causes), "pairs_with_adopt": pairs,
           "adopt_by_class": dict(adopt_classes), "stream_diff_by_class": dict(stream_classes),
           "errors": dict(adopt_classes)}
    print(f"SUMMARY: {len(rows)} decisions over {games} games; served {out['served']}, adopt {len(adopt)} "
          f"({len(adopt_measured)} measured + {out['adopt_inferred']} inferred, "
          f"{out['adopt_share_of_decisions']:.3f}) in {adopt_games} games", flush=True)
    for k, v in causes.most_common():
        print(f"  cause {k:70s} {v}", flush=True)
    print(f"  adopt share of still-skipped: {out['adopt_share_of_still_skipped']:.3f}", flush=True)
    for k, v in adopt_classes.most_common():
        print(f"  adopt {k:70s} {v}", flush=True)
    for k, v in stream_classes.most_common():
        print(f"  stream {k:70s} {v}", flush=True)
    if pairs:
        print("  adopt by deck pair:", flush=True)
        for k, v in pairs.items():
            print(f"    {k:42s} {v['adopt']:4d}/{v['decisions']:5d}  {v['adopt_share']:.3f}  "
                  f"games {v['affected_games']}/{v['n_games']}  {v['errors']}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"-> {a.out}", flush=True)
    return 0


def main() -> int:
    a = parse_args()
    return mode_replay(a) if a.mode == "replay" else mode_summary(a)


if __name__ == "__main__":
    sys.exit(main())
