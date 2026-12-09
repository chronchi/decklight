#!/usr/bin/env python3
"""Paired evaluation of two checkpoints from recorded held-out start positions (gate G1, prereg 2026-11-23).

    uv run python -u scripts/eval/eval_starts.py \
        --starts runs/<run>/starts/s2.eval.jsonl \
        --a cand=runs/<a>/rl/iter-0040.pt --b base=runs/<b>/rl/iter-0040.pt \
        --pilot base=runs/<b>/rl/iter-0040.pt \
        --seeds 4 --out runs/<name>/g1/s2.jsonl

For every start (one line from the starts builder) and every seed k the game is played twice: the learner
seat (`rl.dags.start_team`: the human's seat) piloted by A and the other seat by the pilot, then exactly the same
start and seed with B. Both sides are greedy (argmax with the gauntlet's loop guard) through
`eval.bc_policy.BCPolicy` — the loader `train_rl`'s eval uses, with the architecture in the `metrics.jsonl` next to
the checkpoint.

The game is built exactly as `VecEnv.set_starts` builds it (`try_dags` in `cpp/ygoenv/vecenv.cpp`): a `CppEnv` on
the start's `DuelConfig` (mains already in their final order, `shuffle=False`, the line's hand/draw/lp/setup), then
the recorded option prefix replayed. Each game runs on its own env (over `--threads` workers) instead of a shared
VecEnv, so every (start, seed) pair is played exactly once per arm and the pairing is explicit rather than a random
DAGS draw; the env+prefix path is the same one training replays (`tests/unit/test_eval_starts.py` pins it against
VecEnv).

Seeds: k = 0 is the start's own duel seed (the recorded position). k > 0 is a re-seeded reroll
(`splitmix64(seed + 2^64/phi * k)`), which leaves the deal untouched (the mains are never shuffled; the opening hands
and the prefix come from the line) and re-rolls only the core's RNG state, so the arms meet the same position with
different subsequent draws. A recorded turn-1 line that consumed RNG (a random discard, an excavate) can move under a
reseed: its prefix no longer replays or the cut board changes. Such a reseed is *dropped with an ALERT line* and
counted in the summary (`drops`), never silently mixed in — it is a property of the recorded line, identical for both
arms, so the pairs that remain stay paired. Every start is always played at k = 0.

Invariants (fail loud, per AGENTS.md): exit 2 if A and B hold identical weights; exit 3 if a start does not reproduce
at its own seed (its prefix breaks, the duel ends inside it, or — for S2, whose cut is the learner's own first turn-2
decision — the learner is not to act; an S1 start is the deal, and a start-of-duel trigger may be either seat's); exit
3 if 0 games finish; exit 3 if the first post-start draw of A's and B's games with the same (start, seed) differs on
any of the first 20 pairs.

Output: one JSON line per game (`--out`) plus `<out>.summary.json` with, per kind and overall, each arm's win rate,
the paired difference over (start, seed) pairs with its SE/z and the start-clustered SE/z, and the learner's
turn-2 win/loss rates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from decklight.engine import constants as C
from decklight.engine.cpp_env import CppEnv, cpp_engine
from decklight.engine.duel import DuelConfig, Engine
from decklight.eval.bc_policy import BCPolicy
from decklight.eval.loopguard import LoopGuard
from decklight.model.ckpt import load_state
from decklight.mycard.start_board import board_fingerprint, board_snapshot, cut_details
from decklight.rl.dags import start_kind, start_team

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EMB = ROOT / "data/cards/emb/qwen3-0.6b-d512.npz"
M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


# ---------------------------------------------------------------- starts -> game config


class StartFailure(RuntimeError):
    """A start did not reproduce (an illegal prefix / the duel ended inside it / the learner not to act)."""


def splitmix64(x: int) -> int:
    """One splitmix64 step (the stream `cpp/ygoenv/vecenv.cpp` and `DuelConfig.shuffle_main` use)."""
    z = (int(x) + GOLDEN) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return (z ^ (z >> 31)) & M64


def seed_for(line: dict, k: int) -> int:
    """Seed of pair k of a start: k = 0 keeps the recorded duel seed, k > 0 re-rolls the core's RNG only."""
    s = int(line["seed"])
    return s if k == 0 else splitmix64((s + GOLDEN * k) & M64)


def start_config(line: dict, seed: int) -> DuelConfig:
    """`DuelConfig` of a starts line at `seed` (mains already in final order: no shuffle), as `try_dags` builds it."""
    return DuelConfig(
        SimpleNamespace(main=list(line["main0"]), extra=list(line["extra0"])),
        SimpleNamespace(main=list(line["main1"]), extra=list(line["extra1"])),
        seed=int(seed), hand=int(line.get("hand", 5)), draw=int(line.get("draw", 1)),
        lp=int(line.get("lp", 8000)), setup=tuple(tuple(int(x) for x in p) for p in line.get("setup", [])),
        shuffle=False,
    )


def replay_start(engine, line: dict, seed: int, learner_team: int,
                 require_actor: bool = True) -> tuple[CppEnv, dict]:  # fmt: skip
    """The env at a start's cut (after the prefix). Raises `StartFailure`.

    `require_actor`: the learner must be to act at the cut (S2, where the cut is defined as the learner's first
    turn-2 decision). An S1 start is the deal, not a turn: the first decision of turn 1 may be either seat's (a
    start-of-duel trigger), and `build_starts.py` validates S1 with the same rule."""
    env = CppEnv(engine, start_config(line, seed))
    obs = env.reset()
    if obs is None:
        raise StartFailure("the duel ended at the start")
    for i, a in enumerate(line.get("prefix") or []):
        a = int(a)
        mask = obs["action_mask"]
        if a < 0 or a >= len(mask) or not bool(mask[a]):
            raise StartFailure(f"prefix choice {i}={a} is not legal ({int(mask.sum())} options)")
        obs = env.step(a)
        if obs is None:
            raise StartFailure(f"the duel ended inside the prefix (choice {i})")
    if require_actor and int(env.player) != int(learner_team):
        raise StartFailure(f"the learner (team {learner_team}) is not to act at the cut "
                           f"(player {int(env.player)} is)")
    if "board_fp" in line and seed == int(line["seed"]):
        if int(env.turn) != 2 or board_fingerprint(board_snapshot(env), cut_details(env)) != line["board_fp"]:
            raise StartFailure("the turn-two board differs from its verified build")
    return env, obs


def board_signature(env: CppEnv) -> tuple:
    """The cut board: every non-deck card (location, sequence, code, position) and the deck as a code multiset.

    A reseed may change the hidden deck order (the point of the seeds) but never the visible position: this is
    what the k > 0 check compares against k = 0."""
    c = env.cards()
    out = []
    for p in (0, 1):
        rows, deck = [], []
        sel = c["player"] == p
        for loc, seq, code, pos in zip(c["location"][sel], c["sequence"][sel], c["code"][sel],
                                      c["position"][sel]):  # fmt: skip
            if int(loc) == C.LOCATION_DECK:
                deck.append(int(code))
            else:
                rows.append((int(loc), int(seq), int(code), int(pos)))
        out.append((tuple(sorted(rows)), tuple(sorted(deck))))
    return tuple(out)


def signature_digest(sig: tuple) -> str:
    return hashlib.sha1(repr(sig).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- one game


def _state(env: CppEnv, obs: dict) -> dict:
    """Hands/decks by card id, each deck's card order + whose turn it is, for the first-draw check."""
    c = env.cards()
    actor = int(env.player)
    hands: list[set] = [set(), set()]
    decks: list[set] = [set(), set()]
    order: list[list] = [[], []]
    codes: dict[int, int] = {}
    for p, loc, seq, cid, code in zip(c["player"], c["location"], c["sequence"], c["cardid"], c["code"]):
        p, loc, cid = int(p), int(loc), int(cid)
        codes[cid] = int(code)
        if loc == C.LOCATION_HAND:
            hands[p].add(cid)
        elif loc == C.LOCATION_DECK:
            decks[p].add(cid)
            order[p].append((int(seq), cid))
    turn_player = actor if int(obs["global"][5]) else 1 - actor
    return {"hands": hands, "decks": decks, "order": [tuple(x[1] for x in sorted(o)) for o in order],
            "codes": codes, "turn": int(obs["global"][2]), "turn_player": turn_player}  # fmt: skip


def first_draw(prev: dict, cur: dict) -> dict | None:
    """The draw of a new turn: a single new hand card that was in that player's deck."""
    if cur["turn"] <= prev["turn"]:
        return None
    p = cur["turn_player"]
    new = cur["hands"][p] - prev["hands"][p]
    if len(new) != 1:
        return None
    cid = next(iter(new))
    if cid not in prev["decks"][p]:
        return None
    return {"player": int(p), "code": cur["codes"].get(cid), "turn": int(cur["turn"])}


def play_game(engine, index: int, line: dict, seed: int, learner_team: int, learner, pilot,
              slot: int, max_decisions: int) -> tuple[dict, tuple]:  # fmt: skip
    """One game of a start: learner seat <-> `learner`, the other seat <-> `pilot` (both greedy)."""
    env, obs = replay_start(engine, line, seed, learner_team, require_actor=start_kind(line) == "s2")
    sig = board_signature(env)
    prev = _state(env, obs)
    draw, decisions, cut = None, 0, False
    touched = [False, False]  # did a player's deck change before that player's first post-start draw?
    while True:
        actor = int(env.player)
        pol = learner if actor == learner_team else pilot
        buf = {k: v[None] for k, v in obs.items() if isinstance(v, np.ndarray)}
        a = int(pol(buf, np.zeros(1, np.int64), np.array([slot], np.int64))[0])
        obs = env.step(a)
        decisions += 1
        if obs is None:
            break
        if draw is None:
            cur = _state(env, obs)
            found = first_draw(prev, cur)
            if found is None:  # a deck reordered/removed from before the draw explains any later difference
                touched = [touched[p] or cur["decks"][p] != prev["decks"][p] or cur["order"][p] != prev["order"][p]
                           for p in (0, 1)]  # fmt: skip
            else:
                draw = found
            prev = cur
        if max_decisions and decisions >= max_decisions:
            cut = True
            break
    winner = None if cut else env.winner
    turns = int(env.turn)
    if cut:
        reason = "cut"
    elif winner == 2:
        reason = "draw"
    elif winner == learner_team:
        reason = "learner"
    else:
        reason = "pilot"
    rec = {
        "start": int(index), "kind": start_kind(line), "seed": int(seed), "arm": None,
        "learner_team": int(learner_team), "winner": None if winner is None else int(winner),
        "turns": turns, "decisions": int(decisions), "end_reason": reason,
        "learner_win": 0.5 if winner not in (0, 1) else float(winner == learner_team),
        "won_by_t2": reason == "learner" and turns <= 2, "lost_by_t2": reason == "pilot" and turns <= 2,
        "first_draw": draw, "draw_touched": bool(draw and touched[int(draw["player"])]),
        "board": signature_digest(sig), "game": line.get("game"),
    }
    return rec, sig


# ---------------------------------------------------------------- policy loading


def policy_from_net(net, name: str = "net") -> BCPolicy:
    """`BCPolicy`'s greedy path (argmax + loop guard) on an in-memory net, for tests: one implementation."""
    p = object.__new__(BCPolicy)
    p.model = net.eval()
    p.hist, p.known = 0, False
    p.device = torch.device("cpu")
    p.temperature, p.batch, p.rng = 0.0, 64, np.random.default_rng(0)
    p.name, p.guard = name, LoopGuard()
    return p


def _cmp(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.is_floating_point() else t.to(torch.int64)


def weights_identical(a: dict, b: dict) -> bool:
    """Same architecture and the same numbers in every tensor (an A/A run measures nothing: exit 2)."""
    if a.keys() != b.keys():
        return False
    return all(bool(torch.equal(_cmp(a[k]), _cmp(b[k]))) for k in a)


def checkpoint(named: str, default_name: str) -> tuple[str, Path, dict]:
    """`NAME=PATH` -> (name, path, state); fails loud on a path that cannot be evaluated."""
    name, sep, path = named.partition("=")
    if not sep:
        name, path = default_name, named
    name, path = name.strip(), Path(path.strip())
    if not path.is_file():
        raise SystemExit(f"eval_starts: --a/--b/--pilot: no checkpoint at {path}")
    if not (path.parent / "metrics.jsonl").is_file():
        raise SystemExit(f"eval_starts: {path} has no metrics.jsonl next to it (its architecture lives there); "
                         f"point at the run's rl/ directory")
    return name, path, load_state(path)


def greedy_policy(path: Path, emb) -> BCPolicy:
    """The gauntlet's greedy wrapper (argmax + loop guard) with the architecture from the checkpoint's metrics.jsonl."""
    try:
        return BCPolicy(path, emb)
    except RuntimeError as e:  # strict load: a value/q head the gauntlet wrapper does not build
        raise SystemExit(f"eval_starts: cannot load {path} as a greedy policy: {e}") from e


# ---------------------------------------------------------------- statistics


def paired_stats(win_a: list[float], win_b: list[float], clusters: list[int]) -> dict:
    """Paired difference of two arms over (start, seed) pairs: mean, SE and z, plus the start-clustered SE.

    `win_a`/`win_b` are the learner's score per pair (1/0.5/0), `clusters` the start index of each pair. The
    cluster-robust SE is CR0: Var = S/(S-1) * sum_s (sum_{i in s} d_i - n_s * mean)^2 / N^2."""
    n = len(win_a)
    if n == 0 or n != len(win_b) or n != len(clusters):
        raise ValueError(f"paired_stats: sizes {n}/{len(win_b)}/{len(clusters)}")
    d = [a - b for a, b in zip(win_a, win_b)]
    mean = sum(d) / n
    se = None
    if n > 1:
        var = sum((x - mean) ** 2 for x in d) / (n - 1)
        se = math.sqrt(var / n)
    groups: dict[int, list[float]] = {}
    for x, c in zip(d, clusters):
        groups.setdefault(int(c), []).append(x)
    s = len(groups)
    se_c = None
    if s > 1:
        ss = sum((sum(g) - len(g) * mean) ** 2 for g in groups.values())
        se_c = math.sqrt((s / (s - 1)) * ss / (n * n))
    return {
        "n_pairs": n, "n_starts": s,
        "wr_a": sum(win_a) / n, "wr_b": sum(win_b) / n,
        "diff": mean, "se": se,
        "z": None if se in (None, 0.0) else mean / se,
        "se_cluster": se_c, "z_cluster": None if not se_c else mean / se_c,
    }


def _rates(games: list[dict]) -> dict:
    n = len(games)
    if n == 0:
        return {"n": 0}
    return {"n": n, "won_by_t2": sum(g["won_by_t2"] for g in games) / n,
            "lost_by_t2": sum(g["lost_by_t2"] for g in games) / n,
            "cuts": sum(g["end_reason"] == "cut" for g in games) / n}  # fmt: skip


def summarize(records: list[dict], starts: list[dict]) -> dict:
    """Per kind and overall: arm win rates, the paired (start, seed) difference and the turn-2 rates."""
    by_pair: dict[tuple[int, int], dict[str, dict]] = {}
    for r in records:
        by_pair.setdefault((r["start"], r["k"]), {})[r["arm"]] = r
    kinds = sorted({start_kind(line) for line in starts})
    out: dict = {"games": len(records), "pairs": len(by_pair), "kinds": {}}
    for kind in kinds + ["all"]:
        use = [(key, arms) for key, arms in sorted(by_pair.items())
               if ("a" in arms and "b" in arms)
               and (kind == "all" or arms["a"]["kind"] == kind)]  # fmt: skip
        if not use:
            out["kinds"][kind] = {"n_pairs": 0}
            continue
        st = paired_stats([arms["a"]["learner_win"] for _, arms in use],
                          [arms["b"]["learner_win"] for _, arms in use],
                          [key[0] for key, _ in use])  # fmt: skip
        for arm in ("a", "b"):
            st.update({f"{key}_{arm}": val for key, val in _rates([arms[arm] for _, arms in use]).items()
                       if key != "n"})  # fmt: skip
        out["kinds"][kind] = st
    out["cuts"] = sum(r["end_reason"] == "cut" for r in records)
    out["draws"] = sum(r["end_reason"] == "draw" for r in records)
    return out


def _fmt(v, nd=3) -> str:
    if v is None:
        return "   -  "
    return f"{v:+.{nd}f}" if isinstance(v, float) else str(v)


def print_summary(summary: dict) -> None:
    print("\n[summary] kind   pairs  starts   wr_A    wr_B    diff (SE)        z     z_cluster  "
          "t2win A/B  t2loss A/B", flush=True)
    for kind, st in summary["kinds"].items():
        if not st.get("n_pairs"):
            print(f"[summary] {kind:<5}      0  (no pairs)", flush=True)
            continue
        se = "-" if st["se"] is None else f"{st['se']:.4f}"
        print(f"[summary] {kind:<5} {st['n_pairs']:6d} {st['n_starts']:7d}  {st['wr_a']:.3f}   {st['wr_b']:.3f}  "
              f"{_fmt(st['diff'])} ({se})  {_fmt(st['z'], 2)}  {_fmt(st['z_cluster'], 2)}     "
              f"{st['won_by_t2_a']:.3f}/{st['won_by_t2_b']:.3f}  {st['lost_by_t2_a']:.3f}/{st['lost_by_t2_b']:.3f}",
              flush=True)  # fmt: skip
    print(f"[summary] cuts {summary['cuts']}, draws {summary['draws']} of {summary['games']} games; "
          f"{summary['pairs']} of {summary.get('pairs_attempted', summary['pairs'])} pairs used, "
          f"{len(summary.get('drops', []))} reseeds dropped", flush=True)


# ---------------------------------------------------------------- main


def merge_shards(files: list[Path], lines: list[dict], out_path: Path, args) -> int:
    """--merge: the shards' game records (global start indices) -> one summary, as an unsharded run writes it."""
    records = [json.loads(s) for f in files for s in f.read_text().splitlines() if s.strip()]
    if not records:
        print(f"eval_starts: ALERT --merge: 0 records in {len(files)} files", flush=True)
        return 3
    keys = [(r["start"], r["k"], r["arm"]) for r in records]
    if len(set(keys)) != len(keys):
        print("eval_starts: ALERT --merge: a (start, seed, arm) appears twice: overlapping shards", flush=True)
        return 3
    if max(r["start"] for r in records) >= len(lines):
        print("eval_starts: ALERT --merge: a start index beyond --starts: wrong starts file", flush=True)
        return 3
    summary = summarize(records, lines)
    summary["starts_file"] = str(args.starts)
    summary["shards"] = [str(f) for f in files]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sp = out_path.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    print(f"eval_starts: merged {len(records)} games from {len(files)} shards -> {sp}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--starts", type=Path, required=True, help="starts file (build_starts.py output)")
    ap.add_argument("--a", metavar="NAME=CKPT", help="arm A (learner seat)")
    ap.add_argument("--b", metavar="NAME=CKPT", help="arm B (learner seat)")
    ap.add_argument("--pilot", metavar="NAME=CKPT", help="the other seat, for both arms")
    ap.add_argument("--shard", default="0/1", metavar="I/K",
                    help="play only starts i with i %% K == I (start indices stay global; one process per shard "
                         "instead of many threads in one: 32 threads in one process ran ~5 games/min)")
    ap.add_argument("--merge", nargs="+", type=Path, metavar="JSONL",
                    help="no games: summarize the --shard outputs of one --starts file into --out's summary")
    ap.add_argument("--seeds", type=int, default=1, help="seeds per start (k = 0 keeps the recorded seed)")
    ap.add_argument("--out", type=Path, required=True, help="one JSON line per game")
    ap.add_argument("--threads", type=int, default=4, help="worker threads (one game each)")
    ap.add_argument("--envs", type=int, default=0, help="games kept in flight (default 2 x --threads)")
    ap.add_argument("--max-starts", type=int, default=0, help="use only the first M starts")
    ap.add_argument("--max-decisions", type=int, default=1500, help="cut a game after N decisions (0 = never)")
    ap.add_argument("--emb", type=Path, default=DEFAULT_EMB, help="card embeddings the policy loads")
    args = ap.parse_args(argv)

    if args.seeds < 1:
        raise SystemExit("eval_starts: --seeds must be >= 1")
    if args.threads < 1:
        raise SystemExit("eval_starts: --threads must be >= 1")
    envs = args.envs if args.envs > 0 else 2 * args.threads

    lines = [json.loads(s) for s in Path(args.starts).read_text().splitlines() if s.strip()]
    if args.max_starts:
        lines = lines[: args.max_starts]
    if not lines:
        raise SystemExit(f"eval_starts: no starts in {args.starts}")
    if args.merge:
        return merge_shards(args.merge, lines, Path(args.out), args)
    if not (args.a and args.b and args.pilot):
        raise SystemExit("eval_starts: --a, --b and --pilot are required (unless --merge)")
    shard_i, shard_k = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_i < shard_k:
        raise SystemExit(f"eval_starts: --shard {args.shard}: want I/K with 0 <= I < K")
    mine = [i for i in range(len(lines)) if i % shard_k == shard_i]

    name_a, path_a, state_a = checkpoint(args.a, "a")
    name_b, path_b, state_b = checkpoint(args.b, "b")
    name_p, path_p, _ = checkpoint(args.pilot, "pilot")
    if weights_identical(state_a, state_b):
        print(f"eval_starts: ALERT arms A ({name_a}) and B ({name_b}) hold identical weights: the difference "
              f"would be exactly 0 by construction", flush=True)
        return 2
    if not Path(args.emb).is_file():
        raise SystemExit(f"eval_starts: no card embeddings at {args.emb} (check --emb)")
    emb = dict(np.load(args.emb))  # loaded once: the three policies share the arrays
    pol_a = greedy_policy(path_a, emb)
    pol_b = greedy_policy(path_b, emb)
    pol_p = greedy_policy(path_p, emb)

    engine = Engine()
    cpp_engine(engine)  # build the shared C++ engine once, before the workers
    torch.set_num_threads(1)

    # Pre-flight: every start must reproduce at its own seed (fail fast, before any game is played).
    refs: dict[int, dict] = {}
    for i in mine:
        line = lines[i]
        team = start_team(line)
        try:
            env, _ = replay_start(engine, line, seed_for(line, 0), team,
                                  require_actor=start_kind(line) == "s2")  # fmt: skip
        except StartFailure as e:
            print(f"eval_starts: ALERT start {i} ({start_kind(line)}, {line.get('game')}) does not reproduce "
                  f"at its own seed: {e}", flush=True)
            return 3
        sig = board_signature(env)
        refs[i] = {"team": team, "kind": start_kind(line), "sig": sig,
                   "board": signature_digest(sig)}  # fmt: skip
    print(f"eval_starts: {len(mine)} of {len(lines)} starts (shard {args.shard}), {args.seeds} seeds, arms A={name_a} B={name_b} pilot={name_p}, "
          f"{envs} envs over {args.threads} threads", flush=True)

    pairs = [(i, k) for i in mine for k in range(args.seeds)]
    tasks = [(i, k, arm) for i, k in pairs for arm in ("a", "b")]
    total = len(tasks)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stops = threading.Event()
    slots = iter(range(1 << 30))
    slot_lock = threading.Lock()

    def run_task(task):
        i, k, arm = task
        if stops.is_set():
            return None
        line = lines[i]
        seed = seed_for(line, k)
        learner, pilot = (pol_a, pol_p) if arm == "a" else (pol_b, pol_p)
        with slot_lock:
            slot = next(slots)
        try:
            rec, sig = play_game(engine, i, line, seed, refs[i]["team"], learner, pilot, slot,
                                 args.max_decisions)  # fmt: skip
        except StartFailure as e:
            if k == 0:  # every start reproduces at its own seed (checked above): this is a real bug
                raise
            return {"start": i, "k": k, "arm": arm, "dropped": f"reseed: {e}"}
        rec["arm"] = arm
        rec["k"] = k
        if sig != refs[i]["sig"]:
            rec["dropped"] = "board_changed"
        return rec

    records: list[dict] = []
    dropped: list[list] = []
    done = 0
    with out_path.open("w") as f, ThreadPoolExecutor(max_workers=args.threads) as ex:
        pending: deque = deque()
        ti = iter(tasks)
        while True:
            while len(pending) < envs and not stops.is_set():
                try:
                    task = next(ti)
                except StopIteration:
                    break
                pending.append((task, ex.submit(run_task, task)))
            if not pending:
                break
            task, fut = pending.popleft()
            try:
                rec = fut.result()
            except StartFailure as e:
                stops.set()
                print(f"eval_starts: ALERT start {task[0]} seed {task[1]} ({task[2]}) does not reproduce: {e}",
                      flush=True)
                return 3
            if rec is None:
                continue
            done += 1
            if rec.get("dropped"):
                if (task[0], task[1]) not in {(d[0], d[1]) for d in dropped}:
                    dropped.append([task[0], task[1], rec["dropped"]])
                print(f"eval_starts: ALERT start {task[0]} seed {task[1]} ({task[2]}): {rec['dropped']} "
                      f"(pair dropped, both arms)", flush=True)
            else:
                records.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{done}/{total}] start {task[0]} k {task[1]} arm {task[2]}: "
                      f"{rec['end_reason']} turn {rec['turns']} ({rec['decisions']} decisions)", flush=True)

    if not records:
        print("eval_starts: ALERT 0 games finished (every pair was dropped or failed)", flush=True)
        return 3

    # The pairing is real only if both arms faced the same draws: check the first 20 pairs. Skipped (reported,
    # never silently): a game that ended before any post-start draw, and a deck one arm's play reordered or dug
    # into before the draw (both are legitimate differences, not evidence about the pairing).
    by_pair: dict[tuple[int, int], dict[str, dict]] = {}
    for r in records:
        by_pair.setdefault((r["start"], r["k"]), {})[r["arm"]] = r
    checked, skipped, draw_ok = 0, 0, True
    for i, k in pairs:
        arms = by_pair.get((i, k))
        if not arms or "a" not in arms or "b" not in arms:
            continue
        ra, rb = arms["a"], arms["b"]
        if ra["first_draw"] is None or rb["first_draw"] is None:
            skipped += 1
            if ra["first_draw"] != rb["first_draw"]:
                print(f"eval_starts: pair start {i} seed {k}: one game ended before its first post-start draw "
                      f"(A {ra['first_draw']}, B {rb['first_draw']}): not a pairing check", flush=True)
            continue
        if ra["first_draw"] != rb["first_draw"]:
            if ra["draw_touched"] or rb["draw_touched"]:
                skipped += 1
                print(f"eval_starts: pair start {i} seed {k}: first post-start draw differs (A {ra['first_draw']}, "
                      f"B {rb['first_draw']}) after one arm touched that deck: not a pairing check", flush=True)
                continue
            draw_ok = False
            print(f"eval_starts: ALERT start {i} seed {k}: A's and B's first post-start draw differ "
                  f"(A {ra['first_draw']}, B {rb['first_draw']}) with neither deck touched: the two arms did not "
                  f"face the same draws", flush=True)
            break
        checked += 1
        if checked >= 20:
            break
    if draw_ok:
        if checked:
            print(f"eval_starts: first post-start draw identical on {checked} pairs ({skipped} skipped: no draw yet "
                  f"or deck touched)", flush=True)
        else:
            print(f"eval_starts: ALERT the pairing could not be verified on any pair ({skipped} skipped: a game "
                  f"ended before the draw, or one arm touched the drawing deck); check the games' draws", flush=True)

    summary = summarize(records, lines)
    summary["pairs_attempted"] = len(pairs)
    summary["arms"] = {"a": name_a, "b": name_b, "pilot": name_p}
    summary["drops"] = dropped
    summary["draw_checks"] = checked
    summary["draw_skipped"] = skipped
    summary["draw_ok"] = draw_ok
    summary["starts_file"] = str(args.starts)
    summary["seeds"] = args.seeds
    sp = out_path.with_suffix(".summary.json")
    sp.write_text(json.dumps(summary, indent=2) + "\n")
    print_summary(summary)
    print(f"eval_starts: wrote {out_path} and {sp}", flush=True)
    if not draw_ok:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
