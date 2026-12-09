"""Python oracle for the A3b-1 product games (the Rust bin is `product_games`).

    OMP_NUM_THREADS=1 YGO_SEARCH_CLONE=0 uv run python scripts/app/product_games_py.py \\
        --pairs blue-eyes:dark-magician branded:dinosaur --games 4 --seed 0 --choice-seed 0 \\
        --out data/cache/app/product_py.jsonl.gz [--io-hash-out data/cache/app/io_py.jsonl]

The CLI takes the product's search flags (`scripts/app/product.sh`): honest, det-tries, det-fallback, horizon, k,
samples, conf-skip, own-frac, ho, det-public, root-reshuffle, S1 table, value-observable, opp-deck-prior and the
belief world source (`--world belief-adopt --belief-stream seat --belief-timeout 2 --belief-stop-first-fail 1`).

`--world det` (default) plays Determinizer worlds. `--world belief-adopt` plays belief worlds the way
`search_match.py` does: the per-decision source is `search/belief_world.BeliefWorldSource(stream=...)` (the seat's
own stream rebuilt by `BeliefAdopt.seat_items`, the opponent list from the public opponent-deck prior, 2 s per
reconstruction, stop after a failed first try); the worlds are adopted Rust-core duels, as in the shared-engine plan.
`--reality` picks the core the *played* duel runs on: `cpp` (default, the Rust bin's statically linked env) or
`rust` (the `_ygoenv_rs` module, the Rust bin's `--reality rust`). The belief seat stream replays on the played env's core and
the requests name it (`core`), so `--world belief-adopt --reality cpp` is the product's own configuration: the real
duel on the C++ core (the EDOPro room core) and the worlds on the Rust core (`CppEnv.adopted`'s `module("rust")`).
`--det-public` / `--root-reshuffle` are Determinizer settings only: the belief path builds no
Determinizer, so they are ignored there (and said so).

Per game the world source prints its counters (`proposals`, `accepted`, `early_stops`, `skips by reason`, and the
seat stream's `seat_*` counters), checked against the GameResult's own `det_*` sums.

`--s1-table PATH` gates the searches with the served S1 lookup rule (`config/wsp/s1_lookup.json`); the dump then
carries each log entry's `s1_score_bits`/`searched` and the game's `n_s1_skipped`, so the Rust bin's output can be
compared field for field.

Plays the same games as the Rust bin with `search_game_gen` itself (never reimplements the loop): S = the product
(honest k4 s4 h1, det-tries 32, det-fallback skip, conf-skip 0.9, ho), R = a splitmix64 human fed as one-hot logits
and unguarded (`guard_mode="per_seat"`, `unguarded_seat=R`). The forward routes rollout obs and S's outer obs to the
ONNX policy (one ORT call per request) and R's outer obs to the one-hot, exactly as `ProductDriver._forward`.

Both sides must use the same onnxruntime library file (`ORT_DYLIB_PATH`) and intra_op threads 1.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import struct
import sys
import time
from pathlib import Path


# The oracle is the default C++ core with prefix replays (A3a's path), the Rust bin's statically linked env.
# `--reality rust` runs the played duel on the Rust-core extension (`_ygoenv_rs`) instead, mirroring the Rust
# bin's `--reality rust`: the belief worlds are adopted Rust-core duels either way, and the belief seat stream
# replays on the played env's core (its core messages are the format `seat_items` reads).
def _arg_from_argv(argv: list[str], name: str) -> str:
    """`--name VALUE` / `--name=VALUE` from the raw argv (the core is chosen before argparse runs)."""
    for i, x in enumerate(argv):
        if x == name:
            return argv[i + 1] if i + 1 < len(argv) else ""
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return ""


_ARGV = sys.argv[1:]
_REALITY = _arg_from_argv(_ARGV, "--reality") or "cpp"
_WORLD = _arg_from_argv(_ARGV, "--world") or "det"
if _REALITY == "rust":
    os.environ["YGO_CORE"] = "rust"
else:
    os.environ.pop("YGO_CORE", None)
# Branch setup: the belief path branches by cloning each world's root env (as the Rust bin does), which needs
# the Rust core's clone; every other path keeps the prefix replays (`YGO_SEARCH_CLONE=0`, the A/A oracle). An
# adopted world's env is always on the Rust core, so a C++ reality clones too (`search_clone(env.core)`).
os.environ["YGO_SEARCH_CLONE"] = "1" if _WORLD == "belief-adopt" else "0"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from decklight.engine.duel import DuelConfig, Engine
from decklight.model.onnx_export import (
    codes_to_rows,
    with_history_source,
    pad_logits,
    raw_table,
    sorted_codes,
    trim_obs_np,
)
from decklight.search.honest import HonestRule
from decklight.search.play import argmax_select, search_game_gen
from decklight.search.product import build_search, product_search_kwargs, seat_of, tag_game
from decklight.search.turn1 import _batch

M64 = (1 << 64) - 1
DTYPE_TAG = {np.dtype(np.int32): 1, np.dtype(np.bool_): 2, np.dtype(np.float32): 3}


class SplitMix:
    def __init__(self, s: int) -> None:
        self.s = s & M64

    def next(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)


def bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def resolve_deck(s: str) -> Path:
    p = Path(s)
    if p.exists():
        return p
    pool = ROOT / "decks" / "pool" / f"{s}.ydk"
    if pool.exists():
        return pool
    pool2 = ROOT / "decks" / "pool" / s
    if pool2.exists():
        return pool2
    raise SystemExit(f"deck not found: {s}")


def parse_pairs(items: list[str]) -> list[tuple[str, Path, Path]]:
    out = []
    for it in items:
        x, sep, y = it.partition(":")
        if not sep:
            raise SystemExit(f"--pairs entry {it!r} needs deck0:deck1")
        out.append((it, resolve_deck(x), resolve_deck(y)))
    return out


def _hash_inputs(inputs: list[str], feed: dict[str, np.ndarray], text_sha: bytes) -> str:
    h = hashlib.sha256()
    for name in inputs:
        a = np.ascontiguousarray(feed[name])
        tag = DTYPE_TAG[a.dtype]
        h.update(name.encode())
        h.update(b"\x00")
        h.update(bytes([tag]))
        h.update(struct.pack("<Q", a.ndim))
        for d in a.shape:
            h.update(struct.pack("<Q", int(d)))
        # The text table is large and constant; bind its shape and precomputed digest (as the Rust side).
        h.update(text_sha if name == "text" else a.tobytes())
    return h.hexdigest()


class OrtNets:
    """The product nets through onnxruntime with run_ort_full's feeding code (imported, not copied)."""

    def __init__(self, onnx_dir: Path, emb_path: Path, io_path: Path | None) -> None:
        import onnxruntime as ort

        self.ort = ort
        self.dir = onnx_dir
        man = json.loads((onnx_dir / "manifest.json").read_text())
        self.io_maps = man["graphs"]
        # Which obs key feeds each graph's history inputs (Y: the policy reads obs_history; absent = history).
        self.hist_src = {"policy": man.get("history_source", "history"), "value": man.get("value_history_source", "history")}
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = {
            k: ort.InferenceSession(
                str(onnx_dir / f"{k}.onnx"), sess_options=so, providers=["CPUExecutionProvider"]
            )
            for k in ("card_proj", "card_proj_value", "policy", "value")
        }
        emb = dict(np.load(emb_path))
        self.codes = sorted_codes(emb)
        raw = raw_table(emb).astype(np.float32)
        unknown = np.load(onnx_dir / "unknown.npy").reshape(1, -1).astype(np.float32)
        unknown_v = np.load(onnx_dir / "unknown_value.npy").reshape(1, -1).astype(np.float32)
        self.text = self.sess["card_proj"].run(["text"], {"raw": np.concatenate([unknown, raw])})[0]
        self.text_v = self.sess["card_proj_value"].run(["text"], {"raw": np.concatenate([unknown_v, raw])})[0]
        self.text_sha = hashlib.sha256(np.ascontiguousarray(self.text).tobytes()).digest()
        self.text_v_sha = hashlib.sha256(np.ascontiguousarray(self.text_v).tobytes()).digest()
        self.io_path = io_path
        self.io_idx = 0
        self.game = 0
        self.io_f = None
        if io_path is not None:
            io_path.parent.mkdir(parents=True, exist_ok=True)
            self.io_f = open(io_path, "w")  # noqa: SIM115 (streamed per call)

    def _trim(self, batch: dict[str, np.ndarray], graph: str):
        b = with_history_source(codes_to_rows(batch, self.codes), self.hist_src[graph])
        b, n_opt = trim_obs_np(b)
        return b, n_opt

    def _run(self, graph: str, obs_list: list[dict], is_policy: bool) -> np.ndarray:
        batch = _batch(obs_list)
        sl, n_opt = self._trim(batch, graph)
        inputs = self.io_maps[graph]["inputs"]
        text = self.text if is_policy else self.text_v
        feed = {name: np.ascontiguousarray(sl[name]) for name in inputs if name != "text"}
        feed["text"] = text
        out = self.sess[graph].run([self.io_maps[graph]["outputs"][0]], feed)[0]
        if self.io_f is not None:
            out32 = np.asarray(out, dtype=np.float32)
            rec = {
                "kind": "io",
                "g": self.game,
                "idx": self.io_idx,
                "call": graph,
                "batch": len(obs_list),
                "input": _hash_inputs(inputs, feed, self.text_sha if is_policy else self.text_v_sha),
                "output": hashlib.sha256(out32.tobytes()).hexdigest(),
                "shape": list(out32.shape),
            }
            self.io_idx += 1
            self.io_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self.io_f.flush()
        if is_policy:
            return pad_logits(out, n_opt)
        return out

    def policy_logits(self, obs_list: list[dict]) -> np.ndarray:
        return self._run("policy", obs_list, True)

    def values_batch(self, batch: dict[str, np.ndarray]) -> np.ndarray:
        n = next(iter(batch.values())).shape[0]
        out = np.zeros(n, np.float32)
        for i in range(0, n, 512):
            sl = {k: np.asarray(v[i : i + 512]) for k, v in batch.items()}
            out[i : i + 512] = np.clip(np.asarray(self._run("value", _unbatch(sl), False)).reshape(-1), -1, 1)
        return out


def _unbatch(batch: dict[str, np.ndarray]) -> list[dict]:
    n = next(iter(batch.values())).shape[0]
    return [{k: v[i] for k, v in batch.items()} for i in range(n)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="*", required=True)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--choice-seed", type=int, default=0)
    ap.add_argument("--game-offset", type=int, default=0)
    ap.add_argument("--onnx", type=Path, default=ROOT / "data/cache/onnx/r1")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "data/cache/app/product_py.jsonl.gz")
    ap.add_argument("--io-hash-out", type=Path, default=None)
    ap.add_argument("--s1-table", type=Path, default=None,
                    help="S1 lookup trigger (search/s1.py): decisions below its threshold play the policy's move")
    # The product's search flags (scripts/app/product.sh); the defaults are the product's.
    ap.add_argument("--honest", type=int, choices=(0, 1), default=1, help="determinized worlds (product: 1)")
    ap.add_argument("--det-tries", type=int, default=32, help="rejection-sampling proposals per world (product: 32)")
    ap.add_argument("--det-fallback", default="skip", choices=("true", "skip"),
                    help="failed world: play the true config, or skip the decision (product: skip)")
    ap.add_argument("--horizon", type=int, default=1, help="turns played out (product: 1)")
    ap.add_argument("--k", type=int, default=4, help="policy candidates per searched decision (product: 4)")
    ap.add_argument("--samples", type=int, default=4, help="rollouts per candidate (product: 4)")
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--conf-skip", type=float, default=0.9, help="skip search when softmax(z).max() >= this")
    ap.add_argument("--own-frac", type=float, default=1.0)
    ap.add_argument("--own-turn1", type=int, choices=(0, 1), default=0)
    ap.add_argument("--ho", type=int, choices=(0, 1), default=1, help="honest override (product: 1)")
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--max-search-turn", type=int, default=0)
    ap.add_argument("--max-searches", type=int, default=0)
    ap.add_argument("--det-public", type=int, choices=(0, 1), default=0,
                    help="honest worlds align with the true game only on what S observed (determinize.py "
                         "public_replay). The Rust bin refuses 1 until it ports it")
    ap.add_argument("--root-reshuffle", type=int, choices=(0, 1), default=0,
                    help="honest worlds get their own deck order and RNG (determinize.py root_reshuffle). The Rust "
                         "bin refuses 1 until it ports it")
    ap.add_argument("--value-observable", type=int, choices=(0, 1), default=None,
                    help="1: the value graph must read obs_history (the product's --value-observable 1); 0: "
                         "history. Default: accept the export's manifest, and say which one was used")
    ap.add_argument("--world", default="det",
                    help="world source: 'det' = the Determinizer (default), 'belief-adopt' = the belief replay's own "
                         "adopted duel (search/belief_world.BeliefWorldSource, as search_match.py's belief_source)")
    ap.add_argument("--reality", choices=("cpp", "rust"), default=_REALITY,
                    help="core the played duel runs on: 'cpp' (default, the Rust bin's static env) or 'rust' "
                         "(the _ygoenv_rs module, the Rust bin's --reality rust; the belief seat stream then "
                         "replays on the Rust core too)")
    ap.add_argument("--belief-stream", default="seat", choices=("record", "seat"),
                    help="--world belief-adopt: where the searcher's stream comes from (product: seat)")
    ap.add_argument("--belief-timeout", type=float, default=120.0,
                    help="--world belief-adopt: seconds per reconstruction (product: 2)")
    ap.add_argument("--belief-stop-first-fail", type=int, choices=(0, 1), default=0,
                    help="--world belief-adopt: 1 = a failed first try skips the decision's other tries (product: 1)")
    ap.add_argument("--opp-deck-prior", default="",
                    help="comma-separated .ydk dirs: honest worlds draw the opponent's list from this prior "
                         "instead of its true list (search/deck_prior.py, the product's public opponent-deck prior)")
    ap.add_argument("--prior-cond", type=int, choices=(0, 1), default=1)
    ap.add_argument("--prior-eps", type=float, default=0.02)
    a = ap.parse_args(argv)
    if a.world not in ("det", "belief-adopt"):
        print(f"ALERT product_games_py: --world {a.world} is not in this loop: use 'det' or 'belief-adopt' "
              f"(search_match.py's bridge mode needs --belief-bridge, which this harness has no flag for).",
              flush=True)
        raise SystemExit(3)
    if a.world == "belief-adopt" and not a.honest:
        print("ALERT product_games_py: --world belief-adopt needs --honest 1 (the belief world is a world source "
              "for honest search)", flush=True)
        raise SystemExit(3)

    from decklight.decks import load_ydk

    s1_rule = None
    if a.s1_table is not None:
        from decklight.search.s1 import S1Error, S1Rule

        try:
            s1_rule = S1Rule.load(a.s1_table)
        except S1Error as e:
            print(f"ALERT product_games_py: {e}", flush=True)
            raise SystemExit(3) from None
        print(f"product_games_py: S1 trigger: {a.s1_table} rule {s1_rule.rule!r}, base {s1_rule.base}, "
              f"theta {s1_rule.theta} (share {s1_rule.share}, realised {s1_rule.realised_share}, "
              f"population {s1_rule.population}, git {s1_rule.git_sha})", flush=True)

    pairs = parse_pairs(a.pairs)
    decks = [(load_ydk(x), load_ydk(y)) for _, x, y in pairs]
    engine = Engine()
    nets = OrtNets(a.onnx, a.emb, a.io_hash_out)
    if a.value_observable is not None:
        want = "obs_history" if a.value_observable else "history"
        got = nets.hist_src["value"]
        if got != want:
            print(f"ALERT product_games_py: --value-observable {a.value_observable} needs a value net exported with "
                  f"history_source={want}, but {a.onnx} reads {got}. Re-export it (scripts/release/export_onnx.py "
                  f"--value-observable {a.value_observable}) or pass the flag that matches the export.", flush=True)
            raise SystemExit(3)
    if a.opp_deck_prior and not a.honest:
        print("ALERT product_games_py: --opp-deck-prior needs --honest 1 (it samples the hidden opponent list)",
              flush=True)
        raise SystemExit(3)
    prior = None
    if a.opp_deck_prior:
        from decklight.search.deck_prior import DeckPrior

        prior = DeckPrior.from_dirs([Path(x) for x in a.opp_deck_prior.split(",")], known=engine.cards,
                                    cond=bool(a.prior_cond), eps=a.prior_eps)
        print(f"product_games_py: opp deck prior: {len(prior.decks)} lists ({len(prior.dropped)} dropped: unknown "
              f"cards), cond {a.prior_cond}", flush=True)
    print(f"product_games_py: world = {a.world}, reality = {a.reality} (value history source "
          f"{nets.hist_src['value']}); honest {a.honest}, det-tries {a.det_tries}, det-fallback {a.det_fallback}, "
          f"ho {a.ho}, det-public {a.det_public}, root-reshuffle {a.root_reshuffle}", flush=True)
    if a.world == "belief-adopt":
        print(f"product_games_py: belief worlds: stream {a.belief_stream}, timeout {a.belief_timeout}s, "
              f"stop-first-fail {a.belief_stop_first_fail} (det-public/root-reshuffle are Determinizer settings: "
              f"the belief path builds no Determinizer and ignores them)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    belief_adopt = None
    if a.world == "belief-adopt":
        from decklight.search.belief_world import BeliefAdopt

        # The reconstruction in-process (`OCG_ExtBeliefAdopt` on the Rust module); it also sets YGO_ROOT once.
        belief_adopt = BeliefAdopt()

    def belief_source(cfg, opp_name: str, true_opp: tuple[list[int], list[int]], stats: dict, seed: int):
        """`search_match.py`'s `belief_source` for one game (also `streams`/`seat_stats`: the seat stream is per game)."""
        from decklight.search.belief_world import BeliefWorldSource

        ki = {"opp_name": opp_name, "prior_exclude": (opp_name,)}
        if prior is None:
            ki["completion"] = "true"
            ki["opp_true"] = true_opp
        else:
            ki["completion"] = "prior"
            ki["sampler"] = prior
        streams: dict = {}
        sources: list = []

        def make(**kw):
            # play.py passes me/env/prefix/seen/root_obs/prefix_keys plus game_seed/k: the same knobs
            # search_match.py maps, and game_seed/k seed the list sampler per decision.
            gs, k = kw.pop("game_seed", 0), kw.pop("k", 0)
            src = BeliefWorldSource(
                engine, cfg, kw.pop("me"), rng=random.Random(f"{seed}:{gs}:{k}:belief"),
                timeout=a.belief_timeout, adopt=belief_adopt, stop_first_fail=bool(a.belief_stop_first_fail),
                stream=a.belief_stream, streams=streams, seat_stats=stats, **ki, **kw,
            )
            sources.append(src)
            return src

        make.streams = streams
        make.sources = sources
        return make

    wall_search: list[float] = []
    n_searched = n_over = n_branches = n_capped = n_skip = n_s1_skipped = 0

    with gzip.open(a.out, "wt") as w:
        for gi in range(a.games):
            g = a.game_offset + gi
            name, deck_a, deck_b = pairs[g % len(pairs)]
            deck0, deck1 = decks[g % len(decks)]
            s = a.seed + g
            cfg = DuelConfig(deck0, deck1, seed=s)
            s_seat = int(g % 2)
            route: dict[int, tuple[int, int] | None] = {}
            kw = dict(product_search_kwargs(fast=False))
            kw.update({
                "k": a.k, "horizon": a.horizon, "samples": a.samples, "rollout_temp": a.rollout_temp,
                "conf_skip": a.conf_skip, "own_frac": a.own_frac, "own_turn1": bool(a.own_turn1),
                "honest": bool(a.honest), "det_tries": a.det_tries, "det_fallback": a.det_fallback,
                "margin": a.margin, "max_search_turn": a.max_search_turn, "max_searches": a.max_searches,
                "ho": bool(a.ho),
            })
            # `search_match.py`'s det_kwargs: the prior excludes the opponent's own deck name (a prior dir may hold
            # the same list under its name); public replay / root reshuffle only when asked (the Rust bin refuses
            # them for now).
            opp_path = deck_b if s_seat == 0 else deck_a
            det_kwargs: dict = {}
            if prior is not None:
                det_kwargs["opp_prior"] = prior
                det_kwargs["prior_exclude"] = frozenset({opp_path.stem})
            if a.det_public:
                det_kwargs["public_replay"] = True
            if a.root_reshuffle:
                det_kwargs["root_reshuffle"] = True
            # The belief world source replaces the Determinizer for this game (play.py builds one per searched
            # decision from the game's seat stream); det_kwargs only ever reach a Determinizer, so none are passed.
            world_wsrc = None
            world_stats: dict | None = None
            if a.world == "belief-adopt":
                opp_deck = deck1 if s_seat == 0 else deck0
                world_stats = {"seat_skipped": 0, "seat_misses": 0, "seat_streams": 0, "seat_syncs": 0}
                world_wsrc = belief_source(
                    cfg, opp_path.stem, ([int(c) for c in opp_deck.main], [int(c) for c in opp_deck.extra]),
                    world_stats, s,
                )
            search_kw = {k: kw.pop(k) for k in ("k", "horizon", "samples", "rollout_temp")}
            gen_kw = {
                "conf_skip": kw.pop("conf_skip"),
                "own_frac": kw.pop("own_frac"),
                "own_turn1": kw.pop("own_turn1"),
                "honest": kw.pop("honest"),
                "det_tries": kw.pop("det_tries"),
                "det_fallback": kw.pop("det_fallback"),
                "margin": kw.pop("margin"),
                "max_search_turn": kw.pop("max_search_turn"),
                "max_searches": kw.pop("max_searches"),
                "ho": HonestRule() if kw.pop("ho", False) else None,
            }
            assert not kw, kw
            search = build_search(
                engine, seed=s, value=nets.values_batch, route=route, pool=None, **search_kw
            )
            nets.game = g
            nets.io_idx = 0
            human = SplitMix(a.choice_seed ^ g)
            pending: list[dict] = []

            def forward(req):
                missing = object()
                base_at, base_obs, r_at = [], [], []
                outer = None
                for i, o in enumerate(req):
                    tag = route.pop(id(o), missing)  # noqa: B023 -- the closure runs within its own game iteration
                    if tag is missing:
                        raise RuntimeError("untagged obs in the batch")
                    if tag is None:
                        base_at.append(i)
                        base_obs.append(o)
                    else:
                        if len(req) != 1:
                            raise RuntimeError("mixed rollout/outer batch")
                        _, s_seat_tag = tag
                        if seat_of(o) == s_seat_tag:
                            base_at.append(i)
                            base_obs.append(o)
                            outer = ("s", o)
                        else:
                            r_at.append(i)
                            outer = ("r", o)
                a_width = int(req[0]["action_mask"].shape[0])
                lg = np.zeros((len(req), a_width), np.float32)
                if base_obs:
                    b = np.asarray(nets.policy_logits(base_obs))
                    if b.shape[1] != a_width:
                        raise RuntimeError(f"policy width {b.shape[1]} != {a_width}")
                    for k, i in enumerate(base_at):
                        lg[i] = b[k]
                if outer is not None:
                    kind, o = outer
                    pending.append(  # noqa: B023
                        {
                            "actor": int(seat_of(o)),
                            "n": int(o["action_mask"].sum()),
                            "turn": int(o["global"][2]),
                        }
                    )
                    if kind == "r":
                        n_legal = int(o["action_mask"].sum())
                        h = int(human.next() % n_legal)  # noqa: B023
                        lg[0, h] = 1.0
                return lg

            t0 = time.perf_counter()
            gen = tag_game(
                0,
                s_seat,
                search_game_gen(
                    engine,
                    cfg,
                    search,
                    s_seat,
                    argmax_select,
                    game_seed=s,
                    guard_mode="per_seat",
                    unguarded_seat=1 - s_seat,
                    latency=True,
                    s1_table=s1_rule,
                    det_kwargs=None if world_wsrc is not None else (det_kwargs or None),
                    world_source=world_wsrc,
                    **gen_kw,
                ),
                route,
            )
            req = next(gen)
            try:
                while True:
                    fb = forward(req)
                    req = gen.send(fb)
            except StopIteration as stop:
                res = stop.value
            game_wall = time.perf_counter() - t0
            if world_wsrc is not None:
                # The world source's own counters (search/belief_world.BeliefWorldSource), summed over the game's
                # per-decision sources and checked against the GameResult's sums: the two must agree.
                props = sum(x.proposals for x in world_wsrc.sources)
                acc = sum(x.accepted for x in world_wsrc.sources)
                early = sum(x.early_stops for x in world_wsrc.sources)
                reasons: dict[str, int] = {}
                for x in world_wsrc.sources:
                    for kk, vv in x.reasons.items():
                        if vv:
                            reasons[kk] = reasons.get(kk, 0) + vv
                print(f"product_games_py: g={g} world: proposals={props} worlds={acc} early_stops={early} "
                      f"skips_by_reason={reasons} seat={world_stats}", flush=True)
                if props != res.det_proposals or acc != res.det_accepted:
                    print(f"ALERT product_games_py: g={g}: the world source counted {props}/{acc} "
                          f"proposals/worlds, the GameResult {res.det_proposals}/{res.det_accepted}: the two "
                          f"disagree", flush=True)
                    raise SystemExit(3)
                for st in world_wsrc.streams.values():
                    st.close()
            wall_search.extend(res.lat_search)
            n_searched += res.n_searched
            n_over += res.n_override
            n_branches += res.n_branches
            n_capped += res.n_capped
            n_skip += res.det_skipped
            n_s1_skipped += res.n_s1_skipped

            searched = set(res.searched_idx)
            assert len(pending) == len(res.choices), (len(pending), len(res.choices))
            si = ri = 0
            for k, (p, chosen) in enumerate(zip(pending, res.choices, strict=True)):
                is_s = k in searched
                if is_s:
                    wall = res.lat_search[si]
                    si += 1
                else:
                    wall = res.lat_raw[ri]
                    ri += 1
                w.write(
                    json.dumps(
                        {
                            "kind": "decision",
                            "g": g,
                            "k": k,
                            "actor": p["actor"],
                            "turn": p["turn"],
                            "n": p["n"],
                            "chosen": int(chosen),
                            "searched": bool(is_s),
                            "wall_bits": bits(wall),
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            for e in res.log:
                # An S1-skipped entry has no search: no scores/samples, the policy's move in chosen/played/best.
                scores_all = {kk: [bits(float(x)) for x in col] for kk, col in e.get("scores_all", {}).items()}
                samples = [[bits(round(float(x), 4)) for x in col] for col in e.get("samples", [])]
                ho = None
                if "ho" in e:
                    h = e["ho"]
                    ho = {
                        "status": h["status"],
                        "gap_bits": bits(h["gap"]),
                        "se_bits": None if h["se"] is None else bits(h["se"]),
                        "n": int(h["n"]),
                        "challenger": h["challenger"],
                        "rounds": int(h["rounds"]),
                    }
                w.write(
                    json.dumps(
                        {
                            "kind": "log",
                            "g": g,
                            "k": e["k"],
                            "seat": e["seat"],
                            "kind2": e["kind"],
                            "turn": e["turn"],
                            "cands": [int(x) for x in e["cands"]],
                            "scores_bits": [bits(float(x)) for x in e.get("scores", [])],
                            "scores_all_bits": scores_all,
                            "chosen": int(e.get("chosen", e["played"])),
                            "played": int(e["played"]),
                            "best": int(e.get("best", e["played"])),
                            "samples_bits": samples,
                            "ho": ho,
                            "s1_score_bits": bits(float(e["s1_score"])) if "s1_score" in e else None,
                            "searched": bool(e.get("searched", True)),
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            w.write(
                json.dumps(
                    {
                        "kind": "game",
                        "g": g,
                        "pair": name,
                        "s_seat": s_seat,
                        "seed": s,
                        "choice_seed": a.choice_seed,
                        "ws_seed": s,
                        "game_seed": s,
                        "winner": res.winner,
                        "truncated": bool(res.truncated),
                        "turns": int(res.turns),
                        "choices": [int(x) for x in res.choices],
                        "actors": [int(x) for x in res.actors],
                        "decision_turns": [int(x) for x in res.decision_turns],
                        "n_searched": res.n_searched,
                        "n_override": res.n_override,
                        "n_branches": res.n_branches,
                        "n_capped": res.n_capped,
                        "det_proposals": res.det_proposals,
                        "det_accepted": res.det_accepted,
                        "det_fallbacks": res.det_fallbacks,
                        "det_skipped": res.det_skipped,
                        "n_s1_skipped": res.n_s1_skipped,
                        "search_cut": bool(res.search_cut),
                        "lat_raw_bits": [bits(x) for x in res.lat_raw],
                        "lat_search_bits": [bits(x) for x in res.lat_search],
                        "lat_turn_bits": [bits(x) for x in res.lat_turn],
                        "game_wall_bits": bits(game_wall),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            print(
                f"product_games_py: g={g} pair={name} S=seat{s_seat} winner={res.winner} "
                f"decisions={len(res.choices)} searched={res.n_searched} overrides={res.n_override} "
                f"det_skip={res.det_skipped} s1_skip={res.n_s1_skipped} wall={game_wall:.1f}s "
                f"world_s={res.det_s:.1f}s",
                flush=True,
            )
    if nets.io_f is not None:
        nets.io_f.close()
        print(f"product_games_py: ORT I/O hashes -> {a.io_hash_out}", flush=True)
    arr = np.asarray(wall_search, dtype=np.float64)
    if len(arr):
        print(
            f"product_games_py: searched={n_searched} overrides={n_over} branches={n_branches} "
            f"capped={n_capped} det_skipped={n_skip} s1_skipped={n_s1_skipped} s/search mean={arr.mean():.3f} "
            f"p50={np.percentile(arr, 50):.3f} p90={np.percentile(arr, 90):.3f} max={arr.max():.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
