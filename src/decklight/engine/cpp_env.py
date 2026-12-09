"""The C++ env extension (built by scripts/dev/build_ext.sh) behind the same interface as `PyEnv`.

Two builds exist and can be loaded *in the same process* (shared-engine plan step 2): `_ygoenv` links the
C++ core (`build/core/libocgcore.so`) and `_ygoenv_rs` links tsoj's Rust core
(`build/rust/libocgcore_rs.so`). The bindings make every type module-local, so `module(core)` picks one
and a `CppEnv(core=...)` runs on it. `YGO_CORE` still only sets the default (`_ygoenv` here).
"""

import itertools
import json
import os
from collections.abc import Sequence

from decklight.engine.duel import DuelConfig, Engine

# Which build the process defaults to (unchanged: YGO_CORE=rust picks the Rust core; fixed at import,
# like `_ygoenv` below, so `module(None)` and `CppEnv(core=None)` always mean the same module).
_DEFAULT_CORE = "rust" if os.environ.get("YGO_CORE") == "rust" else "cpp"
_CORES = ("cpp", "rust")
_BUILD_HINTS = {
    "cpp": "scripts/dev/build_core.sh then scripts/dev/build_ext.sh",
    "rust": "scripts/dev/build_rust_core.sh then YGO_CORE=rust scripts/dev/build_ext.sh",
}


def default_core() -> str:
    """The process default core: "rust" when `YGO_CORE=rust`, else "cpp"."""
    return _DEFAULT_CORE


def core_name(core: str | None = None) -> str:
    """`core` if given and valid, else the YGO_CORE default."""
    if core is None:
        return default_core()
    if core not in _CORES:
        raise ValueError(f"unknown core {core!r}: use 'cpp', 'rust' or None (the YGO_CORE default)")
    return core


def module(core: str | None = None):
    """The env extension for `core`: `decklight._ygoenv` ("cpp") or `decklight._ygoenv_rs` ("rust").

    `None` returns the process default (`YGO_CORE`, unchanged behaviour). Each import is lazy, so a
    process that only needs one core never loads the other; a missing build names its build script."""
    name = core_name(core)
    try:
        if name == "cpp":
            from decklight import _ygoenv as m
        else:
            from decklight import _ygoenv_rs as m
    except ImportError as e:
        ext = "_ygoenv" if name == "cpp" else "_ygoenv_rs"
        raise ImportError(
            f"the {name}-core env extension (decklight.{ext}) is not built ({e}); build it with: "
            f"{_BUILD_HINTS[name]}"
        ) from e
    assert m.OBS_VERSION == 1
    return m


# The default module: other code reads `cpp_env._ygoenv` (it stays the YGO_CORE default).
_ygoenv = module()


def _clone_supported(core: str) -> bool:
    return core == "rust" and os.environ.get("YGO_SEARCH_CLONE", "1") != "0"


def search_clone(core: str | None = None) -> bool:
    """Can the search build branches by cloning an env that runs on `core`? Only the Rust core binds a
    working `clone`. `YGO_SEARCH_CLONE=0` keeps the prefix replays (for A/A).

    `None` (an env created without an explicit core, so it runs on the process default) returns the module
    global `SEARCH_CLONE`, which scripts and tests may override. A given `core` decides for itself: an
    adopted belief world on the Rust core clones even when the real duel (the process default) is on the
    C++ core, which cannot clone."""
    if core is None or core_name(core) == _DEFAULT_CORE:
        return SEARCH_CLONE
    return _clone_supported(core_name(core))


# R1: search builds branches by cloning a root env (Rust core only). The default for an env without an
# explicit core, keyed by `CppEnv.core` through `search_clone(core)`.
SEARCH_CLONE = _clone_supported(_DEFAULT_CORE)


def _engine_for(m, engine: Engine, core: str):
    """A C++ engine on module `m` with the same card data and script index as `engine` (cached on it,
    one per module: the two cores' `Engine` types are different Python classes)."""
    cache = getattr(engine, "_cpp_by_core", None)
    if cache is None:
        cache = {}
        engine._cpp_by_core = cache
    cached = cache.get(core)
    if cached is None:
        cached = m.Engine()
        for cd in engine.cards.values():
            cached.add_card(
                cd.code, cd.alias, list(cd.setcodes), cd.type, cd.level, cd.attribute, cd.race,
                cd.attack, cd.defense, cd.lscale, cd.rscale, cd.link_marker,
            )  # fmt: skip
        cached.set_scripts({name: str(path) for name, path in engine._script_paths.items()})
        cached.finalize()
        cache[core] = cached
    return cached


def cpp_engine(engine: Engine, core: str | None = None) -> "_ygoenv.Engine":
    """A C++ engine for `core` (default: YGO_CORE) with the same card data and script index as `engine`."""
    name = core_name(core)
    return _engine_for(module(name), engine, name)


def _config_for(m, config: DuelConfig) -> "_ygoenv.DuelConfig":
    if config.lp_team is not None:
        raise ValueError("CppEnv has one starting LP: lp_team is PyEnv only")
    return m.DuelConfig(
        main0=config.main_of(0), extra0=list(config.deck0.extra),
        main1=config.main_of(1), extra1=list(config.deck1.extra),
        seed=config.seed, flags=config.flags, lp=config.lp, hand=config.hand, draw=config.draw,
        setup=[tuple(p) for p in config.setup],
        creation=[tuple(c) for c in config.creation],
        order_ids=[list(x) for x in config.order_ids],
        forced_shuffles=[(int(p), int(loc), [int(c) for c in codes]) for p, loc, codes in config.forced_shuffles],
        forced_set_shuffles=[[int(c) for c in xs] for xs in config.forced_set_shuffles],
        forced_coins=[int(x) for x in config.forced_coins], forced_dice=[int(x) for x in config.forced_dice],
        forced_random_selects=[tuple(int(x) for x in r) for r in config.forced_random_selects],
        seed_state=[int(x) for x in (config.seed_state or ())],
    )  # fmt: skip


def cpp_config(config: DuelConfig, core: str | None = None) -> "_ygoenv.DuelConfig":
    """The extension's config for `core` (default: YGO_CORE)."""
    return _config_for(module(core), config)


class FlightRecorder:
    """Crash forensics for engine segfaults (NOTEBOOK 2026-10-13 14:20): when `$YGO_FLIGHT_DIR` is set, each
    recorded game writes `<dir>/<pid>-<n>.jsonl`: its config as line 1, then one line per choice, flushed before
    the engine step. The file is removed when the game ends, so a segfaulted process leaves its in-flight
    games behind; `scripts/eval/audit/flight_replay.py` replays them to find the crashing deal."""

    _ids = itertools.count()

    def __init__(self, config: DuelConfig) -> None:
        d = os.environ.get("YGO_FLIGHT_DIR")
        self._f = None
        if not d:
            return
        os.makedirs(d, exist_ok=True)
        self.path = os.path.join(d, f"{os.getpid()}-{next(self._ids)}.jsonl")
        self._f = open(self.path, "w", buffering=1)  # noqa: SIM115 (kept open for the game)
        self._f.write(json.dumps({
            "deck0_main": list(config.main_of(0)), "deck0_extra": list(config.deck0.extra),
            "deck1_main": list(config.main_of(1)), "deck1_extra": list(config.deck1.extra),
            "seed": int(config.seed), "flags": int(config.flags), "lp": int(config.lp), "hand": int(config.hand),
            "draw": int(config.draw), "setup": [list(p) for p in config.setup],
        }) + "\n")  # fmt: skip

    def choice(self, index: int) -> None:
        if self._f is not None:
            self._f.write(f"{int(index)}\n")

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            os.remove(self.path)
            self._f = None


class CppEnv:
    def __init__(self, engine: Engine, config: DuelConfig, auto_single: bool = True,
                 core: str | None = None) -> None:
        """An env on `core` ("cpp" = the C++ core extension, "rust" = tsoj's Rust core; None =
        the YGO_CORE default). The two modules can live in one process (bindings are module-local)."""
        self.core = core_name(core)
        self._m = module(self.core)
        self.config = config
        self._env = self._m.Env(_engine_for(self._m, engine, self.core),
                                _config_for(self._m, config), auto_single)

    def reset(self):
        return self._env.reset()

    def step(self, index: int):
        return self._env.step(index)

    def obs_now(self):
        """The current pending decision's observation (None once the duel is over)."""
        return self._env.obs_now()

    @classmethod
    def adopted(cls, engine: Engine, config: DuelConfig, source: "CppEnv", handle: int, pending: str,
                viewer: int, auto_single: bool = True) -> "CppEnv":
        """An env on the in-process belief reconstruction's own duel (`belief_adopt`, wsp).

        `handle` is the reconstruction's `Box<ygo_core::duel::Duel>` (owned by the new env now),
        `pending` the hex of its pending select message, `viewer` the searcher's seat `source` is
        observed from. The bookkeeping our observation encoder needs (history windows, card
        knowledge, turn/phase/events) comes from `source`, the viewer's real env at the decision:
        what the viewer saw is identical in every consistent world. What the viewer did not see
        (the other seat's private decisions, the codes of hand cards it never learned) is blanked,
        so filling the other seat's observation for a rollout leaks nothing (Env::adopt).

        `source` may run on either core. The world always runs on the Rust core (the
        reconstruction's duel is a Rust `OCG_Duel`); when `source` is on the C++ core its bookkeeping
        crosses the module boundary as `source.viewer_book()` (the two modules' types cannot be
        shared, shared-engine plan step 2 C).
        """
        new = object.__new__(cls)
        new.core = "rust"
        new._m = module("rust")
        new.config = config
        new._engine = engine  # keep the card data/scripts alive as long as the adopted duel
        # Same module: hand the source Env over directly (one encode less). Other core: its book.
        book = source._env if getattr(source, "core", None) == "rust" else source.viewer_book()
        new._env = new._m.Env.adopted(_engine_for(new._m, engine, new.core), _config_for(new._m, config),
                                      book, int(handle), str(pending), int(viewer), bool(auto_single))
        return new

    def viewer_book(self) -> bytes:
        """The bookkeeping an adopted world takes from this env, serialized (`Env::viewer_book`: the
        turn/phase/events, card knowledge and recorded history windows of the viewer's seat).

        A world on the other core's extension is adopted from these bytes (`CppEnv.adopted`), so the
        real duel can run on the C++ core while its belief worlds run on the Rust core. Raises when the
        env has no duel yet (`reset` first)."""
        return bytes(self._env.viewer_book())

    def observe_as(self, viewer: int):
        """The observation from `viewer`'s side at the current position (a debug/audit view: the
        rollout fills the other seat this way, `Env::fill_obs_as`)."""
        return self._env.observe_as(int(viewer))

    def replay_from_reset(self, choices: Sequence[int]):
        """Reset, replay `choices`, return the final obs (None if the duel ended).

        One C++ call with the GIL released; identical state effects to reset + step per
        choice. Out-of-range indices raise, exactly like `step`."""
        return self._env.replay([int(c) for c in choices])

    def replay_raw(self, responses_hex: Sequence[str]):
        """Reset and apply each core response (hex) exactly (the belief-world path)."""
        return self._env.replay_raw([str(h) for h in responses_hex])

    def replay_keys(self, keys_ranks: Sequence[tuple[tuple[int, ...], int]]):
        """Reset, then resolve each (key, rank) to a legal option by meaning
        (`find_by_key_rank` semantics) and step it. Returns
        `(obs | None, resolved: list[int], reason: str | None)` with reason `no_key`
        (no legal option has the key) or `replay_error` (the duel ended before all keys
        were consumed). When every key resolved, reason is None and obs is the final obs
        (None if the duel ended exactly at the end, as in the Python loop)."""
        return self._env.replay_keys([(tuple(int(x) for x in k), int(r)) for k, r in keys_ranks])

    def clone(self) -> "CppEnv":
        """A full, independent copy at the current decision (Rust core only:
        the C++ build raises RuntimeError)."""
        new = object.__new__(CppEnv)
        new.config = self.config
        new.core = self.core
        new._m = self._m
        new._env = self._env.clone()
        return new

    def shuffle_decks(self, seed: int) -> None:
        """Root reshuffle of both decks in place (honest-search worlds: same cards, new order,
        no observation change). Deterministic in `seed`, so a branch rebuilt from
        `(config, prefix)` applies the world's own order. Needs a pending decision: it raises
        otherwise (a silent no-op would leak the true draw order)."""
        try:
            self._env.shuffle_decks(int(seed))
        except AttributeError as e:  # a stale extension: fail with the action, not an AttributeError in the search
            raise RuntimeError(
                "this _ygoenv build has no shuffle_decks: rebuild the extension (scripts/dev/build_ext.sh; "
                "YGO_CORE=rust: scripts/dev/build_rust_core.sh + scripts/dev/build_ext.sh)"
            ) from e

    def reseed(self, seed: int) -> None:
        """Re-seed the duel's core RNG at the current point (honest-search worlds: future coin
        flips, dice and effect shuffles differ per world instead of replaying the true game's)."""
        try:
            self._env.reseed(int(seed))
        except AttributeError as e:
            raise RuntimeError(
                "this _ygoenv build has no reseed: rebuild the extension (scripts/dev/build_ext.sh; "
                "YGO_CORE=rust: scripts/dev/build_rust_core.sh + scripts/dev/build_ext.sh)"
            ) from e

    def cards(self) -> dict:
        """Every card of both players (DECK/HAND/MZONE/SZONE/GRAVE/REMOVED/EXTRA) with its
        creation id: dict of numpy arrays `player, location, sequence, position, code, cardid,
        is_public, known` (`known` = the other player can point at this HAND card: knows its identity and slot, no shuffle
        since; engine/knowledge.py)."""
        import numpy as np

        rows = self._env.cards()
        n = len(rows)
        out = {
            "player": np.empty(n, np.int64),
            "location": np.empty(n, np.int64),
            "sequence": np.empty(n, np.int64),
            "position": np.empty(n, np.int64),
            "code": np.empty(n, np.int64),
            "cardid": np.empty(n, np.int64),
            "is_public": np.empty(n, np.bool_),
            "known": np.empty(n, np.bool_),
        }
        for i, c in enumerate(rows):
            out["player"][i] = c.controller
            out["location"][i] = c.location
            out["sequence"][i] = c.sequence
            out["position"][i] = c.position
            out["code"][i] = c.code
            out["cardid"][i] = c.cardid
            out["is_public"][i] = c.is_public
            out["known"][i] = c.known
        return out

    def __getattr__(self, name):  # done, winner, player, turn, errors, choices, decisions, truncated
        return getattr(self._env, name)

    @classmethod
    def replay(
        cls, engine: Engine, config: DuelConfig, choices: Sequence[int], auto_single: bool = True,
        core: str | None = None,
    ) -> "CppEnv":
        env = cls(engine, config, auto_single, core=core)
        env.reset()
        for i in choices:
            env.step(i)
        return env


class VecEnv:
    """N C++ envs stepped by a thread pool. `buf` holds zero-copy views (N, ...) that each `reset`/`step`
    overwrites in place: the obs arrays plus `player` (to act), `done` and `winner` (episode just ended in that
    env; its obs row already shows the next episode). Finished games: `pop_finished()` → replayable records."""

    TRUNCATED = 3  # Episode.winner of a game cut by set_max_decisions

    def __init__(
        self,
        engine: Engine,
        decks: Sequence,
        num_envs: int,
        num_threads: int,
        seed: int,
        auto_single: bool = True,
        core: str | None = None,
    ) -> None:
        self.decks = list(decks)
        self.core = core_name(core)
        self._m = module(self.core)
        pairs = [(list(d.main), list(d.extra)) for d in self.decks]
        self._v = self._m.VecEnv(_engine_for(self._m, engine, self.core), pairs, num_envs, num_threads, seed,
                                 auto_single)
        self.buf = self._v.buffers()
        self.num_envs = num_envs

    def reset(self) -> dict:
        self._v.reset()
        return self.buf

    def step(self, actions) -> dict:
        self._v.step(actions)
        return self.buf

    def async_reset(self) -> dict:
        """Queue an episode start for every env and return at once; collect starts via `recv`."""
        self._v.async_reset()
        return self.buf

    def send(self, ids, actions) -> None:
        """Queue env `ids[k]` to step with `actions[k]` (no wait)."""
        import numpy as np

        self._v.send(np.asarray(ids, dtype=np.int32), np.asarray(actions, dtype=np.int32))

    def recv(self, min_ready: int = 1, max_ready=None):
        """Block until at least `min_ready` envs are ready, return up to `max_ready` ready env ids
        (completion order). Rows `buf[k][ids]` are valid until those ids are sent again; copy what you keep."""
        import numpy as np

        if max_ready is None:
            max_ready = self.num_envs
        out = self._v.recv(int(min_ready), int(max_ready))
        return np.asarray(out, dtype=np.int32)

    def set_schedule(self, games: Sequence[tuple[int, int, int]]) -> None:
        """Evaluation mode: play exactly these (deck0 index, deck1 index, seed) games, then idle (player -1).
        Call before `reset`. Finished episodes carry `.index` into this list."""
        self._v.set_schedule(list(games))

    def set_max_decisions(self, n: int) -> None:
        """Cut every episode after n decisions (0 = never); it finishes with winner `TRUNCATED` (RL rollouts)."""
        self._v.set_max_decisions(n)

    def set_ga_share(self, p: float, start: int, count: int, mixed: bool = False) -> None:
        """Gauntlet pool (deck-aware RL league): with probability `p` an episode draws both
        decks uniformly from `self.decks[start:start+count]` (the gauntlet slice) and flags
        `buf["ga"][i]`; `buf["deck0"][i]`/`buf["deck1"][i]` carry the episode's deck indices
        (-1 for DAGS/idle). `p = 0` keeps behaviour bit-identical. Call before `reset`.

        With `mixed=True` (overfitting rule) a gauntlet episode draws one train-pool
        deck from `[0, pool_count)` and one gauntlet deck from the slice instead, flagged
        `buf["ga"][i]` = 1 (gauntlet on seat 0) or 2 (seat 1); 0 = not gauntlet.
        `buf["ga"]` is uint8 so old `bool(...)` checks keep working."""
        self._v.set_ga_share(float(p), int(start), int(count), bool(mixed))

    def set_pool_count(self, n: int) -> None:
        """Train-pool restriction (overfitting rule): ordinary episodes draw from
        `self.decks[:n]` only. No call = all decks = bit-identical to before."""
        self._v.set_pool_count(int(n))

    def set_starts(self, starts, p: float, seed: int) -> None:
        """DAGS mid-game starts (RL v2): `starts` is a list of
        `(main0, extra0, main1, extra1, duel_seed, prefix[, hand, draw, lp, setup])` with the mains
        already in final (shuffled) order. With probability `p` a non-scheduled episode starts from
        one of them (uniform pick). `p = 0` keeps behaviour bit-identical. Call before `reset`."""
        self._v.set_starts(list(starts), float(p), int(seed))

    def set_start_plan(self, start_indices, group_size: int) -> None:
        """Grouped starts (GRPO): each new non-scheduled episode consumes the next index into the
        `set_starts` list (so the list must hold DAGS starts and/or synthetic fresh starts), and
        `buf["group"][i]` records a unique group id (`-1` once the plan is exhausted). Consecutive
        `group_size` plan entries form one group. A new call starts a fresh plan with fresh ids, so
        groups straddling a push never collide. Call before `reset` (and before each collect)."""
        self._v.set_start_plan([int(x) for x in start_indices], int(group_size))

    def set_start_weights(self, weights) -> None:
        """Pass-rate curriculum: draw DAGS starts proportionally to `weights`
        (len == len(starts), each >= 0, sum > 0) instead of uniformly.
        `buf["start"][i]` is the starts-list index of the DAGS episode now on
        env i (-1 when it is not a DAGS episode). No call = uniform."""
        self._v.set_start_weights([float(w) for w in weights])

    @property
    def dags_used(self) -> int:
        return self._v.dags_used

    @property
    def dags_bad(self) -> int:
        return self._v.dags_bad

    @property
    def remaining(self) -> int:
        return self._v.remaining

    def pop_finished(self) -> list:
        return self._v.pop_finished()

    def episode_config(self, ep) -> DuelConfig:
        return DuelConfig(self.decks[ep.deck0], self.decks[ep.deck1], seed=ep.seed)


def fresh_start(deck0, deck1, seed: int, hand: int = 5, draw: int = 1, lp: int = 8000) -> tuple:
    """A synthetic fresh DAGS start (empty prefix) for grouped starts (GRPO).

    The mains are pre-shuffled exactly like an ordinary fresh VecEnv episode
    (`DuelConfig.main_of` / `shuffle_main`), so replaying this start through the DAGS path is the
    same initial state as a fresh game from the same deck pair and seed.
    """
    from decklight.engine.duel import shuffle_main

    main0, main1 = list(deck0.main), list(deck1.main)
    shuffle_main(main0, int(seed), 0)
    shuffle_main(main1, int(seed), 1)
    return (main0, list(deck0.extra), main1, list(deck1.extra), int(seed), [],
            int(hand), int(draw), int(lp), [])
