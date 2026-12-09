"""Belief-replay worlds: a world source with the Determinizer's interface (wsp).

The Determinizer guesses a world by permuting the hidden cards of the true game. This source asks
tsoj's belief replay (../yugioh_ai crates/bot/src/belief, used with permission, AGPL-3.0-or-later)
to *reconstruct* both decklists and their orders from the searcher's own observation stream, and
turns that into a world of ours.

Two ways (`adopt=`):
* `adopt=None`: the bridge exports the reconstruction's recipe (pile orders, forced outcomes, its
  response trace) and our `CppEnv` replays it (exact trace first, the Determinizer's public semantic
  replay as fallback). Historic path; the exact replay diverges late (`docs/briefs/
  wsp-belief-search-report.md`).
* `adopt=BeliefAdopt()`: the reconstruction runs *inside* the env extension's library
  (`OCG_ExtBeliefAdopt`) and returns the duel it built; `Env::adopt` drives it directly (the
  pointer `(config, [], env)`), so no response stream is replayed at all
  (`docs/briefs/wsp-belief-adopt-report.md`). Adopted worlds are rehydrated after a consistent
  reconstruction (`rehydrate=True`, `docs/briefs/wsp-belief-adopt-fix-report.md` "Step 5"): each
  opponent face-down card the viewer never identified exchanges places with a real card of the
  completion's list that fits the same need, so the rollouts see real threats instead of the
  reconstruction's effect-less stand-ins (which the past's replay needs).

Both return worlds shaped like `Determinizer.sample_many` (`(config, resolved_prefix, env)` with
`keep_env=True`), so `search/window.py`'s branch builder consumes them unchanged. An adopted world
whose option list is the seat's in another order carries `(config, [], env, None, map)` instead:
`map[seat_index]` is the world's option index, and the branch builder appends `map[candidate]`.
`None` = no world for that try.

The leak rule (docs/briefs/wsp-belief-search.md step 3) splits the calls: `mode="items"` (the
bridge that owns the record) replays the true game and returns the viewer's own observation stream
(`items`) and `init` — just a dump of what the searcher already sees; the world call gets ONLY
`items` + `init` + the completion (a sampled list, or the true list as the control) and refuses
every other field, so the true seed, the opponent's stream and the true deck orders cannot reach
the reconstruction. `_assert_no_leak` enforces the same in Python (and in Rust).

The historic path's cost note: a world's recipe is `DuelConfig(shuffle=False)`, so its replay uses
the reconstructed pile orders directly; in-game shuffles before the decision are replayed by the
world's own core RNG (not the observed outcomes), so a decision after one may be rejected.
Measured in scripts/eval/wsp/belief_replay/belief_rate.py.

Where the searcher's stream comes from (`stream=`), shared-engine plan step 2: `"record"` (default)
replays the whole recorded game on the Rust core and dumps the viewer's items (`BeliefAdopt.items`);
`"seat"` rebuilds them from the seat's own stream only (`BeliefAdopt.seat_items`): a `SeatStream`
holds one Python `Duel` of the real game on the core the real env runs (C++ or Rust), feeds it the
env's core responses as they appear and appends the per-seat filtered messages and the seat's own
responses. The request says which core's byte formats those messages carry (`core=`), so the same
`seat_items` reads a C++ room's stream and this library's own (`rust/ocgshim/src/std_msgs.rs`).
`init` is built from seat knowledge (own list, own Extra Deck order, the opponent's
sizes, the duel settings). Search_match keeps one `SeatStream` per game and seat.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig, seed_words
from decklight.search.determinize import (
    Determinizer,
    root_obs_equal,
    root_obs_equal_public,  # noqa: F401 -- re-exported for belief_replay's diagnostics
    root_obs_equal_public_unordered,
)

ROOT = Path(__file__).resolve().parents[3]
# The belief replay's own core seed (build_duel): every world uses it, never the true game's. The
# same 4-word state as his duel, so any random operation the stream did not pin (hidden coin flips,
# unobserved shuffles) draws the same values in our replay.
CORE_SEED = (0x1234, 0x5678, 0x9ABC, 0xDEF0)
WORLD_KEYS = frozenset({"mode", "viewer", "items", "init", "cut", "completion", "timeout_s", "label",
                        "stand_ins", "rehydrate", "core"})


def bridge_path() -> Path:
    for cand in (os.environ.get("YGO_BELIEF_BRIDGE"),
                 ROOT / "scripts/eval/wsp/belief_replay/belief_bridge/target/release/belief-bridge",
                 Path("~/Documents/ygo-projects/yugioh_ai/ygopro-core-rust/target/release/belief-bridge")):
        if cand and Path(cand).exists():
            return Path(cand)
    raise RuntimeError(
        "no belief-bridge binary: build it (scripts/eval/wsp/belief_replay/build_bridge.sh) or set "
        "YGO_BELIEF_BRIDGE to its path")


def belief_root() -> Path:
    """The card-data root tsoj's code reads (`$YGO_ROOT/external/{BabelCDB,CardScripts}`).

    His `ygo_arbiter::init` loads the database from there (once per process); without it the
    database is empty and every duel it builds has no cards. Created under build/ (untracked).
    """
    root = Path(os.environ.get("YGO_ROOT") or (ROOT / "build/belief/ygo_root"))
    ext = root / "external"
    ext.mkdir(parents=True, exist_ok=True)
    for name, target in (("BabelCDB", ROOT / "third_party/BabelCDB"),
                         ("CardScripts", ROOT / "third_party/CardScripts")):
        link = ext / name
        if not link.exists():
            link.symlink_to(target)
    lua = ROOT / "third_party/tsoj-belief/lua_fixes"  # tsoj's corrected scripts (vendored; script index)
    if lua.exists() and not (root / "lua_fixes").exists():
        (root / "lua_fixes").symlink_to(lua)
    if not (root / "lua_fixes").exists():
        raise RuntimeError(f"belief_adopt: no lua_fixes under {root} (third_party/tsoj-belief/lua_fixes)")
    if not (ext / "BabelCDB").exists():
        raise RuntimeError(f"belief_adopt: no card database under {ext} (set YGO_ROOT or check third_party/)")
    return root


class BeliefAdopt:
    """tsoj's belief reconstruction in-process, returning the *duel* it built (wsp: adopt).

    It runs inside the env extension's library (`rust/ocgshim/src/belief.rs`), so the adopted duel
    is driven by the same `ygo-core` copy as the env's own duels. Same request/leak rules as the
    bridge's `world` mode; on success the JSON carries `handle` (an `OCG_Duel`, adopted by
    `CppEnv.adopted`) and `pending` (the hex of the core prompt it waits at).
    """

    def __init__(self) -> None:
        from decklight.engine import cpp_env

        # Adoption only exists on the Rust core (the reconstruction's duel is a Rust `OCG_Duel`), so
        # name that module: the process default may be the C++ one (shared-engine plan step 2, where
        # the real duel runs on the C++ core and only the worlds are Rust).
        try:
            self._m = cpp_env.module("rust")
        except ImportError as e:
            raise RuntimeError(
                f"belief adoption needs the Rust-core extension ({e}): build it with "
                f"YGO_CORE=rust scripts/dev/build_rust_core.sh, then YGO_CORE=rust scripts/dev/build_ext.sh") from e
        if not hasattr(self._m, "belief_adopt"):
            raise RuntimeError(
                "this _ygoenv_rs build has no belief_adopt (wsp adopt): rebuild the extension on the Rust "
                "core (YGO_CORE=rust scripts/dev/build_rust_core.sh, then scripts/dev/build_ext.sh)")
        # The reconstruction's own card database (loaded once, before the first call).
        os.environ["YGO_ROOT"] = str(belief_root())
        self.n = 0

    def world(self, req: dict) -> dict:
        _assert_no_leak(req)
        out = self._m.belief_adopt(json.dumps(req))
        self.n += 1
        return json.loads(out)

    def items(self, req: dict) -> dict:
        """The viewer's stream (`items` + `init`) of the true record, as the bridge's `items` mode.

        The record is the searcher's own game (it never reaches `world`); same JSON as the bridge.
        """
        if not hasattr(self._m, "belief_items"):
            raise RuntimeError("this _ygoenv_rs build has no belief_items: rebuild the extension "
                               "(YGO_CORE=rust scripts/dev/build_rust_core.sh, then scripts/dev/build_ext.sh)")
        return json.loads(self._m.belief_items(json.dumps(req)))

    def seat_items(self, req: dict) -> dict:
        """The viewer's `items` rebuilt from one seat's stream (`{"viewer", "core", "events"}`), no duel.

        Shared-engine plan step 1: what a room client receives (per-seat filtered messages and its
        own responses) is enough for the same observation stream, so the reconstruction can run
        from the seat's stream alone (no record, no local duel). `core` is the core the real env
        plays on (`env_core`, `cpp_env.default_core()`), whose byte formats the events carry
        (`std_msgs.rs`): "rust" (default) or "cpp". The stream equals the record dump (`items`,
        `with_state: false`) except the codes EDOPro's server blanks for every seat -- see
        `seat_dump_differences`.
        """
        if not hasattr(self._m, "belief_seat_items"):
            raise RuntimeError("this _ygoenv_rs build has no belief_seat_items: rebuild the extension "
                               "(YGO_CORE=rust scripts/dev/build_rust_core.sh, then scripts/dev/build_ext.sh)")
        return json.loads(self._m.belief_seat_items(json.dumps(req)))

    def free_duel(self, handle: int) -> None:
        """Drop a reconstructed duel no env took (adoption failed)."""
        self._m.belief_free_duel(int(handle))


def _assert_no_leak(req: dict) -> None:
    """The reconstruction's input may only carry the viewer's stream and init (step 3)."""
    extra = set(req) - WORLD_KEYS
    if extra:
        raise AssertionError(f"belief world request carries forbidden fields {sorted(extra)}; the "
                             f"reconstruction gets only the searcher's stream and init")
    blob = json.dumps({"items": req.get("items"), "init": req.get("init")})
    for word in ('"deck_orders"', '"core_seed"', '"record"'):
        if word in blob:
            raise AssertionError(f"belief world request leaks {word}")


class BeliefBridge:
    """A persistent `belief-bridge --serve` process: one JSON line in, one out."""

    def __init__(self, cmd: str | Path | None = None, ygo_root: str | Path | None = None) -> None:
        env = dict(os.environ)
        # Card scripts / DB from our checkout (the bridge's `paths` uses $YGO_ROOT). `belief_root()`
        # is the same root `BeliefAdopt` loads; a /tmp path from an old scratchpad must not be used.
        if ygo_root is None:
            env.setdefault("YGO_ROOT", str(belief_root()))
        else:
            env.setdefault("YGO_ROOT", str(ygo_root))
        self.proc = subprocess.Popen([str(cmd or bridge_path()), "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                                     env=env)
        self.n = 0

    def call(self, req: dict) -> dict:
        if self.proc.poll() is not None:
            err = self.proc.stderr.read()[-2000:] if self.proc.stderr else ""
            raise RuntimeError(f"belief-bridge exited ({self.proc.returncode}): {err}")
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read()[-2000:] if self.proc.stderr else ""
            raise RuntimeError(f"belief-bridge gave no answer: {err}")
        self.n += 1
        return json.loads(line)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)


def core_deck_order(main: Sequence[int]) -> list[int]:
    """`main` (as added by our env) in the order the core ends up with (bottom first).

    `Duel`/`CppEnv` add card i at sequence i, and the core's `field::add_card` pushes sequence 0
    and *inserts* sequence 1 at the bottom (`src/decklight/play/yrp.py::edopro_main`): the first
    two cards end up swapped. `setup_duel` (the record dump) sets the pile to `deck_orders`
    directly, so the record must carry this order or it replays a different duel (the first
    in-game shuffle then diverges). Its own inverse.
    """
    m = list(main)
    return [m[1], m[0], *m[2:]] if len(m) > 1 else m


def record_json(config: DuelConfig) -> dict:
    """The bridge's GameRecord for `config` (the true game; used only by the `items` dump)."""
    return {
        "decks": [{"name": "", "main": list(config.deck0.main), "extra": list(config.deck0.extra)},
                  {"name": "", "main": list(config.deck1.main), "extra": list(config.deck1.extra)}],
        "seed": int(config.seed),
        "core_seed": [int(w) for w in (config.seed_state or seed_words(config.seed))],
        "deck_orders": [core_deck_order(config.main_of(0)), core_deck_order(config.main_of(1))],
        "config": {"flags": int(config.flags), "start_lp": int(config.lp), "start_hand": int(config.hand),
                   "draw_per_turn": int(config.draw)},
        "responses": [], "result": {}, "agents": [],
    }


def seat_events(engine, config: DuelConfig, responses: Sequence[str | bytes], viewer: int,
                stop_after: int | None = None, trace_types: list | None = None,
                stats: dict | None = None) -> list[dict]:
    """One seat's stream of a game, as the EDOPro server sends it (shared-engine plan step 1).

    Replays `config` on `engine`'s core with `responses` (the game's core responses, in order, for
    both seats) and keeps what `viewer`'s seat receives: every raw core message
    `filtered_message` passes to it as `{"msg": hex}`, and its own responses as
    `{"response": hex}`, in arrival order. The duel is the record's own (same decks, seed and
    responses), so this is the stream the seat would have had.

    `stop_after`: cut after that many prompts (both seats), before answering the next one -- the
    same cut `dump_items` makes for a decision (the decision's prompt is the last event).
    `trace_types`: if a list is passed, the type byte of every raw message the core emitted is
    appended to it (the cross-core check compares two cores' message sequences). `stats`: if a dict
    is passed, it receives `prompts` (responses fed to the replay) and `ended`.
    """
    from decklight.edopro.filter import filtered_message
    from decklight.engine.duel import Duel

    duel = Duel(engine, config)
    events: list[dict] = []
    seen = 0  # trace entries already turned into events
    used = 0  # prompts seen (both seats), as dump_items counts them
    try:
        while True:
            msg = duel.advance()
            for raw in duel.trace[seen:]:
                if trace_types is not None:
                    trace_types.append(raw[0])
                out = filtered_message(raw, viewer)
                if out is not None:
                    events.append({"msg": out.hex()})
            seen = len(duel.trace)
            if msg is None:
                break
            if stop_after is not None and used == stop_after:
                break
            raw = responses[used]
            used += 1
            if isinstance(raw, str):
                raw = bytes.fromhex(raw)
            if int(msg.player) == viewer:
                events.append({"response": raw.hex()})
            duel.respond(raw)
    finally:
        if stats is not None:
            stats["prompts"] = used
            stats["ended"] = bool(duel.ended)
        duel.close()
    return events


REALITY_LIBS = {
    "cpp": ROOT / "build/core/libocgcore.so",
    "rust": ROOT / "build/rust/libocgcore_rs.so",
}


def env_core(env) -> str:
    """The core (part A's `CppEnv.core`) the real env runs on; the process default when unset."""
    from decklight.engine import cpp_env

    core = getattr(env, "core", None)
    fn = getattr(cpp_env, "core_name", None)
    if fn is not None:
        return fn(core)
    return core or ("rust" if os.environ.get("YGO_CORE") == "rust" else "cpp")


def reality_engine(engine, core: str):
    """A ctypes `Duel.Engine` on `core`'s library with `engine`'s card data and scripts.

    The Python `Duel` driver is the oracle for both cores; the reality replay must run on the same
    one as the real env (`env_core`), or a rare card plays differently and the stream is another duel.
    Cached on `engine` (one per core), and `engine` itself is reused when it already holds the lib.
    """
    from decklight.engine.duel import Engine as DuelEngine

    if core not in REALITY_LIBS:
        raise ValueError(
            f"unknown reality core {core!r}: a seat stream is replayed on 'rust' "
            f"({REALITY_LIBS['rust'].name}) or 'cpp' ({REALITY_LIBS['cpp'].name}), the core the real "
            f"env plays on (cpp_env.default_core())")
    want = REALITY_LIBS[core].resolve()
    have = getattr(getattr(engine, "lib", None), "_name", None)
    if have and Path(have).resolve() == want:
        return engine
    cache = getattr(engine, "_reality_engines", None)
    if cache is None:
        cache = {}
        engine._reality_engines = cache
    if core not in cache:
        cache[core] = DuelEngine(lib_path=REALITY_LIBS[core], cards=engine.cards,
                                 scripts=engine._script_paths)
    return cache[core]


class SeatStream:
    """One seat's stream of a live game, replayed incrementally on its reality core.

    Holds a Python `Duel` of the true game (`config` + the env's own core responses) on the core the
    real env runs (`env_core`), an incremental form of `seat_events`: every time the source is asked
    for the stream it feeds the responses the env answered since the last call and appends what the
    seat received (its filtered messages and its own responses) to `events`. One stream per game and
    seat (`search_match` keeps them in a per-game cache), so the game is never replayed from the start
    at a decision.

    `init` is tsoj's `InitInfo` from the seat's own knowledge only: its own decklist and Extra Deck
    order, the opponent's deck/extra *sizes* (public at the start) and the duel's settings. The
    opponent's list and the seat's own pile order are never read from `config`.
    """

    def __init__(self, engine, config: DuelConfig, viewer: int, core: str = "rust") -> None:
        from decklight.engine.duel import Duel

        if core not in REALITY_LIBS:
            raise ValueError(f"unknown reality core {core!r}: use 'rust' or 'cpp' (env_core of the real env)")
        self.core = core
        self.viewer = int(viewer)
        self.config = config
        self.engine = reality_engine(engine, core)
        self.duel = Duel(self.engine, config)
        self.events: list[dict] = []
        self.seen = 0     # trace entries already turned into events
        self.prompts = 0  # responses fed to the replay (both seats)
        self.syncs = 0    # decisions this one duel was brought to
        self.duels = 1    # duels built (stays 1: a second decision reuses this stream)
        self.init = self._init()

    def _init(self) -> dict:
        """tsoj's `InitInfo` from what this seat knows before the duel (see the class docstring)."""
        from decklight.engine import constants as C

        me = self.viewer
        own = self.config.deck0 if me == 0 else self.config.deck1

        def count(location: int, player: int) -> int:
            return sum(1 for c in self.duel.query_location(player, location) if c is not None)

        extra_order = [int(c.code) for c in self.duel.query_location(me, C.LOCATION_EXTRA) if c is not None]
        c = self.config
        return {
            "player": me,
            "deck": {"name": "", "main": [int(x) for x in own.main], "extra": [int(x) for x in own.extra]},
            "extra_order": extra_order,
            "opponent_deck_size": count(C.LOCATION_DECK, 1 - me),
            "opponent_extra_size": count(C.LOCATION_EXTRA, 1 - me),
            "config": {"flags": int(c.flags), "start_lp": int(c.lp), "start_hand": int(c.hand),
                       "draw_per_turn": int(c.draw)},
        }

    def advance(self, env) -> list[dict]:
        """Bring the replay to `env`'s live decision; return this seat's stream so far."""
        from decklight.edopro.filter import filtered_message

        stop = int(env.core_responses)
        if stop < self.prompts:
            raise RuntimeError(
                f"seat stream: the env answered {stop} prompts, the replay already {self.prompts}: "
                f"these are different duels")
        responses = env.core_responses_hex
        while True:
            msg = self.duel.advance()
            for raw in self.duel.trace[self.seen:]:
                out = filtered_message(raw, self.viewer)
                if out is not None:
                    self.events.append({"msg": out.hex()})
            self.seen = len(self.duel.trace)
            if msg is None or self.prompts >= stop:
                break  # ended, or this prompt is the decision: its response is not in the stream yet
            if self.prompts >= len(responses):
                raise RuntimeError(
                    f"seat stream: the replay needs prompt {self.prompts}'s response, the env has "
                    f"{len(responses)}")
            raw = responses[self.prompts]
            raw = bytes.fromhex(raw) if isinstance(raw, str) else bytes(raw)
            self.prompts += 1
            if int(msg.player) == self.viewer:
                self.events.append({"response": raw.hex()})
            self.duel.respond(raw)
        self.syncs += 1
        self.check(env)
        return self.events

    def check(self, env) -> None:
        """The replay is in step with the real env at the live decision (else they are different duels)."""
        prompts = int(env.core_responses)
        if self.prompts != prompts:
            raise RuntimeError(
                f"seat stream out of step: replay answered {self.prompts} prompts, the env {prompts}")
        pending = self.duel.pending
        obs = env.obs_now()
        if (obs is None) != (pending is None):
            raise RuntimeError(
                f"seat stream out of step: the replay is {'pending' if pending else 'over'}, the env is "
                f"{'over' if obs is None else 'pending'} (different duels)")
        if pending is None:
            return
        if int(pending.type) != int(obs["global"][21]):
            raise RuntimeError(
                f"seat stream out of step: the replay awaits message {int(pending.type)}, the env "
                f"{int(obs['global'][21])} (different duels)")
        if int(pending.player) != int(env.player):
            raise RuntimeError(
                f"seat stream out of step: the replay's prompt is for player {int(pending.player)}, the env's "
                f"for {int(env.player)} (different duels)")

    def close(self) -> None:
        self.duel.close()


def trim_at_win(items: Sequence[dict]) -> list[dict]:
    """`items` up to and including the first WIN: the end of the game, as a seat sees it.

    The core's last batch repeats WIN and adds a hint after it; `Duel.advance` stops reading at the
    first WIN (so a replay-built seat stream ends there), while `dump_items` passes every message
    of the batch to its log. Nothing after the result is part of a game.
    """
    out: list[dict] = []
    for it in items:
        out.append(it)
        if isinstance(it, dict) and (it.get("Msg") or {}).get("type") == "WIN":
            break
    return out


def _diff_paths(a, b, path: tuple = ()) -> list[tuple]:
    """(path, a value, b value) for every field where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + (k,), a.get(k), b.get(k)))
            else:
                out += _diff_paths(a[k], b[k], path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path + ("<length>",), len(a), len(b))]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff_paths(x, y, path + (i,))
        return out
    return [] if a == b else [(path, a, b)]


# The prompt types whose opponent-card codes EDOPro's server blanks for the choosing player
# (gframe/generic_duel.cpp MSG_SELECT_CARD / MSG_SELECT_TRIBUTE / MSG_SELECT_UNSELECT_CARD).
PROMPT_CARD_LISTS = ("cards", "select_cards", "unselect_cards")
PROMPT_CARD_TYPES = ("SELECT_CARD", "SELECT_TRIBUTE", "SELECT_UNSELECT_CARD")


def _server_blanked(seat_item: dict, path: tuple, viewer: int) -> bool:
    """Is this difference one of the codes EDOPro's server zeroes for every seat?

    `gframe/generic_duel.cpp`: MSG_SET blanks its code for everyone (line 1042), and a
    SELECT_CARD/SELECT_TRIBUTE/SELECT_UNSELECT_CARD prompt blanks the code of every listed card its
    controller is not the choosing player (lines 925-960). The arbiter's filter keeps both (its bot
    has its own duel), so a seat's stream differs from its dump exactly there.
    """
    seat = seat_item.get("Msg") if isinstance(seat_item, dict) else None
    if seat is not None:
        return path == ("Msg", "code") and seat["type"] == "SET" and seat["code"] == 0
    pr = seat_item.get("Prompt") if isinstance(seat_item, dict) else None
    if pr and len(path) == 5 and path[0] == "Prompt" and path[1] == 0 and path[4] == "code" \
            and path[2] in PROMPT_CARD_LISTS and pr[0]["type"] in PROMPT_CARD_TYPES:
        card = pr[0][path[2]][path[3]]
        return card["code"] == 0 and card["con"] != viewer
    return False


def seat_dump_differences(seat: Sequence[dict], dump: Sequence[dict], viewer: int,
                          trim_win: bool = True) -> dict:
    """How a seat's observation items differ from the record dump's (shared-engine plan step 1).

    `seat_items` fills the codes EDOPro's server blanks from the seat's own card tracker
    (`seat_track.rs`), so `blanked` is expected to be all zeros now; it still classifies them
    (`_server_blanked`) so a stream from an older build, or one where the tracker lost the code,
    reports exactly what it is. Anything not classifiable is a real gap, so the caller fails on
    `unexplained`. Returns `{"length": (seat, dump) or None, "blanked": {kind: count},
    "unexplained": [{index, path, seat, dump}]}` where `blanked` counts the codes zeroed by the
    server (`Msg.code`, `Prompt card code`).
    """
    a = list(trim_at_win(seat)) if trim_win else list(seat)
    b = list(trim_at_win(dump)) if trim_win else list(dump)
    out: dict = {"length": None, "blanked": {"Msg.code": 0, "Prompt card code": 0}, "unexplained": []}
    if len(a) != len(b):
        out["length"] = (len(a), len(b))
    for i in range(min(len(a), len(b))):
        for path, x, y in _diff_paths(a[i], b[i]):
            if not _server_blanked(a[i], path, viewer):
                out["unexplained"].append({"index": i, "path": list(path), "seat": x, "dump": y})
            elif path == ("Msg", "code"):
                out["blanked"]["Msg.code"] += 1
            else:
                out["blanked"]["Prompt card code"] += 1
    return out


class BeliefWorldSource:
    """Determinizer-compatible worlds from a belief reconstruction.

    Constructor mirrors `Determinizer`'s arguments the search has at a decision:
    `engine, config (true game), me, prefix (choices so far), seen, root_obs, prefix_keys,
    opp_floating`. `env` is the live env at the decision (its core responses are the stream's
    prefix and its `core_responses` is the cut). `completion="prior"` samples the opponent's
    list from `sampler` (search/deck_prior); `"true"` uses the true list (the control only).
    """

    def __init__(self, engine, config: DuelConfig, me: int, *, env: CppEnv, prefix: Sequence[int],
                 seen: set[int], root_obs: dict, prefix_keys: Sequence[tuple[tuple[int, ...], int]],
                 bridge: BeliefBridge | None = None, completion: str = "prior", sampler=None,
                 prior_exclude: Sequence[str] = (), prior_exclude_lists: Sequence[Sequence[int]] = (),
                 prior_exclude_apply: bool = True,
                 opp_name: str = "", opp_true: tuple[list[int], list[int]] | None = None,
                 opp_floating: Sequence[int] = (), timeout: float = 120.0, rng: random.Random | None = None,
                 auto_single: bool = True, dump: tuple[list, dict] | None = None, cut: int | None = None,
                 adopt: BeliefAdopt | None = None, stand_ins: str = "vanilla",
                 rehydrate: bool = True, stop_first_fail: bool = False, stream: str = "record",
                 streams: dict | None = None, seat_stats: dict | None = None) -> None:
        self.engine = engine
        # A decision's tries succeed or fail together (the failure is in the reconstruction of the shared history,
        # not the sampled list: 27/27 failing decisions failed all 4 tries, prior and true list alike, 2026-11-22).
        # True: when the first try fails, the remaining tries are not run (None each), saving their time.
        self.stop_first_fail = bool(stop_first_fail)
        self.early_stops = 0
        self.config = config
        self.me = int(me)
        self.env = env
        self.prefix = list(prefix)
        self.seen = set(seen)
        self.root_obs = root_obs
        self.prefix_keys = [(tuple(k), int(r)) for k, r in prefix_keys]
        self.bridge = bridge
        self._own = bridge is None
        self.completion = completion
        self.sampler = sampler
        self.prior_exclude = tuple(prior_exclude)
        # Lists the prior may never pick (the gate's true opponent list, main+extra): exact picks and lists sharing
        # >= DeckPrior.NEAR_DUP of an excluded list's copies. The counter lands in the game's `seat_stats` below.
        self.prior_exclude_lists = tuple(tuple(int(c) for c in x) for x in prior_exclude_lists)
        # `False` is the positive control's flag-off arm: the picks are not filtered, so a leak still gets counted.
        # Every production caller leaves it True (the lists exist only to be excluded).
        self.prior_exclude_apply = bool(prior_exclude_apply)
        self.opp_name = opp_name
        self.opp_true = opp_true
        self.opp_floating = list(opp_floating)
        self.timeout = float(timeout)
        self.rng = rng or random.Random(0)
        self.auto_single = auto_single
        self.seconds = 0.0
        self.proposals = 0
        self.accepted = 0
        self.fallbacks = 0  # parity with the Determinizer's attributes (worlds=None per try)
        # Adopted worlds whose option list was the same multiset in another order (the root check accepted a
        # permutation and the branch candidate index goes through its seat->world map).
        self.permuted = 0
        self.reasons: dict[str, int] = {"bridge": 0, "raw": 0, "no_key": 0, "replay_error": 0, "obs_mismatch": 0,
                                        "adopt": 0, "permuted": 0}
        self._dump: tuple[list, dict] | None = dump
        self.cut = None if cut is None else int(cut)
        self._det: Determinizer | None = None
        # In-process reconstruction (adopt mode): the world is the reconstruction's own duel.
        self.adopt = adopt
        # "list": fill never-revealed hidden cards with the completion's own cards (diagnostic: the
        # leak audit's chance-level control); "vanilla" (default): the author's effect-less stand-ins,
        # which cannot change the duel (the production behaviour).
        self.stand_ins = stand_ins
        # Adopted worlds (STEER 2, 2026-11-22 02:57): after a consistent reconstruction, each of the
        # opponent's never-identified face-down cards is exchanged with a real card of the
        # completion's list that fits the same need (the stand-in goes where that card was). The
        # past is already replayed, so only the rollouts see it. `False` = the comparison arm.
        self.rehydrate = bool(rehydrate)
        self.rehydrated = 0      # face-down cards exchanged with a real list card (all worlds)
        self.stand_ins_seen = 0  # face-down stand-ins at the adopted decisions (all worlds)
        self.rehydrate_left = 0  # those left as stand-ins (no fitting hidden list card, or refused)
        self.rehydrate_problems: list[str] = []
        # Where the viewer's stream comes from (shared-engine plan step 2): "record" = the dump of the
        # full record on the Rust core (today's behaviour); "seat" = the seat's own stream, replayed
        # incrementally on the REALITY core (`SeatStream`), with `init` from seat knowledge only.
        self.stream = stream
        if stream not in ("record", "seat"):
            raise ValueError(f"stream must be 'record' or 'seat', got {stream!r}")
        # Which core's byte formats the items carry: a "seat" stream is the reality core's
        # (`env_core`), a "record" stream is always this library's Rust core (the dump). The world
        # request passes it on, so the reconstruction compares against the right message format
        # (step.rs `same_observed`: a standard-core stream lacks two things tsoj's core adds).
        self.core = env_core(env) if stream == "seat" else "rust"
        # One incremental SeatStream per seat, shared by the decision's sources (keyed by seat);
        # search_match keeps one such dict per game. `seat_stats` collects the stream counters.
        self.streams = streams
        self.seat_stats = seat_stats
        self.seat_skipped = 0  # server refresh packets (MSG_UPDATE_DATA / MSG_UPDATE_CARD) in the stream
        self.seat_misses = 0   # responses the reconstruction could not convert (as `dump_items`.misses)
        self.seat_restored: dict[str, int] = {}  # blank codes the seat's tracker filled, by kind
        self.seat_unrestorable: dict[str, int] = {}  # blank codes it could not fill (the arbiter shows them)

    # -- stream dump ---------------------------------------------------------------------
    def _stream(self) -> tuple[list, dict]:
        """The viewer's items + init, cut at the live decision (cached)."""
        if self._dump is None:
            if self.stream == "seat":
                self._dump = self._seat_dump()
            else:
                self._dump = self._record_dump()
        return self._dump

    def _seat(self) -> SeatStream:
        """This game's incremental stream for `me` (created once, reused by every decision's source)."""
        if self.adopt is None:
            raise RuntimeError(
                "stream='seat' needs the in-process reconstruction (adopt=BeliefAdopt()): seat_items "
                "lives in the Rust-core extension")
        if self.streams is None:
            self.streams = {}
        st = self.streams.get(self.me)
        if st is None:
            core = self.core
            st = SeatStream(self.engine, self.config, self.me, core=core)
            self.streams[self.me] = st
            if self.seat_stats is not None:
                self.seat_stats["seat_streams"] = self.seat_stats.get("seat_streams", 0) + 1
        return st

    def _seat_dump(self) -> tuple[list, dict]:
        """`items` + `init` from the seat's own stream only (shared-engine plan step 2)."""
        st = self._seat()
        events = st.advance(self.env)
        # The stream's bytes are the reality core's: seat_items must read its message formats.
        out = self.adopt.seat_items({"viewer": self.me, "core": st.core, "events": list(events)})
        if "fatal" in out:
            raise RuntimeError(f"belief seat items: {out['fatal']}")
        skipped = sum(int(v) for v in (out.get("skipped") or {}).values())
        misses = len(out.get("misses") or ())
        self.seat_skipped += skipped
        self.seat_misses += misses
        # Codes EDOPro's server blanks but this seat's stream showed it (`seat_track.rs`): filled,
        # and (must be empty in every game) the ones the arbiter's view shows and it could not fill.
        restored = {k: int(v) for k, v in (out.get("restored") or {}).items()}
        unrestorable = {k: int(v) for k, v in (out.get("unrestorable") or {}).items()}
        # Fields only the patched core's trailers carry (`std_msgs.rs`): filled from this seat's
        # knowledge, or left absent because a standard client cannot know them.
        filled = {k: int(v) for k, v in (out.get("filled") or {}).items()}
        unknown = {k: int(v) for k, v in (out.get("unknown") or {}).items()}
        for k, v in restored.items():
            self.seat_restored[k] = self.seat_restored.get(k, 0) + v
        for k, v in unrestorable.items():
            self.seat_unrestorable[k] = self.seat_unrestorable.get(k, 0) + v
        if self.seat_stats is not None:
            self.seat_stats["seat_skipped"] = self.seat_stats.get("seat_skipped", 0) + skipped
            self.seat_stats["seat_misses"] = self.seat_stats.get("seat_misses", 0) + misses
            self.seat_stats["seat_syncs"] = self.seat_stats.get("seat_syncs", 0) + 1
            for prefix, counts in (("seat_restored", restored), ("seat_unrestorable", unrestorable),
                                   ("seat_filled", filled), ("seat_unknown", unknown)):
                for k, v in counts.items():
                    key = f"{prefix}_{k.lower()}"
                    self.seat_stats[key] = self.seat_stats.get(key, 0) + v
        return (out["items"], st.init)

    def _record_dump(self) -> tuple[list, dict]:
        """`items` + `init` from a replay of the full record on the Rust core (the historical path)."""
        req = {"mode": "items", "record": record_json(self.config),
               "responses": [{"player": 0, "hex": h} for h in self.env.core_responses_hex],
               "viewer": self.me, "stop_after": int(self.env.core_responses)}
        if os.environ.get("YGO_BELIEF_NO_STATE") == "1":  # experiment: prompts without board snapshots
            req["with_state"] = False
        if self.adopt is not None and self.bridge is None:
            out = self.adopt.items(req)  # in-process (rust/ocgshim belief_items.rs): no bridge binary
        else:
            bridge = self.bridge or BeliefBridge()
            self.bridge = bridge
            out = bridge.call(req)
        if "fatal" in out:
            raise RuntimeError(f"belief-bridge items: {out['fatal']}")
        return (out["items"], out["init"])

    # -- one world -----------------------------------------------------------------------
    def _completion(self) -> dict | None:
        if self.completion == "true":
            if self.opp_true is None:
                raise ValueError("completion='true' needs opp_true=(main, extra)")
            return {"main": [int(c) for c in self.opp_true[0]], "extra": [int(c) for c in self.opp_true[1]]}
        # Condition the list on what the viewer knows of the opponent, as the Determinizer does: codes of its cards the
        # viewer has seen (SeenTracker) or that are public now, plus the floating codes (G2: the pick ignored them).
        d = self.sampler.pick(self.rng, self._opp_known_codes() + list(self.opp_floating),
                              frozenset(self.prior_exclude),
                              exclude_lists=self.prior_exclude_lists if self.prior_exclude_apply else ())
        self._note_excluded_pick(d)
        return {"main": [int(c) for c in d.main], "extra": [int(c) for c in d.extra]}

    def _note_excluded_pick(self, d) -> None:
        """`seat_prior_excl_exact`/`_near`: a pick that rebuilds an excluded list, or a >= 90 % near-duplicate.

        The exclusion above cannot fire on today's arms (measured max copy overlap 0.691 public / 0.492 private vs
        NEAR_DUP 0.9), so a zero counter is the expected clean reading and any non-zero voids the arm (plan §5.2).
        """
        if not self.prior_exclude_lists or self.seat_stats is None:
            return
        from collections import Counter

        from decklight.search.deck_prior import DeckPrior

        picked = Counter(int(c) for c in d.main)
        picked.update(int(c) for c in d.extra)
        near = False
        for x in self.prior_exclude_lists:
            ref = Counter(int(c) for c in x)
            if picked == ref:
                self.seat_stats["seat_prior_excl_exact"] = self.seat_stats.get("seat_prior_excl_exact", 0) + 1
                return
            shared = sum(min(n, ref[c]) for c, n in picked.items())
            if shared >= DeckPrior.NEAR_DUP * max(1, sum(ref.values())):
                near = True
        if near:
            self.seat_stats["seat_prior_excl_near"] = self.seat_stats.get("seat_prior_excl_near", 0) + 1

    def _opp_known_codes(self) -> list[int]:
        """Codes of the opponent's main/extra cards `me` knows: seen ids, or public where they lie (cached)."""
        if getattr(self, "_known", None) is None:
            from decklight.search.determinize import _is_public

            cur = self.env.cards()
            opp = 1 - self.me
            self._known = [int(cur["code"][i]) for i in range(len(cur["code"]))
                           if int(cur["player"][i]) == opp and int(cur["code"][i])
                           and (int(cur["cardid"][i]) in self.seen
                                or _is_public(int(cur["location"][i]), int(cur["position"][i]),
                                              bool(cur["is_public"][i])))]
        return self._known

    def _config(self, out: dict) -> DuelConfig:
        orders = out["deck_orders"]
        extra = out["extra_orders"]
        # An unknown Extra order comes back empty (the tracker leaves it to the creation order): use
        # the decklist as the pile order then (hidden for the opponent, and for the viewer only when
        # the stream never showed it -- `init.extra_order` covers the viewer's own).
        decks = [SimpleNamespace(main=[int(c) for c in (orders[p] or out["decks"][p][0])],
                                 extra=[int(c) for c in (extra[p] or out["decks"][p][1])])
                 for p in (0, 1)]
        # The reconstruction's creation order (setup_duel's default: sorted codes, deck then extra,
        # player 0 then 1); card ids (and so simultaneous-trigger order) follow it.
        creation = tuple((p, loc, int(code))
                         for p in (0, 1)
                         for loc, cards in ((1, out["decks"][p][0]), (0x40, out["decks"][p][1]))
                         for code in sorted(int(c) for c in cards))
        c = out["config"]
        order_ids = ()
        d, x = out.get("deck_ids") or [], out.get("extra_ids") or []
        if len(d) == 2 and len(x) == 2 and all(
                len(d[p]) == len(decks[p].main) and len(x[p]) == len(decks[p].extra) for p in (0, 1)):
            order_ids = (tuple(int(v) for v in d[0]), tuple(int(v) for v in x[0]),
                         tuple(int(v) for v in d[1]), tuple(int(v) for v in x[1]))
        forced = out.get("forced") or out
        shuffles = tuple((int(p), int(loc), tuple(int(x) for x in codes))
                         for p, loc, codes in forced.get("forced_shuffles") or ())
        return DuelConfig(decks[0], decks[1], seed=CORE_SEED[0], seed_state=CORE_SEED, shuffle=False, flags=int(c["flags"]),
                          lp=int(c["start_lp"]), hand=int(c["start_hand"]), draw=int(c["draw_per_turn"]),
                          creation=creation, order_ids=order_ids, forced_shuffles=shuffles,
                          forced_set_shuffles=tuple(tuple(int(x) for x in xs)
                                                    for xs in forced.get("forced_set_shuffles") or ()),
                          forced_coins=tuple(int(x) for x in forced.get("forced_coins") or ()),
                          forced_dice=tuple(int(x) for x in forced.get("forced_dice") or ()),
                          forced_random_selects=tuple(tuple(int(x) for x in r)
                                                      for r in forced.get("forced_random_selects") or ()))

    def _adopt_config(self, out: dict) -> DuelConfig:
        """The recipe of an adopted world: the reconstruction's decklists and duel settings.

        Only `known_codes` (the declarable pool) and `Env::clone` read it after adoption; the core
        duel is the adopted one, so no creation order / pile order / forced outcome is needed.
        """
        decks = [SimpleNamespace(main=[int(c) for c in out["decks"][p][0]],
                                 extra=[int(c) for c in out["decks"][p][1]])
                 for p in (0, 1)]
        c = out["config"]
        return DuelConfig(decks[0], decks[1], seed=CORE_SEED[0], seed_state=CORE_SEED, shuffle=False,
                          flags=int(c["flags"]), lp=int(c["start_lp"]), hand=int(c["start_hand"]),
                          draw=int(c["draw_per_turn"]))

    def _adopt_world(self, res: dict):
        """Adopt the reconstruction's duel as an env at the decision, or (None, reason)."""
        cfg = self._adopt_config(res)
        handle = int(res["handle"])
        rh = res.get("rehydrate") or {}
        self.rehydrated += int(rh.get("swapped") or 0)
        self.stand_ins_seen += int(rh.get("stand_ins") or 0)
        self.rehydrate_left += int(rh.get("left") or 0)
        for p in rh.get("problems") or ():
            if len(self.rehydrate_problems) < 20:
                self.rehydrate_problems.append(str(p))
        try:
            env = CppEnv.adopted(self.engine, cfg, self.env, handle, res["pending"], self.me,
                                 self.auto_single)
        except Exception:
            self.adopt.free_duel(handle)  # the env never took ownership
            raise
        obs = env.obs_now()
        if obs is None:
            return None, "replay_error"
        # The viewer's legal options and visible board must be the true ones (the stream fixes them). The options may
        # be listed in another order: the core enumerates effects by their creation-order id
        # (`effect_sort_id`, processor.cpp), and the reconstruction builds its cards in its own order. That order is
        # not a fact the seat can observe; accept the same multiset and carry the seat->world index map into the
        # rollouts (`window.py` branches with `world_prefix + [map[candidate]]`).
        ok, opt_map = root_obs_equal_public_unordered(self.root_obs, obs)  # seat -> world
        if not ok:
            return None, "obs_mismatch"
        if opt_map is not None and any(i != j for i, j in enumerate(opt_map)):
            self.permuted += 1
            self.reasons["permuted"] += 1
            return (cfg, [], env, None, opt_map), None
        return (cfg, [], env), None  # the identity map keeps the old world shape

    def _determinizer(self) -> Determinizer:
        if self._det is None:
            # Re-use the Determinizer's tested public replay (semantic keys, hidden opponent codes
            # masked): the world is played by meaning, not by the true game's index stream.
            self._det = Determinizer(self.engine, self.config, self.auto_single, self.me, self.prefix,
                                     self.seen, self.root_obs, self.rng, tries=1, keep_env=True,
                                     prefix_keys=self.prefix_keys, public_replay=True,
                                     opp_floating=self.opp_floating, core="rust")
        return self._det

    def replay(self, cfg: DuelConfig, trace: list | None = None):
        """The world's root env (at the decision) and its resolved prefix, or (None, reason).

        With the reconstruction's response `trace` (the production path) the world is replayed
        exactly (`CppEnv.replay_raw`): the reconstruction already chose the opponent's answers
        consistent with the viewer's stream. Without it (a bridge without the trace) the
        Determinizer's public semantic replay is used as a fallback.
        """
        env = CppEnv(self.engine, cfg, self.auto_single, core="rust")
        if trace:
            try:
                obs = env.replay_raw([h for _, h, _ in trace])
            except RuntimeError as e:
                # The reconstruction's stream is the first try; where our env cannot apply it
                # (a forced-random/shuffle subtlety the export does not carry yet), fall back to
                # the Determinizer's public semantic replay with the belief recipe.
                self.last_raw = str(e)[:300]
                self.reasons["raw"] += 1
            else:
                if obs is None:
                    return None, "replay_error"
                if not root_obs_equal(obs, self.root_obs):
                    return None, "obs_mismatch"
                return (list(env.choices), env), None
        det = self._determinizer()
        obs, resolved, reason, _stats = det._replay_public(env)  # noqa: SLF001 (same package's tested path)
        if reason is not None:
            return None, reason
        if not det._root_ok(obs):  # noqa: SLF001
            return None, "obs_mismatch"
        return (resolved, env), None

    def sample_many(self, n: int, pool=None) -> list:
        """`n` worlds (or None per try), shaped as `Determinizer.sample_many` with keep_env."""
        out = []
        t_all = time.perf_counter()
        items, init = self._stream()
        cut = len(items) if self.cut is None else self.cut
        items = list(items[:cut])
        for i in range(int(n)):
            if self.stop_first_fail and i == 1 and out[0] is None:
                self.early_stops += 1
                out.extend([None] * (int(n) - 1))
                break
            self.proposals += 1
            t0 = time.perf_counter()
            completion = self._completion()
            req = {"mode": "world", "viewer": self.me, "items": items, "init": init,
                   "cut": len(items), "completion": completion, "timeout_s": self.timeout}
            if self.adopt is not None:
                # The items' core (the reality's): only the in-process reconstruction takes it; the
                # bridge's `world` mode is the historic recipe export (a Rust-core stream only).
                req["core"] = self.core
            if self.stand_ins != "vanilla":
                req["stand_ins"] = self.stand_ins
            _assert_no_leak(req)
            if self.adopt is not None:
                # In-process: the reconstruction returns the duel it built (no replay of its stream).
                req = dict(req, rehydrate=bool(self.rehydrate))
                res = self.adopt.world(req)
                if not res.get("ok"):
                    self.reasons["adopt"] = self.reasons.get("adopt", 0) + 1
                    self.last_error = (res.get("error") or "")[:400]
                    self.last_raw = self.last_error
                    out.append(None)
                    continue
                got, reason = self._adopt_world(res)
                if got is None:
                    self.reasons[reason] = self.reasons.get(reason, 0) + 1
                    self.last_raw = reason
                    out.append(None)
                    continue
                self.accepted += 1
                out.append(got)
                continue
            res = self.bridge.call(req)
            if "fatal" in res:
                raise RuntimeError(f"belief-bridge world: {res['fatal']}")
            if not res.get("ok"):
                self.reasons["bridge"] += 1
                self.last_error = (res.get("error") or "")[:400]
                out.append(None)
                continue
            cfg = self._config(res)
            got, reason = self.replay(cfg, res.get("trace"))
            if got is None:
                if reason != "raw":
                    self.reasons[reason] = self.reasons.get(reason, 0) + 1
                out.append(None)
                continue
            resolved, env = got
            self.accepted += 1
            out.append((cfg, resolved, env))
        self.seconds += time.perf_counter() - t_all
        return out


def sampler_for(spec: str, engine):
    """`deck_prior` sampler from a spec (`mycard:prior=...;decks/gauntlet`)."""
    from decklight.search.deck_prior import build_sampler, parse_sampler

    _, _ = parse_sampler(spec)
    return build_sampler(spec, engine.cards)


def close(bridge: BeliefBridge | None) -> None:
    if bridge is not None:
        bridge.close()
