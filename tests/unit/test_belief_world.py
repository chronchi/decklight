"""A belief-replay world reaches the decision on the Rust core, with the true game's legal keys.

Step 4 of docs/briefs/wsp-belief-search.md. The game is generated here (two gauntlet decks, the
first legal option each step), the stream is dumped from our env's own core responses, and the
reconstruction is completed with the true opponent list (the control; the MyCard sampler is the
production path). < 60 s on the laptop (`taskset -c 0-1`).

    YGO_CORE=rust PYTHONPATH=src .venv/bin/python -m pytest tests/unit/test_belief_world.py -q
"""

from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

_prev_core = os.environ.get("YGO_CORE")
os.environ["YGO_CORE"] = "rust"  # only around the decklight import that binds the core (see finally)

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    from decklight.engine.cpp_env import CppEnv  # noqa: E402
    from decklight.engine.duel import DuelConfig, Engine  # noqa: E402
    from decklight.decks import load_ydk  # noqa: E402
    from decklight.engine import constants as C  # noqa: E402
    from decklight.search.belief_world import _assert_no_leak, belief_root, bridge_path as _bridge_path  # noqa: E402
    from decklight.search.determinize import (  # noqa: E402
        SeenTracker, key_rank_of_choice, option_key,
    )
finally:
    # Do not leak the Rust default into every later test of this xdist worker (and its subprocesses).
    if _prev_core is None:
        os.environ.pop("YGO_CORE", None)
    else:
        os.environ["YGO_CORE"] = _prev_core


def bridge_path():
    """The belief-bridge is a developer cross-check (a separate Rust build); a checkout without it skips these tests."""
    try:
        return _bridge_path()
    except RuntimeError as e:
        pytest.skip(str(e))

# tsoj's reconstruction (in-process and the bridge subprocess) reads its card DB and scripts from
# `$YGO_ROOT/external`. `BeliefAdopt` sets it; `BeliefBridge` otherwise falls back to a hardcoded
# /tmp path (belief_world.py:199) and every dump fails "deck order ... does not match the deck list".
os.environ.setdefault("YGO_ROOT", str(belief_root()))

G1 = "BestowedDragon"
G2 = "BestowedDragon2"


@pytest.fixture(scope="module")
def game():
    """(engine, cfg, target decision) of a deterministic short game."""
    eng = Engine()
    cfg = DuelConfig(load_ydk(ROOT / "decks/gauntlet" / f"{G1}.ydk"),
                     load_ydk(ROOT / "decks/gauntlet" / f"{G2}.ydk"), seed=4242)
    env = CppEnv(eng, cfg, True, core="rust")  # these fixtures clone: Rust core only
    obs = env.reset()
    tr = SeenTracker(0)
    tr.update(env)
    keys, prefix = [], []
    target = None
    prev_cr = -1
    vp = 0  # the searcher's prompt ordinal in its own stream (opponent prompts are not in it)
    for k in range(500):
        if obs is None:
            break
        cr = int(env.core_responses)
        first = cr > prev_cr
        prev_cr = cr
        legal = np.flatnonzero(obs["action_mask"].astype(bool))
        mine = int(env.player) == 0
        if first and mine:
            vp += 1
        if mine and int(env.turn) >= 1 and len(legal) >= 2 and first and target is None:
            target = {"k": k, "ordinal": cr, "vp": vp - 1, "prefix": list(prefix), "keys": list(keys),
                      "seen": set(tr.seen), "floating": list(tr.floating), "obs": obs,
                      "env": env.clone()}
        c = int(legal[0])
        keys.append(key_rank_of_choice(obs, c))
        prefix.append(c)
        obs = env.step(c)
        tr.update(env)
    if target is None:
        pytest.skip("no searcher decision with 2+ options from turn 2 in the generated game")
    target["ended"] = obs is None
    target["final_responses"] = list(env.core_responses_hex)  # the whole game, for the end-of-game check
    return eng, cfg, target


def test_belief_world_reaches_the_decision(game):
    eng, cfg, t = game
    import decklight.engine.cpp_env as _ce
    # The guard is about the module this test loads, not the process default: under `-n 4` another
    # test file may already have bound the C++ extension first (the module-level YGO_CORE then comes
    # too late), and `CppEnv(core="rust")` still resolves the Rust one.
    rust_mod = _ce.module("rust")
    assert rust_mod.__name__.endswith("_ygoenv_rs"), (
        f"the test needs the Rust core extension, got {rust_mod.__name__}: build it with "
        f"YGO_CORE=rust scripts/dev/build_rust_core.sh, then YGO_CORE=rust scripts/dev/build_ext.sh")
    bridge = bridge_path()
    from decklight.search.belief_world import BeliefBridge, BeliefWorldSource

    b = BeliefBridge(bridge)
    try:
        # the leak invariant: the reconstruction must refuse the true seed / deck orders
        with pytest.raises(AssertionError):
            _assert_no_leak({"mode": "world", "viewer": 0, "items": [], "init": {}, "cut": 0, "seed": 1})
        dump = b.call({"mode": "items", "record": _record(cfg), "viewer": 0,
                       "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                       "stop_after": t["ordinal"]})
        assert "fatal" not in dump, dump
        items, init = dump["items"], dump["init"]
        # the cut: the item index of the target prompt + 1
        n, cut = 0, None
        for i, it in enumerate(items):
            if "Prompt" in it:
                if n == t["vp"]:
                    cut = i + 1
                    break
                n += 1
        assert cut is not None
        src = BeliefWorldSource(
            eng, cfg, 0, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
            prefix_keys=t["keys"], bridge=b, completion="true",
            opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)), opp_floating=t["floating"],
            dump=(items, init), cut=cut)
        got = src.sample_many(1)
        assert got and got[0] is not None, f"no world: {src.reasons} {getattr(src, 'last_error', '')}"
        _cfg, _resolved, world = got[0]
        obs = world.obs_now()
        assert obs is not None, "the world ended before the decision"
        true_legal = [option_key(t["obs"]["actions"][i]) for i in np.flatnonzero(t["obs"]["action_mask"])]
        world_legal = [option_key(obs["actions"][i]) for i in np.flatnonzero(obs["action_mask"])]
        assert sorted(world_legal) == sorted(true_legal), (
            f"legal keys differ ({len(world_legal)} vs {len(true_legal)})")
    finally:
        b.close()


def test_belief_adopt_steps_forward(game):
    """The adopted world is the viewer's observation exactly, and it steps forward (wsp: adopt)."""
    eng, cfg, t = game
    from decklight.search.belief_world import BeliefAdopt, BeliefBridge, BeliefWorldSource
    from decklight.search.determinize import root_obs_equal_public

    b = BeliefBridge(bridge_path())
    try:
        dump = b.call({"mode": "items", "record": _record(cfg), "viewer": 0,
                       "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                       "stop_after": t["ordinal"]})
        assert "fatal" not in dump, dump
        items, init = dump["items"], dump["init"]
        n, cut = 0, None
        for i, it in enumerate(items):
            if "Prompt" in it:
                if n == t["vp"]:
                    cut = i + 1
                    break
                n += 1
        assert cut is not None
        adopt = BeliefAdopt()
        src = BeliefWorldSource(
            eng, cfg, 0, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
            prefix_keys=t["keys"], bridge=b, completion="true",
            opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)), opp_floating=t["floating"],
            dump=(items, init), cut=cut, adopt=adopt)
        got = src.sample_many(1)
        assert got and got[0] is not None, f"no adopted world: {src.reasons} {getattr(src, 'last_raw', '')}"
        _cfg, prefix, world = got[0][0], got[0][1], got[0][2]  # (cfg, prefix, env[, root seed, option map])
        assert prefix == []
        obs = world.obs_now()
        assert obs is not None, "the adopted duel ended before the decision"
        assert root_obs_equal_public(obs, t["obs"]), "the adopted world's viewer observation differs"
        # search branches clone the world (Rust core, YGO_SEARCH_CLONE): two clones of the adopted
        # env see the original's decision and play the same line identically
        ca, cb = world.clone(), world.clone()
        oa, ob = ca.obs_now(), cb.obs_now()
        assert oa is not None and root_obs_equal_public(oa, obs), "the clone's observation differs"
        for _ in range(12):
            if oa is None or ob is None:
                assert oa is None and ob is None, "one clone ended, the other did not"
                break
            la = np.flatnonzero(oa["action_mask"].astype(bool))
            assert list(la) == list(np.flatnonzero(ob["action_mask"].astype(bool))), "clones diverged"
            oa, ob = ca.step(int(la[0])), cb.step(int(la[0]))
        obs = world.obs_now()
        # step forward: 20 plies of the first legal option (the world must play on, not stall)
        steps = 0
        while steps < 20 and obs is not None:
            legal = np.flatnonzero(obs["action_mask"].astype(bool))
            assert len(legal), "a decision with no legal option"
            obs = world.step(int(legal[0]))
            steps += 1
        assert steps == 20 or obs is None
        assert world.decisions >= steps
    finally:
        b.close()


@pytest.fixture(scope="module")
def late(game):
    """A fixture decision deep enough for the book to carry real history: the first searcher decision on
    turn 3+ with a non-empty history window (the game fixture's first decision has none)."""
    eng, cfg, _t = game
    env = CppEnv(eng, cfg, True, core="rust")  # these fixtures clone: Rust core only
    obs = env.reset()
    tr = SeenTracker(0)
    tr.update(env)
    keys, prefix = [], []
    prev_cr, target = -1, None
    for _k in range(2000):
        if obs is None:
            break
        cr = int(env.core_responses)
        first = cr > prev_cr
        prev_cr = cr
        legal = np.flatnonzero(obs["action_mask"].astype(bool))
        if not len(legal):
            break
        mine = int(env.player) == 0
        if (target is None and mine and first and len(legal) >= 2 and int(env.turn) >= 3
                and env.history_len() > 0):
            target = {"ordinal": cr, "prefix": list(prefix), "keys": list(keys),
                      "seen": set(tr.seen), "floating": list(tr.floating), "obs": obs,
                      "env": env.clone()}
        c = int(legal[0])
        keys.append(key_rank_of_choice(obs, c))
        prefix.append(c)
        obs = env.step(c)
        tr.update(env)
    assert target is not None, "the fixture game has no turn-3 searcher decision with a history window"
    return eng, cfg, target


class _BookOnly:
    """An env handed to `CppEnv.adopted` as its viewer book only (or raw book bytes).

    That is exactly what a reality env on the C++ core provides: the other module's `Env` type cannot
    be passed to this module, so its `viewer_book()` bytes cross the boundary instead (shared-engine
    plan step 2 C). Everything else delegates to the wrapped env, so the world source's other reads
    (cards, responses) see the real one.
    """

    def __init__(self, source, core: str = "cpp") -> None:
        self._source, self.core = source, core

    def viewer_book(self) -> bytes:
        src = self._source
        return src.viewer_book() if hasattr(src, "viewer_book") else src

    def __getattr__(self, name):
        return getattr(self._source, name)


def _dump_at(cfg, t):
    """`(items, init, cut)` of the reconstruction's stream at the target decision `t` (in-process).

    The stream is stopped at the target's core response (`stop_after`), so its end is the cut: the
    reconstruction stops before the viewer's prompt there (a prompt-ordinal cut is only the same thing
    at the game's first decision)."""
    from decklight.search.belief_world import BeliefAdopt

    out = BeliefAdopt().items({"mode": "items", "record": _record(cfg), "viewer": 0,
                               "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                               "stop_after": t["ordinal"], "with_state": False})
    assert "fatal" not in out, out
    items, init = out["items"], out["init"]
    assert items and "Prompt" in items[-1], "the stream does not end at the target decision"
    return items, init, len(items)


def _adopt_world(eng, cfg, t, dump, cut, source):
    """A world adopted from `source` (an env object or `_BookOnly`) at the target decision `t`."""
    from decklight.search.belief_world import BeliefAdopt, BeliefWorldSource

    src = BeliefWorldSource(
        eng, cfg, 0, env=source, prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
        prefix_keys=t["keys"], completion="true",
        opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)), opp_floating=t["floating"],
        dump=dump, cut=cut, adopt=BeliefAdopt())
    got = src.sample_many(1)
    assert got and got[0] is not None, f"no adopted world: {src.reasons} {getattr(src, 'last_raw', '')}"
    return got[0][2]


def _assert_same_decision(a, b, steps: int = 0) -> None:
    """`a` and `b` see the same decision (every obs array but the critic's `priv_code`), then play
    `steps` plies of the first legal option identically."""
    oa, ob = a.obs_now(), b.obs_now()
    assert oa is not None and ob is not None, "one world ended at the target decision"

    def legal(o):
        return sorted(option_key(o["actions"][i]) for i in np.flatnonzero(o["action_mask"]))

    assert legal(oa) == legal(ob), "the worlds' legal options differ"
    differ = sorted(k for k in oa if k != "priv_code" and not np.array_equal(oa[k], ob[k]))
    assert set(oa) == set(ob) and not differ, f"the worlds' observations differ ({differ})"
    plies = 0
    while plies < steps and oa is not None and ob is not None:
        la = np.flatnonzero(oa["action_mask"].astype(bool))
        lb = np.flatnonzero(ob["action_mask"].astype(bool))
        assert list(la) == list(lb), f"the worlds diverged at ply {plies}"
        c = int(la[0])
        oa, ob = a.step(c), b.step(c)
        plies += 1
        assert (oa is None) == (ob is None), f"one world ended at ply {plies}, the other did not"
        if oa is not None:
            differ = sorted(k for k in oa if k != "priv_code" and not np.array_equal(oa[k], ob[k]))
            assert not differ, f"the worlds' obs differ at ply {plies} ({differ})"
    assert plies == steps or oa is None, f"only {plies} plies compared"


def test_viewer_book_adopts_the_same_world(late):
    """A world adopted from `viewer_book()` bytes is the world adopted from the env object.

    A reality env on the C++ core can only cross the module boundary as bytes (shared-engine step 2 C);
    a book-only source makes that path visible on the fixture's Rust env, at a decided game (history
    window, public events and hand knowledge all non-empty). What the book carries must come out
    identical: the two worlds' own `viewer_book()` bytes are equal, and so is every observation array
    the viewer sees. The adopted world's own book adopts again (decode -> encode -> decode): its bytes
    are the first world's except the prompt ordinal, which adoption always advances by one.
    """
    eng, cfg, t = late
    assert t["env"].history_len() > 0, "the fixture decision has an empty history window: nothing tested"
    items, init, cut = _dump_at(cfg, t)
    book = t["env"].viewer_book()
    assert len(book) > 12 and book == t["env"].viewer_book(), "viewer_book() is not deterministic"
    w_env = _adopt_world(eng, cfg, t, (items, init), cut, t["env"])
    w_book = _adopt_world(eng, cfg, t, (items, init), cut, _BookOnly(t["env"]))
    # The book is exactly the state the env-object path copies: byte for byte, dec_seq included.
    assert w_env.viewer_book() == w_book.viewer_book(), "the book path's bookkeeping differs from the env path's"
    _assert_same_decision(w_env.clone(), w_book)
    # decode -> encode -> decode: the book of an adopted world adopts the same bookkeeping again.
    w_rt = _adopt_world(eng, cfg, t, (items, init), cut, _BookOnly(w_book))
    b1, b3 = w_book.viewer_book(), w_rt.viewer_book()
    assert b3[:-8] == b1[:-8], "the round trip changed the bookkeeping"
    assert struct.unpack("<q", b3[-8:])[0] == struct.unpack("<q", b1[-8:])[0] + 1, (
        "adoption did not advance the prompt ordinal by exactly one")
    _assert_same_decision(w_book, w_rt)
    # 20 plies on the book-adopted world: a complete world, identical to its clone (the env path's own
    # check in test_belief_adopt_steps_forward). Two ADOPTED worlds cannot be compared ply by ply: the
    # reconstruction draws each proposal's hidden fill from a per-world seed, so the worlds legitimately
    # differ in unobservable state from the next decision on.
    _assert_same_decision(w_book.clone(), w_book, steps=20)


def test_viewer_book_rejects_a_corrupted_book(game):
    """A wrong magic, a short header or a truncated body raises with a clear message (not a misread)."""
    eng, cfg, t = game

    book = t["env"].viewer_book()
    assert len(book) > 40
    with pytest.raises(RuntimeError, match="magic"):
        CppEnv.adopted(eng, cfg, _BookOnly(bytes([book[0] ^ 0xFF]) + book[1:]), 0, "00", 0)
    with pytest.raises(RuntimeError, match="too short"):
        CppEnv.adopted(eng, cfg, _BookOnly(book[:10]), 0, "00", 0)
    with pytest.raises(RuntimeError, match="truncated"):
        CppEnv.adopted(eng, cfg, _BookOnly(book[:-5]), 0, "00", 0)
    # a valid book with no reconstruction handle: the guard is still the clear one, not a crash
    with pytest.raises(RuntimeError, match="null duel handle"):
        CppEnv.adopted(eng, cfg, _BookOnly(book), 0, "0000", 0)


def _leak_targets(eng, max_games: int = 12, want: int = 6) -> list[dict]:
    """Viewer decisions where the opponent has a face-down card the viewer never knew, and the
    viewer's own env holds the opponent's private decision that played it (the leak path: a copy of
    that row would carry the true card code to the world's other seat)."""
    return _face_down_targets(eng, max_games, want, require_private_row=True)


def _face_down_targets(eng, max_games: int = 12, want: int = 6,
                       require_private_row: bool = True) -> list[dict]:
    """Viewer decisions where the opponent has a face-down MZONE/SZONE card the viewer never knew.

    Such a card is a stand-in in the reconstruction (its identity was never revealed). With
    `require_private_row` the viewer's env must also hold the opponent's private decision that
    played it (the leak path choices of `_leak_targets`)."""
    me = 0
    opp = 1
    out: list[dict] = []
    for gi in range(max_games):
        cfg = DuelConfig(load_ydk(ROOT / "decks/gauntlet" / f"{G1}.ydk"),
                         load_ydk(ROOT / "decks/gauntlet" / f"{G2}.ydk"), seed=4242 + gi)
        env = CppEnv(eng, cfg, True, core="rust")  # these fixtures clone: Rust core only
        obs = env.reset()
        tr = SeenTracker(me)
        tr.update(env)
        was_known: set[int] = set()
        prefix: list[int] = []
        keys: list = []
        found_here = 0
        for _ in range(400):
            if obs is None:
                break
            cs = env.cards()
            floating = {int(x) for x in env.hand_floating(opp)}
            down: list[tuple[int, int, int, int]] = []
            for j in range(len(cs["code"])):
                p, loc = int(cs["player"][j]), int(cs["location"][j])
                code, pos, cid = int(cs["code"][j]), int(cs["position"][j]), int(cs["cardid"][j])
                if p == opp and loc == C.LOCATION_HAND and (bool(cs["known"][j]) or code in floating):
                    was_known.add(cid)
                if (p == opp and loc in (C.LOCATION_MZONE, C.LOCATION_SZONE) and pos & C.POS_FACEDOWN
                        and cid not in was_known):
                    down.append((loc, int(cs["sequence"][j]), code, cid))
            if down and int(env.player) == me and int(obs["global"][2]) >= 2 and int(obs["action_mask"].sum()) >= 2:
                hlog = env.history_log()
                picked = [
                    (loc, seq, code) for loc, seq, code, _cid in down
                    # never seen publicly, but present in a private row of the other seat
                    if all(int(r[2]) != code for r in hlog if int(r[13]))
                    and any(int(r[2]) == code for r in hlog if int(r[10]) == opp and not int(r[13]))
                ]
                if picked or not require_private_row:
                    out.append({"cfg": cfg, "env": env.clone(), "obs": obs, "prefix": list(prefix),
                                "keys": list(keys), "seen": set(tr.seen), "floating": list(tr.floating),
                                "ordinal": int(env.core_responses), "codes": [c for *_, c in picked],
                                "down": list(down), "me": me})
                    found_here += 1
                    if len(out) >= want or found_here >= 2:
                        break
            legal = np.flatnonzero(obs["action_mask"].astype(bool))
            if not len(legal):
                break
            c = int(legal[0])
            keys.append(key_rank_of_choice(obs, c))
            prefix.append(c)
            obs = env.step(c)
            tr.update(env)
        if len(out) >= want:
            break
    return out


def test_belief_adopt_does_not_leak_the_opponents_private_rows():
    """An adopted world may fill the other seat's observation (rollouts): no copied row may carry
    the real opponent's private card codes (wsp leak fix)."""
    eng = Engine()
    targets = _leak_targets(eng)
    assert targets, "no decision with a never-known face-down opponent card in the generated games"
    from decklight.search.belief_world import BeliefAdopt, BeliefBridge, BeliefWorldSource

    b = BeliefBridge(bridge_path())
    adopt = BeliefAdopt()
    built = 0
    try:
        for t in targets:
            cfg, me = t["cfg"], t["me"]
            opp = 1 - me
            # the leak path is real in the viewer's env: the other seat's private row carries the code
            hsrc = t["env"].history_log()
            assert any(int(r[10]) != me and not int(r[13]) and int(r[2]) in t["codes"] for r in hsrc)
            true_deck = cfg.deck1 if me == 0 else cfg.deck0
            dump = b.call({"mode": "items", "record": _record(cfg), "viewer": me,
                           "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                           "stop_after": t["ordinal"]})
            assert "fatal" not in dump, dump
            items, init = dump["items"], dump["init"]
            src = BeliefWorldSource(
                eng, cfg, me, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
                prefix_keys=t["keys"], bridge=b, completion="true",
                opp_true=(list(true_deck.main), list(true_deck.extra)), opp_floating=t["floating"],
                dump=(items, init), cut=len(items), adopt=adopt)
            got = [w for w in src.sample_many(1) if w is not None]
            if not got:
                continue  # a divergent reconstruction (the known one-game issue); try another target
            world = got[0][2]
            built += 1
            # (1) the copied history itself: the other seat's private rows have no code columns
            hlog = world.history_log()
            bad = [(int(r[0]), int(r[2])) for r in hlog
                   if int(r[10]) != me and not int(r[13]) and int(r[2]) != 0]
            assert not bad, f"copied private rows keep their codes: {bad}"
            # (2) the other seat's observation, exactly how a rollout fills it
            oo = world.observe_as(opp)
            for window in ("history", "hist_long", "obs_history"):
                rows = oo[window]
                mask = oo[f"{window}_mask"].astype(bool)
                codes = {int(r[2]) for r, m in zip(rows, mask) if m}
                hit = codes & set(t["codes"])
                assert not hit, f"{window} carries a true Set code the viewer never saw: {hit}"
            # (3) the knowledge memory: the viewer's own known/floating slots only (a card it never
            # knew is not among them)
            for fn in ("hand_floating", "hand_maybe"):
                assert not (set(getattr(world, fn)(opp)) & set(t["codes"])), (
                    f"{fn} carries a true hidden card the viewer never knew")
            break
    finally:
        b.close()
    assert built == 1, "no target decision produced an adopted world"


def _fits_set(cd, loc: int, seq: int) -> bool:
    """A card that can be that face-down zone card: Set S/T (a Field Spell only in the field slot,
    SZONE seq 5) or a main-deck monster Set in a monster zone."""
    t = int(cd.type)
    if loc == C.LOCATION_SZONE:
        if seq == 5:  # the field zone's slot
            return bool(t & C.TYPE_SPELL) and bool(t & C.TYPE_FIELD)
        if t & C.TYPE_MONSTER:
            return False  # (EFFECT_MONSTER_SSET monsters are rare; the gauntlet sets S/T)
        return bool(t & (C.TYPE_SPELL | C.TYPE_TRAP)) and not (t & C.TYPE_FIELD)
    extra = C.TYPE_FUSION | C.TYPE_SYNCHRO | C.TYPE_XYZ | C.TYPE_LINK
    return bool(t & C.TYPE_MONSTER) and not (t & extra)


def test_belief_adopt_rehydrates_never_seen_set_cards():
    """STEER 2: after the consistent reconstruction, an adopted world exchanges each opponent
    face-down card the viewer never identified with a real card of the completion's list that fits
    the same need; the stand-in goes where that card was. The viewer's observation is unchanged."""
    import random

    from decklight.search.belief_world import BeliefAdopt, BeliefBridge, BeliefWorldSource
    from decklight.search.determinize import root_obs_equal_public

    eng = Engine()
    targets = _face_down_targets(eng, want=3, require_private_row=False)
    assert targets, "no viewer decision with a never-known face-down opponent card in the games"
    b = BeliefBridge(bridge_path())
    adopt = BeliefAdopt()
    built = 0
    checked = 0   # zone cards that were exchanged
    try:
        for t in targets:
            cfg, me = t["cfg"], t["me"]
            opp = 1 - me
            true_deck = cfg.deck1 if me == 0 else cfg.deck0
            true_main = {int(c) for c in true_deck.main}
            dump = b.call({"mode": "items", "record": _record(cfg), "viewer": me,
                           "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
                           "stop_after": t["ordinal"]})
            assert "fatal" not in dump, dump
            items, init = dump["items"], dump["init"]

            def world(rehydrate: bool):
                src = BeliefWorldSource(
                    eng, cfg, me, env=t["env"], prefix=t["prefix"], seen=t["seen"], root_obs=t["obs"],
                    prefix_keys=t["keys"], bridge=b, completion="true",
                    opp_true=(list(true_deck.main), list(true_deck.extra)), opp_floating=t["floating"],
                    dump=(items, init), cut=len(items), adopt=adopt, rehydrate=rehydrate,
                    rng=random.Random(f"reh:{rehydrate}"))
                got = [w for w in src.sample_many(1) if w is not None]
                return src, (got[0][2] if got else None)

            src0, w0 = world(False)
            if w0 is None:
                continue  # a divergent reconstruction; try another target
            src1, w1 = world(True)
            if w1 is None:
                continue
            built += 1
            assert src0.rehydrated == 0, "rehydrate=False must leave the stand-ins alone"
            assert src1.stand_ins_seen >= 1, "the world has no opponent stand-in to exchange"
            # (1) each exchanged zone holds a real card of the true list that fits, and the stand-in
            #     left the zone for the opponent's hand/deck
            cs0, cs1 = w0.cards(), w1.cards()

            def row(cs, loc: int, seq: int) -> int:
                js = [j for j in range(len(cs["code"]))
                      if int(cs["player"][j]) == opp and int(cs["location"][j]) == loc
                      and int(cs["sequence"][j]) == seq]
                assert len(js) == 1, f"no single card at ({loc}, {seq})"
                return js[0]

            for loc, seq, _code, _cid in t["down"]:
                j0, j1 = row(cs0, loc, seq), row(cs1, loc, seq)
                c0, id0 = int(cs0["code"][j0]), int(cs0["cardid"][j0])
                c1 = int(cs1["code"][j1])
                if c1 == c0:
                    continue  # no fitting hidden list card for this one (left as a stand-in)
                checked += 1
                assert c1 in true_main, f"the zone holds {c1}, not a card of the completion's list"
                assert _fits_set(eng.cards[c1], loc, seq), (
                    f"the zone card {c1} does not fit a Set card at ({loc}, {seq})")
                where = [int(cs1["location"][j]) for j in range(len(cs1["cardid"])) if int(cs1["cardid"][j]) == id0]
                assert where, "the stand-in card vanished from the world"
                assert where[0] in (C.LOCATION_HAND, C.LOCATION_DECK), (
                    f"the stand-in went to location {where[0]}, not a hidden pile")
                moved = [int(cs1["code"][j]) for j in range(len(cs1["cardid"])) if int(cs1["cardid"][j]) == id0]
                assert moved[0] == c0, "the stand-in's own code changed"
            assert src1.rehydrated >= checked, (src1.rehydrated, checked, src1.rehydrate_problems)
            assert checked >= 1, f"no zone card exchanged: {src1.rehydrate_problems}"
            # (2) the viewer's observation is still the true one (legal keys + visible board)
            assert root_obs_equal_public(w1.obs_now(), t["obs"]), "rehydration changed the viewer's obs"
            if checked:
                break
    finally:
        b.close()
    assert built == 1, "no target decision produced an adopted world"
    assert checked >= 1, "no face-down card was rehydrated"


def _record(cfg) -> dict:
    from decklight.engine.duel import seed_words
    from decklight.search.belief_world import core_deck_order

    return {
        "decks": [{"name": "", "main": list(cfg.deck0.main), "extra": list(cfg.deck0.extra)},
                  {"name": "", "main": list(cfg.deck1.main), "extra": list(cfg.deck1.extra)}],
        "seed": int(cfg.seed),
        "core_seed": [int(w) for w in seed_words(cfg.seed)],
        "deck_orders": [core_deck_order(cfg.main_of(0)), core_deck_order(cfg.main_of(1))],
        "config": {"flags": int(cfg.flags), "start_lp": int(cfg.lp), "start_hand": int(cfg.hand),
                   "draw_per_turn": int(cfg.draw)},
        "responses": [], "result": {}, "agents": [],
    }


def test_in_process_items_equal_the_bridge(game):
    """`BeliefAdopt.items` (rust/ocgshim belief_items.rs) returns the bridge's stream exactly.

    The in-process dump is what search_match --world belief-adopt uses, so a box needs one Rust
    build; the bridge stays the reference it was ported from.
    """
    _eng, cfg, t = game
    from decklight.search.belief_world import BeliefAdopt, BeliefBridge

    req = {"mode": "items", "record": _record(cfg), "viewer": 0,
           "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
           "stop_after": t["ordinal"]}
    got = BeliefAdopt().items(req)
    assert "fatal" not in got, got
    assert got["items"], "empty stream"
    b = BeliefBridge(bridge_path())
    try:
        ref = b.call(req)
    finally:
        b.close()
    assert got.pop("misses") == []  # every recorded response converted and encoded back to its bytes
    assert got == ref


def test_stop_first_fail_skips_the_other_tries():
    """stop_first_fail: a failed first reconstruction ends the decision's tries (None each, one proposal)."""
    from decklight.search.belief_world import BeliefWorldSource

    class _Failing:
        calls = 0

        def world(self, req):
            _Failing.calls += 1
            return {"ok": False, "error": "divergence at item 1"}

    def make(stop):
        return BeliefWorldSource(None, None, 0, env=None, prefix=[], seen=set(), root_obs={}, prefix_keys=[],
                                 completion="true", opp_true=([1], []), dump=([], {}), adopt=_Failing(),
                                 stop_first_fail=stop)

    src = make(True)
    assert src.sample_many(4) == [None] * 4
    assert (src.proposals, _Failing.calls, src.early_stops) == (1, 1, 1)
    _Failing.calls = 0
    src = make(False)
    assert src.sample_many(4) == [None] * 4
    assert (src.proposals, _Failing.calls, src.early_stops) == (4, 4, 0)


def test_items_without_state_drop_only_the_snapshots(game):
    """`with_state: false` (the stream a room client has: no local duel) keeps every item and blanks only the
    prompts' board snapshots (shared-engine plan step 1; the reconstruction served the same decisions without them)."""
    _eng, cfg, t = game
    from decklight.search.belief_world import BeliefAdopt

    req = {"mode": "items", "record": _record(cfg), "viewer": 0,
           "responses": [{"player": 0, "hex": h} for h in t["env"].core_responses_hex],
           "stop_after": t["ordinal"]}
    full = BeliefAdopt().items(req)["items"]
    bare = BeliefAdopt().items(dict(req, with_state=False))["items"]
    assert len(full) == len(bare)
    n_state = 0
    for a, b in zip(full, bare):
        if "Prompt" in a:
            n_state += a["Prompt"][1] is not None
            assert b["Prompt"] == [a["Prompt"][0], None]
        else:
            assert a == b
    assert n_state > 0, "the full stream carried no snapshots: nothing was tested"


@pytest.fixture(scope="module")
def rust_engine(game):
    """The Rust core's `Duel` driver, sharing the game fixture's card data (the seat replay's core)."""
    eng, _cfg, _t = game
    from decklight.engine.duel import Engine as _Engine

    return _Engine(lib_path=ROOT / "build/rust/libocgcore_rs.so", cards=eng.cards,
                   scripts=eng._script_paths)


def _seat_items(engine, cfg, responses, viewer, stop_after):
    from decklight.search.belief_world import BeliefAdopt, seat_events

    events = seat_events(engine, cfg, responses, viewer, stop_after)
    got = BeliefAdopt().seat_items({"viewer": viewer, "events": events})
    assert "fatal" not in got, got
    return got


def _dump_items(cfg, responses, viewer, stop_after):
    from decklight.search.belief_world import BeliefAdopt

    req = {"mode": "items", "record": _record(cfg), "viewer": viewer,
           "responses": [{"player": 0, "hex": h} for h in responses], "with_state": False}
    if stop_after is not None:
        req["stop_after"] = stop_after
    out = BeliefAdopt().items(req)
    assert "fatal" not in out, out
    return out


@pytest.mark.parametrize("viewer", [0, 1])
def test_seat_items_equal_the_record_at_the_decision(game, rust_engine, viewer):
    """The seat's stream rebuilds the record dump's items at a decision (shared-engine plan step 1).

    Strict equality: up to this cut the game has no MSG_SET and no card-selection prompt listing an
    opponent's card, the only places the server blanks a code (`seat_dump_differences`); the
    end-of-game test covers a stream that has them.
    """
    _eng, cfg, t = game
    responses = t["env"].core_responses_hex
    seat = _seat_items(rust_engine, cfg, responses, viewer, t["ordinal"])
    dump = _dump_items(cfg, responses, viewer, t["ordinal"])
    assert seat["misses"] == []
    assert seat["items"] == dump["items"]


@pytest.mark.parametrize("viewer", [0, 1])
def test_seat_items_match_the_record_to_the_end_of_the_game(game, rust_engine, viewer):
    """At the end of the game, the seat's items are the record dump's, code for code.

    EDOPro's server blanks some codes (MSG_SET's for every seat, and a card-selection prompt's
    opponent cards); a room client knows them from its own stream, so `seat_items` fills them back
    (`restored`). Nothing may be left blank that the record shows (`unrestorable` empty) and no
    field may differ (`unexplained` empty): shared-engine plan step 2, part D.
    """
    from decklight.search.belief_world import seat_dump_differences

    _eng, cfg, t = game
    if not t["ended"]:
        pytest.skip("the fixture's game did not end")
    responses = t["final_responses"]
    seat = _seat_items(rust_engine, cfg, responses, viewer, None)
    dump = _dump_items(cfg, responses, viewer, None)
    assert seat["misses"] == []
    d = seat_dump_differences(seat["items"], dump["items"], viewer)
    assert d["length"] is None, f"the streams differ in length: {d['length']}"
    assert d["unexplained"] == [], d["unexplained"][:3]
    assert seat["unrestorable"] == {}, seat["unrestorable"]
    # Every code the server blanked is restored, so this comparison is not vacuous.
    assert sum(d["blanked"].values()) == 0, d["blanked"]
    assert sum(seat["restored"].values()) > 0, (
        "the fixture's game had no server blank to restore: the end-of-game check is vacuous")


def _loc(con: int, loc: int, seq: int, pos: int) -> bytes:
    return struct.pack("<BBII", con, loc, seq, pos)


def _msg(t: int, *parts: bytes) -> str:
    return (bytes([t]) + b"".join(parts)).hex()


def test_seat_items_restore_the_codes_a_client_knows():
    """The tracker fills exactly the codes the seat's own stream showed it (step 2, part D).

    A crafted stream, so each case is exact:
    - the viewer's own set card: the code came with the MOVE that placed it (the server blanks
      MSG_SET's code for everyone) -> restored;
    - a face-up opponent monster listed by the viewer's SELECT_CARD (the server blanks the code of
      every card the chooser does not control) -> restored from the summon;
    - an opponent card the seat knows but that is face down -> stays 0 (the arbiter view hides it);
    - the viewer's own card in the same prompt -> kept as sent.
    """
    from decklight.search.belief_world import BeliefAdopt

    own_code, opp_open, opp_hidden = 55144522, 89631139, 12345678
    events = [
        # the opponent normal-summons a monster face-up: its code is public from here on
        {"msg": _msg(C.MSG_SUMMONING, struct.pack("<I", opp_open),
                     _loc(1, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK))},
        # the viewer sets a card: MOVE hand -> monster zone, then SET with the code blanked
        {"msg": _msg(C.MSG_MOVE, struct.pack("<I", own_code),
                     _loc(0, C.LOCATION_HAND, 0, C.POS_FACEDOWN),
                     _loc(0, C.LOCATION_MZONE, 0, C.POS_FACEDOWN_DEFENSE), struct.pack("<I", 0))},
        {"msg": _msg(C.MSG_SET, struct.pack("<I", 0),
                     _loc(0, C.LOCATION_MZONE, 0, C.POS_FACEDOWN_DEFENSE))},
        # the opponent sets a card the seat happens to know (its code is in this stream)
        {"msg": _msg(C.MSG_MOVE, struct.pack("<I", opp_hidden),
                     _loc(1, C.LOCATION_HAND, 0, C.POS_FACEDOWN),
                     _loc(1, C.LOCATION_MZONE, 1, C.POS_FACEDOWN_DEFENSE), struct.pack("<I", 0))},
        # the viewer must choose among: the open opponent monster, the known-but-face-down one, its own
        {"msg": _msg(C.MSG_SELECT_CARD, bytes([0, 0]), struct.pack("<III", 1, 1, 3),
                     struct.pack("<IBBII", 0, 1, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK),
                     struct.pack("<IBBII", 0, 1, C.LOCATION_MZONE, 1, C.POS_FACEDOWN_DEFENSE),
                     struct.pack("<IBBII", own_code, 0, C.LOCATION_MZONE, 0, C.POS_FACEDOWN_DEFENSE))},
    ]
    got = BeliefAdopt().seat_items({"viewer": 0, "events": events})
    assert "fatal" not in got, got
    assert got["restored"] == {"SET": 1, "SELECT_CARD": 1}, got["restored"]
    assert got["unrestorable"] == {}, got["unrestorable"]
    msgs = [it["Msg"] for it in got["items"] if "Msg" in it]
    set_msg = next(m for m in msgs if m["type"] == "SET")
    assert set_msg["code"] == own_code
    prompt = next(it["Prompt"][0] for it in got["items"] if "Prompt" in it)
    cards = {(c["con"], c["seq"]): c["code"] for c in prompt["cards"]}
    assert cards == {(1, 0): opp_open, (1, 1): 0, (0, 0): own_code}, cards


def test_seat_items_read_the_standard_core_messages():
    """`seat_items(core="cpp")` reads the standard edo9300 formats (shared-engine plan step 2 E).

    The product plays the C++ core and EDOPro's server sends its bytes; tsoj's patched Rust core
    (`std_msgs.rs`) adds three things a standard client never gets: SHUFFLE_HAND's face-up bit and
    `prev` positions, SHUFFLE_EXTRA's face-up bit, SHUFFLE_SET_CARD's `new` zones. Hand-crafted
    standard messages, so each field is exact; the owner's own `prev` is filled from its own hand.
    """
    from decklight.search.belief_world import BeliefAdopt

    adopt = BeliefAdopt()

    def events(*msgs: bytes) -> list[dict]:
        return [{"msg": m.hex()} for m in msgs]

    shuffle_hand = (bytes([C.MSG_SHUFFLE_HAND, 0]) + struct.pack("<I", 2)
                    + struct.pack("<I", 111) + struct.pack("<I", 222))
    shuffle_set = (bytes([C.MSG_SHUFFLE_SET_CARD, C.LOCATION_MZONE, 2])
                   + _loc(0, C.LOCATION_MZONE, 0, C.POS_FACEDOWN_DEFENSE)
                   + _loc(0, C.LOCATION_MZONE, 2, C.POS_FACEDOWN_DEFENSE)
                   + _loc(1, 0, 0, 0) + _loc(1, 0, 0, 0))
    swap = (bytes([C.MSG_SWAP_GRAVE_DECK, 1]) + struct.pack("<I", 2)
            + struct.pack("<I", 1) + b"\x00")
    got = adopt.seat_items({"viewer": 0, "core": "cpp",
                            "events": events(shuffle_hand, shuffle_set, swap)})
    assert "fatal" not in got, got
    msgs = {it["Msg"]["type"]: it["Msg"] for it in got["items"] if "Msg" in it}
    assert msgs["SHUFFLE_HAND"]["codes"] == [111, 222]
    assert msgs["SHUFFLE_HAND"]["public"] == [False, False]
    assert "prev" not in msgs["SHUFFLE_HAND"], "the standard core carries no prev positions"
    assert "new" not in msgs["SHUFFLE_SET_CARD"], "the standard core carries no new zones"
    assert [l["seq"] for l in msgs["SHUFFLE_SET_CARD"]["old"]] == [0, 2]
    assert msgs["SWAP_GRAVE_DECK"] == {"type": "SWAP_GRAVE_DECK", "player": 1, "main_count": 2,
                                       "extra_mask": "00"}
    # what the standard format does not carry and this seat cannot know is counted, not guessed:
    # its own face-down cards' zones after a set-card shuffle, and its own hand's prev order (this
    # stream never showed it its hand, so the order is unknown)
    assert got["unknown"] == {"SHUFFLE_HAND.prev": 1, "SHUFFLE_SET_CARD.new": 1}, got["unknown"]

    # the owner's own hand shuffle: `prev` is filled from the hand order its own DRAW showed it
    draw = (bytes([C.MSG_DRAW, 0]) + struct.pack("<I", 2)
            + struct.pack("<II", 111, C.POS_FACEDOWN) + struct.pack("<II", 222, C.POS_FACEDOWN))
    shuffled = (bytes([C.MSG_SHUFFLE_HAND, 0]) + struct.pack("<I", 2)
                + struct.pack("<I", 222) + struct.pack("<I", 111))
    got = adopt.seat_items({"viewer": 0, "core": "cpp", "events": events(draw, shuffled)})
    assert "fatal" not in got, got
    assert got["filled"] == {"SHUFFLE_HAND.prev": 1}, got
    prev = next(it["Msg"] for it in got["items"] if it.get("Msg", {}).get("type") == "SHUFFLE_HAND")
    assert prev["prev"] == [1, 0], prev  # 222 was at index 1, 111 at index 0

    # two copies of one code in hand: which copy went where is not observable -> left unknown
    draw = (bytes([C.MSG_DRAW, 0]) + struct.pack("<I", 2)
            + struct.pack("<II", 111, C.POS_FACEDOWN) + struct.pack("<II", 111, C.POS_FACEDOWN))
    got = adopt.seat_items({"viewer": 0, "core": "cpp", "events": events(draw, shuffled.replace(
        struct.pack("<I", 111), struct.pack("<I", 222)))})
    assert got["filled"] == {} and got["unknown"] == {"SHUFFLE_HAND.prev": 1}, got

    # a stream that is not the core asked for fails loud instead of guessing
    got = adopt.seat_items({"viewer": 0, "core": "cpp",
                            "events": events(shuffled + b"\x00\x01")})
    assert "fatal" in got and "patched Rust core" in got["fatal"], got
    got = adopt.seat_items({"viewer": 0, "core": "bogus", "events": []})
    assert "fatal" in got and "unknown core" in got["fatal"], got


def test_seat_items_skip_the_servers_refresh_packets():
    """MSG_UPDATE_DATA / MSG_UPDATE_CARD are the server's board refreshes (the core never emits them):
    a room client's stream carries them, the items drop them and count them."""
    from decklight.engine import constants as C
    from decklight.search.belief_world import BeliefAdopt

    events = [{"msg": bytes([C.MSG_UPDATE_DATA, 0, 0, 5, 1, 0, 0, 0]).hex()},
              {"msg": bytes([C.MSG_UPDATE_CARD, 0, 0, 7, 9]).hex()},
              {"msg": bytes([C.MSG_UPDATE_CARD, 0, 0, 7, 9]).hex()}]
    got = BeliefAdopt().seat_items({"viewer": 0, "events": events})
    assert "fatal" not in got, got
    assert got["items"] == []
    assert got["skipped"] == {"UPDATE_CARD": 2, "UPDATE_DATA": 1}
    assert got["misses"] == []


# --- shared-engine plan step 2: the world source reads only the seat's stream ----------------------

def _seat_source(eng, cfg, spot, viewer, *, adopt=None, streams=None, **kw):
    """A `BeliefWorldSource` with `stream="seat"` on the env at `spot` (a decision of the game)."""
    from decklight.search.belief_world import BeliefAdopt, BeliefWorldSource

    return BeliefWorldSource(eng, cfg, viewer, env=spot["env"], prefix=[], seen=set(), root_obs=spot["obs"],
                             prefix_keys=[], adopt=BeliefAdopt() if adopt is None else adopt,
                             stream="seat", streams=streams, **kw)


@pytest.mark.parametrize("viewer", [0, 1])
def test_seat_stream_rebuilds_the_record_from_the_seat(game, rust_engine, viewer):
    """`stream="seat"`: the world source's `items` + `init` come from the seat's own stream only.

    The reference for the items is a replay of the whole game's seat stream (`seat_events`); what a
    client really receives is the record dump minus the codes EDOPro's server blanks. `init` must be
    the record's exactly: every field is public to the seat (its own list and Extra Deck order, the
    opponent's deck/extra sizes, the duel settings), so there is no unknowable field to exclude.
    """
    _eng, cfg, t = game
    from decklight.search.belief_world import seat_dump_differences

    ref = _seat_items(rust_engine, cfg, t["env"].core_responses_hex, viewer, t["ordinal"])
    src = _seat_source(_eng, cfg, t, viewer, completion="true",
                       opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)))
    items, init = src._stream()
    assert src.streams[viewer].core == "rust"  # the reality core of this process (YGO_CORE=rust)
    assert items == ref["items"], "the seat stream's items differ from a replay of the same stream"
    dump = _dump_items(cfg, t["env"].core_responses_hex, viewer, t["ordinal"])
    d = seat_dump_differences(items, dump["items"], viewer)
    assert d["length"] is None, f"the seat stream and the dump differ in length: {d['length']}"
    assert d["unexplained"] == [], d["unexplained"][:3]
    assert init == dump["init"], "the seat's init differs from the record's"
    assert src.seat_misses == 0


def test_seat_stream_world_reaches_the_decision(game):
    """A world comes out of the seat's stream alone at the fixture decision."""
    eng, cfg, t = game

    src = _seat_source(eng, cfg, t, 0, completion="true", opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)),
                       opp_floating=t["floating"])
    got = src.sample_many(1)
    assert got and got[0] is not None, f"no world from the seat's stream: {src.reasons} {getattr(src, 'last_error', '')}"
    obs = got[0][2].obs_now()
    assert obs is not None, "the world ended before the decision"
    true_legal = [option_key(t["obs"]["actions"][i]) for i in np.flatnonzero(t["obs"]["action_mask"])]
    world_legal = [option_key(obs["actions"][i]) for i in np.flatnonzero(obs["action_mask"])]
    assert sorted(world_legal) == sorted(true_legal)


def _first_searcher_decisions(eng, cfg, want: int = 2) -> list[dict]:
    """The game's first `want` decisions of seat 0, each with its own env clone (Rust core: clone)."""
    from decklight.engine.cpp_env import CppEnv

    env = CppEnv(eng, cfg, True, core="rust")  # these fixtures clone: Rust core only
    obs = env.reset()
    spots: list[dict] = []
    prev = -1
    while obs is not None and len(spots) < want:
        cr = int(env.core_responses)
        first = cr > prev
        prev = cr
        legal = np.flatnonzero(obs["action_mask"].astype(bool))
        if not len(legal):
            break
        if first and int(env.player) == 0:
            spots.append({"env": env.clone(), "obs": obs, "ordinal": cr})
        obs = env.step(int(legal[0]))
    return spots


def test_seat_stream_is_incremental(game, rust_engine):
    """Two decisions of one game share one stream: the second feeds only the new responses.

    The counter is the stream's own (`duels` stays 1, `syncs` grows): the game is never replayed from
    the start at a decision, and the events after the second sync are exactly the stream a replay of
    the whole game produces.
    """
    eng, cfg, _t = game
    from decklight.search.belief_world import seat_events

    spots = _first_searcher_decisions(eng, cfg, want=2)
    assert len(spots) == 2, "the fixture game has fewer than two searcher decisions"
    streams: dict = {}
    sources = []
    for spot in spots:
        src = _seat_source(eng, cfg, spot, 0, streams=streams, completion="true",
                           opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)))
        items, _init = src._stream()
        assert items, "empty seat stream"
        sources.append(src)
    st = sources[1].streams[0]
    assert sources[0].streams[0] is st, "the second decision did not reuse the first decision's stream"
    assert st.duels == 1, f"{st.duels} duels built: the game was replayed from the start"
    assert st.syncs == 2
    assert st.prompts == int(spots[1]["env"].core_responses)
    assert st.events == seat_events(rust_engine, cfg, spots[1]["env"].core_responses_hex, 0, spots[1]["ordinal"])


def _part_a_interface_gap() -> str | None:
    """Why the two-core interface (part A) is unusable here, or None when it is in place."""
    import inspect

    from decklight.engine import cpp_env

    if not hasattr(cpp_env, "module"):
        return "part A is not in cpp_env.py (no cpp_env.module(core))"
    if "core" not in inspect.signature(cpp_env.CppEnv.__init__).parameters:
        return "part A is not in cpp_env.py (CppEnv has no core=)"
    try:
        cpp_env.module("cpp")
        cpp_env.module("rust")
    except ImportError as e:  # a missing build says its script
        return f"one of the two extensions is not built: {e}"
    return None


@pytest.fixture(scope="module")
def cpp_spot(game):
    """The fixture game played on the REALITY core = C++, stopped at its first searcher decision."""
    gap = _part_a_interface_gap()
    if gap is not None:
        pytest.skip(gap)
    from decklight.engine.cpp_env import CppEnv

    eng, cfg, _t = game
    env = CppEnv(eng, cfg, True, core="cpp")
    obs = env.reset()
    prev, ordinal = -1, 0
    while obs is not None:
        cr = int(env.core_responses)
        first = cr > prev
        prev = cr
        legal = np.flatnonzero(obs["action_mask"].astype(bool))
        if not len(legal):
            break
        if first and int(env.player) == 0 and len(legal) >= 2:
            ordinal = cr
            break
        obs = env.step(int(legal[0]))
    assert obs is not None, "the game ended before its first searcher decision"
    return {"env": env, "obs": obs, "ordinal": ordinal}


def test_seat_stream_on_the_cpp_reality_core(cpp_spot, game):
    """Reality on the C++ core: the seat's stream is rebuilt on the C++ core's `Duel` (not the Rust one)."""
    _eng, cfg, _t = game
    from decklight.search.belief_world import env_core, seat_dump_differences

    spot = cpp_spot
    assert env_core(spot["env"]) == "cpp"
    src = _seat_source(_eng, cfg, spot, 0, completion="true",
                       opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)))
    items, init = src._stream()
    assert src.streams[0].core == "cpp", "the seat stream replayed on the wrong core"
    assert src.seat_misses == 0
    dump = _dump_items(cfg, spot["env"].core_responses_hex, 0, spot["ordinal"])
    d = seat_dump_differences(items, dump["items"], 0)
    assert d["length"] is None, f"the seat stream and the record differ in length: {d['length']}"
    assert d["unexplained"] == [], d["unexplained"][:3]
    assert init == dump["init"]


def test_belief_world_on_the_cpp_reality_core(cpp_spot, game):
    """A world from the seat's stream while the real duel runs on the C++ core (belief worlds: Rust).

    The C++ reality env and the Rust world cannot share objects, so the world's bookkeeping crosses
    the module boundary as `viewer_book()` bytes (`CppEnv.adopted` with a book): the same world comes
    out, and it passes the source's own root-observation check (obs_mismatch otherwise).
    """
    _eng, cfg, _t = game
    from decklight.search.belief_world import env_core
    from decklight.search.determinize import root_obs_equal_public

    spot = cpp_spot
    assert env_core(spot["env"]) == "cpp"
    src = _seat_source(_eng, cfg, spot, 0, completion="true",
                       opp_true=(list(cfg.deck1.main), list(cfg.deck1.extra)))
    src._stream()
    got = src.sample_many(1)
    assert got and got[0] is not None, f"no world on the C++ reality core: {src.reasons} {src.last_error}"
    world = got[0][2]
    assert world.core == "rust" and world._m.__name__.endswith("_ygoenv_rs"), "the world is not on the Rust core"
    obs = world.obs_now()
    assert obs is not None and root_obs_equal_public(obs, spot["obs"]), (
        "the adopted world's viewer observation differs from the C++ reality env's")



# --- shared-engine plan step 2 F: a STANDARD-core stream is reconstructed -------------------------

@pytest.fixture(scope="module")
def cpp_full_stream(game):
    """The fixture game played to its end on the C++ core, as seat 0's items + init.

    `seat_items(core="cpp")` reads the standard edo9300 bytes; the same stream on the Rust core would
    carry tsoj's trailers (`std_msgs.rs`).
    """
    gap = _part_a_interface_gap()
    if gap is not None:
        pytest.skip(gap)
    from decklight.engine.cpp_env import CppEnv
    from decklight.search.belief_world import BeliefAdopt, reality_engine, seat_events, SeatStream

    eng, cfg, _t = game
    env = CppEnv(eng, cfg, True, core="cpp")
    obs = env.reset()
    while obs is not None:  # the whole game: a hand shuffle and a confirmation come later on
        legal = np.flatnonzero(obs["action_mask"].astype(bool))
        if not len(legal):
            break
        obs = env.step(int(legal[0]))
    responses = list(env.core_responses_hex)
    cpp = reality_engine(eng, "cpp")
    got = BeliefAdopt().seat_items({"viewer": 0, "core": "cpp",
                                    "events": seat_events(cpp, cfg, responses, 0)})
    assert "fatal" not in got, got
    st = SeatStream(eng, cfg, 0, core="cpp")
    init = st.init
    st.close()
    return cfg, got["items"], init


def _cut_after(items: list, i: int) -> int:
    """The item index just after the next viewer prompt (where a reconstruction must stop)."""
    j = i + 1
    while j < len(items) and "Prompt" not in items[j]:
        j += 1
    assert j < len(items), "the stream has no viewer prompt after this item"
    return j + 1


def _adopt(items: list, init: dict, cut: int, cfg, core: str) -> dict:
    from decklight.search.belief_world import BeliefAdopt

    # timeout_s guards against a hang, it is not a speed check: 5 s timed out (5.56 s) under the 16-file
    # parallel fresh-clone run (runs/fresh-clone-20261222-1752).
    return BeliefAdopt().world({"mode": "world", "viewer": 0, "items": items, "init": init, "cut": cut,
                                "completion": {"main": list(cfg.deck1.main), "extra": list(cfg.deck1.extra)},
                                "timeout_s": 30.0, "core": core})


def test_standard_core_stream_tolerates_only_what_a_client_cannot_see(cpp_full_stream):
    """A standard-core stream reconstructs: exactly the fields the C++ core does not send are tolerated.

    Step 1 of the shared-engine plan's part F measured three differences between the cores'
    client-visible messages (`third_party/tsoj-belief/README.md` "Local changes"). This checks the two
    that are field-level, each in the strictest form: the SAME item is accepted for a cpp stream and
    refused for a Rust-core one, and a *known* field still has to be right.
    """
    import copy

    cfg, items, init = cpp_full_stream
    shuffles = [i for i, it in enumerate(items)
                if it.get("Msg", {}).get("type") == "SHUFFLE_HAND" and it["Msg"]["player"] == 0
                and it["Msg"].get("prev")]
    assert shuffles, "the fixture game has no hand shuffle of the viewer with a known prev"
    i = shuffles[0]
    cut = _cut_after(items, i)

    # 1. an unknown `prev` (what `seat_items` leaves when two copies of one code cannot be told
    #    apart: 59 of 160 own-hand shuffles) is accepted instead of ending the reconstruction
    mut = copy.deepcopy(items)
    del mut[i]["Msg"]["prev"]
    assert _adopt(mut, init, cut, cfg, "cpp").get("ok") is True
    rust = _adopt(mut, init, cut, cfg, "rust")
    assert rust.get("ok") is False and "SHUFFLE_HAND" in rust["error"], rust

    # a prev that IS known must still match: a wrong one is not a world (the identities it names
    # contradict the rest of the stream)
    mut = copy.deepcopy(items)
    n = len(items[i]["Msg"]["prev"])
    mut[i]["Msg"]["prev"] = [(k + 1) % n for k in range(n)]
    assert mut[i]["Msg"]["prev"] != items[i]["Msg"]["prev"] or n == 1
    if n > 1:
        wrong = _adopt(mut, init, cut, cfg, "cpp")
        assert wrong.get("ok") is False, wrong

    # 2. a confirmation's audience: the standard core sends a set confirmation to the setter, tsoj's
    #    to the opponent. The same message filtered for the other audience (the codes a client of
    #    that audience cannot see are blanked, exactly as the arbiter's `filter_message` does) is
    #    accepted for a cpp stream only: it is the message the OTHER client received.
    confirms = [j for j, it in enumerate(items)
                if it.get("Msg", {}).get("type") == "CONFIRM_CARDS"
                and any(c["con"] != 0 and c["code"] for c in it["Msg"]["cards"])]
    assert confirms, "the fixture game has no confirmation showing the viewer an opponent card"
    j = confirms[0]
    mut = copy.deepcopy(items)
    mut[j]["Msg"]["player"] = 1
    for c in mut[j]["Msg"]["cards"]:
        if c["con"] != 0:
            c["code"] = 0  # what that audience's client sees
    cut = _cut_after(items, j)
    assert _adopt(mut, init, cut, cfg, "cpp").get("ok") is True
    rust = _adopt(mut, init, cut, cfg, "rust")
    assert rust.get("ok") is False and "CONFIRM_CARDS" in rust["error"], rust
