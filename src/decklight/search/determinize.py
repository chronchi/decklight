"""Honest (determinized) search worlds: the search must not see hidden cards.

`WindowSearch` clones a game by replaying the true config + choice prefix, so its playouts know
the opponent's hidden hand, both deck orders and future draws (an oracle). Before each search
sample, everything the searching player `me` has not seen is re-sampled, keeping the world
consistent with what `me` has observed: the codes of hidden card slots are permuted in the
initial deck orders, the prefix is replayed, and the world is accepted only if `me`'s observation
at the root is identical to the true one (rejection sampling).
"""

from __future__ import annotations

import random
import time
from collections import Counter

import numpy as np

from decklight.engine import constants as C
from decklight.engine.actions import Kind
from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig

# cardid of the first main-deck card is derived empirically (see Determinizer): duel creation
# consumes cardid 1 for something that never reaches the board, so team 0's main block starts at 2.
_DECK = C.LOCATION_DECK
_HAND = C.LOCATION_HAND
_MZONE = C.LOCATION_MZONE
_SZONE = C.LOCATION_SZONE


def obs_equal(a: dict | None, b: dict | None) -> bool:
    """Exact equality of two observations (every array, exactly).

    `priv_code` is skipped: it is a privileged-critic channel (the true hidden codes),
    not part of the agent's observation, so worlds differing only in hidden cards compare
    equal here (RL v2 part B)."""
    if a is None or b is None:
        return a is None and b is None
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        if k == "priv_code":
            continue
        va, vb = a[k], b[k]
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            if not isinstance(va, np.ndarray) or not isinstance(vb, np.ndarray):
                return False
            if va.shape != vb.shape or va.dtype != vb.dtype:
                return False
            if not np.array_equal(va, vb):
                return False
        elif va != vb:
            return False
    return True


# Columns of an option row that describe what the option *means* (obs.py `option_row`):
# [kind, row_of, code, desc_hi, desc_lo, arg, msg_type, loc, ctrl, step]. Cols 1
# (position in the obs card table) and 9 (a counter) are excluded from the key.
_CMP_COLS = [0, 2, 3, 4, 5, 6, 7, 8]


# Wildcard for the code-bearing key columns (code, desc_hi, desc_lo: positions 1-3 of `option_key`). Used for the
# opponent's past choices of cards `me` never saw (mask_hidden_opp): matching their exact code would accept only worlds
# where the hidden card is the true one (wsp 2026-11-21: face-down field slots held the true code in 77% of accepted
# worlds vs 7% by chance).
WILD = -(2**31)
_LOC_HAND_OBS = 2  # obs location id of the hand (option_key index 6; docs/design/obs_spec.md col 1)
# Draw a masked opponent hand choice at random instead of by recorded rank (the rank is the true hand position under
# the shared seed). Off: measured 2026-11-21 it leaves the Set-card leak unchanged (true code in the zone 0.465 vs
# 0.504 by rank, control 0.22) and raises world skips 0.083 -> 0.233 (NOTEBOOK, set-card leak run 2).
WILD_HAND_RANDOM = False
_KEY_CODE_POS = (1, 2, 3)


def _key_match(k: tuple[int, ...], key: tuple[int, ...]) -> bool:
    if key[1] != WILD:
        return k == key
    return all(a == b for i, (a, b) in enumerate(zip(k, key, strict=True)) if i not in _KEY_CODE_POS)


def option_key(row) -> tuple[int, ...]:
    """Meaning of one option row (all columns except `row_of` and `step`)."""
    return (int(row[0]), int(row[2]), int(row[3]), int(row[4]),
            int(row[5]), int(row[6]), int(row[7]), int(row[8]))


def key_rank_of_choice(obs: dict, idx: int) -> tuple[tuple[int, ...], int]:
    """Key of the chosen option plus its rank among the legal options with the same key
    (0 for the first, 1 for the second identical copy, ...; ordered by option index)."""
    acts = obs["actions"]
    mask = obs["action_mask"].astype(bool)
    key = option_key(acts[int(idx)])
    rank = 0
    for j in range(int(idx)):
        if bool(mask[j]) and option_key(acts[j]) == key:
            rank += 1
    return key, rank


def find_by_key_rank(obs: dict, key: tuple[int, ...], rank: int) -> int | None:
    """Legal option index with this key and rank, or the last copy with the key when fewer
    copies exist, or None when no legal option has the key."""
    acts = obs["actions"]
    mask = obs["action_mask"].astype(bool)
    matches = [j for j in range(len(mask)) if bool(mask[j]) and _key_match(option_key(acts[j]), key)]
    if not matches:
        return None
    if int(rank) < len(matches):
        return matches[int(rank)]
    return matches[-1]


def find_wild(obs: dict, key: tuple[int, ...], rng: random.Random) -> int | None:
    """A uniformly random legal option matching a WILD key (an opponent choice of a hand card `me` cannot identify),
    or None. The recorded rank is the true hand position: with the world's core seed equal to the real one the hand
    shuffles repeat, so that position holds the true card again (scripts/eval/audit/set_card_leak.py, NOTEBOOK
    2026-11-21)."""
    acts = obs["actions"]
    mask = obs["action_mask"].astype(bool)
    matches = [j for j in range(len(mask)) if bool(mask[j]) and _key_match(option_key(acts[j]), key)]
    return rng.choice(matches) if matches else None


def prefix_keys_for(engine, config, prefix: list[int], auto_single: bool = True,
                    ) -> list[tuple[tuple[int, ...], int]]:
    """(key, rank) of every choice of `prefix` in the true game (for the Determinizer)."""
    env = CppEnv(engine, config, auto_single)
    obs = env.reset()
    out = []
    for c in prefix:
        out.append(key_rank_of_choice(obs, int(c)))
        obs = env.step(int(c))
    return out


def apply_root_seed(env, seed: int) -> None:
    """Root reshuffle + core-RNG reseed of an accepted world (honest search).

    Both decks get a new order and the duel's random stream a new state, so the world's future draws and its
    coin flips / dice / effect shuffles differ from the true game's and from other worlds. Applied after the
    root obs check (the public observation does not change: deck cards are no obs row and a pending response
    resolves against `core.select_cards` pointers), and the seed is carried in the world so a branch rebuilt
    from `(config, prefix)` applies the same state (search/window.py `_branch_envs` / `_branch_clones`).
    Raises when the env has no pending decision (a silent no-op would hand the world the true order)."""
    env.shuffle_decks(int(seed))
    env.reseed(int(seed))


def root_obs_equal(a: dict | None, b: dict | None) -> bool:
    """`me`'s root-obs comparison for semantic replay: `actions` matches on the meaning
    columns only (`_CMP_COLS`), the mask and every other array match exactly. `priv_code`
    is skipped (privileged-critic channel, not observed: RL v2 part B)."""
    if a is None or b is None:
        return a is None and b is None
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        if k == "priv_code":
            continue
        va, vb = a[k], b[k]
        if k == "actions":
            if not isinstance(va, np.ndarray) or not isinstance(vb, np.ndarray):
                return False
            if va.shape != vb.shape:
                return False
            if not np.array_equal(va[:, _CMP_COLS], vb[:, _CMP_COLS]):
                return False
        elif isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            if not isinstance(va, np.ndarray) or not isinstance(vb, np.ndarray):
                return False
            if va.shape != vb.shape or va.dtype != vb.dtype:
                return False
            if not np.array_equal(va, vb):
                return False
        elif va != vb:
            return False
    return True


# Keys a client never sees for the OTHER player: the full decision history (every prompt either player answered,
# passes included) and the long window built from it. The public-replay check compares `obs_history` instead
# (own decisions + the opponent's public events), which is what the observable policy reads.
_PRIVATE_OBS_KEYS = frozenset({"history", "history_mask", "hist_long", "hist_long_mask", "priv_code"})


def root_obs_equal_public(a: dict | None, b: dict | None) -> bool:
    """`root_obs_equal` on what `me` can observe: the full-history windows are skipped (they record the opponent's
    private prompts, e.g. a chain-window pass that exists only when it holds a responder)."""
    if a is None or b is None:
        return a is None and b is None
    if "obs_history" not in a or "obs_history" not in b:
        raise KeyError("public replay needs obs_history in the obs")
    return root_obs_equal({k: v for k, v in a.items() if k not in _PRIVATE_OBS_KEYS},
                          {k: v for k, v in b.items() if k not in _PRIVATE_OBS_KEYS})


def root_obs_equal_public_unordered(a: dict | None, b: dict | None) -> tuple[bool, list[int] | None]:
    """`root_obs_equal_public` with the option *list* compared as a multiset, for adopters whose worlds list the
    same options in another order (`BeliefWorldSource._adopt_world`).

    An option's observable identity is its meaning columns (`_CMP_COLS`: kind, code, description, argument,
    message type, location, controller). Col 1 is the row index in the obs card table and col 9 is a step
    counter, so neither can be part of an identity. Two options with the same key are interchangeable and are
    mapped in order. Every other field is compared exactly, as in `root_obs_equal_public`; the returned map takes
    a seat option index `i` to the world index `map[i]` (the identity when the lists are row-for-row equal).

    Returns `(ok, map)`: `map` is `None` unless `ok`; both observations `None` gives `(True, [])`.
    `root_obs_equal_public` (the exact, all-rows check) stays the default for sources whose world reproduces the
    option order (the Determinizer)."""
    from collections import defaultdict, deque

    if a is None or b is None:
        ok = a is None and b is None
        return ok, ([] if ok else None)
    if "obs_history" not in a or "obs_history" not in b:
        raise KeyError("public replay needs obs_history in the obs")
    a = {k: v for k, v in a.items() if k not in _PRIVATE_OBS_KEYS}
    b = {k: v for k, v in b.items() if k not in _PRIVATE_OBS_KEYS}
    if set(a.keys()) != set(b.keys()):
        return False, None
    # Every non-option field exactly (action_mask included, so the masks below are known equal).
    if not root_obs_equal({k: v for k, v in a.items() if k != "actions"},
                          {k: v for k, v in b.items() if k != "actions"}):
        return False, None
    if "actions" not in a:
        return True, []
    va, vb = a["actions"], b["actions"]
    if not isinstance(va, np.ndarray) or not isinstance(vb, np.ndarray):
        return False, None
    if va.shape != vb.shape or va.shape[1] <= max(_CMP_COLS):
        return False, None
    mask = a["action_mask"].astype(bool)
    legal = np.flatnonzero(mask)
    unmasked = np.flatnonzero(~mask)
    # Rows that are not options are padding today: keep the old exact comparison for them.
    if len(unmasked) and not np.array_equal(va[unmasked][:, _CMP_COLS], vb[unmasked][:, _CMP_COLS]):
        return False, None
    world_by_key: dict[tuple[int, ...], deque] = defaultdict(deque)
    for j in np.flatnonzero(b["action_mask"].astype(bool)):
        world_by_key[tuple(int(x) for x in vb[j, _CMP_COLS])].append(int(j))
    out = list(range(len(va)))
    for i in legal:
        key = tuple(int(x) for x in va[i, _CMP_COLS])
        q = world_by_key.get(key)
        if not q:
            return False, None
        out[int(i)] = q.popleft()
    if any(q for q in world_by_key.values()):
        return False, None
    return True, out


# Option kinds whose effect the other player sees as an event (engine/events.public_events): a recorded opponent
# choice of one of these must replay in the world; any other recorded opponent choice may be absent from it.
_PUBLIC_KINDS = frozenset({int(k) for k in (Kind.SUMMON, Kind.SPSUMMON, Kind.REPOS, Kind.MSET, Kind.SSET,
                                            Kind.ACTIVATE, Kind.ATTACK, Kind.TO_BATTLE, Kind.TO_MAIN2, Kind.TO_END)})
# Answers for a prompt the world gives the opponent but the real game did not record (it "does nothing").
_NEUTRAL_KINDS = (int(Kind.PASS), int(Kind.NO), int(Kind.CANCEL), int(Kind.FINISH))
_MAX_FREE = 64


# Speed plan E5: use the C++ replay fast path (one GIL-released call, obs built only at
# the end). Tests set this False to reach the old per-step Python loop for bit-identity.
USE_CPP_REPLAY = True


def _replay_semantic(env: CppEnv, keys_ranks) -> tuple:
    """Old per-step semantic loop (kept for the bit-identity test); returns
    (obs, resolved, failed_reason_or_None) with the same semantics as the C++ replay_keys."""
    obs = env.reset()
    resolved: list[int] = []
    failed: str | None = None
    for key, rank in keys_ranks:
        if obs is None:
            failed = "replay_error"
            break
        idx = find_by_key_rank(obs, key, rank)
        if idx is None:
            failed = "no_key"
            break
        resolved.append(idx)
        obs = env.step(idx)
    return obs, resolved, failed


def _is_public(loc: int, pos: int, is_pub: bool) -> bool:
    """Mirror of `Board::is_public` (cpp/ygoenv/env.cpp): is this card public to a non-holder?"""
    if loc == C.LOCATION_GRAVE:
        return True
    if bool(is_pub):
        return True
    if loc == _HAND:
        return False
    return bool(pos & C.POS_FACEUP)


class SeenTracker:
    """Cardids player `me` can identify, plus the codes `me` knows are in the opponent's hand without knowing which
    card (`floating`). `update(env)` after every step of the live game.

    A card once seen stays pinned (its code is fixed by the history the worlds must replay), except an opponent card
    now hidden in the hand without a slot or face-down on the field: the client-faithful memory (engine/knowledge.py)
    says a revealed card loses its slot at the next hand shuffle (before 2026-11-21 a searched card the opponent later
    Set kept its true code in every world: NOTEBOOK, determinizer pin audit).

    Known residual leak: a seen card now in a deck (or face-down banished) stays pinned at its true cardid, and the
    world keeps the true deck order (same seed, shuffle=False), so its next draw time is known. Unpinning it (review F2)
    cost 0.083 -> 0.150 world skips and mostly accepts worlds that put the same code there anyway (its past public
    appearances fix the code); the fix is a reshuffle of the world's hidden deck at the root (NOTEBOOK 2026-11-21).
    """

    def __init__(self, me: int) -> None:
        self.me = me
        self.ever: set[int] = set()
        self.seen: set[int] = set()
        self.floating: list[int] = []

    def update(self, env: CppEnv) -> None:
        cards = env.cards()
        me = self.me
        self.floating = [int(c) for c in env.hand_floating(1 - me)]
        now: set[int] = set()
        hidden_now: set[int] = set()
        n = len(cards["code"])
        for i in range(n):
            p = int(cards["player"][i])
            loc = int(cards["location"][i])
            cid = int(cards["cardid"][i])
            pos = int(cards["position"][i])
            if p == me:
                if loc in (_HAND, _MZONE, _SZONE, C.LOCATION_GRAVE, C.LOCATION_REMOVED) or (
                        loc == C.LOCATION_EXTRA and pos & C.POS_FACEUP):
                    now.add(cid)
                # own deck (unknown order) and own face-down extra stay hidden
            elif loc == _HAND:
                if bool(cards["known"][i]):  # hand_slot_: me can point at it (no shuffle since it was revealed)
                    now.add(cid)
                else:
                    hidden_now.add(cid)
            elif _is_public(loc, pos, bool(cards["is_public"][i])):
                now.add(cid)
            elif loc in (_MZONE, _SZONE):
                hidden_now.add(cid)  # face-down field card: the client keeps no slot for it
        self.ever |= now
        self.seen = (self.ever - hidden_now) | now


class _Deck:
    """DeckLike with an explicit main order (for determinized worlds with shuffle=False)."""

    def __init__(self, main, extra) -> None:
        self.main = list(main)
        self.extra = list(extra)


class Determinizer:
    """Draws honest worlds for one searched decision by rejection sampling.

    `sample() -> (DuelConfig, resolved_prefix) | None`: permute the codes among each team's hidden slots (a
    face-down MZONE slot only swaps with monster codes, a face-down SZONE slot only with
    spell/trap codes), rebuild with `shuffle=False`, replay `prefix_keys` by meaning, and accept only if the
    replay raises nothing and `me`'s obs at the end matches `root_obs` on the meaning columns
    (`root_obs_equal`). After `tries` rejections returns None (the caller falls back to the true config).
    `resolved_prefix` is the world's own option indices, so branches extend it with the root candidate
    index (the root options are identical by the obs check). Without `prefix_keys` (None) replays the
    raw `prefix` indices with the exact `obs_equal` check (the old behaviour, for comparison).
    Rejections are counted by reason in `reasons`: `no_key` (no legal option has the recorded key),
    `replay_error` (the env ended early or a step raised), `obs_mismatch` (root obs differs),
    `floating_missing` (an accepted-obs world whose opponent hand lacks a floating code: the replay moved a
    different hidden card, so the world contradicts what `me` knows is in the hand), `prior_short` (the prior
    could not fill a hidden slot).

    `root_reshuffle` (default off): after an accepted world's root check, `apply_root_seed` permutes both decks
    and reseeds the core RNG with a per-proposal seed, carried in the world tuple (index 3) for the branch
    builders. Off keeps every draw and world bit-identical to the previous behaviour.
    """

    def __init__(self, engine, config, auto_single: bool, me: int, prefix: list[int],
                 seen: set[int], root_obs: dict, rng, tries: int = 8,
                 prefix_keys: list[tuple[tuple[int, ...], int]] | None = None,
                 keep_env: bool = False, opp_prior=None, prior_exclude: frozenset[str] = frozenset(),
                 prior_exclude_true: bool = True, mask_hidden_opp: bool = False,
                 public_replay: bool = False, opp_floating=(), root_reshuffle: bool = False,
                 core: str | None = None) -> None:
        # root_reshuffle (wsp 2026-11-21): after an accepted world's root check, permute both decks' card order and
        # reseed the core RNG with a per-proposal seed drawn next to mains["rs"]. Off (the default) is exactly the
        # previous behaviour (same draws, same worlds, same skip/accept rate); on, the world no longer inherits the
        # true game's draw times or its future coin/dice/effect-shuffle stream. The seed travels in the returned
        # world tuple (index 3) so search/window.py rebuilds branches with the world's own order.
        self.root_reshuffle = bool(root_reshuffle)
        # opp_floating (SeenTracker.floating): codes `me` knows are in the opponent's hand without knowing which card;
        # every world puts them on random hidden hand cards (never on the true ones by construction).
        self.opp_floating = [int(c) for c in opp_floating]
        # public_replay: align a world with the true game only on what `me` observed (wsp 2026-11-21 leak fix). Own
        # choices replay by key; the opponent's recorded private choices (pass/no/select/...) may be absent from the
        # world, extra opponent prompts get a neutral answer, its public actions must replay; the root check skips
        # the full-history windows (root_obs_equal_public). Implies mask_hidden_opp.
        self.public_replay = public_replay
        # core: the env extension the worlds play on (`None` = the process default, the old behaviour).
        # The belief reconstruction's worlds only exist on the Rust core (OPE creation order), so
        # `BeliefWorldSource` asks for it explicitly instead of depending on how the process started.
        self.core = core
        if public_replay:
            mask_hidden_opp = True
        # mask_hidden_opp: the opponent's prefix choices whose card code `me` never saw replay by meaning WITHOUT the
        # code (WILD), so a world is not rejected for holding a different hidden card than the true one.
        # opp_prior (search/deck_prior.DeckPrior): the opponent's decklist is unknown; each world picks a list D from
        # the prior (conditioned on the opponent cards `me` has seen) and fills the opponent's hidden main and extra
        # slots from D. prior_exclude: deck names never picked; prior_exclude_true: never pick the true list itself.
        self.opp_prior = opp_prior
        self.prior_exclude = frozenset(prior_exclude)
        # keep_env (R1, Rust core): results are (world, resolved, env), env = the accepted
        # replay at the root decision, which WindowSearch clones per branch instead of replaying.
        self.keep_env = keep_env
        self.engine = engine
        self.config = config
        self.auto_single = auto_single
        self.me = me
        self.prefix = list(prefix)
        self.prefix_keys = (None if prefix_keys is None
                            else [(tuple(k), int(r)) for k, r in prefix_keys])
        self.seen = set(seen)
        self.root_obs = root_obs
        self.rng = rng
        self.tries = tries
        self.proposals = 0
        self.accepted = 0
        self.fallbacks = 0
        self.seconds = 0.0
        self.reasons: dict[str, int] = {"no_key": 0, "replay_error": 0, "obs_mismatch": 0, "floating_missing": 0,
                                        "prior_short": 0}
        # Slot map: at reset, DECK cards are all main-origin, so the main block starts at the
        # lowest deck cardid; main cardids are consecutive in main_of(team) order (verified below).
        probe = CppEnv(engine, config, auto_single, core=core)
        probe.reset()
        table = probe.cards()
        self.base: dict[int, int] = {}
        self.true_main: dict[int, list[int]] = {}
        for team in (0, 1):
            main = list(config.main_of(team))
            m = (table["player"] == team) & (table["location"] == _DECK)
            deck_ids = sorted(table["cardid"][m].tolist())
            assert len(deck_ids) + int(((table["player"] == team) & (table["location"] == _HAND)).sum()) >= len(main)
            base = deck_ids[0] if deck_ids else None
            assert base is not None
            want = set(range(base, base + len(main)))
            got: dict[int, int] = {}
            for loc in (_DECK, _HAND):
                mm = (table["player"] == team) & (table["location"] == loc)
                for cid, code in zip(table["cardid"][mm].tolist(), table["code"][mm].tolist()):
                    if cid in want:
                        got[cid] = code
            assert set(got) == want, f"team {team}: main block is not consecutive"
            assert [got[i] for i in sorted(got)] == main, f"team {team}: codes != main_of"
            self.base[team] = base
            self.true_main[team] = main
        self.true_extra = {t: list((config.deck0 if t == 0 else config.deck1).extra) for t in (0, 1)}
        if opp_prior is not None:
            # extra cardids follow the main block in config order (checked here, as for the main block)
            opp = 1 - me
            xb = self.base[opp] + len(self.true_main[opp])
            mm = (table["player"] == opp) & (table["location"] == C.LOCATION_EXTRA)
            got_x = sorted(zip(table["cardid"][mm].tolist(), table["code"][mm].tolist()))
            assert [c for _, c in got_x] == self.true_extra[opp], "opponent extra codes != config extra order"
            assert not got_x or got_x[0][0] == xb, f"opponent extra block starts at {got_x[0][0]}, expected {xb}"
            self.extra_base = xb
            self.exclude_lists = ([tuple(self.true_main[opp]) + tuple(self.true_extra[opp])]
                                  if prior_exclude_true else [])
        # Current positions of every main-deck card under the true config + prefix.
        live = CppEnv(engine, config, auto_single, core=core)
        lobs = live.reset()
        steps = []  # (actor, obs, choice) of the true prefix, for mask_hidden_opp
        for c in self.prefix:
            if mask_hidden_opp:
                steps.append((int(live.player), lobs, int(c)))
            lobs = live.step(c)
        cur = live.cards()
        self.cur: dict[int, dict[int, dict]] = {0: {}, 1: {}}
        self.cur_extra: dict[int, dict] = {}
        for i in range(len(cur["code"])):
            p = int(cur["player"][i])
            cid = int(cur["cardid"][i])
            base = self.base.get(p)
            if base is None:
                continue
            slot = cid - base
            if opp_prior is not None and p == 1 - me and 0 <= cid - self.extra_base < len(self.true_extra[p]):
                self.cur_extra[cid - self.extra_base] = {"location": int(cur["location"][i]),
                                                         "code": int(cur["code"][i])}
            if 0 <= slot < len(self.true_main[p]):
                self.cur[p][slot] = {
                    "location": int(cur["location"][i]),
                    "position": int(cur["position"][i]),
                    "code": int(cur["code"][i]),
                    "known": bool(cur["known"][i]),
                    "is_public": bool(cur["is_public"][i]),
                }
        self.n_masked = 0
        self.n_free = 0  # free answers to extra opponent prompts, summed over accepted worlds (public replay)
        self.n_skipped = 0  # recorded opponent private choices accepted worlds did not offer (public replay)
        self.rec_actor = [a for a, _, _ in steps]
        if mask_hidden_opp:
            if self.prefix_keys is None:
                raise ValueError("mask_hidden_opp needs prefix_keys (semantic replay)")
            self._mask_keys(cur, steps)

    def _result(self, world, resolved, env, sh):
        """The accepted world shaped as the callers expect: `(world, resolved[, env])` -- with the root seed at
        index 3 when one was drawn (`(world, resolved, env|None, sh)`), which search/window.py `_branch_envs`
        re-applies to a branch rebuilt from `(config, prefix)`. `sh is None` is the previous tuple shape."""
        if sh is None:
            return (world, resolved, env) if self.keep_env else (world, resolved)
        return (world, resolved, env, sh) if self.keep_env else (world, resolved, None, sh)

    def _mask_keys(self, cur, steps) -> None:
        """Rebuild `prefix_keys` with WILD codes on the opponent's choices whose code the opponent still holds in a card
        `me` has not seen (any location), ranks recomputed among the options that match the wildcard key. Code-level on
        purpose: a seen copy (e.g. one in the GY) must not pin an unseen copy that was set face-down. Over-masking a
        choice of a card that is public now is safe: the root check rejects worlds whose public state differs."""
        opp = 1 - self.me
        hidden_codes = {int(c) for p, cid, c in zip(cur["player"].tolist(), cur["cardid"].tolist(),
                                                   cur["code"].tolist(), strict=True)
                        if int(p) == opp and int(cid) not in self.seen}
        keys = []
        self.n_masked = 0
        for actor, obs, c in steps:
            key, rank = key_rank_of_choice(obs, c)
            if actor == opp and key[1] != 0 and key[1] in hidden_codes:
                wk = tuple(WILD if i in _KEY_CODE_POS else v for i, v in enumerate(key))
                acts, mask = obs["actions"], obs["action_mask"].astype(bool)
                rank = sum(1 for j in range(c) if bool(mask[j]) and _key_match(option_key(acts[j]), wk))
                key = wk
                self.n_masked += 1
            keys.append((key, rank))
        self.prefix_keys = keys

    def _floating_ok(self, env: CppEnv) -> bool:
        """Does the world's opponent hand hold every floating code (as a multiset)? `me` knows they are in the hand,
        and a floating code appears in no obs row, so the root-obs check cannot catch a world that moved it elsewhere:
        this is a checked invariant after the replay, not a placement heuristic."""
        if not self.opp_floating:
            return True
        t = env.cards()
        m = (t["player"] == 1 - self.me) & (t["location"] == _HAND)
        have = Counter(int(c) for c in t["code"][m].tolist())
        return not (Counter(self.opp_floating) - have)

    def _root_ok(self, obs) -> bool:
        return root_obs_equal_public(obs, self.root_obs) if self.public_replay else root_obs_equal(obs, self.root_obs)

    def _replay_public(self, env: CppEnv, rs: int | None = None) -> tuple:
        """Replay the prefix aligned on `me`'s view (see `public_replay`); returns (obs at `me`'s root decision,
        resolved world indices, failed reason or None, [skipped, free]) -- `_replay_semantic`'s triple plus this
        proposal's counts, which the caller adds to `n_skipped`/`n_free` for accepted worlds only (review F5)."""
        keys, actors, me = self.prefix_keys, self.rec_actor, self.me
        n = len(keys)
        wild = random.Random(rs)
        obs = env.reset()
        resolved: list[int] = []
        i = free = 0
        stats = [0, 0]  # this proposal's (skipped recorded opponent private choices, free answers)
        while True:
            if obs is None:
                return None, resolved, "replay_error", stats
            a = int(env.player)
            idx = None
            if a == me:
                while i < n and actors[i] != me:  # recorded opponent choices the world skipped: private only
                    if keys[i][0][0] in _PUBLIC_KINDS:
                        return obs, resolved, "no_key", stats
                    i += 1
                    stats[0] += 1
                if i >= n:
                    return obs, resolved, None, stats
                idx = find_by_key_rank(obs, *keys[i])
                if idx is None:
                    return obs, resolved, "no_key", stats
                i += 1
            else:
                # the first recorded opponent choice (before `me`'s next one) the world offers, skipping private ones
                j = i
                while j < n and actors[j] != me:
                    k, r = keys[j]
                    # a masked choice of an opponent HAND card: the recorded rank is the true hand position
                    idx = (find_wild(obs, k, wild) if WILD_HAND_RANDOM and k[1] == WILD and k[6] == _LOC_HAND_OBS
                           else find_by_key_rank(obs, k, r))
                    if idx is not None or keys[j][0][0] in _PUBLIC_KINDS:
                        break
                    j += 1
                if idx is not None:
                    stats[0] += j - i
                    i = j + 1
                elif j < n and actors[j] != me:  # a recorded public opponent action the world cannot make
                    return obs, resolved, "no_key", stats
                else:  # a prompt the real game did not give (or one we cannot match): answer it neutrally
                    acts, mask = obs["actions"], obs["action_mask"].astype(bool)
                    legal = [t for t in range(len(mask)) if mask[t]]
                    kinds = [int(acts[t][0]) for t in legal]
                    neutral = [t for k in _NEUTRAL_KINDS for t, kt in zip(legal, kinds, strict=True) if kt == k]
                    private = [t for t, kt in zip(legal, kinds, strict=True) if kt not in _PUBLIC_KINDS]
                    if not legal:
                        return obs, resolved, "replay_error", stats
                    if not neutral and not private:  # only public actions: the world diverged publicly
                        return obs, resolved, "no_key", stats
                    idx = neutral[0] if neutral else private[0]
                    free += 1
                    stats[1] += 1
                    if free > _MAX_FREE:
                        return obs, resolved, "replay_error", stats
            resolved.append(idx)
            obs = env.step(idx)

    def _hidden_slots(self, team: int) -> list[int]:
        """Main-deck slots of `team` whose code `me` must not see: not in `seen` and still
        concealed (opponent: in the deck, in the hand unknown to me, or face-down on the
        field; me: still in the deck — my hand/field cards are always seen)."""
        base = self.base[team]
        out = []
        for slot, st in self.cur[team].items():
            if base + slot in self.seen:
                continue
            loc = st["location"]
            if team == self.me:
                if loc == _DECK:
                    out.append(slot)
            elif loc in (_DECK, _HAND):
                out.append(slot)
            elif not _is_public(loc, st["position"], st["is_public"]):  # face-down field, banished face-down, ...
                out.append(slot)  # (review F2: a face-down banished card kept its true code before)
            # grave and face-up cards elsewhere are public, hence seen
        return out

    def _code_kind(self, code: int) -> str:
        cd = self.engine.cards.get(code)
        if cd is None:
            return "other"
        t = cd.type
        if t & C.TYPE_MONSTER:
            return "monster"
        if t & (C.TYPE_SPELL | C.TYPE_TRAP):
            return "spell"
        return "other"

    def _slot_need(self, team: int, slot: int) -> str | None:
        """Required code kind for a hidden slot (face-down field), else None."""
        st = self.cur[team][slot]
        if st["location"] == _MZONE:
            return "monster"
        if st["location"] == _SZONE:
            return "spell"
        return None

    def _propose_prior(self) -> tuple[list[int], list[int]] | None:
        """Opponent main + extra from a prior deck D: hidden slots get D's codes minus the copies `me` has seen (padded
        from D when short); seen slots keep their codes. None when D cannot fill a constrained slot."""
        from decklight.search.deck_prior import fill_codes

        opp = 1 - self.me
        hidden = self._hidden_slots(opp)
        hid = set(hidden)
        kept_main = [st["code"] for s, st in self.cur[opp].items() if s not in hid]
        hid_x = [s for s, st in self.cur_extra.items()
                 if self.extra_base + s not in self.seen and st["location"] == C.LOCATION_EXTRA]
        hx = set(hid_x)
        kept_extra = [st["code"] for s, st in self.cur_extra.items() if s not in hx]
        d = self.opp_prior.pick(self.rng, kept_main + kept_extra + self.opp_floating, self.prior_exclude,
                                self.exclude_lists, sizes=(len(self.true_main[opp]), len(self.true_extra[opp])))
        pool = Counter(d.main)
        pool.subtract(Counter(kept_main))
        pool_codes = [c for c, n in pool.items() for _ in range(max(0, n))]
        pre: dict[int, int] = {}
        if self.opp_floating:  # known to be in the hand: placed even when D lacks them (they are seen cards)
            hand = [s for s in hidden if self.cur[opp][s]["location"] == _HAND]
            want = self.opp_floating[: len(hand)]
            pre = dict(zip(self.rng.sample(hand, len(want)), want, strict=True))
            for c in want:
                if c in pool_codes:
                    pool_codes.remove(c)
            hidden = [s for s in hidden if s not in pre]
        needs = {s: self._slot_need(opp, s) for s in hidden}
        assign: dict[int, int] = {}
        for need in ("monster", "spell"):
            slots = [s for s in hidden if needs[s] == need]
            if not slots:
                continue
            got = fill_codes(self.rng, [c for c in pool_codes if self._code_kind(c) == need], len(slots),
                             [c for c in d.main if self._code_kind(c) == need])
            if got is None:
                return None
            assign.update(zip(slots, got, strict=True))
            for c in got:
                if c in pool_codes:
                    pool_codes.remove(c)
        free = [s for s in hidden if needs[s] is None]
        got = fill_codes(self.rng, pool_codes, len(free), list(d.main))
        if got is None:
            return None
        assign.update(zip(free, got, strict=True))
        assign.update(pre)
        main = list(self.true_main[opp])
        for s, c in assign.items():
            main[s] = c
        extra = list(self.true_extra[opp])
        if hid_x:
            xpool = Counter(d.extra)
            xpool.subtract(Counter(kept_extra))
            gx = fill_codes(self.rng, [c for c, n in xpool.items() for _ in range(max(0, n))], len(hid_x),
                            list(d.extra))
            if gx is None:
                return None
            for s, c in zip(hid_x, gx, strict=True):
                extra[s] = c
        return main, extra

    def _propose_mains(self) -> dict | None:
        """Permuted main-deck orders, or None when no valid permutation was found (identity). With `opp_prior`, the
        opponent's lists come from the prior (key "x" holds its extra deck) and None means "no world" (never the
        true list)."""
        out: dict = {}
        for team in (0, 1):
            if self.opp_prior is not None and team != self.me:
                got = self._propose_prior()
                if got is None:
                    return None
                out[team], out["x"] = got[0], {team: got[1]}
                continue
            hidden = self._hidden_slots(team)
            if not hidden:
                out[team] = list(self.true_main[team])
                continue
            codes = [self.cur[team][s]["code"] for s in hidden]
            pre: dict[int, int] = {}
            if team != self.me and self.opp_floating:
                pre = self._place_floating(team, hidden, codes)
                hidden = [s for s in hidden if s not in pre]
                for co in pre.values():
                    codes.remove(co)
            needs = {s: self._slot_need(team, s) for s in hidden}
            # A face-down MZONE slot only swaps with monster codes, SZONE only with spell/trap.
            m_slots = [s for s in hidden if needs[s] == "monster"]
            s_slots = [s for s in hidden if needs[s] == "spell"]
            kinds = {co: self._code_kind(co) for co in set(codes)}
            m_codes = [co for co in codes if kinds[co] == "monster"]
            s_codes = [co for co in codes if kinds[co] == "spell"]
            if len(m_codes) < len(m_slots) or len(s_codes) < len(s_slots):
                return None  # keep identity (always a valid world)
            m_codes = list(m_codes)
            s_codes = list(s_codes)
            self.rng.shuffle(m_codes)
            self.rng.shuffle(s_codes)
            rest = [co for co in codes if kinds[co] not in ("monster", "spell")]
            # leftover monster/spell codes beyond the constrained slots join the free pool
            rest += m_codes[len(m_slots):] + s_codes[len(s_slots):]
            self.rng.shuffle(rest)
            free = [s for s in hidden if needs[s] is None]
            if len(rest) != len(free):
                return None
            assign = dict(zip(m_slots, m_codes[: len(m_slots)], strict=True))
            assign.update(zip(s_slots, s_codes[: len(s_slots)], strict=True))
            assign.update(zip(free, rest, strict=True))
            assign.update(pre)
            new_main = list(self.true_main[team])
            for s, co in assign.items():
                new_main[s] = co
            out[team] = new_main
        return out

    def _place_floating(self, team: int, hidden: list[int], pool: list[int]) -> dict[int, int]:
        """Floating codes on random hidden hand slots: {slot: code}. Codes missing from `pool` and codes beyond the
        number of hidden hand slots are left to the ordinary fill (an under-claim, never a pin)."""
        hand = [s for s in hidden if self.cur[team][s]["location"] == _HAND]
        left = Counter(pool)
        want = []
        for co in self.opp_floating:
            if left[co] > 0:
                left[co] -= 1
                want.append(co)
        want = want[: len(hand)]
        if not want:
            return {}
        return dict(zip(self.rng.sample(hand, len(want)), want, strict=True))

    def _build_config(self, mains: dict) -> DuelConfig:
        cfg = self.config
        xs = mains.get("x", {})
        return DuelConfig(
            deck0=_Deck(mains[0], xs.get(0, list(cfg.deck0.extra))),
            deck1=_Deck(mains[1], xs.get(1, list(cfg.deck1.extra))),
            seed=cfg.seed, flags=cfg.flags, lp=cfg.lp, hand=cfg.hand, draw=cfg.draw,
            setup=cfg.setup, shuffle=False,
        )

    def sample(self):
        """One honest world + its own option indices, or None after `tries` rejections."""
        t0 = time.perf_counter()
        try:
            semantic = self.prefix_keys is not None
            for _ in range(self.tries):
                self.proposals += 1
                mains = self._propose_mains()
                if mains is None:
                    if self.opp_prior is not None:
                        self.reasons["prior_short"] += 1
                        continue
                    mains = {0: list(self.true_main[0]), 1: list(self.true_main[1])}
                if self.public_replay:
                    mains["rs"] = self.rng.getrandbits(64)  # this proposal's WILD-choice draws
                if self.root_reshuffle:
                    mains["sh"] = self.rng.getrandbits(64)  # this proposal's root reshuffle / reseed seed
                world = self._build_config(mains)
                try:
                    env = CppEnv(self.engine, world, self.auto_single, core=self.core)
                    if semantic:
                        assert self.prefix_keys is not None
                        if self.public_replay:
                            obs, resolved, failed, pstats = self._replay_public(env, mains.get("rs"))
                        elif USE_CPP_REPLAY and not self.n_masked:
                            obs, resolved, failed = env.replay_keys(self.prefix_keys)
                        else:  # the C++ replay has no wildcard: masked keys use the Python loop
                            obs, resolved, failed = _replay_semantic(env, self.prefix_keys)
                        if failed is not None:
                            self.reasons[failed] += 1
                            continue
                    else:
                        resolved = list(self.prefix)
                        if USE_CPP_REPLAY:
                            obs = env.replay_from_reset(self.prefix)
                        else:
                            obs = env.reset()
                            for c in self.prefix:
                                obs = env.step(c)
                except Exception:
                    self.reasons["replay_error"] += 1
                    continue
                ok = self._root_ok(obs) if semantic else obs_equal(obs, self.root_obs)
                if ok and not self._floating_ok(env):
                    self.reasons["floating_missing"] += 1
                    continue
                if ok:
                    self.accepted += 1
                    if semantic and self.public_replay:
                        self.n_skipped += pstats[0]
                        self.n_free += pstats[1]
                    sh = mains.get("sh")
                    if sh is not None:  # after the root check: nothing observed changes, future draws do
                        apply_root_seed(env, sh)
                    return self._result(world, resolved, env, sh)
                self.reasons["obs_mismatch"] += 1
            self.fallbacks += 1
            return None
        finally:
            self.seconds += time.perf_counter() - t0

    def _check_proposal(self, mains: dict[int, list[int]]):
        """Replay + root-obs check for one proposed main-deck order (thread-safe: a fresh
        `CppEnv` per call, read-only shared state). Returns (ok, reason, world, resolved, env)
        with the same semantics as one `sample()` try (`reason` is None when accepted), plus the public replay's
        [skipped, free] counts (None otherwise) and the proposal's root seed (`mains["sh"]`, None when the flag
        is off)."""
        if mains is None:  # opp_prior: the prior could not fill the world
            return False, "prior_short", None, None, None, None, None
        world = self._build_config(mains)
        try:
            env = CppEnv(self.engine, world, self.auto_single, core=self.core)
            if self.prefix_keys is not None:
                if self.public_replay:
                    obs, resolved, failed, pstats = self._replay_public(env, mains.get("rs"))
                elif USE_CPP_REPLAY and not self.n_masked:
                    obs, resolved, failed = env.replay_keys(self.prefix_keys)
                else:
                    obs, resolved, failed = _replay_semantic(env, self.prefix_keys)
                if failed is not None:
                    return False, failed, None, None, None, None, None
            else:
                resolved = list(self.prefix)
                if USE_CPP_REPLAY:
                    obs = env.replay_from_reset(self.prefix)
                else:
                    obs = env.reset()
                    for c in self.prefix:
                        obs = env.step(c)
        except Exception:  # noqa: BLE001 -- any replay failure is a rejection (as in sample())
            return False, "replay_error", None, None, None, None, None
        ok = self._root_ok(obs) if self.prefix_keys is not None else obs_equal(obs, self.root_obs)
        if ok and not self._floating_ok(env):
            return False, "floating_missing", None, None, None, None, None
        if ok:
            sh = mains.get("sh")
            if sh is not None:
                apply_root_seed(env, sh)
            return True, None, world, resolved, env, (pstats if self.prefix_keys is not None and self.public_replay
                                                     else None), sh
        return False, "obs_mismatch", None, None, None, None, None

    def sample_many(self, n: int, pool=None):
        """`n` results of `sample()`, bit-identical to `[self.sample() for _ in range(n)]`.

        With `pool` (a `ThreadPoolExecutor`): proposals are still generated sequentially
        with `self.rng` (recording `getstate()` after each), in chunks of the pool size,
        and only the replay+check runs in parallel (one `CppEnv` per proposal; the C++
        replay releases the GIL). Results are scanned in proposal order: at the first
        accepted proposal i only proposals 0..i are counted (as the sequential loop
        would), the rng is rewound with `setstate(state_after_i)`, and sampling moves
        to the next world. A chunk with no acceptance counts all its proposals and the
        next chunk is generated, until `tries` is used up (then `fallbacks += 1` and the
        result is None with the rng after the last proposal). `self.seconds` is wall
        time. With `pool=None` this is exactly the sequential loop. `sample()` is
        unchanged.
        """
        if pool is None:
            return [self.sample() for _ in range(n)]
        chunk_size = max(1, int(getattr(pool, "_max_workers", 2) or 2))
        t0 = time.perf_counter()
        try:
            out = []
            for _ in range(n):
                result = None
                remaining = self.tries
                done = False
                while remaining > 0 and not done:
                    size = min(chunk_size, remaining)
                    generated = []  # (mains, rng state after the proposal)
                    for _c in range(size):
                        mains = self._propose_mains()
                        if mains is None and self.opp_prior is None:
                            mains = {0: list(self.true_main[0]), 1: list(self.true_main[1])}
                        if mains is not None and self.public_replay:
                            mains["rs"] = self.rng.getrandbits(64)  # as in sample()
                        if mains is not None and self.root_reshuffle:
                            mains["sh"] = self.rng.getrandbits(64)  # as in sample()
                        generated.append((mains, self.rng.getstate()))
                    remaining -= size
                    checked = list(pool.map(self._check_proposal, [m for m, _ in generated]))
                    for i, (ok, reason, world, resolved, env, pstats, sh) in enumerate(checked):
                        if not ok:
                            continue
                        # First acceptance: count proposals 0..i exactly as `sample()` would.
                        for k in range(i):
                            self.proposals += 1
                            self.reasons[checked[k][1]] += 1
                        self.proposals += 1
                        self.accepted += 1
                        if pstats is not None:
                            self.n_skipped += pstats[0]
                            self.n_free += pstats[1]
                        self.rng.setstate(generated[i][1])
                        result = self._result(world, resolved, env, sh)
                        done = True
                        break
                    if not done:
                        for ok, reason, _, _, _, _, _ in checked:
                            assert not ok
                            self.proposals += 1
                            self.reasons[reason] += 1
                        if remaining == 0:
                            self.fallbacks += 1
                            done = True
                out.append(result)
            return out
        finally:
            self.seconds += time.perf_counter() - t0
