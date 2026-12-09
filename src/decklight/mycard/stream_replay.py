"""A MyCard replay as two network clients' streams: per seat, the observation and the human's pick at every
real decision (the database plan, step 2).

The old core's buffers are split and translated to EDOPro's layout (`legacy`), then fed exactly as our host feeds a
client (`edopro/host.py` `pump`): before-refreshes, the per-seat filtered message, after-refreshes, with the refresh
rows queried from MyCard's engine (`legacy.parse_field`). Selects go to the chooser's `StreamView.feed_select`; the
human's response is matched to the view's own options (`legacy.match`) and taken, so history, hand memory and
`obs_history` evolve as in a live game.

Checks per decision (counted, never silent): the view's options equal a fresh `make_decision` on the same message
(`opts_mismatch`); the view's own hand and both fields' face-up codes equal the engine's (`board_mismatch`); after
`legacy.remap_codes` (alt arts, pre-release ids), no obs code is outside our card DB (`codes_unknown`).

The decision table (`docs/design/analysis-v1.md` §2) needs every select, not only the multi-option ones
`build_human_shards` / `behaviour_log` train on, and the per-decision checks: `keep_decisions` fills
`out.decisions` (one record per select and its response, `k` = the response index), `keep_counts` adds
the public counts per seat, `keep_truth` the true hands and deck counts (corpus truth only). None of the
three flags changes `out.samples` or `out.counts`, so existing callers' output is byte-identical.

Card codes: deck lists are read as our codes (`play.stream.canonical_code`: `code_map.tsv`, alias, lowest id) and
an unknown code is kept raw, never a KeyError; `out.unknown_codes` lists the raw ones seen in an obs.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from decklight.edopro import filter as F
from decklight.edopro.protocol import build_start
from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine.actions import make_decision
from decklight.engine.obs import CODE_COLUMNS, MAX_OPTIONS
from decklight.mycard import legacy
from decklight.play.stream import StreamView, canonical_code


@dataclass
class Sample:
    seat: int
    turn: int
    msg_type: int
    n_options: int
    pick: int
    obs: dict | None = None
    info: dict | None = None  # keep_info: options as (kind, code), lp, turn player, phase (behaviour metrics)
    wobs: dict | None = None  # keep_waiting: the other seat's StreamView.waiting_obs at this decision (concession v2)
    k: int = -1  # index of the response this pick answered
    valid: dict | None = None  # {opts, board, codes}: this decision's own checks
    substep: int = -1  # physical option step within k, including skipped forced steps


@dataclass
class Decision:
    """One select message and the response to it: the source of one decision-table row (analysis-v1.md §2)."""

    k: int  # index into the replay's responses
    seat: int
    turn: int
    msg_type: int
    opts: list[tuple[str, int, int, int]]  # [kind, code, loc, seq]
    pick: int | list[int]
    info: dict  # lp, turn_player, phase, chain, counts
    valid: dict  # {opts, board, codes}
    forced: bool
    truth: dict | None = None  # keep_truth: {"hands": [codes0, codes1], "deck": [n0, n1]}


@dataclass
class GameStreams:
    samples: list[Sample] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    stopped: str | None = None  # why the stream stopped before the replay's end
    decisions: list[Decision] = field(default_factory=list)  # keep_decisions: every select + response
    unknown_codes: set[int] = field(default_factory=set)  # raw codes outside our card DB, seen in an obs


class _Query:
    """`Duel.query_location` over MyCard's engine, for `filter.refresh_packet`."""

    def __init__(self, core, pd) -> None:
        self.core, self.pd = core, pd

    def query_location(self, player: int, location: int, flags: int = 0):
        return legacy.parse_field(
            self.core.query_field(self.pd, player, location, legacy.QUERY_FLAGS), player, location
        )


def _codes(cards, faceup_only: bool) -> Counter:
    return Counter(c.code for c in cards if c is not None and (not faceup_only or c.position & C.POS_FACEUP))


class StreamReplay:
    """Feed `Core.replay(..., on_buffer=self.on_buffer)`; read `self.out` afterwards."""

    def __init__(
        self, core, r: dict, cards: dict, ours: set[int], keep_obs: bool = False, keep_info: bool = False,
        keep_waiting: bool = False, keep_decisions: bool = False, keep_counts: bool = False, keep_truth: bool = False,
    ) -> None:
        self.core, self.cards, self.keep_obs, self.keep_info = core, cards, keep_obs, keep_info
        self.keep_waiting = keep_waiting
        self.keep_decisions, self.keep_counts, self.keep_truth = keep_decisions, keep_counts, keep_truth
        self.ours = np.array(sorted(ours), dtype=np.int64)  # codes our model knows; the rest are counted
        self.code_map = legacy.load_code_map()
        self.out = GameStreams()
        # the replay's own deck lists: the views must see the raw codes the stream's messages carry (an alt-art
        # code remapped here would no longer match the cards the refreshes name, and the deck count would drift)
        self.decks = [[list(part) for part in r["decks"][s]] for s in (0, 1)]
        (m0, e0), (m1, e1) = self.decks
        self.views = {s: StreamView({"main": list(self.decks[s][0]), "extra": list(self.decks[s][1])}, cards, s)
                      for s in (0, 1)}  # fmt: skip
        for s, v in self.views.items():
            v.feed(build_start(r["lp"], len(m0), len(e0), len(m1), len(e1), s))
        self.q = None
        self._resp_k = 0  # responses fed so far (the select's decision-table `k`)

    def _canon(self, code: int) -> int:
        """A code in our terms for the decision table: the alt-art map, then the DB alias / lowest id, else raw."""
        return canonical_code(code, self.cards, self.code_map)

    def _refresh(self, refs) -> None:
        for ref in refs:
            for s, v in self.views.items():
                pkt = F.refresh_packet(self.q, ref, s)
                if pkt is not None:
                    v.feed(pkt)

    def on_buffer(self, pd, data: bytes, resp: bytes | None) -> None:
        if self.out.stopped:
            return
        self.q = _Query(self.core, pd)
        for old in legacy.split(data):
            t = old[0]
            if t in M.SELECT_TYPES:
                self._refresh(F.before_refreshes(bytes([t, old[1]])))
                if resp is None:  # the recording ends here (surrender, timeout, disconnect): a normal end
                    self.out.counts["ended_waiting"] += 1
                    return
                self._select(old, resp)
                return
            new = legacy.translate(old)
            if new is None:
                self.out.counts["dropped_msgs"] += 1
                continue
            self._refresh(F.before_refreshes(new))
            for s, v in self.views.items():
                f = F.filtered_message(new, s)
                if f is not None:
                    v.feed(f)
            self._refresh(F.after_refreshes(new))

    def _select(self, old: bytes, resp: bytes) -> None:
        k, self._resp_k = self._resp_k, self._resp_k + 1
        msg = legacy.hide_select(legacy.parse_select(old))
        seat = msg.player
        view = self.views[seat]
        view.feed_select(copy.deepcopy(msg))
        pool = lambda: view._known_pool(seat)
        picks = legacy.match(make_decision(copy.deepcopy(msg), self.cards, pool), msg, resp)
        if (
            picks is None
        ):  # outside our action space (idle shuffle-hand, sort keep-order): skipped, stream goes on
            self.out.counts[f"outside_{C_NAMES.get(msg.type, msg.type)}"] += 1
            view.answer_outside(resp)
            return
        d = make_decision(copy.deepcopy(msg), self.cards, pool)
        truth = self._truth() if self.keep_truth else None
        counts = self._counts(view) if self.keep_counts else None
        rows: list[dict] = []
        forced_only = len(picks) == 1
        for substep, p in enumerate(picks):
            opts = d.options()
            ok_codes = True
            if len(opts) > 1:
                if not view.needs_answer:
                    self.out.stopped = "view settled a multi-option step"
                    return
                opts_ok = view.opts == opts[:MAX_OPTIONS]
                if not opts_ok:
                    self.out.counts["opts_mismatch"] += 1
                if p >= MAX_OPTIONS:
                    self.out.counts["past_max"] += 1
                    self.out.stopped = "pick past MAX_OPTIONS"
                    return
                bad = self._check_board(view, seat)
                obs = view.obs()
                self.out.counts["codes_remapped"] += legacy.remap_codes(obs, self.code_map)
                unknown = self._count_unknown(obs)
                ok_codes = unknown == 0
                wobs = None
                if self.keep_waiting:
                    wobs = self.views[1 - seat].waiting_obs()
                    self.out.counts["codes_remapped"] += legacy.remap_codes(wobs, self.code_map)
                    self._count_unknown(wobs)
                valid = {
                    "opts": opts_ok,
                    "board": not any(kk.startswith("board_mismatch") for kk in bad),
                    "codes": ok_codes,
                }
                self.out.samples.append(
                    Sample(
                        seat,
                        view.state.turn,
                        msg.type,
                        len(view.opts),
                        p,
                        obs if self.keep_obs else None,
                        self._info(view) if self.keep_info else None,
                        wobs,
                        k,
                        valid,
                        substep,
                    )
                )
                self.out.counts["samples"] += 1
                rows.append({"opts": opts, "pick": p, "valid": valid})
                view.take(p)
            elif self.keep_decisions and forced_only and not rows:
                # a fully forced select (one legal option): kept for the table, never counted (no existing caller
                # records it, so `out.counts` and `out.samples` stay exactly as before)
                bad = self._check_board(view, seat, count=False)
                obs = view.obs()
                legacy.remap_codes(obs, self.code_map)
                ok_codes = self._count_unknown(obs, count=False) == 0
                rows.append({
                    "opts": opts,
                    "pick": 0,
                    "valid": {
                        "opts": True,
                        "board": not any(kk.startswith("board_mismatch") for kk in bad),
                        "codes": ok_codes,
                    },
                })
            d.choose(p)
        if self.keep_decisions and rows:
            self.out.decisions.append(
                Decision(
                    k=k,
                    seat=seat,
                    turn=view.state.turn,
                    msg_type=msg.type,
                    opts=self._opt_rows(rows[0]["opts"]),
                    pick=rows[0]["pick"] if len(rows) == 1 else [r["pick"] for r in rows],
                    info={
                        "lp": list(view.state.lp),
                        "turn_player": view.state.turn_player,
                        "phase": view.state.phase,
                        "chain": len(view.state.chain),
                        "counts": counts,
                    },
                    valid={kk: all(r["valid"][kk] for r in rows) for kk in ("opts", "board", "codes")},
                    forced=len(rows) == 1 and len(rows[0]["opts"]) == 1,
                    truth=truth,
                )
            )

    def _opt_rows(self, opts) -> list[tuple[str, int, int, int]]:
        """`[kind, code, loc, seq]` per option, with the code in our terms (`code_map`, alias, lowest id)."""
        out = []
        for o in opts:
            code = (o.code or (o.card.code if o.card is not None else 0)) & 0x7FFFFFFF
            out.append((
                o.kind.name.lower(),
                self._canon(code) if code else 0,
                o.card.location if o.card is not None else 0,
                o.card.sequence if o.card is not None else 0,
            ))
        return out

    def _counts(self, view: StreamView) -> list[list[int]]:
        """Public counts per seat, seat 0 first: [hand, deck, extra, gy, banished, mzone, szone]."""
        st = view.state
        out = []
        for p in (0, 1):
            if p == st.seat:  # our own extra deck: the view tracks no rows for it, the engine has the count
                extra = len(self.q.query_location(p, C.LOCATION_EXTRA))
            else:
                extra = len(st.lists[(p, C.LOCATION_EXTRA)])
            out.append([
                len(st.lists[(p, C.LOCATION_HAND)]),
                int(st.deck_count[p]),
                extra,
                len(st.lists[(p, C.LOCATION_GRAVE)]),
                len(st.lists[(p, C.LOCATION_REMOVED)]),
                sum(c is not None for c in st.slots[(p, C.LOCATION_MZONE)]),
                sum(c is not None for c in st.slots[(p, C.LOCATION_SZONE)]),
            ])
        return out

    def _truth(self) -> dict:
        """The true hidden information at this decision: both hands (codes, in slot order) and deck counts.

        The hand is the duel's own slot (sequence) order, not sorted: a known slot `s` of a seat's view is
        the true card `hands[seat][s]` (hand slots are compact).
        """
        hands = []
        for p in (0, 1):
            cards = self.q.query_location(p, C.LOCATION_HAND)
            hands.append([c.code for c in cards if c is not None and c.code])
        deck = [len(self.q.query_location(p, C.LOCATION_DECK)) for p in (0, 1)]
        return {"hands": hands, "deck": deck}

    def _info(self, view: StreamView) -> dict:
        st, cm = view.state, self.code_map
        opts = [(o.kind.name.lower(), cm.get(c, c), o.card.location if o.card is not None else 0)
                for o in view.opts for c in [o.code or (o.card.code if o.card is not None else 0)]]  # fmt: skip
        return {
            "opts": opts,
            "lp": list(st.lp),
            "turn_player": st.turn_player,
            "phase": st.phase,
            "chain": len(st.chain),
        }

    def _count_unknown(self, obs: dict, count: bool = True) -> int:
        n = 0
        for e in CODE_COLUMNS:
            if e["key"] in obs:
                c = np.asarray(obs[e["key"]][..., e["col"]], dtype=np.int64).ravel()
                c = c[c >= 10000]  # smaller values in desc columns are system-string ids, not cards
                i = np.searchsorted(self.ours, c).clip(max=len(self.ours) - 1)
                miss = self.ours[i] != c
                hit = int(miss.sum())
                if hit:
                    n += hit
                    self.out.unknown_codes.update(int(x) for x in c[miss])
        if count and n:
            self.out.counts["codes_unknown"] += n
        return n

    def _check_board(self, view: StreamView, seat: int, count: bool = True) -> Counter:
        st = view.state
        bad = Counter()
        bad["board_checks"] += 1
        true_hand = self.q.query_location(seat, C.LOCATION_HAND)
        if _codes(st.lists[(seat, C.LOCATION_HAND)], False) != _codes(true_hand, False):
            bad["board_mismatch_hand"] += 1
        for p in (0, 1):
            for loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
                if _codes(st.slots[(p, loc)], True) != _codes(self.q.query_location(p, loc), True):
                    bad[f"board_mismatch_{'m' if loc == C.LOCATION_MZONE else 's'}zone"] += 1
            for loc in (C.LOCATION_GRAVE, C.LOCATION_REMOVED):
                if _codes(st.lists[(p, loc)], True) != _codes(self.q.query_location(p, loc), True):
                    bad["board_mismatch_" + ("grave" if loc == C.LOCATION_GRAVE else "removed")] += 1
        if count:
            self.out.counts.update(bad)
        return bad


C_NAMES = {v: k[4:] for k, v in vars(C).items() if k.startswith("MSG_") and isinstance(v, int)}


def _same_replay_reply(msg: int, generated: bytes, original: bytes) -> bool:
    if msg not in (C.MSG_SELECT_CARD, C.MSG_SELECT_TRIBUTE, C.MSG_SELECT_SUM):
        return generated == original
    if generated == b"\xff" * 4:
        return generated == original

    def indices(reply):
        if len(reply) < 4:
            return None
        encoding = int.from_bytes(reply[:4], "little")
        if encoding == 3:
            return tuple(i for i in range(8 * (len(reply) - 4)) if reply[4 + i // 8] & (1 << (i % 8)))
        if encoding > 2 or len(reply) < 8:
            return None
        count = int.from_bytes(reply[4:8], "little")
        width = (4, 2, 1)[encoding]
        if len(reply) != 8 + count * width:
            return None
        picks = sorted(int.from_bytes(reply[i:i + width], "little") for i in range(8, len(reply), width))
        return tuple(picks) if len(set(picks)) == count else None

    expected = indices(generated)
    return expected is not None and expected == indices(original)


def _replay_path(decision, reply: bytes, cards) -> list[int]:
    """Canonical order for unwitnessed replies, with bounded depth and option attempts."""
    remaining = 20_000
    msg = decision.msg.type

    def at_depth(branch, depth):
        nonlocal remaining
        options = branch.options()[:MAX_OPTIONS]
        if not options:
            return None, False
        if not depth:
            return None, True
        deeper = False
        for index, _ in enumerate(options):
            if remaining == 0:
                raise ValueError("option search exceeded its work budget")
            remaining -= 1
            child = copy.deepcopy(branch, {id(cards): cards})
            output = child.choose(index)
            if output is not None:
                if _same_replay_reply(msg, output, reply):
                    return [index], False
                continue
            suffix, has_deeper = at_depth(child, depth - 1)
            if suffix is not None:
                return [index, *suffix], False
            deeper |= has_deeper
        return None, deeper

    for depth in range(1, 10):
        path, deeper = at_depth(decision, depth)
        if path is not None:
            return path
        if not deeper:
            break
    raise ValueError("missing replay evidence: no reproducible response within option search bounds")


def read_scoring_rows(game: dict) -> list[dict]:
    """Read keyed scoring rows. Historical compact decisions have no response/substep evidence."""
    rows = game.get("rows")
    if game.get("row_basis") != "replayed_substeps" or not isinstance(rows, list):
        raise ValueError("missing replay evidence: replay the game to recover keyed substeps")
    previous = (-1, -1)
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("invalid scoring decision row")
        key = row.get("k"), row.get("substep")
        if any(type(x) is not int or x < 0 for x in key) or key <= previous:
            raise ValueError("invalid or unordered scoring decision identity")
        previous = key
    return rows


def replay_scoring_rows(record: dict, engine=None) -> dict:
    """Replay this backend's full v2 record as independent Python substeps.

    The same population rule as StreamReplay.samples applies. Retain physical response/substep
    keys through forced steps and never join over an invalid step.
    """
    from decklight.analysis.table import _duel_counts, _opt_rows, row
    from decklight.engine.duel import Engine
    from decklight.engine.env import PyEnv
    from decklight.play.match_record import config_of
    from decklight.play.replay_turns import lps

    table = record.get("table", [])
    responses = record.get("responses", [])
    if (record.get("format") != "decklight.match/2" or record.get("kind") != "full" or not responses
            or record.get("source") not in ("engine", "yrpx", "converted") or len(table) != len(responses)):
        raise ValueError("missing replay evidence: supply a full replay with matching response rows")
    engine = Engine() if engine is None else engine
    env = PyEnv(engine, config_of(record), auto_single=False)
    obs = env.reset()
    rows, adjacency = [], []
    forced_steps = 0
    preceding = None
    for k, response in enumerate(responses):
        if obs is None or table[k]["k"] != k or env.player != response["seat"] or table[k]["seat"] != env.player:
            raise ValueError(f"response {k} has inconsistent decision identity")
        want = bytes.fromhex(response["r"])
        select = env.dec.msg.type
        path = response.get("opt")
        if path is None:
            path = _replay_path(env.dec, want, engine.cards)
        first = None
        for substep, pick in enumerate(path):
            if obs is None or len(env.duel.responses) != k or not 0 <= pick < len(env.opts):
                raise ValueError(f"response {k} substep {substep} is outside the pending decision")
            opts = _opt_rows(env.opts)
            step = row(
                k=k, turn=env.duel.turn, seat=env.player, tp=env.duel.turn_player,
                phase=env.duel.phase, msg=select, chain=env.duel.chain_len, lp=lps(env),
                count=_duel_counts(env.duel), opts=opts, pick=pick, forced=len(opts) == 1, valid=table[k]["valid"],
            )
            if first is None:
                first = step
            eligible = all(step["valid"].values())
            if not eligible:
                preceding = None
            if step["forced"]:
                forced_steps += 1
            else:
                if preceding is not None:
                    adjacency.append([preceding, len(rows)])
                preceding = len(rows) if eligible else None
                rows.append({
                    **step, "substep": substep, "legal_mask": obs["action_mask"].astype(int).tolist(),
                    "chosen_code": opts[pick][1],
                })
            obs = env.step(pick)
        if len(env.duel.responses) != k + 1 or not _same_replay_reply(select, env.duel.responses[k], want):
            raise ValueError(f"response {k}: engine reply differs from the recording")
        merged = {**first, "pick": path if len(path) > 1 else path[0], "forced": len(path) == 1 and first["forced"]}
        if any(table[k].get(key) != val for key, val in merged.items()):
            raise ValueError(f"response {k}: replay evidence disagrees with the stored decision")
    return {
        "row_basis": "replayed_substeps", "responses": len(responses),
        "forced_steps": forced_steps, "rows": rows, "adjacency": adjacency,
    }
