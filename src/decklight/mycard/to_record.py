"""A MyCard `.yrp` replay → match record v2, `kind:"full"`, `source:"mycard"` (`docs/design/analysis-v1.md` §1).

The record replays in MyCard's core of its date, not ours: `engine.core` is `mycard/<rev>`, `engine.scripts` is
the scripts date `yrp2_replay.Core.as_of` picked, and `decks[i].main` is the replay's own add order (every card at
sequence 0, `deck_add:"edopro"`). `game` is the sha256 of the `.yrp` bytes.

The end is honest (§1, review A#6): MyCard's recordings stop waiting for the next response; that is `no_response`,
never "surrender". The winner, when the header names one, is kept, and `result` agrees with `end`.

The table and `truth` come from the replay's own per-decision records (`StreamReplay(keep_decisions=True,
keep_counts=True, keep_truth=True)`): `truth.turn_ends` holds both hands (codes) and both deck counts at each
turn's last decision, for corpus statistics only.

Alt-art / pre-release codes: deck lists and option codes were already read as our codes by the replay
(`play.stream.canonical_code`); a code still outside our card DB is kept raw and listed in `codes.unknown`.
"""

from __future__ import annotations

import hashlib
import struct

from decklight.analysis import records2, table
from decklight.engine import constants as C
from decklight.play import match_record as MR
from decklight.play.stream import canonical_code_kind


# --- the per-seat view stream: what each seat's StreamView was fed (`views`) --------------------------------

# MyCard's selects are in the old core's layout; `decklight-view` reads EDOPro's. `pack_select` is the inverse of
# `legacy.parse_select` for the parsed dataclass (the `raw` field keeps the old bytes, which a Rust reader cannot
# parse). Round-trip: `M.parse_one(pack_select(legacy.parse_select(old)))` has the same fields as the old select.


def _u8(v: int) -> bytes:
    return struct.pack("<B", int(v))


def _u16(v: int) -> bytes:
    return struct.pack("<H", int(v))


def _u32(v: int) -> bytes:
    return struct.pack("<I", int(v))


def _u64(v: int) -> bytes:
    return struct.pack("<Q", int(v))


def _card_info(c) -> bytes:  # code u32, controller u8, location u8, sequence u32, position u32
    return _u32(c.code) + _u8(c.controller) + _u8(c.location) + _u32(c.sequence) + _u32(c.position)


def _card_seq32(c) -> bytes:  # code u32, con u8, loc u8, seq u32
    return _u32(c.code) + _u8(c.controller) + _u8(c.location) + _u32(c.sequence)


def _card_seq8(c) -> bytes:  # code u32, con u8, loc u8, seq u8
    return _u32(c.code) + _u8(c.controller) + _u8(c.location) + _u8(c.sequence)


def _chain_short(o) -> bytes:  # idle/battle activatable
    return _card_seq32(o.card) + _u64(o.description) + _u8(o.client_mode)


def _chain_full(o) -> bytes:  # SELECT_CHAIN
    return _card_info(o.card) + _u64(o.description) + _u8(o.client_mode)


def _list(items, fn) -> bytes:
    return _u32(len(items)) + b"".join(fn(x) for x in items)


def pack_select(msg) -> bytes:
    """A parsed `engine.messages.Select` in EDOPro's wire layout (the inverse of `legacy.parse_select`)."""
    t = msg.type
    b = bytearray([t, msg.player])
    match t:
        case C.MSG_SELECT_IDLECMD:
            b += _list(msg.summonable, _card_seq32)
            b += _list(msg.spsummonable, _card_seq32)
            b += _list(msg.repositionable, _card_seq8)
            b += _list(msg.msetable, _card_seq32)
            b += _list(msg.ssetable, _card_seq32)
            b += _list(msg.activatable, _chain_short)
            b += _u8(msg.can_battle_phase) + _u8(msg.can_end_phase) + _u8(msg.can_shuffle)
        case C.MSG_SELECT_BATTLECMD:
            b += _list(msg.activatable, _chain_short)
            b += _list(msg.attackable, lambda x: _card_seq8(x[0]) + _u8(x[1]))
            b += _u8(msg.can_main2) + _u8(msg.can_end_phase)
        case C.MSG_SELECT_EFFECTYN:
            b += _card_info(msg.card) + _u64(msg.description)
        case C.MSG_SELECT_YESNO:
            b += _u64(msg.description)
        case C.MSG_SELECT_OPTION:
            b += _u8(len(msg.options)) + b"".join(_u64(x) for x in msg.options)
        case C.MSG_SELECT_CARD:
            b += _u8(msg.cancelable) + _u32(msg.min) + _u32(msg.max) + _list(msg.cards, _card_info)
        case C.MSG_SELECT_UNSELECT_CARD:
            b += _u8(msg.finishable) + _u8(msg.cancelable) + _u32(msg.min) + _u32(msg.max)
            b += _list(msg.selectable, _card_info) + _list(msg.unselectable, _card_info)
        case C.MSG_SELECT_CHAIN:
            b += _u8(msg.spe_count) + _u8(msg.forced) + _u32(msg.hint_timing) + _u32(msg.hint_timing_other)
            b += _list(msg.chains, _chain_full)
        case C.MSG_SELECT_PLACE | C.MSG_SELECT_DISFIELD:
            b += _u8(msg.count) + _u32(msg.flag)
        case C.MSG_SELECT_POSITION:
            b += _u32(msg.code) + _u8(msg.positions)
        case C.MSG_SELECT_TRIBUTE:
            b += _u8(msg.cancelable) + _u32(msg.min) + _u32(msg.max)
            b += _list(msg.cards, lambda x: _card_seq32(x[0]) + _u8(x[1]))
        case C.MSG_SELECT_COUNTER:
            b += _u16(msg.counter_type) + _u16(msg.count)
            b += _list(msg.cards, lambda x: _card_seq8(x[0]) + _u16(x[1]))
        case C.MSG_SELECT_SUM:
            b += _u8(msg.at_least) + _u32(msg.acc) + _u32(msg.min) + _u32(msg.max)
            b += _list(msg.must, lambda x: _card_info(x[0]) + _u32(x[1]))
            b += _list(msg.cards, lambda x: _card_info(x[0]) + _u32(x[1]))
        case C.MSG_SORT_CARD | C.MSG_SORT_CHAIN:
            b += _list(msg.cards, lambda c: _u32(c.code) + _u8(c.controller) + _u32(c.location) + _u32(c.sequence))
        case C.MSG_ANNOUNCE_RACE:
            b += _u8(msg.count) + _u64(msg.available)
        case C.MSG_ANNOUNCE_ATTRIB:
            b += _u8(msg.count) + _u32(msg.available)
        case C.MSG_ANNOUNCE_CARD:
            b += _u8(len(msg.opcodes)) + b"".join(_u64(x) for x in msg.opcodes)
        case C.MSG_ANNOUNCE_NUMBER:
            b += _u8(len(msg.options)) + b"".join(_u64(x) for x in msg.options)
        case C.MSG_ROCK_PAPER_SCISSORS:
            pass
        case _:
            raise ValueError(f"select type {t:#x} has no EDOPro layout")
    return bytes(b)


class ViewRecorder:
    """The exact STOC_GAME_MSG streams a `StreamReplay` feeds its two `StreamView`s, plus the responses.

    Wrap a `StreamReplay` before `Core.replay`; `messages[s]` is every packet seat s's view received (filtered
    core messages, the host's before/after refresh packets and its own select, packed by `pack_select`), in order.
    `responses[s]` holds the raw response of each of seat s's selects, in the same order. These are the bytes a
    Rust `StreamSource` folds in, so `views` rebuilds exactly the seat's table (`analysis-v1.md` §2).
    """

    def __init__(self, sr) -> None:
        from decklight.edopro.protocol import build_start

        self.messages: list[list[bytes]] = [[], []]
        self.responses: list[list[bytes]] = [[], []]
        self.picks: list[list[list[int]]] = [[], []]
        self._cur: list[list[int]] = [[], []]
        self._auto_at: list[int | None] = [None, None]
        for s, v in sr.views.items():
            # StreamReplay feeds MSG_START before a recorder can wrap it; the view's state still holds the
            # deal (LP and both deck counts), so the stream starts with the same packet the seating applies.
            st = v.state
            start = build_start(
                st.lp[0], st.deck_count[0], len(sr.decks[0][1]), st.deck_count[1], len(sr.decks[1][1]), s
            )
            self.messages[s].append(start)
            orig_feed, orig_select = v.feed, v.feed_select
            orig_take, orig_outside = v.take, v.answer_outside

            def feed(pkt, s=s, orig_feed=orig_feed):
                if pkt:
                    self.messages[s].append(bytes(pkt))
                orig_feed(pkt)

            def feed_select(msg, s=s, orig_select=orig_select, v=v):
                self.messages[s].append(pack_select(msg))
                self._auto_at[s] = None  # only this select's own auto may be replaced by a later answer_outside
                self._cur[s] = []
                orig_select(msg)
                # A fully forced select settles inside feed_select: option 0, and its EDOPro response is `_auto`
                if v._auto is not None:
                    self.responses[s].append(bytes(v._auto))
                    self.picks[s].append([0])
                    self._auto_at[s] = len(self.responses[s]) - 1

            def take(i, s=s, orig_take=orig_take):
                self._cur[s].append(int(i))
                resp = orig_take(i)
                if resp is not None:  # the last pick of the response: the wire bytes, once per select
                    self.responses[s].append(bytes(resp))
                    self.picks[s].append(self._cur[s])
                    self._cur[s] = []
                    self._auto_at[s] = None
                return resp

            def answer_outside(resp, s=s, orig_outside=orig_outside):
                # a select outside our action space: no EDOPro response to match. A fully forced one already
                # appended `_auto` in feed_select; replace that slot instead of adding a second.
                self._cur[s] = []
                if self._auto_at[s] is not None:
                    self.responses[s][self._auto_at[s]] = b""
                    self.picks[s][self._auto_at[s]] = []
                    self._auto_at[s] = None
                else:
                    self.responses[s].append(b"")
                    self.picks[s].append([])
                return orig_outside(resp)

            v.feed, v.feed_select, v.take, v.answer_outside = feed, feed_select, take, answer_outside


def _iso(ts: int) -> str:
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _winner(r: dict) -> int | None:
    """MyCard's `[Winner]` name marker (the replay itself carries no winner field)."""
    hits = [i for i, n in enumerate(r["names"]) if n.startswith("[Winner]")]
    return hits[0] if len(hits) == 1 else None


def to_record(
    raw: bytes,
    r: dict,
    sr,
    *,
    outcome: str | None,
    date: str | None,
    core_rev: str | None,
    cards: dict,
    app: str = "decklight-import/2",
    views=None,
) -> dict:
    """Build the v2 record from a replayed game. `sr`: the `StreamReplay` with `keep_decisions/counts/truth`.

    `outcome`: `yrp2_replay.Core.replay`'s outcome (`end` / `out_of_responses` / ...); `date`: the scripts date
    that replayed it; `core_rev`: MyCard's core revision; `cards`: our card DB (for `codes.unknown`); `views`: the
    `ViewRecorder` wrapped around `sr` before the replay (the two seats' filtered message streams, §"seat view").
    """
    if not sr.out.decisions:
        raise ValueError("to_record: the replay recorded no decision (build StreamReplay with keep_decisions=True)")
    if any(d.truth is None for d in sr.out.decisions):
        raise ValueError("to_record: a decision has no truth (build StreamReplay with keep_truth=True)")
    rows = table.from_mycard(sr.out)
    truth = table.turn_ends_from_rows(rows, [d.truth for d in sr.out.decisions])
    winner = _winner(r)
    view0 = sr.views[0].state
    turn = max(int(x["turn"]) for x in rows) if rows else int(view0.turn)
    end_lp = [int(view0.lp[0]), int(view0.lp[1])]
    if outcome == "end" and winner is not None:
        kind = "lp0" if end_lp[1 - winner] <= 0 else "win_msg"
        reason = None
    else:
        kind = "no_response"
        reason = "the recording stops waiting for the next response (never a surrender)"
    seat_of_k = {d.k: d.seat for d in sr.out.decisions}
    decks, deck_remaps, guessed = [], 0, {}
    for s in (0, 1):
        parts = []
        for part in sr.decks[s]:
            out = []
            for c in part:
                mapped, how = canonical_code_kind(c, cards, sr.code_map)
                if how == "remapped" and mapped != c:
                    deck_remaps += 1
                elif how == "guessed":
                    guessed[(c, mapped)] = None
                out.append(mapped)
            parts.append(out)
        main, extra = parts
        decks.append({"main": main, "extra": extra, "hash": MR.deck_hash(main, extra)})
    rec = {
        "format": records2.FORMAT,
        "id": MR.uuid7(int(r["start_time"]) * 1000),
        "created": _iso(int(r["start_time"])),
        "app": app,
        "source": "mycard",
        "engine": {
            "core": f"mycard/{core_rev}" if core_rev else "mycard/unknown",
            "scripts": date or "unknown",
        },
        "importer": records2.IMPORTER,
        "cards": {"pack": f"mycard/{date or 'unknown'}", "sha256": "0" * 64, "server": True},
        "rules": {
            "duel_flags": str(r["duel_flag"]),
            "start_lp": int(r["lp"]),
            "start_hand": int(r["hand"]),
            "draw_count": int(r["draw"]),
        },
        "kind": "full",
        "game": hashlib.sha256(raw).hexdigest(),
        "engine_seed": [str(w) for w in r["seeds"]],
        "first": view0.first_player,
        "deck_add": "edopro",
        "decks": decks,
        "seats": [{"type": "human"}, {"type": "human"}],
        "mode": "online",
        "responses": [
            {"seat": int(seat_of_k.get(k, -1)), "r": resp.hex(), "opt": None}
            for k, resp in enumerate(r["responses"])
        ],
        "result": {"winner": winner, "turns": turn, "surrendered": False, "disconnected": False},
        "end": {"kind": kind, "winner": winner, "lp": end_lp, "turn": turn, **({"reason": reason} if reason else {})},
        "codes": {
            "remapped": int(sr.out.counts.get("codes_remapped", 0)) + deck_remaps,
            "guessed": [[raw, mapped] for raw, mapped in sorted(guessed)],
            "unknown": [],
        },
        "table": rows,
        "truth": truth,
    }
    if views is not None:
        rec["views"] = [[m.hex() for m in part] for part in views.messages]
        rec["view_responses"] = [[r.hex() for r in part] for part in views.responses]
        rec["view_picks"] = [list(part) for part in views.picks]
    known = set(cards)
    deck_unknown = {c for d in rec["decks"] for c in d["main"] + d["extra"] if c not in known}
    rec["codes"]["unknown"] = sorted(set(sr.out.unknown_codes) | deck_unknown)
    return rec
