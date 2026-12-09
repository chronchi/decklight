"""MyCard board / option-key helpers shared by the S2 builder and the ADR 0013 oracle checks.

These are the reviewed functions of the internal start builder moved to a module with no C++ env dependency
(`CppEnv` needs the compiled extension, `Core` does not), so a read-only oracle check can reuse them unchanged:
`CodeMap`, `KeyReplay`, `query_board`, `board_core`, `deal_core`, `cut_core`, `pick_seat`, `KIND`, `BOARD_KEYS`.
The builder imports them from here; behaviour is identical.
"""

from __future__ import annotations

import bisect
import copy
from collections import Counter

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine.actions import Kind, make_decision
from decklight.engine.obs import LOC_ID
from decklight.mycard import legacy
from decklight.mycard.start_board import position_class
from decklight.mycard.stream_replay import StreamReplay

KIND = {int(k): k.name.lower() for k in Kind}
BOARD_KEYS = ("mzone", "szone", "gy", "rem")


class CodeMap(dict):
    """MyCard card code -> our code (`legacy.load_code_map`), plus an alt-art print for a code our DB lacks.

    MyCard prints alternate arts under their own codes and sometimes under OCG ids we do not ship: the table covers
    the common ones, and a code that is still unknown here is mapped to our print within the alt-art convention's 20
    (the same rule as the internal card-use alt-art map). A code our DB does know is returned unchanged, so
    this never renames a card we ship; a wrong guess can only cost a game (the board check still decides).
    """

    def __init__(self, base: dict[int, int], ours: dict) -> None:
        super().__init__(base)
        self._known = set(ours)
        self._codes = sorted(self._known)
        self._alias = {c: int(d.alias) for c, d in ours.items()}
        self._guessed: dict[int, int] = {}

    def alt(self, code: int) -> int | None:
        """Our print of an unknown MyCard code, or None (nearest candidate inside ±19 whose alias fits the family)."""
        i = bisect.bisect_left(self._codes, code - 19)
        best = None
        while i < len(self._codes) and self._codes[i] <= code + 19:
            o, d = self._codes[i], abs(self._codes[i] - code)
            a = self._alias.get(o, 0)
            if d and (a in (0, code) or abs(a - code) < 20) and (best is None or d < best[0]):
                best = (d, o)
            i += 1
        return None if best is None else best[1]

    def get(self, code, default=None):
        code = int(code)
        v = dict.get(self, code)
        if v is not None:
            return v
        if code in self._known:
            return code
        v = self._guessed.get(code)
        if v is None:
            v = self.alt(code)
            if v is None:
                return default
            self._guessed[code] = v
        return v


# --- MyCard side: replay one record and capture the deal + the human's decisions ---------------------------------


def query_board(core, pd, p: int, loc: int) -> list:
    return legacy.parse_field(core.query_field(pd, p, loc, legacy.QUERY_FLAGS), p, loc)


def board_core(core, pd, code_map: dict) -> dict:
    """MyCard's board for both seats: field rows, GY / banished / hand multisets, deck size."""
    out = {}
    for p in (0, 1):
        out[p] = {
            "mzone": {s: (code_map.get(c.code, c.code), position_class(C.LOCATION_MZONE, c.position))
                      for s, c in enumerate(query_board(core, pd, p, C.LOCATION_MZONE)) if c is not None},
            "szone": {s: (code_map.get(c.code, c.code), position_class(C.LOCATION_SZONE, c.position))
                      for s, c in enumerate(query_board(core, pd, p, C.LOCATION_SZONE)) if c is not None},
            "gy": Counter(code_map.get(c.code, c.code) for c in query_board(core, pd, p, C.LOCATION_GRAVE) if c),
            "rem": Counter(code_map.get(c.code, c.code) for c in query_board(core, pd, p, C.LOCATION_REMOVED) if c),
            "hand": Counter(code_map.get(c.code, c.code) for c in query_board(core, pd, p, C.LOCATION_HAND) if c),
            "deck": sum(c is not None for c in query_board(core, pd, p, C.LOCATION_DECK)),
        }  # fmt: skip
    return out


def deal_core(core, pd, code_map: dict) -> dict:
    """The deal MyCard's engine holds at the first decision: deck order (end = top) and hand order (draw order)."""
    def q(p, loc):
        return [code_map.get(c.code, c.code) for c in query_board(core, pd, p, loc) if c is not None]

    return {p: {"deck": q(p, C.LOCATION_DECK), "hand": q(p, C.LOCATION_HAND), "extra": q(p, C.LOCATION_EXTRA)}
            for p in (0, 1)}


def cut_core(core, pd, code_map, lp):
    """Fields needed at the training cut beyond the matcher’s board view."""
    cut = {}
    for p in (0, 1):
        monsters = {slot: card for slot, card in enumerate(query_board(core, pd, p, C.LOCATION_MZONE)) if card}
        cut[p] = {
            "lp": int(lp[p]),
            "monster_stats": {s: (c.attack, c.defense) for s, c in monsters.items()},
            "materials": {s: tuple(code_map.get(n, n) for n in c.overlay)
                          for s, c in monsters.items() if c.overlay},
            "grave_order": tuple(code_map.get(c.code, c.code) for c in query_board(core, pd, p, C.LOCATION_GRAVE) if c),
        }
    return cut


class KeyReplay(StreamReplay):
    """`StreamReplay` + the full option key of each human sample (the parent keeps only (kind, code, location)).

    `keys[i]` is sample i's pick as (kind, code, location id, own-card, arg): the arg tells one zone
    (MSG_SELECT_PLACE) apart from another, and `own` is the controller in the picker's frame (obs `actions` col 8).
    """

    def __init__(self, *a, code_map: dict | None = None, **kw) -> None:
        super().__init__(*a, **kw)
        self.keys: list[tuple | None] = []
        self.code_map = code_map or {}  # the codes are recorded in our numbering, like every board comparison

    def _select(self, old: bytes, resp: bytes) -> None:
        start = len(self.out.samples)
        keys = self._keys(old, resp)
        super()._select(old, resp)
        n = len(self.out.samples) - start
        keys = keys or []
        self.keys.extend(keys[:n])
        if len(keys) < n:  # the parent recorded a sample this helper could not key: never guess
            self.keys.extend([None] * (n - len(keys)))
            self.out.counts["keys_short"] += n - len(keys)

    def _keys(self, old: bytes, resp: bytes) -> list[tuple] | None:
        msg = legacy.hide_select(legacy.parse_select(old))
        seat = msg.player
        pool = lambda: self.views[seat]._known_pool(seat)
        picks = legacy.match(make_decision(copy.deepcopy(msg), self.cards, pool), msg, resp)
        if picks is None:  # outside our action space (idle shuffle-hand, sort keep-order): the parent skips it too
            return None
        d, out = make_decision(copy.deepcopy(msg), self.cards, pool), []
        for p in picks:
            opts = d.options()
            if len(opts) > 1:  # the parent records a sample here
                o = opts[p]
                code = o.code or (o.card.code if o.card is not None else 0)
                code = int(self.code_map.get(int(code), int(code)))  # alt-art / OCG print -> our code
                seq = 0 if o.card is None or o.card.location == C.LOCATION_DECK else o.card.sequence + 1
                out.append((KIND[o.kind], code, LOC_ID.get(o.card.location, 0) if o.card is not None else 0,
                            int(o.card.controller == seat) if o.card is not None else -1, int(o.arg),
                            int(seq)))  # fmt: skip
            d.choose(p)
        return out


def pick_seat(data: bytes) -> int:
    """The picker's seat of the select message in `data` (-1 when there is none)."""
    for old in legacy.split(data) if data else ():
        if old[0] in M.SELECT_TYPES:
            try:
                return int(legacy.hide_select(legacy.parse_select(old)).player)
            except Exception:  # noqa: BLE001 - a malformed message must not hide the game's other data
                return -1
    return -1


