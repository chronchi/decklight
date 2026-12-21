"""Board/prompt/event builders for the web client (W1 server side).

The human's view is built from `obs.Board(duel, human)` — the same visibility
rules as the model's own observation — over the full zone layout from `query.py`.
`uid` is `<controller>:<location>:<sequence>:<code>`: stable while a card stays
in one place (a move changes location/sequence; a different card reusing a slot
changes the code), so the client can animate moves. The core exposes no
per-card identity beyond (controller, location, sequence, code) and no
counters, so `counters` is always 0.
"""

from __future__ import annotations

import re
import sqlite3
import struct
from pathlib import Path

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine.actions import Kind, zone_bit
from decklight.engine.obs import Board
from decklight.engine.resources import default_cdbs

ROOT = Path(__file__).resolve().parents[3]
STRINGS_CONF = ROOT / "third_party" / "edopro-strings.conf"

PHASE_NAMES = {
    C.PHASE_DRAW: "draw", C.PHASE_STANDBY: "standby", C.PHASE_MAIN1: "main1",
    C.PHASE_BATTLE_START: "battle", C.PHASE_BATTLE_STEP: "battle",
    C.PHASE_DAMAGE: "battle", C.PHASE_DAMAGE_CAL: "battle", C.PHASE_BATTLE: "battle",
    C.PHASE_MAIN2: "main2", C.PHASE_END: "end",
}

_LOC_ZONES = {
    C.LOCATION_HAND: "hand", C.LOCATION_GRAVE: "gy", C.LOCATION_REMOVED: "banished",
    C.LOCATION_EXTRA: "extra", C.LOCATION_DECK: "deck", C.LOCATION_OVERLAY: "extra",
}

# The `view.loc.*` enum token of a location (the `select` branch of
# `view.prompt.effectyn_in`); empty for a location with no word.
_LOC_KEYS = {
    C.LOCATION_HAND: "hand", C.LOCATION_GRAVE: "gy", C.LOCATION_REMOVED: "banished",
    C.LOCATION_EXTRA: "extra", C.LOCATION_DECK: "deck", C.LOCATION_MZONE: "mzone",
    C.LOCATION_SZONE: "szone", C.LOCATION_OVERLAY: "overlay",
}

_LOC_WORDS = {
    C.LOCATION_HAND: "hand", C.LOCATION_GRAVE: "GY", C.LOCATION_REMOVED: "banishment",
    C.LOCATION_EXTRA: "Extra Deck", C.LOCATION_DECK: "Deck", C.LOCATION_MZONE: "Monster Zone",
    C.LOCATION_SZONE: "Spell & Trap Zone", C.LOCATION_OVERLAY: "Xyz Materials",
}
_FMT = re.compile(r"%l?[sdux]|%X")
_GENERIC_TRIGGER = (0, 221)  # system strings "Activate the [Trigger] Effect of %ls from [%ls]?"


def _fill(text: str, name: str = "", loc: str = "") -> str:
    """Fill EDOPro printf placeholders (%ls name, %ls location, ...) as its client does;
    no raw placeholder ever reaches the player."""
    if not text or "%" not in text:
        return text
    args = [name, loc]
    out = _FMT.sub(lambda m: args.pop(0) if args else "", text)
    out = out.replace('""', "").replace("[]", "").replace("  ", " ")
    return out.strip()


def _loc_word(ref) -> str:
    return _LOC_WORDS.get(getattr(ref, "location", 0), "") if ref is not None else ""


_VERBS = {
    Kind.SUMMON: "normal", Kind.SPSUMMON: "special", Kind.MSET: "set",
    Kind.SSET: "set_spell", Kind.REPOS: "position", Kind.ACTIVATE: "activate",
    Kind.TO_BATTLE: "to_battle", Kind.TO_MAIN2: "to_main2", Kind.TO_END: "end_turn",
    Kind.PASS: "pass", Kind.YES: "yes", Kind.NO: "no", Kind.OPTION: "option",
    Kind.SELECT: "select", Kind.UNSELECT: "unselect", Kind.FINISH: "finish",
    Kind.CANCEL: "cancel", Kind.PLACE: "place", Kind.POSITION: "position",
    Kind.NUMBER: "announce", Kind.ATTRIBUTE: "announce", Kind.RACE: "announce",
    Kind.DECLARE: "announce", Kind.SORT: "sort", Kind.COUNTER: "select",
    Kind.RPS: "select",
}

_SAY = {
    Kind.SUMMON: "Normal Summons", Kind.SPSUMMON: "Special Summons",
    Kind.REPOS: "changes the position of", Kind.MSET: "sets a monster",
    Kind.SSET: "sets a spell/trap", Kind.ACTIVATE: "activates",
    Kind.ATTACK: "attacks with", Kind.TO_BATTLE: "enters the Battle Phase",
    Kind.TO_MAIN2: "goes to Main Phase 2", Kind.TO_END: "ends the turn",
    Kind.YES: "uses the effect of", Kind.NO: "declines the effect of",
    Kind.OPTION: "chooses", Kind.SELECT: "selects", Kind.UNSELECT: "unselects",
    Kind.FINISH: "finishes the selection", Kind.CANCEL: "cancels",
    Kind.PLACE: "places in", Kind.POSITION: "chooses position for",
    Kind.NUMBER: "declares the number", Kind.ATTRIBUTE: "declares the attribute",
    Kind.RACE: "declares the type", Kind.DECLARE: "declares the card",
    Kind.SORT: "orders", Kind.COUNTER: "removes counters from",
    Kind.RPS: "plays rock-paper-scissors", Kind.PASS: "passes",
}

# Verbs whose _SAY wording needs a card name to read as a sentence (a bare
# "Chooses" / "Selects" is the bug). Announce verbs (NUMBER/ATTRIBUTE/RACE)
# read fine without one ("declares the number"), so they stay out.
_NEEDS_OBJECT = {
    Kind.SUMMON, Kind.SPSUMMON, Kind.REPOS, Kind.MSET, Kind.SSET, Kind.ACTIVATE,
    Kind.ATTACK, Kind.YES, Kind.NO, Kind.OPTION, Kind.SELECT, Kind.UNSELECT,
    Kind.POSITION, Kind.SORT, Kind.COUNTER,
}

# Generic wording for the bot's hidden actions (the client learns nothing).
_HIDDEN_SAY = {
    Kind.ACTIVATE: "activates a face-down card", Kind.SELECT: "selects a card",
    Kind.UNSELECT: "selects a card", Kind.SUMMON: "summons a monster",
    Kind.SPSUMMON: "special summons a monster", Kind.MSET: "sets a monster",
    Kind.SSET: "sets a spell/trap", Kind.REPOS: "changes a monster's position",
    Kind.POSITION: "chooses a position", Kind.YES: "uses a hidden effect",
    Kind.NO: "declines a hidden effect", Kind.OPTION: "chooses an effect",
    Kind.ATTACK: "attacks with a hidden monster", Kind.PLACE: "chooses a zone",
}

_HIDDEN_KEYS = {
    Kind.ACTIVATE: "view.hidden.activate",
    Kind.SELECT: "view.hidden.select",
    Kind.UNSELECT: "view.hidden.select",
    Kind.SUMMON: "view.hidden.summon",
    Kind.SPSUMMON: "view.hidden.spsummon",
    Kind.MSET: "view.hidden.mset",
    Kind.SSET: "view.hidden.sset",
    Kind.REPOS: "view.hidden.repos",
    Kind.POSITION: "view.hidden.position",
    Kind.YES: "view.hidden.effect_yes",
    Kind.NO: "view.hidden.effect_no",
    Kind.OPTION: "view.hidden.option",
    Kind.ATTACK: "view.hidden.attack",
    Kind.PLACE: "view.hidden.place",
}

# Duel-log verb + its `view.say.*` key (the key owns the whole sentence, §1.4).
_SAY_KEYS = {
    Kind.SUMMON: "view.say.summon", Kind.SPSUMMON: "view.say.spsummon",
    Kind.REPOS: "view.say.repos", Kind.MSET: "view.say.mset",
    Kind.SSET: "view.say.sset", Kind.ACTIVATE: "view.say.activate",
    Kind.ATTACK: "view.say.attack", Kind.TO_BATTLE: "view.say.to_battle",
    Kind.TO_MAIN2: "view.say.to_main2", Kind.TO_END: "view.say.end_turn",
    Kind.YES: "view.say.effect_yes", Kind.NO: "view.say.effect_no",
    Kind.OPTION: "view.say.choose", Kind.SELECT: "view.say.select",
    Kind.UNSELECT: "view.say.unselect", Kind.FINISH: "view.say.finish",
    Kind.CANCEL: "view.say.cancel", Kind.PLACE: "view.say.place_in",
    Kind.POSITION: "view.say.position_for", Kind.NUMBER: "view.say.declare_number",
    Kind.ATTRIBUTE: "view.say.declare_attribute", Kind.RACE: "view.say.declare_type",
    Kind.DECLARE: "view.say.declare_card", Kind.SORT: "view.say.order",
    Kind.COUNTER: "view.say.remove_counters", Kind.RPS: "view.say.rock_paper_scissors",
    Kind.PASS: "view.say.pass",
}

# History rows the chain prompt walks back over: they are not the event being answered.
_CHAIN_SKIP = {Kind.TO_BATTLE, Kind.TO_MAIN2, Kind.TO_END, Kind.PASS, Kind.NO, Kind.PLACE}


def english(text: str, msg: str | None = None, args: dict | None = None) -> dict:
    """One translatable message: the frozen English plus its `{msg, args}` (schema §1.1).

    `msg` is None only where no catalog entry can reproduce the English (the unnamed
    card's "a face-down card" / a named card declaration): that text stays untranslatable
    content and travels without a key.
    """
    out: dict = {"text": text}
    if msg is not None:
        out["msg"] = msg
        out["args"] = args or {}
    return out


def attach(frame: dict, message: dict) -> dict:
    """Put a message's `msg`/`args` beside its English field (a no-op without a key)."""
    if message.get("msg") is not None:
        frame["msg"] = message["msg"]
        frame["args"] = message.get("args") or {}
    return frame


def message_json(message: dict) -> dict:
    """The bare `{msg, args}` of a message (a nested argument, §5.2)."""
    return {"msg": message["msg"], "args": message.get("args") or {}}


def _capitalize(text: str) -> str:
    return text[:1].upper() + text[1:] if text else ""


def _loc_key(ref) -> str:
    return _LOC_KEYS.get(getattr(ref, "location", 0), "") if ref is not None else ""


def _hidden_key(kind) -> str:
    return _HIDDEN_KEYS.get(kind, "view.hidden.other")


def _event_english(kind, code: int, is_public: bool, me: bool) -> dict:
    """One history row's English plus its `{msg, args}` (the Rust `event_english`)."""
    if not me and not is_public:
        base = _HIDDEN_SAY.get(kind, "makes a hidden move") if kind is not None else "makes a hidden move"
        return english(_capitalize(base), _hidden_key(kind))
    nm = DB.names().get(code, f"#{code}") if code else ""
    if kind is Kind.PLACE:  # the zone itself is not in the history row
        if not nm:
            return english("Chooses a zone", "view.say.place_anonymous")
        return english(f"Places {nm}", "view.say.place", {"card": code})
    if not nm and kind in _NEEDS_OBJECT:
        return english(_capitalize(_HIDDEN_SAY.get(kind, "makes a hidden move")), _hidden_key(kind))
    verb = _SAY.get(kind, "plays") if kind is not None else "plays"
    key = _SAY_KEYS.get(kind, "view.say.plays") if kind is not None else "view.say.plays"
    text = _capitalize(f"{verb} {nm}".strip())
    # A card arg is a passcode; rows whose English carries a name they do not pass stay text-only.
    takes_card = key == "view.say.plays" or (kind is not None and kind in _NEEDS_OBJECT)
    if key == "view.say.declare_card" or (takes_card and nm):
        return english(text, key, {"card": code})
    if not nm and not takes_card:
        return english(text, key)
    return english(text)


class _Db:
    """Card names, effect texts and description strings (lazy, cached)."""

    def __init__(self) -> None:
        self._names: dict[int, str] | None = None
        self._texts: dict[int, str] | None = None
        self._sys: dict[int, str] | None = None
        self._card_strs: dict[int, list[str]] | None = None
        self._stats: dict[int, tuple] | None = None

    def names(self) -> dict[int, str]:
        if self._names is None:
            out: dict[int, str] = {}
            for path in default_cdbs():
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    for code, name in con.execute("SELECT id, name FROM texts").fetchall():
                        out[int(code)] = str(name)
                finally:
                    con.close()
            self._names = out
        return self._names

    def stats(self) -> dict[int, tuple]:
        """code -> (attack, defense, level, rank, link, type) from the card DB."""
        if self._stats is None:
            out: dict[int, tuple] = {}
            for path in default_cdbs():
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    rows = con.execute(
                        "SELECT id, type, atk, def, level FROM datas").fetchall()
                finally:
                    con.close()
                for code, type_, atk, dfn, level in rows:
                    level = int(level)
                    lv = -(level & 0xFF) if level < 0 else level & 0xFF
                    rank = link_rating = 0
                    if type_ & C.TYPE_XYZ:
                        rank = lv
                        lv = 0
                    if type_ & C.TYPE_LINK:
                        link_rating = lv
                        lv = 0
                        dfn = 0
                    out[int(code)] = (int(atk), int(dfn), lv, rank, link_rating, int(type_))
            self._stats = out
        return self._stats

    def effect_text(self, code: int) -> str:
        if self._texts is None:
            out: dict[int, str] = {}
            for path in default_cdbs():
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    for c, desc in con.execute("SELECT id, desc FROM texts").fetchall():
                        out.setdefault(int(c), str(desc or ""))
                finally:
                    con.close()
            self._texts = out
        import re

        return re.sub(r"\s+", " ", self._texts.get(int(code), "")).strip()

    def desc_text(self, hi: int, lo: int) -> str:
        """Text of an engine description id (card str<lo+1> or system string lo)."""
        hi, lo = int(hi), int(lo)
        if hi <= 0:
            if self._sys is None:
                sys: dict[int, str] = {}
                if STRINGS_CONF.exists():
                    for line in STRINGS_CONF.read_text(encoding="utf-8").splitlines():
                        if line.startswith("!system "):
                            _, num, *rest = line.split(" ", 2)
                            if num.isdigit() and rest:
                                sys[int(num)] = rest[0].strip()
                self._sys = sys
            return self._sys.get(lo, "")
        if self._card_strs is None:
            out: dict[int, list[str]] = {}
            cols = ", ".join(f"str{i}" for i in range(1, 17))
            for path in default_cdbs():
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    for row in con.execute(f"SELECT id, {cols} FROM texts").fetchall():
                        out[int(row[0])] = [str(x or "") for x in row[1:]]
                finally:
                    con.close()
            self._card_strs = out
        strs = self._card_strs.get(hi, [])
        t = strs[lo].strip() if 0 <= lo < len(strs) else ""
        return "" if "%" in t else t


DB = _Db()


# --- cards ---


def _uid(controller: int, location: int, sequence: int, code: int) -> str:
    return f"{controller}:{location:#x}:{sequence}:{code}"


def _blank_card(uid: str) -> dict:
    return {"uid": uid, "code": 0, "name": None, "faceup": False, "pos": None,
            "atk": 0, "def": 0, "level": 0, "rank": 0, "link": 0,
            "counters": 0, "overlays": []}


def _pos_of(location: int, position: int) -> str | None:
    fd = bool(position & C.POS_FACEDOWN)
    if location == C.LOCATION_MZONE:
        if fd:
            return "set"
        if position & C.POS_FACEUP_ATTACK:
            return "atk"
        return "def"
    if location in (C.LOCATION_SZONE,):
        return "set" if fd else None
    return None


def _full_card(controller: int, location: int, sequence: int, code: int, *,
               faceup: bool, pos: str | None, atk: int = 0, dfn: int = 0,
               level: int = 0, rank: int = 0, link: int = 0,
               overlays: list | None = None) -> dict:
    names = DB.names()
    return {"uid": _uid(controller, location, sequence, code), "code": code,
            "name": names.get(code, f"#{code}"), "faceup": faceup, "pos": pos,
            "atk": atk, "def": dfn, "level": level, "rank": rank, "link": link,
            "counters": 0, "overlays": overlays or []}


def _state_card(c, *, visible: bool) -> dict:
    """A queried board card as the viewer sees it (hidden zone cards: code 0)."""
    uid = _uid(c.controller, c.location, c.sequence, c.code if visible else 0)
    if not visible:
        d = _blank_card(uid)
        d["pos"] = _pos_of(c.location, c.position)
        return d
    overlays = [_full_card(c.controller, C.LOCATION_OVERLAY, i, code, faceup=True, pos=None)
                for i, code in enumerate(c.overlay)]
    faceup = True if c.location == C.LOCATION_HAND else bool(c.position & C.POS_FACEUP)
    return _full_card(c.controller, c.location, c.sequence, c.code, faceup=faceup,
                      pos=_pos_of(c.location, c.position), atk=c.attack, dfn=c.defense,
                      level=c.level, rank=c.rank, link=c.link, overlays=overlays)


def _named_card(code: int, uid: str) -> dict:
    """A card known only by code (history entries): stats from the DB when known."""
    st = DB.stats().get(int(code))
    if st is None:
        return _full_card(0, 0, 0, int(code), faceup=True, pos=None)
    atk, dfn, level, rank, link, _type = st
    d = _full_card(0, 0, 0, int(code), faceup=True, pos=None,
                   atk=atk, dfn=dfn, level=level, rank=rank, link=link)
    d["uid"] = uid
    return d


def _visible(controller: int, c, me: int) -> bool:
    return controller == me or Board._public(c)


# --- view ---


def build_view(env, human_seat: int, reveal_all: bool = False) -> dict:
    """The human's board view (hidden hand/banished cards are null entries).

    With `reveal_all` every card is visible (spectator replay: both hands face-up).
    """
    duel = env.duel
    me = human_seat
    q = {(p, loc): duel.query_location(p, loc) for p in (0, 1)
         for loc in (C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE,
                     C.LOCATION_GRAVE, C.LOCATION_REMOVED, C.LOCATION_EXTRA,
                     C.LOCATION_DECK)}
    field = duel.query_field()
    from decklight.engine.query import lps

    lp = lps(field)
    from decklight.engine.query import parse_chain

    chain = parse_chain(field)

    def side(p: int) -> dict:
        mine = True if reveal_all else p == me
        hand = []
        for c in q[(p, C.LOCATION_HAND)]:
            if c is None:
                continue
            hand.append(_state_card(c, visible=True) if mine or Board._public(c) else None)
        mz = q[(p, C.LOCATION_MZONE)]
        mzone = [_slot(c, mine, p) for c in list(mz[:5]) + [None] * (5 - len(mz[:5]))]
        emz = [_slot(c, mine, p) for c in list(mz[5:7]) + [None] * (2 - len(mz[5:7]))]
        sz = q[(p, C.LOCATION_SZONE)]
        szone = [_slot(c, mine, p) for c in list(sz[:5]) + [None] * (5 - len(sz[:5]))]
        fz = sz[5] if len(sz) > 5 else None
        fcard = _slot(fz, mine, p) if fz is not None else None
        gy = [_state_card(c, visible=True) for c in q[(p, C.LOCATION_GRAVE)] if c is not None]
        ban = []
        for c in q[(p, C.LOCATION_REMOVED)]:
            if c is None:
                continue
            ban.append(_state_card(c, visible=True)
                       if mine or Board._public(c) else None)
        extra_all = [c for c in q[(p, C.LOCATION_EXTRA)] if c is not None]
        if mine:
            extra = [_state_card(c, visible=True) for c in extra_all]
        else:
            extra = [_state_card(c, visible=True) for c in extra_all
                     if c.position & C.POS_FACEUP]
        deck_n = sum(c is not None for c in q[(p, C.LOCATION_DECK)])
        return {"lp": max(0, lp[p] - (1 << 32) if lp[p] >= 1 << 31 else lp[p]), "deck": deck_n, "extra_count": len(extra_all),
                "hand": hand, "mzone": mzone, "emz": emz, "szone": szone,
                "field": fcard, "gy": gy, "banished": ban, "extra": extra}

    def _slot(c, mine: bool, p: int) -> dict | None:
        if c is None:
            return None
        if mine or Board._public(c):
            return _state_card(c, visible=True)
        return _state_card(c, visible=False)

    chain_out = []
    for ch in chain:
        found = None
        for p in (0, 1):
            for loc in (C.LOCATION_MZONE, C.LOCATION_SZONE, C.LOCATION_HAND,
                        C.LOCATION_GRAVE, C.LOCATION_REMOVED):
                for c in q[(p, loc)]:
                    # The location must match too: without it a same-code card at the same index in
                    # another zone (e.g. a hidden hand card) stood in for the chain card (A2b-3b leak).
                    if (c is not None and c.controller == ch.controller and c.location == ch.location
                            and c.sequence == ch.sequence and c.code == ch.code):
                        found = c
                        break
        # Every chained card was announced, so its code is public even while
        # the card itself is still hidden (e.g. a hand trap); the slot lookup
        # only fills in live stats when the same card is still there.
        card = (_state_card(found, visible=True) if found is not None
                else _named_card(ch.code, _uid(ch.controller, ch.location,
                                               ch.sequence, ch.code)))
        chain_out.append({"card": card,
                          "controller": "you" if ch.controller == me else "bot"})
    return {"turn": duel.turn, "phase": PHASE_NAMES.get(duel.phase, "main1"),
            "turn_player": "you" if duel.turn_player == me else "bot",
            "you": side(me), "bot": side(1 - me), "chain": chain_out}


# --- prompt ---


def _prompt_kind(msg) -> str:
    if isinstance(msg, M.SelectIdleCmd):
        return "idle"
    if isinstance(msg, M.SelectBattleCmd):
        return "battle"
    if isinstance(msg, M.SelectChain):
        return "chain"
    if isinstance(msg, (M.SelectEffectYn,)):
        return "effectyn"
    if isinstance(msg, M.SelectYesNo):
        return "yesno"
    if isinstance(msg, M.SelectOption):
        return "option"
    if isinstance(msg, (M.SelectCard, M.SelectTribute, M.SelectSum, M.SelectUnselectCard)):
        return "card"
    if isinstance(msg, M.SelectPlace):
        return "place"
    if isinstance(msg, M.SelectPosition):
        return "position"
    if isinstance(msg, (M.AnnounceNumber, M.AnnounceRace, M.AnnounceAttrib,
                        M.AnnounceCard, M.RockPaperScissors)):
        return "announce"
    if isinstance(msg, M.SortCards):
        return "sort"
    if isinstance(msg, M.SelectCounter):
        return "counter"
    return "card"


def _select_hint(env, human_seat: int) -> str:
    """The engine's select hint (MSG_HINT HINT_SELECTMSG) for the pending decision."""
    for raw in reversed(env.duel.trace):
        if raw[0] != C.MSG_HINT or len(raw) < 11:
            continue
        if raw[1] == C.HINT_SELECTMSG and raw[2] == human_seat:
            (data,) = struct.unpack_from("<Q", raw, 3)
            return _fill(DB.desc_text(data >> 20, data & 0xFFFFF))
    return ""


def _phase_label(phase: str) -> str:
    return {"draw": "Draw Phase", "standby": "Standby Phase", "main1": "Main Phase 1",
            "battle": "Battle Phase", "main2": "Main Phase 2",
            "end": "End Phase"}.get(phase, phase)


def zone_label(arg: int, human_seat: int, selecting_player: int) -> str:
    """Words for a SelectPlace option arg, from the human's point of view.

    Columns count from the human's left (the opponent's board is mirrored on
    screen: their seq 0 is the human's rightmost column). The two Extra
    Monster Zone halves and the two Pendulum Zones are left/right from the
    human's view. `selecting_player` is the seat that was asked (rel in
    `zone_bit` is relative to it).
    """
    rel, loc, seq = zone_bit(arg)
    mine = (selecting_player ^ rel) == human_seat
    who = "Your" if mine else "Opponent's"
    if loc == C.LOCATION_MZONE:
        if seq >= 5:  # the shared Extra Monster Zone: left cell holds your seq 5 / their seq 6
            side = "left" if (seq == 5) == mine else "right"
            return f"Extra Monster Zone ({side})"
        col = seq + 1 if mine else 5 - seq
        return f"{who} Monster Zone {col}"
    if seq <= 4:
        col = seq + 1 if mine else 5 - seq
        return f"{who} Spell & Trap Zone {col}"
    if seq == 5:
        return f"{who} Field Zone"
    side = "left" if (seq == 6) == mine else "right"
    return f"{who} Pendulum Zone ({side})"


def zone_text(arg: int, human_seat: int, selecting_player: int) -> dict:
    """The typed `{msg, args}` of a SelectPlace option (V44): the English plus the client's picker data.

    `side` is `you|opp`, `zone` is `mzone|szone|field|pendulum|emz`, `seq` the 0-based slot in
    that side's own orientation, `col` the 1-5 the user reads and `slot` left/right for EMZ/pendulum.
    """
    rel, loc, seq = zone_bit(arg)
    mine = (selecting_player ^ rel) == human_seat
    side = "you" if mine else "opp"
    if loc == C.LOCATION_MZONE:
        if seq >= 5:
            slot = "left" if (seq == 5) == mine else "right"
            return english(zone_label(arg, human_seat, selecting_player), "view.zone.emz",
                           {"side": side, "zone": "emz", "seq": None, "col": None, "slot": slot})
        col = seq + 1 if mine else 5 - seq
        return english(zone_label(arg, human_seat, selecting_player), "view.zone.mzone",
                       {"side": side, "zone": "mzone", "seq": seq, "col": col, "slot": None})
    if seq <= 4:
        col = seq + 1 if mine else 5 - seq
        return english(zone_label(arg, human_seat, selecting_player), "view.zone.szone",
                       {"side": side, "zone": "szone", "seq": seq, "col": col, "slot": None})
    if seq == 5:
        return english(zone_label(arg, human_seat, selecting_player), "view.zone.field",
                       {"side": side, "zone": "field", "seq": None, "col": None, "slot": None})
    slot = "left" if (seq == 6) == mine else "right"
    return english(zone_label(arg, human_seat, selecting_player), "view.zone.pendulum",
                   {"side": side, "zone": "pendulum", "seq": None, "col": None, "slot": slot})


def _place_card_hint(env, human_seat: int) -> int | None:
    """The passcode a pending SelectPlace moves (its HINT_SELECTMSG), if the engine sent one."""
    for raw in reversed(env.duel.trace):
        if raw[0] != C.MSG_HINT or len(raw) < 11:
            continue
        if raw[1] == C.HINT_SELECTMSG and raw[2] == human_seat:
            (data,) = struct.unpack_from("<Q", raw, 3)
            return int(data) & 0xFFFFFFFF
    return None


def _place_card_name(env, human_seat: int) -> str:
    """The card a pending SelectPlace is moving, from its HINT_SELECTMSG.

    Every engine path that asks for a zone first announces the moving card's
    code that way (operations.cpp); without it the placement is anonymous.
    """
    code = _place_card_hint(env, human_seat)
    return DB.names().get(code, "") if code else ""


def _prompt_english(env, human_seat: int, kind: str, view: dict, msg) -> dict:
    """The prompt's English plus its `{msg, args}` (byte-identical to the Rust `prompt_english`)."""
    if kind == "idle":
        phase = view["phase"]
        return english(f"Your move — {_phase_label(phase)}", "view.prompt.idle", {"phase": phase})
    if kind == "battle":
        return english("Battle Phase — choose your attack", "view.prompt.battle")
    if kind == "chain":
        # Name the event being answered: walk back over the chain-resolution/quiet rows
        # (Battle Phase, Main 2, End, a pass, a decline, a zone placement) to the first
        # public event; hidden opponent rows are skipped so the prompt never leaks a card.
        for e in reversed(getattr(env, "history", [])):
            try:
                kind_ = Kind(e.row[0])
            except ValueError:
                kind_ = None
            if kind_ in _CHAIN_SKIP:
                continue
            me = e.actor == human_seat
            if not e.public and not me:
                continue
            said = _event_english(kind_, e.row[2], e.public, me)
            if not said["text"].strip():
                continue
            who_text, who = ("You", "you") if me else ("Opponent", "opponent")
            text = f"{who_text}: {said['text'].rstrip('.')}. Chain?"
            if said.get("msg") is not None:
                return english(text, "view.prompt.chain",
                               {"who": who, "said": message_json(said)})
            return english(text)
        return english("Respond to the chain?", "view.prompt.chain_plain")
    if kind == "effectyn":
        c = _ref_card(env, human_seat, msg.card)
        raw_name = (c or {}).get("name")
        named = isinstance(raw_name, str) and bool(raw_name)
        nm = raw_name if named else "this card"
        code = (c or {}).get("code") or getattr(msg.card, "code", 0) or 0
        hi, lo = msg.description >> 20, msg.description & 0xFFFFF
        loc = _loc_word(msg.card)
        if hi <= 0 and lo in _GENERIC_TRIGGER:  # no effect-specific text: say where it is
            if not loc:
                return english(f"Use {nm}'s effect?",
                               "view.prompt.effectyn" if named else None,
                               {"card": code} if named else None)
            return english(f"Use {nm}'s effect in the {loc}?",
                           "view.prompt.effectyn_in" if named else None,
                           {"card": code, "zone": _loc_key(msg.card)} if named else None)
        d = _fill(DB.desc_text(hi, lo), nm, loc)
        if not d:
            return english(f"Use {nm}'s effect?",
                           "view.prompt.effectyn" if named else None,
                           {"card": code} if named else None)
        return english(f'Use {nm}\'s effect? ("{d}")',
                       "view.prompt.effectyn_text" if named else None,
                       {"card": code, "text": d} if named else None)
    if kind == "yesno":
        d = _fill(DB.desc_text(msg.description >> 20, msg.description & 0xFFFFF))
        return english(d, "view.prompt.yesno_text", {"text": d}) if d else english(
            "Answer yes or no", "view.prompt.yesno")
    if kind == "option":
        return english("Choose one of the effect's options", "view.prompt.option")
    if kind == "card":
        hint = _select_hint(env, human_seat)
        if hint:
            base, base_msg = hint, english(hint, "view.prompt.card_hint", {"text": hint})
        else:
            base, base_msg = "Select the card(s)", english("Select the card(s)", "view.prompt.card")
        if hasattr(msg, "min") and hasattr(msg, "max"):
            if msg.max > msg.min:
                return english(f"{base} (pick {msg.min}–{msg.max})", "view.prompt.card_pick_range",
                               {"prompt": message_json(base_msg), "min": int(msg.min), "max": int(msg.max)})
            if msg.min == 1 and msg.max == 1:
                return english(f"{base} (pick 1)", "view.prompt.card_pick_one",
                               {"prompt": message_json(base_msg)})
        return base_msg
    if kind == "place":
        nm = _place_card_name(env, human_seat)
        if not nm:
            return english("Choose a zone", "view.prompt.place")
        code = _place_card_hint(env, human_seat) or 0
        return english(f"Choose a zone for {nm}", "view.prompt.place_card", {"card": code})
    if kind == "position":
        # Name the monster when the DB knows its passcode; an unnamed card keeps the old sentence
        # (the frozen `en` entry assumes a named card, so that frame stays text-only like place).
        nm = DB.names().get(msg.code, "") if isinstance(msg, M.SelectPosition) and msg.code else ""
        if nm:
            return english(f"Choose a battle position for {nm}", "view.prompt.position_card",
                           {"card": msg.code})
        return english("Choose a battle position", "view.prompt.position")
    if kind == "announce":
        if isinstance(msg, M.AnnounceCard):
            return english("Declare a card", "view.prompt.announce_card")
        return english("Make your declaration", "view.prompt.announce")
    if kind == "sort":
        return english("Order the cards", "view.prompt.sort")
    return english("Choose", "view.prompt.choose")


def _prompt_text(env, human_seat: int, kind: str, view: dict, msg) -> str:
    return _prompt_english(env, human_seat, kind, view, msg)["text"]


def _prompt_card(env, human_seat: int, kind: str, view: dict, msg) -> dict | None:
    """The card the prompt is about: the message's own card when it names one
    (effect yes/no, the monster whose position is chosen); else the activating
    card on top of the chain."""
    if kind == "effectyn":
        return _ref_card(env, human_seat, msg.card)
    if isinstance(msg, M.SelectPosition) and msg.code:
        return _named_card(msg.code, f"pos:{msg.code}")
    if getattr(msg, "card", None) is not None and hasattr(msg.card, "location"):
        return _ref_card(env, human_seat, msg.card)
    if kind == "place":
        return None  # the message names no card; the chain top would be the wrong one
    if view["chain"]:
        return view["chain"][-1]["card"]
    return None


def _ref_card(env, human_seat: int, ref, board=None) -> dict | None:
    """An option's card as the human sees it (hidden field cards: code 0)."""
    if ref is None:
        return None
    board = board if board is not None else Board(env.duel, human_seat)
    r = board.row_of(ref)
    if r >= 0:
        row = board.rows[r]
        d = _state_card(row.card, visible=row.visible)
        if d["code"] and ref.location not in (C.LOCATION_MZONE, C.LOCATION_SZONE):
            d["faceup"] = True  # revealed to the chooser (own Deck/GY/hand in a selection)
        return d
    if ref.controller == human_seat or ref.location in (C.LOCATION_DECK, C.LOCATION_EXTRA):
        return _named_card(ref.code, _uid(ref.controller, ref.location,
                                          ref.sequence, ref.code))
    d = _blank_card(_uid(ref.controller, ref.location, ref.sequence, 0))
    d["pos"] = "set"
    return d


def _where(ref, human_seat: int) -> dict | None:
    if ref is None:
        return None
    if ref.location == C.LOCATION_MZONE:
        zone = "mzone" if ref.sequence < 5 else "emz"
    elif ref.location == C.LOCATION_SZONE:
        zone = "field" if ref.sequence == 5 else "szone"
    else:
        zone = _LOC_ZONES.get(ref.location, "deck")
    return {"side": "you" if ref.controller == human_seat else "bot",
            "zone": zone, "seq": ref.sequence}


def _verb(opt) -> str:
    if opt.kind == Kind.ATTACK:
        return "direct" if opt.arg else "attack"
    return _VERBS.get(opt.kind, opt.kind.name.lower())


def _effect(opt) -> str | None:
    if opt.kind in (Kind.ACTIVATE, Kind.OPTION, Kind.YES, Kind.NO) and opt.desc:
        hi, lo = opt.desc >> 20, opt.desc & 0xFFFFF
        if hi <= 0 and lo in _GENERIC_TRIGGER and opt.kind in (Kind.YES, Kind.NO):
            return None  # the prompt text already says it
        nm = DB.names().get(getattr(opt.card, "code", 0), "") if opt.card is not None else ""
        return _fill(DB.desc_text(hi, lo), nm, _loc_word(opt.card)) or None
    return None


def _label_english(opt, card: dict | None, where: dict | None, effect: str | None,
                   human_seat: int | None = None, selecting_player: int | None = None,
                   prompt_kind: str | None = None) -> dict:
    """An option's label plus its `{msg, args}` (the Rust `label_english`, V20-V46)."""
    raw_name = (card or {}).get("name") if card else None
    named = isinstance(raw_name, str) and bool(raw_name)
    nm = raw_name if named else ("a face-down card" if card is not None else "")
    code = (card or {}).get("code", 0) if card else 0

    def with_card(msg: str) -> str | None:
        return msg if named else None

    k = opt.kind
    # A chain window's decline is the engine's PASS (kind 11); a kind 13 there would be the same answer.
    on_chain = prompt_kind == "chain"
    if k == Kind.PASS:
        if on_chain:
            return english("Don't chain", "view.label.dont_chain")
        return english("Pass", "view.label.pass")
    if k == Kind.YES:
        if not nm:
            return english("Yes", "view.label.yes")
        return english(f"Yes — use {nm}", with_card("view.label.yes_card"), {"card": code})
    if k == Kind.NO:
        if not nm:
            if on_chain:
                return english("Don't chain", "view.label.dont_chain")
            return english("No", "view.label.no")
        return english(f"No — decline {nm}", with_card("view.label.decline"), {"card": code})
    if k == Kind.FINISH:
        return english("Done", "view.label.done")
    if k == Kind.CANCEL:
        return english("Cancel", "view.label.cancel")
    if k == Kind.TO_BATTLE:
        return english("Go to Battle Phase", "view.label.to_battle")
    if k == Kind.TO_MAIN2:
        return english("Go to Main Phase 2", "view.label.to_main2")
    if k == Kind.TO_END:
        return english("End the turn", "view.label.end_turn")
    if k == Kind.ATTACK:
        return english(f"Direct attack with {nm}", with_card("view.label.direct_attack"), {"card": code}) if opt.arg else english(
            f"Attack with {nm}", with_card("view.label.attack"), {"card": code})
    if k == Kind.SUMMON:
        return english(f"Normal Summon {nm}", with_card("view.label.normal_summon"), {"card": code})
    if k == Kind.SPSUMMON:
        return english(f"Special Summon {nm}", with_card("view.label.special_summon"), {"card": code})
    if k == Kind.MSET:
        return english(f"Set {nm} (monster)", with_card("view.label.set_monster"), {"card": code})
    if k == Kind.SSET:
        return english(f"Set {nm}", with_card("view.label.set_spell"), {"card": code})
    if k == Kind.ACTIVATE:
        base = f"Activate {nm}"
        if effect:
            return english(f'{base} ("{effect}")',
                           "view.label.activate_effect" if named else None,
                           {"card": code, "effect": effect} if named else None)
        return english(base, with_card("view.label.activate"), {"card": code})
    if k == Kind.REPOS:
        return english(f"Change {nm}'s position", with_card("view.label.change_position"), {"card": code})
    if k == Kind.POSITION:
        text, key = {1: ("Attack Position", "view.label.pos_attack"),
                     2: ("Face-down Attack", "view.label.pos_fd_attack"),
                     4: ("Defense Position", "view.label.pos_defense"),
                     8: ("Face-down Defense", "view.label.pos_fd_defense")}.get(
                         opt.arg, ("Choose a position", "view.label.pos_choose"))
        return english(text, key)
    if k == Kind.NUMBER:
        return english(f"Declare {opt.arg}", "view.label.declare_number", {"n": int(opt.arg)})
    if k in (Kind.RACE, Kind.ATTRIBUTE):
        hex_code = f"{opt.arg:#x}"
        return english(f"Declare ({hex_code})", "view.label.declare_code", {"code": hex_code})
    if k == Kind.DECLARE:
        return english(nm) if nm else english("Declare a card", "view.prompt.announce_card")
    if k == Kind.SORT:
        return english(f"Put {nm} next", with_card("view.label.put_next"), {"card": code})
    if k == Kind.OPTION:
        if effect:
            return english(effect, "view.label.option_effect", {"effect": effect})
        return english(f"Option {opt.arg + 1}", "view.label.option", {"n": int(opt.arg) + 1})
    if k == Kind.SELECT:
        zone = where["zone"] if where and where.get("zone") not in ("hand", "deck") else None
        if not nm:
            return english("Select a face-down card", "view.label.select_face_down")
        text = f"{nm} ({zone})" if zone else nm
        if named and zone:
            return english(text, "view.label.card_zone", {"card": code, "zone": zone})
        return english(text)
    if k == Kind.UNSELECT:
        return english(f"Unselect {nm}", with_card("view.label.unselect_card"), {"card": code}) if nm else english(
            "Unselect", "view.label.unselect")
    if k == Kind.PLACE:
        if human_seat is not None and selecting_player is not None:
            return zone_text(opt.arg, human_seat, selecting_player)
        return english(f"Place in zone {opt.arg}")
    if k == Kind.COUNTER:
        return english(f"Remove from {nm}", with_card("view.label.remove_from"), {"card": code}) if nm else english(
            "Remove a counter", "view.label.remove_counter")
    base = k.name.lower()
    text = f"{base} {nm}".strip()
    if named and base:
        return english(text, "view.label.kind", {"kind": base, "card": code})
    return english(text)


def _label(opt, card: dict | None, where: dict | None, effect: str | None,
           human_seat: int | None = None, selecting_player: int | None = None,
           prompt_kind: str | None = None) -> str:
    return _label_english(opt, card, where, effect, human_seat, selecting_player, prompt_kind)["text"]


def _option_position(opt) -> str | None:
    """The typed battle position of a POSITION option (consumer C4): atk|def|fd_attack|fd_defense."""
    if opt.kind != Kind.POSITION:
        return None
    return {1: "atk", 2: "fd_attack", 4: "def", 8: "fd_defense"}.get(opt.arg)


def build_prompt(env, human_seat: int, prompt_id: int) -> dict | None:
    """The human's pending prompt (None when the human has nothing to answer)."""
    if env.done or env.player != human_seat:
        return None
    dec = env.pending_decision()
    if dec is None:
        return None
    opts = env.opts
    if len(opts) <= 1:
        return None
    view = build_view(env, human_seat)
    board = Board(env.duel, human_seat)
    kind = _prompt_kind(dec.msg)
    options = []
    for i, opt in enumerate(opts):
        card = _ref_card(env, human_seat, opt.card, board)
        where = _where(opt.card, human_seat)
        effect = _effect(opt)
        label = _label_english(opt, card, where, effect, human_seat, dec.msg.player, kind)
        options.append(attach(
            {"index": i, "verb": _verb(opt), "label": label["text"],
             "card": card, "where": where, "effect": effect,
             "position": _option_position(opt)},
            label))
    min_n = int(getattr(dec.msg, "min", 0) or 0)
    max_n = int(getattr(dec.msg, "max", 0) or 0)
    prompt_text = _prompt_english(env, human_seat, kind, view, dec.msg)
    prompt = {
        "id": prompt_id, "kind": kind,
        "text": prompt_text["text"],
        "card": _prompt_card(env, human_seat, kind, view, dec.msg),
        "options": options, "min": min_n, "max": max_n,
    }
    if kind == "card":
        # Pure data so the client never parses the English ` (pick …)` suffix (consumer C5).
        prompt["pick"] = {"min": min_n, "max": max_n}
    return attach(prompt, prompt_text)


# --- events ---


def build_events(env, human_seat: int, since: int = 0) -> list[dict]:
    """Plain-words public history for the human (the bot's private moves generic)."""
    out = []
    for n, e in enumerate(env.history[since:], start=since + 1):
        try:
            kind = Kind(e.row[0])
        except ValueError:
            kind = None
        code = e.row[2]
        me = e.actor == human_seat
        message = _event_english(kind, code, e.public, me)
        card = None if (not me and not e.public) else (_named_card(code, f"e{n}") if code else None)
        out.append(attach(
            {
                "n": n,
                "actor": "you" if me else "bot",
                "text": message["text"],
                "card": card,
                "kind": kind.name.lower() if kind is not None else None,
                # The view has no negation source (the client marks negations from the chain
                # cues, C16); the field is typed here so a log event always has the same shape.
                "neg": None,
            },
            message))
    return out
