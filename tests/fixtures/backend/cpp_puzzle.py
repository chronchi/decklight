"""Same-decision EDOPro puzzle for ADR 0013 stage 1a source 1 (real EDOPro writer bytes).

The prebuilt `build/core/libocgcore.so` runs the same controlled one-card duel as the MyCard
scenario: identical decks (all one code, so neither core's shuffle can change the card), one card
in each hand, no draws, the same pre-start placements and the same response policy. The fixture
scripts from `tests/fixtures/backend/scripts/` come first in the script index so both cores run the
same Lua. Only message bytes that both cores actually produce are compared; the caller decides
comparability per field.
"""

from __future__ import annotations

from collections import namedtuple
from pathlib import Path

from decklight.engine import constants as C
from decklight.engine import responses as R
from decklight.engine.duel import DuelConfig, Engine, Placement
from decklight.engine.resources import index_scripts

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE / "scripts"
Deck = namedtuple("Deck", "main extra")
VANILLA = 423706
# alias-zero normal Trap in BabelCDB (and in MyCard's cards.cdb); the script is mounted at its
# original code because both cores load card_data::get_original_code().
TRAP = 10045474

# The same controlled decks/setups the MyCard scenarios use.
PUZZLES = {
    "P1-direct": dict(main=(VANILLA,) * 12, hand=1, draw=0, setup=()),
    "P1-redirect": dict(
        main=(VANILLA,) * 12,
        hand=1,
        draw=0,
        setup=(
            Placement(1, 423706, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK),
            Placement(1, 423706, C.LOCATION_MZONE, 1, C.POS_FACEUP_ATTACK),
            Placement(1, TRAP, C.LOCATION_SZONE, 0, C.POS_FACEDOWN),
        ),
    ),
    "P2": dict(main=(VANILLA,) * 12, hand=1, draw=0, setup=()),
    "P3": dict(main=(59080,) * 12, hand=1, draw=0, setup=()),
    "P4": dict(main=(96540,) * 12, hand=1, draw=0, setup=()),
    "P5": dict(main=(313513,) * 12, hand=1, draw=0, setup=()),
}


def _engine() -> Engine:
    scripts = dict(index_scripts())
    for path in SCRIPTS.glob("c*.lua"):
        scripts[path.name] = path
    return Engine(scripts=scripts)


def _place(msg) -> bytes:
    # `flag` is the disabled-zone mask (playerop.cpp:560-590): pick a clear zone.
    flag = msg.flag
    for player in (msg.player, 1 - msg.player):
        base = 0 if player == msg.player else 16
        for loc, seqs, off in ((C.LOCATION_MZONE, range(7), 0), (C.LOCATION_SZONE, range(5), 8)):
            for seq in seqs:
                if not flag & (1 << (base + off + seq)):
                    return R.place([(player, loc, seq)])
    raise RuntimeError(f"EDOPro puzzle: no available placement zone for flag {flag:#x}")


def _ref(row) -> dict:
    return {"code": row[0], "controller": row[1], "location": row[2], "sequence": row[3]}


def _trap_index(chains) -> int | None:
    """The offered index of the fixture trap, located by identity (never by response order)."""
    for i, link in enumerate(chains):
        card = link.card
        if (card.code, card.controller, card.location, card.sequence) == (TRAP, 1, C.LOCATION_SZONE, 0):
            return i
    return None


def _target_index(cards) -> int | None:
    """The offered index of the defender's monster at sequence 0."""
    for i, card in enumerate(cards):
        if (card.controller, card.location, card.sequence) == (1, C.LOCATION_MZONE, 0):
            return i
    return None


def _policy(name: str, state: dict, duel, msg, evidence: dict | None = None) -> bytes:
    t = msg.type
    ev = evidence if evidence is not None else {}
    row: dict = {"type": t, "player": msg.player, "raw_hex": msg.raw.hex()}
    if t == C.MSG_SELECT_IDLECMD:
        if name in ("P1-direct", "P1-redirect"):
            if msg.player == 0 and not state.get("summoned") and msg.summonable:
                state["summoned"] = True
                return R.command(R.IDLE_SUMMON, 0)
            if msg.player == 0 and duel.turn >= 3 and msg.can_battle_phase and not state.get("battle"):
                state["battle"] = True
                return R.command(R.IDLE_BATTLE)
            return R.command(R.IDLE_END)
        if name == "P2":
            if msg.player == 0 and not state.get("set") and msg.msetable:
                state["set"] = True
                return R.command(R.IDLE_MSET, 0)
            if msg.player == 0 and state.get("set") and msg.repositionable and not state.get("flipped"):
                state["flipped"] = True
                return R.command(R.IDLE_REPOS, 0)
            return R.command(R.IDLE_END)
        # P3/P4/P5: activate the single scripted spell.
        if msg.player == 0 and not state.get("activated") and msg.activatable:
            state["activated"] = True
            return R.command(R.IDLE_ACTIVATE, 0)
        return R.command(R.IDLE_END)
    if t == C.MSG_SELECT_BATTLECMD:
        row["offered"] = [{"card": _ref(ref), "direct": bool(direct)} for ref, direct in msg.attackable]
        row["chosen"] = None
        if msg.player == 0 and not state.get("attacked"):
            want_direct = name != "P1-redirect"
            idx = next((i for i, (_ref, direct) in enumerate(msg.attackable) if direct == want_direct), None)
            if idx is not None:
                state["attacked"] = True
                row["chosen"] = idx
                ev.setdefault("selects", []).append(row)
                return R.command(R.BATTLE_ATTACK, idx)
        ev.setdefault("selects", []).append(row)
        return R.command(R.BATTLE_END)
    if t == C.MSG_SELECT_PLACE:
        return _place(msg)
    if t == C.MSG_SELECT_CARD:
        row["offered"] = [_ref(card) for card in msg.cards]
        idx = _target_index(msg.cards)
        if name == "P1-redirect" and idx is None:
            raise RuntimeError("EDOPro P1-redirect: the defender's monster sequence 0 was not offered")
        idx = 0 if idx is None else idx
        row["chosen"] = idx
        ev.setdefault("selects", []).append(row)
        return R.cards([idx])
    if t == C.MSG_SELECT_CHAIN:
        row["offered"] = [{"card": _ref(link.card), "description": link.description,
                           "client_mode": link.client_mode} for link in msg.chains]
        idx = _trap_index(msg.chains) if name == "P1-redirect" else None
        row["chosen"] = idx if idx is not None else -1
        ev.setdefault("selects", []).append(row)
        return R.int32(row["chosen"])
    if t in (C.MSG_SELECT_YESNO, C.MSG_SELECT_EFFECTYN):
        return R.int32(0)
    if t == C.MSG_SELECT_POSITION:
        return R.int32(C.POS_FACEUP_ATTACK)
    raise RuntimeError(f"EDOPro puzzle {name} has no policy for select {t:#x}")


def run(name: str, max_steps: int = 4000, evidence: dict | None = None) -> list[bytes]:
    """Run one puzzle on the prebuilt EDOPro core; return every raw message in order.

    `evidence`, when given, receives the offered and chosen select rows (the actual select format
    of this core) and the ordered battle trace.
    """
    spec = PUZZLES[name]
    engine = _engine()
    config = DuelConfig(
        Deck(spec["main"], ()),
        Deck((VANILLA,) * 12, ()),
        seed=1,
        hand=spec["hand"],
        draw=spec["draw"],
        setup=spec["setup"],
    )
    duel = engine.new_duel(config)
    state: dict = {}
    try:
        for _ in range(max_steps):
            msg = duel.advance()
            if msg is None:
                break
            duel.respond(_policy(name, state, duel, msg, evidence))
            if name == "P1-direct" and any(raw[0] == C.MSG_ATTACK for raw in duel.trace):
                break  # the direct attack boundary is captured
            if name == "P1-redirect" and any(
                raw[0] == C.MSG_ATTACK and raw[12] != 0 and int.from_bytes(raw[13:17], "little") == 1
                for raw in duel.trace
            ):
                break  # both attack boundaries are in the trace; this puzzle has no more target
    finally:
        duel.close()
    if evidence is not None:
        evidence["trace"] = [{"type": raw[0], "offset": None, "raw_hex": raw.hex()} for raw in duel.trace]
    return list(duel.trace)


def _loc(msg: bytes, off: int) -> tuple[int, int, int, int]:
    return msg[off], msg[off + 1], int.from_bytes(msg[off + 2 : off + 6], "little"), int.from_bytes(
        msg[off + 6 : off + 10], "little"
    )


def pick(trace: list[bytes], fixture: str) -> bytes | None:
    """The EDOPro frame for one MyCard fixture (explicit layout offsets, not the walker)."""
    if fixture in ("MOVE", "SUMMONING", "SET", "FLIPSUMMONING", "CHAINING", "CARD_HINT",
                   "PLAYER_HINT", "SHUFFLE_HAND", "CONFIRM_CARDS"):
        t = {
            "MOVE": C.MSG_MOVE, "SUMMONING": C.MSG_SUMMONING, "SET": C.MSG_SET,
            "FLIPSUMMONING": C.MSG_FLIPSUMMONING, "CHAINING": C.MSG_CHAINING,
            "CARD_HINT": C.MSG_CARD_HINT, "PLAYER_HINT": C.MSG_PLAYER_HINT,
            "SHUFFLE_HAND": C.MSG_SHUFFLE_HAND, "CONFIRM_CARDS": C.MSG_CONFIRM_CARDS,
        }[fixture]
        return next((m for m in trace if m[0] == t), None)
    if fixture == "HINT":
        # The script's Duel.Hint(HINT_SELECTMSG=3, 0, 1002), not the engine's event hints.
        return next(
            (m for m in trace if m[0] == C.MSG_HINT and m[1] == 3 and int.from_bytes(m[3:11], "little") == 1002),
            None,
        )
    if fixture == "SPSUMMONING":
        return next(
            (m for m in trace if m[0] == C.MSG_SPSUMMONING and not (_loc(m, 5)[3] & C.POS_FACEDOWN_DEFENSE)),
            None,
        )
    if fixture == "SPSUMMONING_facedown":
        return next(
            (m for m in trace if m[0] == C.MSG_SPSUMMONING and (_loc(m, 5)[3] & C.POS_FACEDOWN_DEFENSE)),
            None,
        )
    if fixture == "ATTACK_direct":
        return next(
            (m for m in trace if m[0] == C.MSG_ATTACK and m[11:21] == bytes(10)), None
        )
    if fixture == "ATTACK_monster":
        return next(
            (m for m in trace if m[0] == C.MSG_ATTACK and _loc(m, 11)[2] == 0 and m[11:21] != bytes(10)),
            None,
        )
    if fixture == "ATTACK_redirect":
        return next((m for m in trace if m[0] == C.MSG_ATTACK and _loc(m, 11)[2] == 1), None)
    raise KeyError(fixture)
