"""Card-knowledge memory: what each player knows about the other's hidden hand cards.

`HandMemory` keeps, per player, the hand sequence aligned with the core's: `known[p][i]` is
True when player 1-p knows that card's identity (a searched card that was revealed, a monster
bounced from the field, a public draw, ...), and `codes[p][i]` is the true passcode (needed
for the shuffle realignment, which only sees codes).

Updated from the core's informational messages in `Duel.advance` (both the Python reference
duel and the C++ duel, in lockstep). Layouts verified against the core's message writers in
`third_party/ygopro-core/`:

- MSG_MOVE (0x32, 29 bytes): code u32 + from loc_info (con u8, loc u8, seq u32, pos u32) +
  to loc_info + reason u32. Written before the removal / after the insertion, so `from.seq`
  is the pre-removal index and `to.seq` the post-insertion index. Hand adds always append
  (`field::add_card`: push_back); removals erase + resequence (`remove_card` + `reset_sequence`).
- MSG_DRAW (0x5A): player u8 + drawn u32 + drawn x (code u32, position u32), in hand-append
  order. The opening hands arrive this way too (Processors::Startup draws via Processors::Draw).
- MSG_CONFIRM_CARDS (0x1F, ConfirmCards in libduel.cpp): viewer u8 + count u32 + count x
  (code u32, controller u8, location u8, sequence u32). `viewer` is the player the cards are
  shown to; confirm-to-self does not count.
- MSG_POS_CHANGE (0x35, 10 bytes): code u32 + controller u8 + location u8 + sequence u8 + previous position u8 +
  new position u8. A face-down card revealed face-up (a flip or a Set S/T activation) shows its exact code: it
  cannot still be a maybe code in the hand.
- MSG_SHUFFLE_HAND (0x21): player u8 + count u32 + count x code u32, in the new hand order.
  Identical copies are interchangeable, so the known flags are re-aligned by code. The Rust core
  (third_party/ygopro-core-rust, "Differences from upstream") also sets the top bit of a face-up
  card's code and appends count x u8 (each card's index before the shuffle); both are ignored
  here, so the two cores give the same knowledge.
- MSG_SWAP_GRAVE_DECK never touches hands; MSG_TAG_SWAP only exists in tag duels (1v1: never
  sent). Anything else that would desynchronise the lists is caught by the resync guard in
  `Duel.advance` (tracked length vs queried hand size at every decision).

Client-faithful (wsp 2026-11-21, NOTEBOOK "hand-memory over-claim"): the core shuffles a hand after every non-draw
add, and the EDOPro client zeroes the opponent's hand codes on MSG_SHUFFLE_HAND (gframe/duelclient.cpp), so after a
shuffle the other player knows *that* a card is in the hand, not *which* one. Three layers per player p, all from
the other player's point of view:
- `slot[p][i]`: the other player can point at hand card i (a public add or a confirm since the last shuffle). Only
  this attaches knowledge to an opponent row (obs `card_known == 1`, search pins).
- `known[p][i]`: "the other player knows p holds a copy of this code" (realigned by code on a shuffle, copies are
  interchangeable). `known and not slot` is a floating code: certainly in the hand, slot unknown (`floating(p)`).
  The owner's rows show it as `card_known == 2`.
- `maybe[p]`: floating codes after a card left the hand from an unknown slot to a hidden place (Set, back to the
  Deck, face-down banish): it may have been any of them. A public reveal of that code (the card leaving the hand or a
  face-down card for a public place) removes one copy.
Under-claims on purpose (a Set straight from a slot-known card stays unknown on the field; a maybe code is not cleared
by every reveal), never over-claims.
"""

import struct
from collections import Counter

from decklight.engine import constants as C

MOVE_LEN = 1 + 4 + 10 + 10 + 4  # MSG_MOVE is always code + from + to + reason


def _loc_info(raw: bytes, off: int) -> tuple[int, int, int, int]:
    """(controller, location, sequence, position) at offset `off`."""
    con, loc = raw[off], raw[off + 1]
    (seq,) = struct.unpack_from("<I", raw, off + 2)
    (pos,) = struct.unpack_from("<I", raw, off + 6)
    return con, loc, seq, pos


def source_public(from_loc: int, from_pos: int) -> bool:
    """Was a card leaving (from_loc, from_pos) public to a player other than its holder?

    Mirrors `Board._public` (obs.py): face-up field, GY, face-up banished / face-up Extra Deck,
    and overlay materials (always public) count. Deck / face-down / hand (handled by the caller)
    do not.
    """
    if from_loc & C.LOCATION_OVERLAY:
        return True
    if from_loc == C.LOCATION_GRAVE:
        return True
    if from_loc in (C.LOCATION_REMOVED, C.LOCATION_EXTRA):
        return bool(from_pos & C.POS_FACEUP)
    if from_loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
        return bool(from_pos & C.POS_FACEUP)
    return False


class HandMemory:
    """Per-player hand knowledge + true codes, both aligned with the core's hand sequences."""

    def __init__(self, setup_hands: tuple[list[int], list[int]] = ([], [])) -> None:
        # Cards placed in hands before the duel starts (puzzle setup): no messages announce them,
        # so they seed the lists (unknown to the opponent). Everything else arrives via messages.
        self.known: list[list[bool]] = [[False] * len(h) for h in setup_hands]
        self.slot: list[list[bool]] = [[False] * len(h) for h in setup_hands]
        self.codes: list[list[int]] = [[int(c) for c in h] for h in setup_hands]
        self.maybe: list[Counter[int]] = [Counter(), Counter()]

    def floating(self, p: int) -> list[int]:
        """Codes the other player knows are in p's hand without knowing the slot, sorted."""
        return sorted(c for c, k, s in zip(self.codes[p], self.known[p], self.slot[p], strict=True) if k and not s)

    def maybe_codes(self, p: int) -> list[int]:
        """Codes that were floating in p's hand when a card left it unseen, sorted (with multiplicity)."""
        return sorted(self.maybe[p].elements())

    def note(self, raw: bytes) -> bool:
        """Fold one raw core message in. Returns False when a shuffle length mismatch rebuilt
        a list (the caller counts the resync); True otherwise."""
        if not raw:
            return True
        t = raw[0]
        if t == C.MSG_MOVE:
            self._move(raw)
        elif t == C.MSG_DRAW:
            self._draw(raw)
        elif t == C.MSG_CONFIRM_CARDS:
            self._confirm(raw)
        elif t == C.MSG_POS_CHANGE:
            self._pos_change(raw)
        elif t == C.MSG_SHUFFLE_HAND:
            return self._shuffle(raw)
        return True

    def guard(self, sizes: tuple[int, int]) -> bool:
        """Resync guard: rebuild any list whose length differs from the queried hand size as
        all-unknown. Returns False when anything was rebuilt (the caller counts the resync)."""
        ok = True
        for p in (0, 1):
            if len(self.known[p]) != sizes[p]:
                self.known[p] = [False] * sizes[p]
                self.slot[p] = [False] * sizes[p]
                self.codes[p] = [0] * sizes[p]
                self.maybe[p] = Counter()
                ok = False
        return ok

    # --- messages ---

    def _move(self, raw: bytes) -> None:
        if len(raw) != MOVE_LEN:
            return
        (code,) = struct.unpack_from("<I", raw, 1)
        from_con, from_loc, from_seq, from_pos = _loc_info(raw, 5)
        to_con, to_loc, to_seq, to_pos = _loc_info(raw, 15)
        from_hand = from_loc == C.LOCATION_HAND and from_con in (0, 1)
        to_hand = to_loc == C.LOCATION_HAND and to_con in (0, 1)
        # where the card lands is seen by the other player (EDOPro shows the code)
        dest_public = (to_hand and from_hand and to_con != from_con) or (
            not to_hand and source_public(to_loc, to_pos))
        if (not from_hand and from_con in (0, 1) and from_loc in (C.LOCATION_MZONE, C.LOCATION_SZONE)
                and not from_pos & C.POS_FACEUP and dest_public):
            self._unmaybe(from_con, code)  # a face-down card revealed
        if not from_hand and not to_hand:
            return
        old = old_slot = False
        if from_hand and 0 <= from_seq < len(self.known[from_con]):
            p = from_con
            old, old_slot = self.known[p][from_seq], self.slot[p][from_seq]
            del self.known[p][from_seq]
            del self.slot[p][from_seq]
            del self.codes[p][from_seq]
            if not old_slot:  # the other player did not know which card this was
                if dest_public:
                    if not old:  # the revealed code may be a floating copy elsewhere in the hand
                        j = next((i for i, (c, k, sl) in enumerate(zip(self.codes[p], self.known[p], self.slot[p],
                                                                       strict=True)) if c == code and k and not sl),
                                 None)
                        if j is not None:
                            self.known[p][j] = False
                        else:
                            self._unmaybe(p, code)
                else:  # unseen exit: every floating code may have been this card, but at most one copy left
                    fl = [c for c, k, sl in zip(self.codes[p], self.known[p], self.slot[p], strict=True) if k and not sl]
                    # one card left, so each candidate code gains at most one maybe copy (review F8: the leaving
                    # card's own code used to be added twice when it was floating)
                    for c in set(fl) | ({code} if old else set()):
                        self.maybe[p][c] += 1
                    for i, (c, k, sl) in enumerate(zip(self.codes[p], self.known[p], self.slot[p], strict=True)):
                        if k and not sl:
                            self.known[p][i] = False
        if to_hand:
            if from_hand and from_con == to_con:
                known = old  # same-player reorder (defensive; move_card refuses these)
                sl = old_slot
            elif from_hand:
                known = sl = True  # a card changing hands: the previous holder knows what they gave
            else:
                known = sl = bool(to_pos & C.POS_FACEUP) or source_public(from_loc, from_pos)
            at = min(to_seq, len(self.known[to_con]))
            self.known[to_con].insert(at, known)
            self.slot[to_con].insert(at, sl)
            self.codes[to_con].insert(at, code)

    def _pos_change(self, raw: bytes) -> None:
        """MSG_POS_CHANGE (0x35, 10 bytes): code u32, controller u8, location u8, sequence u8, previous position u8,
        current position u8 (third_party/ygopro-core/operations.cpp, `MSG_POS_CHANGE` writer). A face-down card
        flipped or activated face-up reveals its exact code on the field, so it cannot still be a maybe code in the
        hand (review F3: the core never sends MSG_MOVE for a flip, so the face-down-reveal clearing never fired)."""
        if len(raw) < 10:
            return
        (code,) = struct.unpack_from("<I", raw, 1)
        con, prev, cur = raw[5], raw[8], raw[9]
        if con in (0, 1) and prev & C.POS_FACEDOWN and cur & C.POS_FACEUP:
            self._unmaybe(con, code)

    def _unmaybe(self, p: int, code: int) -> None:
        if self.maybe[p][code] > 0:
            self.maybe[p][code] -= 1
            if not self.maybe[p][code]:
                del self.maybe[p][code]

    def _draw(self, raw: bytes) -> None:
        if len(raw) < 6:
            return
        player, (drawn,) = raw[1], struct.unpack_from("<I", raw, 2)
        if player not in (0, 1) or len(raw) != 6 + 8 * drawn:
            return
        for i in range(drawn):
            (code,) = struct.unpack_from("<I", raw, 6 + 8 * i)
            (pos,) = struct.unpack_from("<I", raw, 6 + 8 * i + 4)
            self.known[player].append(bool(pos & C.POS_FACEUP))
            self.slot[player].append(bool(pos & C.POS_FACEUP))
            self.codes[player].append(code)

    def _confirm(self, raw: bytes) -> None:
        if len(raw) < 6:
            return
        viewer, (count,) = raw[1], struct.unpack_from("<I", raw, 2)
        if viewer not in (0, 1) or len(raw) != 6 + 10 * count:
            return
        for i in range(count):
            off = 6 + 10 * i
            con, loc = raw[off + 4], raw[off + 5]
            (seq,) = struct.unpack_from("<I", raw, off + 6)
            if loc == C.LOCATION_HAND and con in (0, 1) and viewer != con and 0 <= seq < len(
                self.known[con]
            ):
                if not self.slot[con][seq]:
                    code = self.codes[con][seq]
                    if self.known[con][seq]:
                        pass  # it was a floating copy: now pinned to this slot
                    else:  # a floating copy elsewhere may be this card: drop one; else one maybe copy
                        j = next((i for i, (c, k, sl) in enumerate(zip(self.codes[con], self.known[con],
                                                                       self.slot[con], strict=True))
                                  if i != seq and c == code and k and not sl), None)
                        if j is not None:
                            self.known[con][j] = False
                        else:
                            self._unmaybe(con, code)
                self.known[con][seq] = True
                self.slot[con][seq] = True

    def _shuffle(self, raw: bytes) -> bool:
        if len(raw) < 6:
            return True
        player, (count,) = raw[1], struct.unpack_from("<I", raw, 2)
        if player not in (0, 1) or len(raw) not in (6 + 4 * count, 6 + 5 * count):
            return True
        codes = [struct.unpack_from("<I", raw, 6 + 4 * i)[0] & 0x7FFFFFFF for i in range(count)]
        cur, cur_codes = self.known[player], self.codes[player]
        if len(codes) != len(cur) or len(cur_codes) != len(cur):
            self.known[player] = [False] * len(codes)
            self.slot[player] = [False] * len(codes)
            self.codes[player] = list(codes)
            self.maybe[player] = Counter()
            return False
        keep: Counter[int] = Counter()
        for known, code in zip(cur, cur_codes, strict=True):
            if known:
                keep[code] += 1
        out: list[bool] = []
        for c in codes:
            out.append(keep[c] > 0)
            if keep[c]:
                keep[c] -= 1
        self.known[player] = out
        self.slot[player] = [False] * len(codes)  # the other player no longer knows which card is which
        self.codes[player] = list(codes)
        return True
