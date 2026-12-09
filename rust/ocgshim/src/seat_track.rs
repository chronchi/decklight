//! A seat's card tracker: the codes that seat's own stream has shown it, per card position
//! (shared-engine plan step 2, part D).
//!
//! EDOPro's server blanks two kinds of codes that the arbiter's own view keeps
//! (`gframe/generic_duel.cpp`): MSG_SET's code for every seat (line 1042), and the code of every
//! card a card-selection prompt lists whose controller is not the choosing player (lines 925-960).
//! A real client knows both anyway: its own set card's code reached it earlier (its hand, the MOVE
//! that placed it) and a public opponent card's code is on its board. This module keeps that
//! knowledge over the seat's own stream only (never a record, a duel or the other seat) and fills
//! the blanks from it; a code that may be stale is dropped, never guessed.
//!
//! Positions are `(controller, location, sequence)`; an overlay card (location with
//! `LOCATION_OVERLAY`) also carries its index among the host's materials, which the message's `pos`
//! holds. Piles (hand, deck, grave, banished, Extra Deck) are vectors in the core: when a card
//! leaves one, the later cards move down one sequence, so the tracker does the same.
//!
//! It also keeps the viewer's **own hand order** (`hand`), because the standard (C++ core)
//! `SHUFFLE_HAND` does not carry where each card was before the shuffle (`std_msgs.rs`); the owner
//! of the hand knows that, and [`SeatTrack::fill_trailers`] fills it when the copy mapping is
//! unique. Every message that could reorder that hand in a way the tracker does not model
//! (`ReloadField`, `TagSwap`, an exchange through the hand, a slot it did not know) makes it
//! unknown instead of guessed.

use std::collections::BTreeMap;

use ygo_arbiter::messages::{Card, Loc, Msg};
use ygo_arbiter::observe::loc_visible;
use ygo_core::constants::*;

/// `(controller, location, sequence, overlay index)`; the index is 0 for a card that is not
/// overlay material and `pos + 1` for material (its `pos` is its index among the host's cards).
type Key = (u32, u32, u32, u32);

fn key(l: &Loc) -> Key {
    if l.loc & LOCATION_OVERLAY != 0 {
        // (the host's slot is index 0: an overlay card's index is shifted by one so material 0
        // never collides with the monster the material sits under)
        (l.con, l.loc & !LOCATION_OVERLAY, l.seq, l.pos + 1)
    } else {
        (l.con, l.loc, l.seq, 0)
    }
}

/// A location the core keeps as a vector: removing a card moves the later ones down.
fn is_pile(loc: u32) -> bool {
    loc & (LOCATION_DECK | LOCATION_HAND | LOCATION_GRAVE | LOCATION_REMOVED | LOCATION_EXTRA) != 0
}

/// The codes one seat's stream has shown it, per card position, and the blanks it filled.
#[derive(Default)]
pub struct SeatTrack {
    viewer: u32,
    codes: BTreeMap<Key, u32>,
    /// The viewer's own hand in order (`Some` while every step that touched it was understood;
    /// `None` = unknown, and then nothing is guessed). A code of 0 is a slot the seat cannot name.
    /// Only used to fill a field the standard core's SHUFFLE_HAND does not carry (`prev`).
    hand: Option<Vec<u32>>,
    /// Blank codes filled from the tracker, by message/prompt kind.
    pub restored: BTreeMap<&'static str, u64>,
    /// Blank codes the tracker could not fill although the arbiter's view shows a code, by kind.
    pub unrestorable: BTreeMap<&'static str, u64>,
    /// Fields only the patched core's trailers carry that the seat's own knowledge filled.
    pub filled: BTreeMap<&'static str, u64>,
    /// Such fields it could not know (left absent, as a standard client has them).
    pub unknown: BTreeMap<&'static str, u64>,
}

impl SeatTrack {
    pub fn new(viewer: u32) -> SeatTrack {
        // (a seat starts knowing it holds no cards: the opening draw comes as MSG_DRAW)
        SeatTrack { viewer, hand: Some(Vec::new()), ..SeatTrack::default() }
    }

    fn bump(map: &mut BTreeMap<&'static str, u64>, kind: &'static str) {
        *map.entry(kind).or_default() += 1;
    }

    /// The code the seat last saw at this position.
    fn get(&self, con: u32, loc: u32, seq: u32, idx: u32) -> Option<u32> {
        let l = Loc { con, loc, seq, pos: idx };
        self.codes.get(&key(&l)).copied()
    }

    /// Record `code` at `l` (`0` = the seat does not know the card there: forget it).
    fn arrive(&mut self, l: &Loc, code: u32) {
        if code == 0 {
            self.codes.remove(&key(l));
        } else {
            self.codes.insert(key(l), code);
        }
    }

    /// A card left `l`: forget it, and move the pile's later cards down one sequence.
    fn leave(&mut self, l: &Loc) {
        let (con, loc, seq, idx) = key(l);
        let old = std::mem::take(&mut self.codes);
        if l.loc & LOCATION_OVERLAY != 0 {
            // Overlay material: the host's later materials move down.
            for (k, v) in old {
                if k.0 == con && k.1 == loc && k.2 == seq {
                    if k.3 == idx {
                        continue; // the card that left
                    }
                    if k.3 > idx {
                        self.codes.insert((k.0, k.1, k.2, k.3 - 1), v);
                        continue;
                    }
                }
                self.codes.insert(k, v);
            }
        } else if is_pile(loc) {
            for (k, v) in old {
                if k.0 == con && k.1 == loc {
                    if k.2 == seq {
                        continue;
                    }
                    if k.2 > seq {
                        self.codes.insert((k.0, k.1, k.2 - 1, k.3), v);
                        continue;
                    }
                }
                self.codes.insert(k, v);
            }
        } else {
            self.codes = old;
            self.codes.remove(&(con, loc, seq, idx));
        }
    }

    /// Forget every card the seat thinks is in `(player, loc)` (a shuffle or an unknown reorder).
    fn forget_pile(&mut self, player: u32, loc: u32) {
        self.codes.retain(|k, _| !(k.0 == player && k.1 == loc));
    }

    /// Record the codes a card listing shows (`code` 0 = hidden, so forget that position).
    fn see_cards(&mut self, cards: &[Card]) {
        for c in cards {
            if c.code == 0 {
                continue;
            }
            // (a prompt can name one of the viewer's own hand cards: that fills a slot it could
            // not name before, never reorders the hand)
            if c.con == self.viewer && c.loc == LOCATION_HAND
                && let Some(h) = self.hand.as_mut()
                && let Some(slot) = h.get_mut(c.seq as usize)
                && *slot == 0
            {
                *slot = c.code;
            }
            self.arrive(&Loc { con: c.con, loc: c.loc, seq: c.seq, pos: c.pos.unwrap_or(0) }, c.code);
        }
    }

    /// The viewer's own hand order is unknown from here on (never guess it back).
    fn forget_hand(&mut self) {
        self.hand = None;
    }

    /// Fill the fields only the patched core's trailers carry, from what this seat knows.
    ///
    /// `SHUFFLE_HAND.prev` (the position of each card before the shuffle) exists only in tsoj's
    /// core, and only the owner's own shuffle keeps it in the arbiter's view
    /// (`observe::filter_message` drops it for the opponent). The owner does know its own hand
    /// order (`hand`), but not *which copy* is which when it holds two cards of the same code, so
    /// it is filled only when that mapping is unique; otherwise it stays absent and is counted in
    /// `unknown`. Called before [`SeatTrack::observe`] (which applies the shuffle).
    pub fn fill_trailers(&mut self, m: &mut Msg) {
        if let Msg::ShuffleHand { player, codes, prev, .. } = m {
            if *player != self.viewer || prev.is_some() {
                return;
            }
            match self.prev_from_hand(codes) {
                Some(p) => {
                    *prev = Some(p);
                    Self::bump(&mut self.filled, "SHUFFLE_HAND.prev");
                }
                None => Self::bump(&mut self.unknown, "SHUFFLE_HAND.prev"),
            }
        }
    }

    /// For each card of the new hand order, its index in the viewer's known hand order -- when that
    /// index is unique (all codes distinct and every one of them in the known order).
    fn prev_from_hand(&self, codes: &[u32]) -> Option<Vec<u32>> {
        let before = self.hand.as_ref()?;
        if before.len() != codes.len() || codes.iter().any(|&c| c == 0) {
            return None;
        }
        if codes.iter().enumerate().any(|(i, &c)| codes[..i].contains(&c)) {
            return None; // two copies of one code: which one is which is not observable
        }
        codes
            .iter()
            .map(|c| before.iter().position(|b| b == c).map(|i| i as u32))
            .collect()
    }

    /// Remember what one message the seat received shows about where cards are.
    ///
    /// Every message that moves or hides a card is handled: a position whose card the seat cannot
    /// name is dropped rather than kept (a stale code must never be filled).
    pub fn observe(&mut self, m: &Msg) {
        use Msg::*;
        match m {
            Move { code, from, to, .. } => {
                let mut unknown = false;
                if from.con == self.viewer && from.loc == LOCATION_HAND {
                    match self.hand.as_mut() {
                        Some(h) if (from.seq as usize) < h.len() => {
                            h.remove(from.seq as usize);
                        }
                        _ => unknown = true, // (a hand slot this seat did not model)
                    }
                }
                if to.con == self.viewer && to.loc == LOCATION_HAND {
                    match self.hand.as_mut() {
                        // (the core appends a card that enters the hand: `field::add_card`)
                        Some(h) if to.seq as usize == h.len() => h.push(*code),
                        _ => unknown = true,
                    }
                }
                if unknown {
                    self.forget_hand();
                }
                if from.loc != 0 {
                    self.leave(from);
                }
                self.arrive(to, *code);
            }
            PosChange { code, con, loc, seq, pos, .. } => {
                // (face-up: the code comes with the flip; face-down to face-down keeps the card)
                if pos & POS_FACEUP != 0 {
                    self.arrive(&Loc { con: *con, loc: *loc, seq: *seq, pos: *pos }, *code);
                }
            }
            Set { code, con, loc, seq, pos }
            | Summoning { code, con, loc, seq, pos }
            | Spsummoning { code, con, loc, seq, pos }
            | Flipsummoning { code, con, loc, seq, pos }
            | Chaining { code, con, loc, seq, pos, .. } => {
                self.arrive(&Loc { con: *con, loc: *loc, seq: *seq, pos: *pos }, *code);
            }
            Swap { code1, loc1, code2, loc2 } => {
                // (the two cards keep their zones and exchange places; each message names the
                // card that is now at the *other* place)
                if [loc1, loc2].iter().any(|l| l.con == self.viewer && l.loc == LOCATION_HAND) {
                    self.forget_hand(); // an exchange that changed the viewer's hand order
                }
                self.leave(loc1);
                self.leave(loc2);
                self.arrive(loc1, *code2);
                self.arrive(loc2, *code1);
            }
            Draw { player, cards } => {
                if *player == self.viewer
                    && let Some(h) = self.hand.as_mut()
                {
                    // (drawn cards are appended, in this order: `operations.cpp` draw())
                    h.extend(cards.iter().map(|c| c.code));
                }
                for c in cards {
                    self.arrive(&Loc { con: *player, loc: LOCATION_HAND, seq: c.pos, pos: 0 }, c.code);
                }
            }
            ConfirmCards { cards, .. } | ConfirmDecktop { cards, .. } | ConfirmExtratop { cards, .. } => {
                self.see_cards(cards);
            }
            ShuffleHand { player, codes, .. } => {
                if *player == self.viewer {
                    self.hand = Some(codes.clone()); // its own hand, in the new order
                }
                self.forget_pile(*player, LOCATION_HAND);
                for (i, &c) in codes.iter().enumerate() {
                    self.arrive(&Loc { con: *player, loc: LOCATION_HAND, seq: i as u32, pos: 0 }, c);
                }
            }
            ShuffleExtra { player, codes, .. } => {
                self.forget_pile(*player, LOCATION_EXTRA);
                for (i, &c) in codes.iter().enumerate() {
                    self.arrive(&Loc { con: *player, loc: LOCATION_EXTRA, seq: i as u32, pos: 0 }, c);
                }
            }
            ShuffleDeck { player } => self.forget_pile(*player, LOCATION_DECK),
            SwapGraveDeck { player, .. } => {
                self.forget_pile(*player, LOCATION_GRAVE);
                self.forget_pile(*player, LOCATION_DECK);
            }
            ReverseDeck {} => {
                self.forget_pile(0, LOCATION_DECK);
                self.forget_pile(1, LOCATION_DECK);
            }
            DeckTop { player, .. } => {
                // (its sequence is the distance from the top, not the card's place in the pile)
                self.forget_pile(*player, LOCATION_DECK);
            }
            ShuffleSetCard { location, old, new, .. } => {
                // (the zones of its own face-down cards only their controller learns)
                let known: Vec<Option<u32>> = old.iter().map(|l| self.codes.get(&key(l)).copied()).collect();
                for l in old {
                    self.leave(l);
                }
                if old.first().is_some_and(|l| l.con == self.viewer) {
                    if let Some(new) = new {
                        for (i, &zone) in new.iter().enumerate() {
                            if let Some(c) = known.get(i).copied().flatten() {
                                self.arrive(&Loc { con: old[i].con, loc: *location, seq: zone, pos: 0 }, c);
                            }
                        }
                    }
                }
            }
            RemoveCards { cards } => {
                if cards.iter().any(|l| l.con == self.viewer && l.loc == LOCATION_HAND) {
                    self.forget_hand();
                }
                for l in cards {
                    self.leave(l);
                }
            }
            // A whole-board reload / tag switch shows nothing per card: every position may differ.
            ReloadField { .. } | TagSwap { .. } => {
                self.codes.clear();
                self.forget_hand();
            }
            // Prompts list cards the seat has to choose from: their codes are what it can see.
            SelectCard { cards, .. }
            | SelectTribute { cards, .. }
            | SelectCounter { cards, .. }
            | SortCard { cards, .. }
            | SortChain { cards, .. }
            | SelectChain { chains: cards, .. } => self.see_cards(cards),
            SelectUnselectCard { select_cards, unselect_cards, .. } => {
                self.see_cards(select_cards);
                self.see_cards(unselect_cards);
            }
            SelectSum { must_cards, cards, .. } => {
                self.see_cards(must_cards);
                self.see_cards(cards);
            }
            SelectEffectyn { code, con, loc, seq, pos, .. } => {
                self.arrive(&Loc { con: *con, loc: *loc, seq: *seq, pos: *pos }, *code);
            }
            SelectIdlecmd { summonable, spsummonable, repositionable, msetable, ssetable, activatable, .. } => {
                for l in [summonable, spsummonable, repositionable, msetable, ssetable, activatable] {
                    self.see_cards(l);
                }
            }
            SelectBattlecmd { activatable, attackable, .. } => {
                self.see_cards(activatable);
                self.see_cards(attackable);
            }
            _ => {}
        }
    }

    /// Fill the codes this prompt blanks for an opponent card the arbiter's view would show.
    fn fill_cards(&mut self, cards: &mut [Card], has_pos: bool, kind: &'static str) {
        for c in cards.iter_mut() {
            if c.code != 0 || c.con == self.viewer {
                continue;
            }
            if !has_pos || !loc_visible(c.con, c.loc, c.pos.unwrap_or(0), self.viewer) {
                continue; // the arbiter's view hides it too
            }
            match self.get(c.con, c.loc, c.seq, c.pos.unwrap_or(0)) {
                Some(code) => {
                    c.code = code;
                    Self::bump(&mut self.restored, kind);
                }
                None => Self::bump(&mut self.unrestorable, kind),
            }
        }
    }

    /// Fill the codes the EDOPro server blanked but the seat's own knowledge (and the arbiter's
    /// view) shows: its own set card, and a public opponent card a selection prompt lists.
    pub fn fill(&mut self, m: &mut Msg) {
        use Msg::*;
        match m {
            Set { code, con, loc, seq, .. } => {
                if *code == 0 && *con == self.viewer {
                    match self.get(*con, *loc, *seq, 0) {
                        Some(c) => {
                            *code = c;
                            Self::bump(&mut self.restored, "SET");
                        }
                        None => Self::bump(&mut self.unrestorable, "SET"),
                    }
                }
            }
            SelectCard { cards, .. } => self.fill_cards(cards, true, "SELECT_CARD"),
            SelectUnselectCard { select_cards, unselect_cards, .. } => {
                self.fill_cards(select_cards, true, "SELECT_UNSELECT_CARD");
                self.fill_cards(unselect_cards, true, "SELECT_UNSELECT_CARD");
            }
            SelectTribute { cards, .. } => self.fill_cards(cards, false, "SELECT_TRIBUTE"),
            // A standard-core stream has no zone trailer: even the owner cannot know which of its
            // own face-down cards went to which zone (a random permutation), so it stays absent.
            ShuffleSetCard { old, new: None, .. } if old.first().is_some_and(|l| l.con == self.viewer) => {
                Self::bump(&mut self.unknown, "SHUFFLE_SET_CARD.new");
            }
            _ => {}
        }
    }
}
