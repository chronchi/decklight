//! What one seat learned in each duel of a match (best of 3): the result and the opponent's revealed cards.
//!
//! A port of `src/decklight/edopro/match_memory.py`; the root `tests/fixtures/match_memory.json` checks both.
//! Nothing plays from it yet.

use std::collections::BTreeMap;

use decklight_core::constants as C;
use decklight_view::stream::{StreamState, source_public};
use serde_json::{Value, json};

const FIELD: [u32; 2] = [C::LOCATION_MZONE, C::LOCATION_SZONE];
/// Hand, Deck, GY, banished and Extra Deck cards always belong to the player who holds them.
const PILES: [u32; 3] = [C::LOCATION_GRAVE, C::LOCATION_REMOVED, C::LOCATION_EXTRA];
const CONFIRMS: [u32; 3] = [C::MSG_CONFIRM_CARDS, C::MSG_CONFIRM_DECKTOP, C::MSG_CONFIRM_EXTRATOP];
/// The messages after which a new opponent card can be visible: the board is only counted after these.
const REVEALS: [u32; 5] =
    [C::MSG_MOVE, C::MSG_DRAW, C::MSG_POS_CHANGE, C::MSG_UPDATE_DATA, C::MSG_UPDATE_CARD];

/// Card code -> copies.
pub type Counts = BTreeMap<u32, u32>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DuelMemory {
    pub seat: u8,
    /// `None`: no turn began.
    pub we_started: Option<bool>,
    /// The winning seat, 2 for a draw; `None`: the duel had no `MSG_WIN`.
    pub winner: Option<u8>,
    pub reason: Option<u8>,
    pub turns: u32,
    /// Opponent card code -> the most copies seen at the same time, so never more than the deck holds: one
    /// card seen twice (returned to the hand or Deck and played again) counts once. `None`: the view follows
    /// no board.
    pub revealed: Option<Counts>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MatchMemory {
    pub duels: Vec<DuelMemory>,
}

impl MatchMemory {
    /// Fold one game message in, after the view folded it into `state` (`None`: a view without a board).
    pub fn note(&mut self, payload: &[u8], state: Option<&StreamState<'_>>) {
        let Some(&t) = payload.first() else { return };
        let t = t as u32;
        if t == C::MSG_START {
            if let Some(b) = payload.get(1) {
                self.duels.push(DuelMemory { seat: b & 0xF, ..Default::default() });
            }
            return;
        }
        let Some(duel) = self.duels.last_mut() else { return };
        if t == C::MSG_NEW_TURN && payload.len() >= 2 {
            duel.turns += 1;
            duel.we_started.get_or_insert(payload[1] & 1 == duel.seat);
        } else if t == C::MSG_WIN && payload.len() >= 3 {
            (duel.winner, duel.reason) = (Some(payload[1]), Some(payload[2]));
        }
        let Some(state) = state else { return };
        let revealed = duel.revealed.get_or_insert_with(Counts::new);
        if REVEALS.contains(&t) || CONFIRMS.contains(&t) {
            raise(revealed, &visible_opponent_cards(state, payload));
        }
    }

    /// Opponent card code -> the most copies seen in one duel (not the sum: the same deck returns).
    pub fn revealed(&self) -> Counts {
        let mut out = Counts::new();
        for cards in self.duels.iter().filter_map(|d| d.revealed.as_ref()) {
            raise(&mut out, cards);
        }
        out
    }

    pub fn to_json(&self) -> Value {
        let counts = |cards: &Counts| -> Value {
            Value::Object(cards.iter().map(|(code, n)| (code.to_string(), json!(n))).collect())
        };
        let duels: Vec<Value> = self
            .duels
            .iter()
            .map(|d| {
                json!({"seat": d.seat, "we_started": d.we_started, "winner": d.winner, "reason": d.reason,
                       "turns": d.turns, "revealed": d.revealed.as_ref().map(counts)})
            })
            .collect();
        json!({"duels": duels, "revealed": counts(&self.revealed())})
    }
}

fn raise(into: &mut Counts, from: &Counts) {
    for (&code, &n) in from {
        let have = into.entry(code).or_insert(0);
        *have = n.max(*have);
    }
}

/// The opponent's own cards this seat can name now, plus those `payload` shows if it is a confirm message.
///
/// Left out: tokens, our cards on their field, and Xyz materials (the stream does not name their owner).
pub fn visible_opponent_cards(state: &StreamState<'_>, payload: &[u8]) -> Counts {
    let opp = 1 - state.seat;
    let mut seen = Counts::new();
    let field = (0..2u32).flat_map(|p| FIELD.map(|loc| (p, loc)));
    for (p, loc) in field.chain(PILES.map(|loc| (opp, loc))) {
        for c in state.query_location(p, loc).into_iter().flatten() {
            // A face-down card is skipped: after a hand shuffle its remembered code can be another card's.
            if c.code != 0 && c.owner as u32 == opp && source_public(c.location, c.position) {
                *seen.entry(c.code).or_insert(0) += 1;
            }
        }
    }
    let memory = &state.memory;
    let mut hand = Counts::new();
    for (&code, &known) in memory.codes[opp as usize].iter().zip(&memory.known[opp as usize]) {
        if code != 0 && known {
            *hand.entry(code).or_insert(0) += 1;
        }
    }
    let mut shown = Counts::new();
    for (code, loc, seq) in confirmed(payload, opp) {
        if loc == C::LOCATION_HAND {
            *shown.entry(code).or_insert(0) += 1;
        } else if loc == C::LOCATION_DECK {
            *seen.entry(code).or_insert(0) += 1;
        } else if FIELD.contains(&loc) || PILES.contains(&loc) {
            if let Some(Some(c)) = state.query_location(opp, loc).get(seq as usize) {
                if c.owner as u32 == opp && !source_public(loc, c.position) {
                    *seen.entry(code).or_insert(0) += 1; // (a public one is already counted)
                }
            }
        }
    }
    raise(&mut hand, &shown); // the hand memory may or may not hold the cards just shown
    for (code, n) in hand {
        *seen.entry(code).or_insert(0) += n;
    }
    seen.retain(|code, _| state.cards_db.get(code).is_none_or(|row| row.type_ & C::TYPE_TOKEN == 0));
    seen
}

/// (code, location, sequence) of `player`'s cards a confirm message names.
fn confirmed(payload: &[u8], player: u32) -> Vec<(u32, u32, u32)> {
    if payload.len() < 6 || !CONFIRMS.contains(&(payload[0] as u32)) {
        return Vec::new();
    }
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let refs = &payload[6..];
    if refs.len() as u64 != 10 * u32_at(payload, 2) as u64 {
        return Vec::new();
    }
    refs.chunks_exact(10)
        .map(|r| (u32_at(r, 0) & 0x7FFF_FFFF, r[4] as u32, r[5] as u32, u32_at(r, 6)))
        .filter(|&(code, con, ..)| code != 0 && con == player)
        .map(|(code, _, loc, seq)| (code, loc, seq))
        .collect()
}
