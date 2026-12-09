//! A joined room's seat reality: the bytes the seat received, and nothing else (shared-engine plan step 4 B2).
//!
//! `product_host` searches from a *local* env: the seat's stream is `SeatStream`'s replay of the true duel, the
//! honest tracker reads the env's card table, and an adopted world takes its bookkeeping from the live env's
//! `viewer_book`. A joined room has no env at all. This module is the other reality `play::SeatState` can run
//! on:
//!
//! - the seat stream is the received `STOC_GAME_MSG` payloads plus the seat's own responses, in arrival order
//!   (exactly the bytes `product_host`'s `check_stream` proved equal to `SeatStream`'s filtered replay; the
//!   server blanks a message for the seat the same way `filter::filtered_message` does);
//! - `init` is the seat's own knowledge only: its `.ydk` lists, its Extra Deck order (the list is created in the
//!   order the client sent it) and the opponent's pile sizes from `MSG_START`;
//! - the viewer book (`ygo_env_adopt_book`'s input) is encoded from the seat's own observable history
//!   (`HistoryRow`s: its picks and the opponent's public events) and its client-faithful hand memory, both from
//!   `decklight_view::StreamObs`;
//! - the opponent's known codes (the deck prior's condition) are the opponent cards whose code this stream
//!   carries: a stream only fills a code it saw.
//!
//! The env-backed path is untouched: `belief_world::Live::Env` still replays `SeatStream` and asks the env for
//! its book, so `product_games` and `product_host` keep their byte-identical behaviour.

use decklight_core::constants as C;
use decklight_core::query as Q;
use decklight_view::stream::HistoryRow;
use decklight_view::StreamState;
use serde_json::{Value, json};

use crate::belief_world::BeliefLib;

/// The viewer-book layout the adopting env decodes (`cpp/ygoenv/env.cpp` `encode_viewer_book`).
const BOOK_MAGIC: &[u8; 8] = b"YGOVBK01";
const BOOK_VERSION: u32 = 1;

/// A room's duel runs the standard (C++) core: the messages' byte formats are the `"cpp"` ones.
pub const ROOM_CORE: &str = "cpp";

/// The duel rules of the room being played, as the room announced them in `STOC_JOIN_GAME` (its `HostInfo`).
/// `MSG_START` carries the LP and the pile sizes but not the flags, hand size or draw count, and a world built
/// with other rules is a different game: our own host's `ygoenv_sys::TCG_FLAGS` adds `DUEL_TCG_SEGOC_NONPUBLIC`
/// (a `DUEL_MODE_GOAT` component) that the ProjectIgnis rooms do not run (they send `0x2e800`, Master Rule 5).
/// With that flag a hidden hand trigger (Sky Striker Ace - Roze) is asked in the SEGOC prompt and the hand quick
/// effect Ghost Ogre & Snow Rabbit is not offered in the same window, so every adopt at such a window was refused
/// (NOTEBOOK 2026-11-23, game g4 duel 2 item 31). Read the rules from the room, never assume them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomRules {
    pub flags: u64,
    pub start_hand: u32,
    pub draw_per_turn: u32,
}

impl RoomRules {
    /// The rules of a room from its `STOC_JOIN_GAME` `HostInfo`.
    pub fn from_host(info: &decklight_edopro::protocol::HostInfo) -> RoomRules {
        RoomRules {
            flags: (u64::from(info.duel_flag_high) << 32) | u64::from(info.duel_flag_low),
            start_hand: u32::from(info.start_hand),
            draw_per_turn: u32::from(info.draw_count),
        }
    }
}

fn hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &c in b {
        s.push(H[(c >> 4) as usize] as char);
        s.push(H[(c & 15) as usize] as char);
    }
    s
}

fn u16_at(b: &[u8], i: usize) -> Option<u16> {
    b.get(i..i + 2).map(|s| u16::from_le_bytes([s[0], s[1]]))
}

fn u32_at(b: &[u8], i: usize) -> Option<u32> {
    b.get(i..i + 4).map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// One seat in a joined room: its stream, its `init`, and the per-decision viewer book.
pub struct LiveStream {
    viewer: u8,
    /// `{"msg"|"response": hex}` in arrival order: what `OCG_ExtBeliefSeatItems` reads.
    events: Vec<Value>,
    init: Value,
    /// The viewer's observable history rows, in order, with "is an opponent event" (`obs_history`'s flag).
    rows: Vec<(HistoryRow, bool)>,
    /// The encoded viewer book of the pending decision (`ygo_env_adopt_book`'s input).
    book: Vec<u8>,
    /// The opponent's cards this stream carries a code for (the deck prior's condition).
    opp_known: Vec<u32>,
    pub msgs: usize,
    pub responses: usize,
    pub skipped_start: usize,
    /// Server-only messages dropped from the seat stream (MSG_WAITING, MSG_RETRY).
    pub skipped_server: usize,
    /// After a MSG_RETRY, the prompt the server re-sends (equal to the last one already in the stream) is skipped once.
    retry_prompt: Option<String>,
}

impl LiveStream {
    /// A fresh seat reality at `MSG_START`. `start` is that payload (LP, deck and Extra Deck sizes of both
    /// seats); `own_main`/`own_extra` are this seat's `.ydk` lists.
    pub fn new(
        viewer: u8,
        own_main: &[u32],
        own_extra: &[u32],
        start: &[u8],
        rules: &RoomRules,
    ) -> Result<LiveStream, String> {
        if viewer > 1 {
            return Err(format!("LiveStream: viewer must be 0 or 1, got {viewer}"));
        }
        if start.first().copied().map(u32::from) != Some(C::MSG_START) {
            return Err("LiveStream: the seat's first message is not MSG_START".into());
        }
        let lp = u32_at(start, 2).ok_or("LiveStream: MSG_START truncated (LP)")?;
        // MSG_START: seat, lp0, lp1, then (deck, extra) per seat as u16s (host.rs `build_start`).
        let sizes = |p: usize| -> Result<(u32, u32), String> {
            let d = u16_at(start, 10 + 4 * p).ok_or("LiveStream: MSG_START truncated (deck size)")?;
            let x = u16_at(start, 12 + 4 * p).ok_or("LiveStream: MSG_START truncated (extra size)")?;
            Ok((d as u32, x as u32))
        };
        let opp = 1 - viewer as usize;
        let (opp_main, opp_extra) = sizes(opp)?;
        if opp_main == 0 && opp_extra == 0 {
            return Err(format!("LiveStream: MSG_START reports an empty opponent pile (seat {opp})"));
        }
        let init = json!({
            "player": viewer,
            "deck": {"name": "", "main": own_main, "extra": own_extra},
            // The Extra Deck is created in the order the client sent it (`OCG_ExtSetLocationOrder`), so the
            // seat knows its own Extra Deck order; `seat_init` reads the true duel's table for the same list.
            "extra_order": own_extra,
            "opponent_deck_size": opp_main,
            "opponent_extra_size": opp_extra,
            "config": {
                "flags": rules.flags,
                "start_lp": lp,
                "start_hand": rules.start_hand,
                "draw_per_turn": rules.draw_per_turn,
            },
        });
        Ok(LiveStream {
            viewer,
            events: Vec::new(),
            init,
            rows: Vec::new(),
            book: Vec::new(),
            opp_known: Vec::new(),
            msgs: 0,
            responses: 0,
            skipped_start: 0,
            skipped_server: 0,
            retry_prompt: None,
        })
    }

    pub fn viewer(&self) -> u8 {
        self.viewer
    }

    pub fn init(&self) -> &Value {
        &self.init
    }

    /// One received `STOC_GAME_MSG` payload. `MSG_START` is not a duel message (`init` already has it, and the
    /// env-backed stream never carries it), so it is counted and dropped.
    pub fn msg(&mut self, payload: &[u8]) -> Result<(), String> {
        if payload.is_empty() {
            return Ok(());
        }
        if payload[0] as u32 == C::MSG_START {
            self.skipped_start += 1;
            return Ok(());
        }
        // A real server (Multirole) sends MSG_WAITING to the seat that is not deciding. It is the server's, not a
        // core message (our DuelHost never sends it, the env-backed stream never carries it), and seat_items
        // rejects it ("unknown message type 3"): the first live game died on it (NOTEBOOK 2026-11-23 02:3x).
        if payload[0] as u32 == C::MSG_WAITING {
            self.skipped_server += 1;
            return Ok(());
        }
        // MSG_RETRY: the server refused this seat's last response and asks again. That response never reached
        // the duel, so it leaves the seat stream; the retried one is recorded when it is sent.
        if payload[0] as u32 == C::MSG_RETRY {
            self.skipped_server += 1;
            match self.events.last() {
                Some(e) if e.get("response").is_some() => {
                    self.events.pop();
                    self.responses = self.responses.saturating_sub(1);
                    self.retry_prompt =
                        self.events.last().and_then(|e| e.get("msg")).and_then(Value::as_str).map(str::to_owned);
                    eprintln!("ALERT product_join: the server refused our response (MSG_RETRY); it is dropped from the seat stream");
                }
                _ => {
                    return Err("ALERT product_join: MSG_RETRY without a preceding response in the seat stream".into());
                }
            }
            return Ok(());
        }
        let h = hex(payload);
        if self.retry_prompt.as_deref() == Some(h.as_str()) {
            self.retry_prompt = None;
            self.skipped_server += 1;
            return Ok(());
        }
        self.events.push(json!({"msg": h}));
        self.msgs += 1;
        Ok(())
    }

    /// One response this seat sent (`SeatStream.advance`'s `{"response"}`), at the point it was sent: before
    /// the next received message.
    pub fn response(&mut self, resp: &[u8]) {
        if resp.is_empty() {
            return;
        }
        self.retry_prompt = None;
        self.events.push(json!({"response": hex(resp)}));
        self.responses += 1;
    }

    /// The seat's own picks (`obs_history` flag 0) and the opponent's public events (flag 1) as the row
    /// `StreamObs` recorded them: what `Env::viewer_book` stores in `history`/`ohist`.
    pub fn note_rows(&mut self, rows: &[HistoryRow], is_event: bool) {
        for r in rows {
            self.rows.push((r.clone(), is_event));
        }
    }

    /// The seat stream's `items` and `init` (`BeliefWorldSource._stream`).
    pub fn items(&self, lib: &BeliefLib) -> Result<(Vec<Value>, Value), String> {
        let out = lib.seat_items(&json!({"viewer": self.viewer, "core": ROOM_CORE, "events": self.events}))?;
        if let Some(f) = out.get("fatal") {
            return Err(format!("belief seat items: {f}"));
        }
        let items = out.get("items").and_then(Value::as_array).cloned().unwrap_or_default();
        Ok((items, self.init.clone()))
    }

    /// The opponent's codes this stream carries (a code is only in the stream when this seat saw it): what the
    /// deck prior conditions on (`BeliefWorldSource._opp_known_codes`).
    pub fn opp_known_codes(&self) -> &[u32] {
        &self.opp_known
    }

    /// Refresh this decision's view of the seat's own state: the viewer book (`Env::viewer_book`'s fields, from
    /// the stream's history and hand memory) and the opponent's known codes.
    pub fn begin_decision(&mut self, state: &StreamState<'_>) -> Result<(), String> {
        let opp = (1 - self.viewer) as u32;
        let mut codes: Vec<u32> = Vec::new();
        for loc in Q::QUERY_LOCATIONS {
            for c in state.query_location(opp, loc).into_iter().flatten() {
                if c.code != 0 {
                    codes.push(c.code);
                }
            }
        }
        self.opp_known = codes;
        self.book = self.encode_book(state);
        Ok(())
    }

    /// The encoded viewer book of the pending decision (empty before the first `begin_decision`).
    pub fn book(&self) -> &[u8] {
        &self.book
    }

    fn encode_book(&self, state: &StreamState<'_>) -> Vec<u8> {
        let mut w = Writer(Vec::with_capacity(4096 + self.rows.len() * 57));
        w.0.extend_from_slice(BOOK_MAGIC);
        w.u32(BOOK_VERSION);
        w.i32(state.turn);
        w.i32(state.turn_player);
        w.i32(state.first_player.unwrap_or(0));
        w.i32(state.phase);
        // The live env's open-chain counter, as a client counts it (`MSG_CHAINING`/`CHAIN_SOLVED`): the open
        // links this stream holds. It only feeds the world's *future* event emission (`emit_events`).
        let chain_len = state.chain.len() as i32;
        w.i32(chain_len);
        w.i32(0); // knowledge_resyncs: a client has no env-side resync counter
        // `Duel::events` is the duel's own event log; after adoption it only has to be consistent with
        // `events_seen` (the world appends its own future events), so it is the opponent's public events.
        let evs: Vec<&HistoryRow> = self.rows.iter().filter(|(_, is_ev)| *is_ev).map(|(r, _)| r).collect();
        w.u32(evs.len() as u32);
        for e in &evs {
            for v in e.to_log_row() {
                w.i32(v);
            }
        }
        for p in 0..2 {
            let m = &state.memory;
            let known: Vec<u8> = m.known[p].iter().map(|&b| u8::from(b)).collect();
            let slot: Vec<u8> = m.slot[p].iter().map(|&b| u8::from(b)).collect();
            w.bytes(&known);
            w.bytes(&slot);
            w.codes(&m.codes[p]);
            w.u32(m.maybe[p].len() as u32);
            for (&code, &n) in &m.maybe[p] {
                w.u32(code);
                w.i32(n as i32);
            }
        }
        // `history` (the obs history window) and `ohist` (what a client records): both are the observable rows,
        // in the book's HistoryEntry layout (row[10] + actor, turn, phase, public as u8 = 53 bytes).
        w.u32(self.rows.len() as u32);
        for (r, _) in &self.rows {
            w.entry(&r.to_log_row());
        }
        w.u32(self.rows.len() as u32);
        for (r, _) in &self.rows {
            w.entry(&r.to_log_row());
        }
        let flags: Vec<u8> = self.rows.iter().map(|(_, is_ev)| u8::from(*is_ev)).collect();
        w.bytes(&flags);
        w.u64(evs.len() as u64);
        w.i64(0); // dec_seq: a decision counter, not part of any observation
        w.0
    }
}

/// The book's little-endian writer (`cpp/ygoenv/env.cpp` `BookWriter`).
struct Writer(Vec<u8>);

impl Writer {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    /// `put_entry`: the 14-int log row, encoded as the env's `HistoryEntry` (row 10 + actor, turn, phase, u8).
    fn entry(&mut self, row: &[i32; 14]) {
        for v in &row[..10] {
            self.i32(*v);
        }
        self.i32(row[10]);
        self.i32(row[11]);
        self.i32(row[12]);
        self.0.push(u8::from(row[13] != 0));
    }
    fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
    fn codes(&mut self, v: &[u32]) {
        self.u32(v.len() as u32);
        for &x in v {
            self.u32(x);
        }
    }
}

/// The world-vs-seat adoption check for a stream reality (`root_obs_equal_public_unordered`'s stream twin).
///
/// The seat's own observation is `StreamObs`'s; an env-built world can only be compared on what the stream
/// carries. Measured on 15 host games / 7913 decisions (`data/cache/app/stream_obs/c0_report.json`, and the
/// per-column count in NOTEBOOK 2026-11-23 "product_join"): `card_known`, `known_code`, `chain_mask`,
/// `action_mask`, `obs_history` and `obs_history_mask` never differ between the stream and the engine seat;
/// the differences are
/// - `cards` column 19 (status; 1210 decisions): the client tracks none of SPSUMMON_TURN / ATTACK_CANCELED /
///   FORM_CHANGED, so the engine's transient flags are not in its observation — never an option's identity;
/// - `cards` columns 0..18 / `card_mask` (50 + 25 decisions), `chain` columns 0/2/3 (23), `global` 6/7 (36):
///   the client's own board/chain/count reconstruction. A world that reaches a different board is still
///   rejected (every other column is compared exactly), those 111 decisions just play the policy.
///
/// So the check drops exactly the columns the stream cannot represent, and is exact on all the rest. The
/// env-backed path keeps `root_obs_equal_public_unordered` unchanged.
/// Which fields `root_obs_equal_stream` would reject on, with the first differing cells (`field[i]: a vs b`).
/// A diagnostic for live rooms (`DL_OBS_DIFF=1`): the check itself stays `root_obs_equal_stream`.
pub fn stream_obs_diff(a: &ygoenv_sys::Obs, b: &ygoenv_sys::Obs) -> Vec<String> {
    fn cells<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T], skip: impl Fn(usize) -> bool, out: &mut Vec<String>) {
        let d: Vec<String> = (0..a.len().min(b.len()))
            .filter(|&i| !skip(i) && a[i] != b[i])
            .take(6)
            .map(|i| format!("{i}:{:?}/{:?}", a[i], b[i]))
            .collect();
        if !d.is_empty() {
            out.push(format!("{name}[{}]", d.join(" ")));
        }
    }
    let mut out = Vec::new();
    cells("cards", &a.cards, &b.cards, |i| i % 21 == 19, &mut out);
    if let Some(i) = (0..a.cards.len()).find(|&i| i % 21 != 19 && a.cards[i] != b.cards[i]) {
        let r = i / 21;
        out.push(format!("row{r}: stream {:?} world {:?}", &a.cards[r * 21..r * 21 + 21], &b.cards[r * 21..r * 21 + 21]));
    }
    cells("card_mask", &a.card_mask, &b.card_mask, |_| false, &mut out);
    cells("card_known", &a.card_known, &b.card_known, |_| false, &mut out);
    cells("known_code", &a.known_code, &b.known_code, |_| false, &mut out);
    cells("global", &a.global, &b.global, |i| i == 6 || i == 7, &mut out);
    cells("chain", &a.chain, &b.chain, |i| i % 5 != 1 && i % 5 != 4, &mut out);
    cells("chain_mask", &a.chain_mask, &b.chain_mask, |_| false, &mut out);
    cells("action_mask", &a.action_mask, &b.action_mask, |_| false, &mut out);
    cells("obs_history", &a.obs_history, &b.obs_history, |_| false, &mut out);
    cells("obs_history_mask", &a.obs_history_mask, &b.obs_history_mask, |_| false, &mut out);
    if out.is_empty() {
        cells("actions", &a.actions, &b.actions, |_| false, &mut out);
        out.push("(actions: rejected by root_obs_equal_public_actions)".into());
    }
    out
}

pub fn root_obs_equal_stream(a: Option<&ygoenv_sys::Obs>, b: Option<&ygoenv_sys::Obs>) -> Option<Vec<usize>> {
    let (Some(a), Some(b)) = (a, b) else {
        return if a.is_none() && b.is_none() { Some(Vec::new()) } else { None };
    };
    const CARD_COLS: usize = 21;
    let rows_cards = a.cards.len() / CARD_COLS;
    if b.cards.len() / CARD_COLS != rows_cards
        || a.card_known != b.card_known
        || a.known_code != b.known_code
        || a.chain_mask != b.chain_mask
        || a.action_mask != b.action_mask
        || a.obs_history != b.obs_history
        || a.obs_history_mask != b.obs_history_mask
    {
        return None;
    }
    let cards_equal = (0..rows_cards).all(|r| {
        (0..CARD_COLS).all(|c| c == 19 || a.cards[r * CARD_COLS + c] == b.cards[r * CARD_COLS + c])
    });
    if !cards_equal || a.card_mask != b.card_mask {
        return None;
    }
    // `global`: everything but the viewer's own deck (6) and hand (7) counts.
    if (0..a.global.len()).any(|i| i != 6 && i != 7 && a.global[i] != b.global[i]) {
        return None;
    }
    // `chain`: the option's meaning (code, trigger controller); not the card-table row or the description words.
    let chain_rows = a.chain.len() / 5;
    if b.chain.len() / 5 != chain_rows {
        return None;
    }
    for r in 0..chain_rows {
        for c in [1usize, 4] {
            if a.chain[r * 5 + c] != b.chain[r * 5 + c] {
                return None;
            }
        }
    }
    crate::belief_world::root_obs_equal_public_actions(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use decklight_cards::CardData;
    use ygoenv_sys::Obs;

    /// A ProjectIgnis room's rules (`STOC_JOIN_GAME`: flags 0x2e800, 5 cards, 1 draw).
    const MR5: RoomRules = RoomRules { flags: 0x2e800, start_hand: 5, draw_per_turn: 1 };

    #[test]
    fn room_rules_are_read_from_the_join_packet() {
        // A live ProjectIgnis STOC_JOIN_GAME payload (captured 2026-11-23).
        let hex = "7b1744170300000000000000401f00000501680100000000016201f129000b0001000000010000000100000000e8020000\
                   000000000028003c0000000f0000000f001f1d";
        let b: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
        let info = decklight_edopro::protocol::parse_join_game(&b).unwrap();
        assert_eq!(RoomRules::from_host(&info), MR5);
    }

    fn start(lp: u32, sizes: [(u16, u16); 2]) -> Vec<u8> {
        let mut s = vec![C::MSG_START as u8, 0];
        s.extend_from_slice(&lp.to_le_bytes());
        s.extend_from_slice(&lp.to_le_bytes());
        for (d, x) in sizes {
            s.extend_from_slice(&d.to_le_bytes());
            s.extend_from_slice(&x.to_le_bytes());
        }
        s
    }

    /// The env's `decode_viewer_book` field by field (`cpp/ygoenv/env.cpp`), to pin the layout.
    struct Reader<'a> {
        b: &'a [u8],
        p: usize,
    }

    impl<'a> Reader<'a> {
        fn u32(&mut self) -> u32 {
            let v = u32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
            self.p += 4;
            v
        }
        fn i32(&mut self) -> i32 {
            self.u32() as i32
        }
        fn u8(&mut self) -> u8 {
            let v = self.b[self.p];
            self.p += 1;
            v
        }
        fn bytes(&mut self) -> Vec<u8> {
            let n = self.u32() as usize;
            let v = self.b[self.p..self.p + n].to_vec();
            self.p += n;
            v
        }
        fn codes(&mut self) -> Vec<u32> {
            let n = self.u32() as usize;
            (0..n).map(|_| self.u32()).collect()
        }
        fn entry(&mut self) -> ([i32; 14], bool) {
            let mut row = [0i32; 14];
            for v in row.iter_mut().take(10) {
                *v = self.i32();
            }
            for v in row.iter_mut().skip(10).take(3) {
                *v = self.i32();
            }
            let public = self.u8() != 0;
            row[13] = i32::from(public);
            (row, public)
        }
    }

    #[test]
    fn start_layout_is_read_like_the_host_writes_it() {
        // host.rs `build_start`: MSG_START, seat, lp0, lp1, (deck, extra) per seat.
        let s = start(8000, [(40, 15), (42, 13)]);
        let live = LiveStream::new(1, &[1, 2, 3], &[9, 9], &s, &MR5).unwrap();
        assert_eq!(live.init()["opponent_deck_size"], 40);
        assert_eq!(live.init()["opponent_extra_size"], 15);
        assert_eq!(live.init()["deck"]["main"], json!([1, 2, 3]));
        assert_eq!(live.init()["extra_order"], json!([9, 9]));
        assert_eq!(live.init()["config"]["start_lp"], 8000);
        assert!(LiveStream::new(1, &[], &[], &s[..4], &MR5).is_err(), "a truncated START must fail loud");
        assert!(LiveStream::new(0, &[], &[], &s, &MR5).is_ok(), "seat 0 reads seat 1's piles");
    }

    #[test]
    fn start_is_not_a_duel_message_and_responses_keep_their_place() {
        let mut live = LiveStream::new(0, &[1], &[], &start(8000, [(40, 15), (40, 15)]), &MR5).unwrap();
        live.msg(&start(8000, [(40, 15), (40, 15)])).unwrap();
        assert_eq!(live.skipped_start, 1);
        live.msg(&[C::MSG_DRAW as u8, 0, 1, 0, 0, 0]).unwrap();
        live.response(&[7]);
        assert_eq!(live.events.len(), 2);
        assert!(live.events[0]["msg"].is_string());
        assert_eq!(live.events[1]["response"], "07");
    }

    #[test]
    fn server_only_messages_leave_the_seat_stream() {
        let mut live = LiveStream::new(0, &[1], &[], &start(8000, [(40, 15), (40, 15)]), &MR5).unwrap();
        live.msg(&[C::MSG_WAITING as u8]).unwrap();
        assert!(live.events.is_empty(), "MSG_WAITING is the server's, not a duel message");
        let prompt = [C::MSG_SELECT_IDLECMD as u8, 0, 1, 2];
        live.msg(&prompt).unwrap();
        live.response(&[9]);
        // The server refuses the response, a hint may come, then the same prompt is re-sent.
        live.msg(&[C::MSG_RETRY as u8]).unwrap();
        live.msg(&[C::MSG_HINT as u8, 3, 0]).unwrap();
        live.msg(&prompt).unwrap();
        live.response(&[7]);
        let kinds: Vec<String> = live.events.iter().map(|e| e.to_string()).collect();
        assert_eq!(live.events.len(), 3, "{kinds:?}");
        assert_eq!(live.events[2]["response"], "07");
        assert_eq!(live.skipped_server, 3);
        // A retry with no response before it cannot be repaired: it fails loud.
        let mut bad = LiveStream::new(0, &[1], &[], &start(8000, [(40, 15), (40, 15)]), &MR5).unwrap();
        assert!(bad.msg(&[C::MSG_RETRY as u8]).is_err());
    }

    #[test]
    fn the_book_is_the_env_layout() {
        let cards: std::collections::BTreeMap<u32, CardData> = std::collections::BTreeMap::new();
        let mut state = StreamState::new(&[1, 1, 2], &[9], &cards, 0);
        state.turn = 3;
        state.phase = 0x4;
        state.turn_player = 1;
        state.first_player = Some(0);
        let mut live = LiveStream::new(0, &[1, 1, 2], &[9], &start(8000, [(3, 1), (40, 15)]), &MR5).unwrap();
        // One opponent event row + one own pick row, as `StreamObs` records them.
        let ev = HistoryRow { row: [2, -1, 0, 0, 0, 0, 0, 3, 1, 0], actor: 1, turn: 2, phase: 4, public: true };
        let pk = HistoryRow { row: [11, -1, 0, 0, 0, 0, 0, 0, 0, 0], actor: 0, turn: 2, phase: 4, public: false };
        live.note_rows(std::slice::from_ref(&ev), true);
        live.note_rows(std::slice::from_ref(&pk), false);
        live.begin_decision(&state).unwrap();
        let book = live.book();
        let mut r = Reader { b: book, p: 0 };
        assert_eq!(&book[..8], b"YGOVBK01");
        r.p = 8;
        assert_eq!(r.u32(), BOOK_VERSION);
        assert_eq!(r.i32(), 3); // turn
        assert_eq!(r.i32(), 1); // turn_player
        assert_eq!(r.i32(), 0); // first_player
        assert_eq!(r.i32(), 0x4); // phase
        assert_eq!(r.i32(), 0); // chain_len
        assert_eq!(r.i32(), 0); // knowledge_resyncs
        assert_eq!(r.u32(), 1, "one event row");
        // `Duel::events` rows are 14 i32 (the log row incl. actor/turn/phase/public as ints).
        let mut row = [0i32; 14];
        for v in row.iter_mut() {
            *v = r.i32();
        }
        assert_eq!(row, ev.to_log_row());
        for _ in 0..2 {
            let known = r.bytes();
            let slot = r.bytes();
            let codes = r.codes();
            assert_eq!(known.len(), slot.len());
            assert_eq!(codes.len(), known.len());
            let maybe = r.u32();
            for _ in 0..maybe {
                r.u32();
                r.i32();
            }
        }
        assert_eq!(r.u32(), 2, "history = the observable rows");
        assert_eq!(r.entry().0, ev.to_log_row());
        assert_eq!(r.entry().0, pk.to_log_row());
        assert_eq!(r.u32(), 2, "ohist = the observable rows");
        assert_eq!(r.entry().0, ev.to_log_row());
        assert_eq!(r.entry().0, pk.to_log_row());
        assert_eq!(r.bytes(), vec![1, 0], "the event flags");
        assert_eq!(r.u32() as u64 | ((r.u32() as u64) << 32), 1, "events_seen = the event rows");
        r.u32();
        r.u32();
        assert_eq!(r.p, book.len(), "the encoder wrote exactly the book the env reads");
    }

    fn obs_two_options(only: impl Fn(&mut Obs)) -> Box<Obs> {
        let mut o = Obs::zeroed();
        o.cards[0] = 1234;
        o.card_mask[0] = 1;
        o.global[0] = 8000;
        o.global[1] = 8000;
        o.action_mask[0] = 1;
        o.action_mask[1] = 1;
        o.actions[0] = 2;
        o.actions[2] = 111;
        o.actions[10] = 2;
        o.actions[12] = 222;
        only(&mut o);
        o
    }


    #[test]
    fn the_stream_check_ignores_only_the_unobservable_columns() {
        let a = obs_two_options(|_| {});
        let same = obs_two_options(|_| {});
        assert!(root_obs_equal_stream(Some(&a), Some(&same)).is_some());
        // cards status (col 19) and the viewer's own deck/hand counts (global 6, 7) are the client's own
        // reconstruction: tolerated, as measured.
        let status = obs_two_options(|o| o.cards[19] = 0x200000);
        assert!(root_obs_equal_stream(Some(&a), Some(&status)).is_some());
        let counts = obs_two_options(|o| {
            o.global[6] += 1;
            o.global[7] -= 1;
        });
        assert!(root_obs_equal_stream(Some(&a), Some(&counts)).is_some());
        // Everything else is strict.
        for f in [
            |o: &mut Obs| o.cards[0] = 999,
            |o: &mut Obs| o.card_mask[0] = 0,
            |o: &mut Obs| o.global[0] = 7000,
            |o: &mut Obs| o.global[13] = 3,
            |o: &mut Obs| o.chain[1] = 555,
            |o: &mut Obs| o.action_mask[1] = 0,
            |o: &mut Obs| o.obs_history_mask[0] = 1,
        ] {
            let b = obs_two_options(f);
            assert!(root_obs_equal_stream(Some(&a), Some(&b)).is_none());
        }
        // A different option identity is rejected; a permuted option list is accepted with its map.
        let other = obs_two_options(|o| o.actions[12] = 333);
        assert!(root_obs_equal_stream(Some(&a), Some(&other)).is_none());
        let perm = obs_two_options(|o| {
            o.actions[2] = 222;
            o.actions[12] = 111;
        });
        let m = root_obs_equal_stream(Some(&a), Some(&perm)).expect("a permutation is accepted");
        assert_eq!(&m[..2], &[1, 0]);
    }
}
