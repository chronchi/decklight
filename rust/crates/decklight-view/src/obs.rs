//! The policy's observation built from a room's packet stream (port of the obs half of
//! `src/decklight/play/stream.py` + `src/decklight/engine/obs.py`).
//!
//! In a joined room there is no local duel: every `ygoenv_sys::Obs` field must come from the packets a seat
//! received plus our deck list and the card DB. [`StreamObs`] is the full port of Python's `StreamView` (the
//! oracle): one pending `ygo_decision` built from the seat's select message, the seat's own history rows
//! (`engine.obs.history_entry`) plus the opponent's public events (`engine.events.public_events`), and
//! [`StreamObs::obs`] returning the same [`Obs`] `StreamView.obs()` returns at every decision.
//!
//! Behaviour-for-behaviour notes (each one matters for byte parity):
//! - single-option steps are auto-taken and never recorded (`_settle_singletons`), so the pending decision
//!   always has more than one option (or none: it completed without an agent);
//! - the history records the agent's pick only (not singleton steps), from the board at that moment;
//! - `priv_code` is not part of `build_obs` (a stream client cannot see hidden cards); it stays zero.
//!
//! `build_waiting_obs` is ported too (`waiting_obs`): the encoder inputs of a seat with no pending decision. The
//! search does not read it today (the value net reads the adopted worlds' env obs), but the concession model and
//! a future room client do.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use decklight_cards::CardData;
use decklight_core::constants as C;
use decklight_core::messages as M;
use decklight_core::query::{self as Q, CardState, ChainLink};
use ygoenv_sys::{
    Decision, Engine, GLOBAL_COLS, HISTORY, HISTORY_COLS, HISTORY_MAX, MAX_CARDS, MAX_CHAIN, MAX_OPTIONS,
    OBS_VERSION, Obs, Opt,
};

use crate::stream::{HandMemory, HistoryRow, StreamState, history_from_message, loc_id};

/// Option kinds that carry no information for future decisions (`obs.SALIENT_SKIP`: PASS, PLACE).
const SALIENT_SKIP: [i32; 2] = [11, 19];

/// Status bits a client can observe (`obs.STATUS_OBS_MASK`).
const STATUS_OBS_MASK: u32 = C::STATUS_DISABLED
    | C::STATUS_SET_TURN
    | C::STATUS_SUMMON_TURN
    | C::STATUS_FLIP_SUMMON_TURN
    | C::STATUS_SPSUMMON_TURN
    | C::STATUS_FORM_CHANGED
    | C::STATUS_ATTACK_CANCELED
    | C::STATUS_CHAINING
    | C::STATUS_FORBIDDEN;

/// Row locations in Board order (`obs._ROW_LOCS`).
const ROW_LOCS: [u32; 6] = [
    C::LOCATION_HAND,
    C::LOCATION_MZONE,
    C::LOCATION_SZONE,
    C::LOCATION_GRAVE,
    C::LOCATION_REMOVED,
    C::LOCATION_EXTRA,
];

/// `obs._MZONE_POS`.
fn mzone_pos(position: u32) -> i32 {
    match position {
        C::POS_FACEUP_ATTACK => 1,
        C::POS_FACEDOWN_ATTACK => 2,
        C::POS_FACEUP_DEFENSE => 3,
        C::POS_FACEDOWN_DEFENSE => 4,
        _ => 0,
    }
}

/// `obs.i32`: the low 32 bits of `v`, as a signed int.
#[inline]
pub fn i32_of(v: u64) -> i32 {
    v as u32 as i32
}

/// `obs.Board`: all cards as seen by `me`, in obs row order, with a ref -> row index map.
pub struct Board {
    pub me: i32,
    pub rows: Vec<(CardState, bool)>,
    pub counts: BTreeMap<(u32, u32), i32>,
    pub truncated: i32,
    index: HashMap<(u32, u32, u32, u32), usize>,
    lp: (i64, i64),
    chain: Vec<ChainLink>,
}

fn ref_key(r: &M::CardRef) -> (u32, u32, u32, u32) {
    if r.location & C::LOCATION_OVERLAY != 0 {
        (r.controller as u32, C::LOCATION_OVERLAY, r.sequence, r.position)
    } else {
        (r.controller as u32, r.location, r.sequence, 0)
    }
}

/// `obs.Board._public`.
fn card_is_public(c: &CardState) -> bool {
    if c.location == C::LOCATION_GRAVE || c.location == C::LOCATION_OVERLAY {
        return true;
    }
    c.public || (c.position & C::POS_FACEUP != 0 && c.location != C::LOCATION_HAND)
}

impl Board {
    /// `Board(state, me)` over a stream seat.
    pub fn new(state: &StreamState<'_>) -> Board {
        let me = state.seat as i32;
        let mut q: BTreeMap<(u32, u32), Vec<Option<CardState>>> = BTreeMap::new();
        for p in 0..2u32 {
            for loc in Q::QUERY_LOCATIONS {
                q.insert((p, loc), state.query_location(p, loc));
            }
        }
        let counts: BTreeMap<(u32, u32), i32> =
            q.iter().map(|(k, v)| (*k, v.iter().filter(|c| c.is_some()).count() as i32)).collect();
        let (lp, chain) = state.field_state();
        let mut rows: Vec<(CardState, bool)> = Vec::new();
        for p in [me, 1 - me] {
            let mine = p == me;
            for loc in ROW_LOCS {
                for c in q.get(&(p as u32, loc)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let Some(c) = c else { continue };
                    if loc == C::LOCATION_EXTRA && !mine && c.position & C::POS_FACEUP == 0 {
                        continue;
                    }
                    rows.push((c.clone(), mine || card_is_public(c)));
                }
            }
            for c in q.get(&(p as u32, C::LOCATION_MZONE)).map(|v| v.as_slice()).unwrap_or(&[]) {
                let Some(c) = c else { continue };
                for (i, code) in c.overlay.iter().enumerate() {
                    let overlay = CardState {
                        controller: p as u32,
                        location: C::LOCATION_OVERLAY,
                        sequence: c.sequence,
                        code: *code,
                        public: true,
                        overlay_index: i as u32,
                        ..Default::default()
                    };
                    rows.push((overlay, true));
                }
            }
        }
        let mut deck: Vec<CardState> =
            q.get(&(me as u32, C::LOCATION_DECK)).map(|v| v.iter().flatten().cloned().collect()).unwrap_or_default();
        deck.sort_by_key(|c| (c.code, c.sequence));
        rows.extend(deck.into_iter().map(|c| (c, true)));
        let truncated = (rows.len().saturating_sub(MAX_CARDS)) as i32;
        rows.truncate(MAX_CARDS);
        let mut index = HashMap::with_capacity(rows.len());
        for (i, (c, _)) in rows.iter().enumerate() {
            index.insert((c.controller, c.location, c.sequence, c.overlay_index), i);
        }
        Board { me, rows, counts, truncated, index, lp, chain }
    }

    pub fn row_of(&self, r: Option<&M::CardRef>) -> i32 {
        match r {
            Some(r) => self.index.get(&ref_key(r)).map(|&i| i as i32).unwrap_or(-1),
            None => -1,
        }
    }

    fn visible(&self, i: usize) -> bool {
        self.rows[i].1
    }

    /// `Board.option_code`: the code the viewer may see for an option's card.
    pub fn option_code(&self, opt: &Opt) -> i32 {
        if opt.has_card == 0 {
            return opt.opt_code as i32;
        }
        let r = M::CardRef {
            code: opt.code,
            controller: opt.controller as u8,
            location: opt.location,
            sequence: opt.sequence,
            position: opt.position,
        };
        if let Some(i) = self.index.get(&ref_key(&r)).copied() {
            if !self.visible(i) {
                return 0;
            }
            if opt.opt_code != 0 {
                return opt.opt_code as i32;
            }
            // A filtered stream names visible cards with code 0; the row holds the knowledge.
            return self.rows[i].0.code as i32;
        }
        if opt.controller as i32 == self.me
            || opt.location == C::LOCATION_DECK
            || opt.location == C::LOCATION_EXTRA
        {
            opt.opt_code as i32
        } else {
            0
        }
    }

    /// Codes this viewer can see (`Board.visible_codes`).
    pub fn visible_codes(&self) -> BTreeSet<u32> {
        self.rows
            .iter()
            .filter(|(c, v)| *v && c.code != 0)
            .map(|(c, _)| c.code)
            .collect()
    }

    // --- arrays ---

    fn card_row(&self, i: usize) -> [i32; ygoenv_sys::CARD_COLS] {
        let (c, visible) = &self.rows[i];
        let me = self.me;
        let loc = c.location;
        let pos = if loc == C::LOCATION_MZONE {
            mzone_pos(c.position)
        } else if loc == C::LOCATION_HAND
            || loc == C::LOCATION_DECK
            || loc == C::LOCATION_OVERLAY
        {
            0
        } else if c.position & C::POS_FACEUP != 0 {
            5
        } else {
            6
        };
        let seq = if loc == C::LOCATION_DECK { 0 } else { c.sequence as i32 + 1 };
        let public = i32::from(card_is_public(c));
        let mut row = [0i32; ygoenv_sys::CARD_COLS];
        row[0] = 0;
        row[1] = loc_id(loc);
        row[2] = seq;
        row[3] = c.controller as i32 ^ me;
        row[4] = 0;
        row[5] = pos;
        row[6] = public;
        if !visible {
            return row;
        }
        row[0] = c.code as i32;
        row[4] = if loc != C::LOCATION_OVERLAY { c.owner as i32 ^ me } else { c.controller as i32 ^ me };
        let race = (c.race & 0xFFFF_FFFF) | (((c.race >> 62) & 1) << 31);
        row[7] = c.type_ as i32;
        row[8] = c.attribute as i32;
        row[9] = i32_of(race);
        row[10] = c.level as i32;
        row[11] = c.rank as i32;
        row[12] = c.link as i32;
        row[13] = c.link_marker as i32;
        row[14] = c.attack;
        row[15] = c.defense;
        row[16] = c.base_attack;
        row[17] = c.base_defense;
        row[18] = (c.lscale | c.rscale << 8) as i32;
        row[19] = (c.status & STATUS_OBS_MASK) as i32;
        row[20] = 0;
        row
    }

    /// `Board.cards(selected)` into an Obs (`cards`, `card_mask`, col 20 = selected).
    pub fn cards_into(&self, obs: &mut Obs, selected: &[M::CardRef]) {
        for i in 0..self.rows.len() {
            let row = self.card_row(i);
            obs.cards[i * ygoenv_sys::CARD_COLS..(i + 1) * ygoenv_sys::CARD_COLS].copy_from_slice(&row);
            obs.card_mask[i] = 1;
        }
        for r in selected {
            let i = self.row_of(Some(r));
            if i >= 0 {
                obs.cards[i as usize * ygoenv_sys::CARD_COLS + 20] = 1;
            }
        }
    }

    /// `Board.knowledge(memory)` into an Obs (`card_known`, `known_code`).
    pub fn knowledge_into(&self, obs: &mut Obs, memory: &HandMemory) {
        for (i, (c, visible)) in self.rows.iter().enumerate() {
            if c.location != C::LOCATION_HAND {
                continue;
            }
            let p = c.controller as usize;
            if p > 1 {
                continue;
            }
            let Some(&known) = memory.known[p].get(c.sequence as usize) else { continue };
            if !known {
                continue;
            }
            if c.controller as i32 == self.me {
                obs.card_known[i] = 2; // my own hand is visible to me; the flag is about the opponent
            } else if !*visible
                && memory.slot[p].get(c.sequence as usize).copied().unwrap_or(false)
            {
                // a floating code names no row
                obs.card_known[i] = 1;
                obs.known_code[i] = c.code as i32;
            }
        }
    }

    /// `Board.chain_array` into an Obs.
    pub fn chain_into(&self, obs: &mut Obs) {
        for (i, ch) in self.chain.iter().take(MAX_CHAIN).enumerate() {
            let r = M::CardRef {
                code: ch.code,
                controller: ch.controller,
                location: ch.location as u32,
                sequence: ch.sequence,
                position: ch.position,
            };
            let o = i * ygoenv_sys::CHAIN_COLS;
            obs.chain[o] = self.row_of(Some(&r));
            obs.chain[o + 1] = ch.code as i32;
            obs.chain[o + 2] = i32_of(ch.description >> 20);
            obs.chain[o + 3] = (ch.description & 0xF_FFFF) as i32;
            obs.chain[o + 4] = (ch.triggering_controller as i32) ^ self.me;
            obs.chain_mask[i] = 1;
        }
    }

    /// `Board.global_array`.
    pub fn global_into(&self, obs: &mut Obs, state: &StreamState<'_>, msg_type: i32) {
        let me = self.me;
        let opp = 1 - me;
        let mut g = [0i32; GLOBAL_COLS];
        g[0] = i32_of(if me == 0 { self.lp.0 as u64 } else { self.lp.1 as u64 });
        g[1] = i32_of(if opp == 0 { self.lp.0 as u64 } else { self.lp.1 as u64 });
        g[2] = state.turn;
        g[3] = state.phase;
        g[4] = i32::from(state.first_player == Some(me));
        g[5] = i32::from(state.turn_player == me);
        let mut k = 6;
        for p in [me, opp] {
            for loc in Q::QUERY_LOCATIONS {
                g[k] = self.counts.get(&(p as u32, loc)).copied().unwrap_or(0);
                k += 1;
            }
        }
        g[20] = self.chain.len() as i32;
        g[21] = msg_type;
        g[22] = self.truncated;
        g[23] = OBS_VERSION as i32;
        obs.global.copy_from_slice(&g);
    }

    /// `Board.option_row`.
    pub fn option_row(&self, opt: &Opt, msg_type: i32, step: i32) -> [i32; ygoenv_sys::ACTION_COLS] {
        let has_card = opt.has_card != 0;
        let r = has_card.then(|| M::CardRef {
            code: opt.code,
            controller: opt.controller as u8,
            location: opt.location,
            sequence: opt.sequence,
            position: opt.position,
        });
        [
            opt.kind,
            self.row_of(r.as_ref()),
            self.option_code(opt),
            i32_of(opt.desc >> 20),
            (opt.desc & 0xF_FFFF) as i32,
            opt.arg as u32 as i32,
            msg_type,
            if has_card { loc_id(opt.location) } else { 0 },
            if has_card { (opt.controller as i32) ^ self.me } else { -1 },
            step,
        ]
    }

    /// `obs.history_entry`: the option row from the viewer's board, actor and public flag.
    pub fn history_entry(
        &self, opt: &Opt, msg_type: i32, step: i32, turn: i32, phase: i32,
    ) -> HistoryRow {
        let mut row = self.option_row(opt, msg_type, step);
        row[1] = -1; // the stored history row never names a row index (a shuffle would move it)
        const REVEALING: [i32; 5] = [6, 1, 2, 3, 7]; // ACTIVATE, SUMMON, SPSUMMON, REPOS, ATTACK
        let has_card = opt.has_card != 0;
        let public = if REVEALING.contains(&opt.kind) {
            true
        } else if !has_card {
            !(opt.kind == 20 && (opt.arg as u32 & C::POS_FACEDOWN) != 0)
        } else if opt.controller as i32 != self.me {
            true
        } else {
            let r = M::CardRef {
                code: opt.code,
                controller: opt.controller as u8,
                location: opt.location,
                sequence: opt.sequence,
                position: opt.position,
            };
            self.index
                .get(&ref_key(&r))
                .map(|&i| card_is_public(&self.rows[i].0))
                .unwrap_or(false)
        };
        HistoryRow { row, actor: self.me, turn, phase, public }
    }
}

/// `obs._history_row`: one recorded entry as seen by `me`.
fn history_row(e: &HistoryRow, me: i32, turn: i32) -> [i32; HISTORY_COLS] {
    let mut row = e.row;
    if row[8] >= 0 {
        row[8] ^= e.actor ^ me;
    }
    if e.actor != me && !e.public {
        row[2] = 0;
        row[3] = 0;
        row[4] = 0;
    }
    let mut out = [0i32; HISTORY_COLS];
    out[..10].copy_from_slice(&row);
    out[10] = e.actor ^ me;
    out[11] = turn - e.turn;
    out[12] = e.phase;
    out
}

/// `obs.history_array`: the most recent <= n entries, most-recent-first; `salient` skips PASS/PLACE.
pub fn history_array(
    entries: &[HistoryRow], me: i32, turn: i32, n: usize, salient: bool,
) -> (Vec<i32>, Vec<u8>) {
    let filtered: Vec<&HistoryRow> = if salient {
        entries.iter().filter(|e| !SALIENT_SKIP.contains(&e.row[0])).collect()
    } else {
        entries.iter().collect()
    };
    let start = filtered.len().saturating_sub(n);
    let mut out = vec![0i32; n * HISTORY_COLS];
    let mut mask = vec![0u8; n];
    for (i, e) in filtered[start..].iter().rev().enumerate() {
        out[i * HISTORY_COLS..(i + 1) * HISTORY_COLS].copy_from_slice(&history_row(e, me, turn));
        mask[i] = 1;
    }
    (out, mask)
}

fn copy_rows(obs: &mut Obs, field: &str, rows: &[i32], mask: &[u8]) {
    match field {
        "history" => {
            obs.history[..rows.len()].copy_from_slice(rows);
            obs.history_mask[..mask.len()].copy_from_slice(mask);
        }
        "hist_long" => {
            obs.hist_long[..rows.len()].copy_from_slice(rows);
            obs.hist_long_mask[..mask.len()].copy_from_slice(mask);
        }
        "obs_history" => {
            obs.obs_history[..rows.len()].copy_from_slice(rows);
            obs.obs_history_mask[..mask.len()].copy_from_slice(mask);
        }
        other => unreachable!("{other}"),
    }
}

/// `obs.build_obs`: the policy input for one pending decision, from the stream.
pub fn build_obs(
    board: &Board, dec_msg_type: i32, dec_step: i32, selected: &[M::CardRef], opts: &[Opt],
    history: &[HistoryRow], state: &StreamState<'_>,
) -> Obs {
    let mut obs = *Obs::zeroed();
    board.cards_into(&mut obs, selected);
    board.knowledge_into(&mut obs, &state.memory);
    board.chain_into(&mut obs);
    for (i, o) in opts.iter().take(MAX_OPTIONS).enumerate() {
        obs.actions[i * ygoenv_sys::ACTION_COLS..(i + 1) * ygoenv_sys::ACTION_COLS]
            .copy_from_slice(&board.option_row(o, dec_msg_type, dec_step));
        obs.action_mask[i] = 1;
    }
    let me = board.me;
    let turn = state.turn;
    let (h, hm) = history_array(history, me, turn, HISTORY, false);
    copy_rows(&mut obs, "history", &h, &hm);
    let (hl, hlm) = history_array(history, me, turn, HISTORY_MAX, true);
    copy_rows(&mut obs, "hist_long", &hl, &hlm);
    // A client's own history already is the observable history (own decisions + the opponent's public events):
    // StreamView.obs() passes no `obs_history`, so build_obs uses `history`.
    copy_rows(&mut obs, "obs_history", &h, &hm);
    board.global_into(&mut obs, state, dec_msg_type);
    obs
}

/// `obs.WAITING_MSG`: global[21] of a waiting view.
pub const WAITING_MSG: i32 = 0;

/// `obs.build_waiting_obs`: a seat with no pending decision (the other player is deciding).
pub fn build_waiting_obs(board: &Board, history: &[HistoryRow], state: &StreamState<'_>) -> Obs {
    let mut obs = *Obs::zeroed();
    board.cards_into(&mut obs, &[]);
    board.chain_into(&mut obs);
    let (h, hm) = history_array(history, board.me, state.turn, HISTORY, false);
    copy_rows(&mut obs, "history", &h, &hm);
    board.global_into(&mut obs, state, WAITING_MSG);
    obs
}

// ------------------------------------------------------------------ the stream view

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum Picker {
    /// SELECT_CARD / SELECT_TRIBUTE / SELECT_SUM: every pick appends to `selected`.
    #[default]
    None,
    Cards,
    Sort,
}

/// A `StreamView` in Rust: the seat's pending decision, history and observation from the packet stream alone.
pub struct StreamObs<'e> {
    pub state: StreamState<'e>,
    pub history: Vec<HistoryRow>,
    engine: &'e Engine,
    cards: &'e BTreeMap<u32, CardData>,
    dec: Option<Decision>,
    opts: Vec<Opt>,
    selected: Vec<M::CardRef>,
    picker: Picker,
    resp: Option<Vec<u8>>,
    auto: Option<Vec<u8>>,
    winner: Option<i32>,
    pub retries: usize,
    clear_deck_after: bool,
}

impl<'e> StreamObs<'e> {
    pub fn new(
        deck_main: &[u32], deck_extra: &[u32], cards: &'e BTreeMap<u32, CardData>, seat: u32,
        engine: &'e Engine,
    ) -> StreamObs<'e> {
        StreamObs {
            state: StreamState::new(deck_main, deck_extra, cards, seat),
            history: Vec::new(),
            engine,
            cards,
            dec: None,
            opts: Vec::new(),
            selected: Vec::new(),
            picker: Picker::None,
            resp: None,
            auto: None,
            winner: None,
            retries: 0,
            clear_deck_after: false,
        }
    }

    pub fn seat(&self) -> u32 {
        self.state.seat
    }

    pub fn winner(&self) -> Option<i32> {
        self.winner
    }

    pub fn retries(&self) -> usize {
        self.retries
    }

    /// `StreamView.needs_answer`.
    pub fn needs_answer(&self) -> bool {
        self.dec.is_some() && self.resp.is_none() && self.auto.is_none()
    }

    /// `StreamView.opts`.
    pub fn opts(&self) -> &[Opt] {
        &self.opts
    }

    pub fn decision(&self) -> Option<(i32, i32)> {
        self.dec.as_ref().map(|d| (d.msg_type(), d.player()))
    }

    /// The number of options the pending decision offers now (`Decision.options()`).
    pub fn n_opts(&self) -> usize {
        self.dec.as_ref().map(|d| d.options().len()).unwrap_or(0)
    }

    /// `StreamView.obs`: the policy input for the pending decision.
    pub fn obs(&self) -> Result<Obs, String> {
        let dec = self.dec.as_ref().ok_or("no pending decision")?;
        let board = Board::new(&self.state);
        Ok(build_obs(
            &board,
            dec.msg_type(),
            dec.step(),
            &self.selected,
            &self.opts,
            &self.history,
            &self.state,
        ))
    }

    /// `StreamView.waiting_obs`: this seat's encoder inputs while the other seat decides.
    pub fn waiting_obs(&self) -> Obs {
        build_waiting_obs(&Board::new(&self.state), &self.history, &self.state)
    }

    /// Fold one STOC_GAME_MSG payload in (`StreamView.feed`).
    pub fn feed(&mut self, payload: &[u8]) -> Result<(), String> {
        if payload.is_empty() {
            return Ok(());
        }
        let t = payload[0] as u32;
        if M::is_select_type(t) && payload.get(1).copied() == Some(self.state.seat as u8) {
            return self.feed_select(payload);
        }
        if t == C::MSG_WIN {
            self.winner = payload.get(1).copied().map(|v| v as i32);
            return Ok(());
        }
        if t == C::MSG_RETRY {
            self.retries += 1;
            return Ok(());
        }
        self.state.feed(payload)?;
        self.history.extend(history_from_message(&self.state, payload));
        Ok(())
    }

    fn feed_select(&mut self, payload: &[u8]) -> Result<(), String> {
        if self.needs_answer() {
            return Err("new SELECT while the previous decision is unanswered (desync)".into());
        }
        let msg = M::parse_one(payload).map_err(|e| format!("cannot parse select: {e}"))?;
        self.learn_select(&msg);
        self.selected.clear();
        self.picker = match &msg.body {
            M::Body::SelectSum { must, .. } => {
                self.selected = must.iter().map(|(r, _)| *r).collect();
                Picker::Cards
            }
            M::Body::SelectCard { .. } | M::Body::SelectTribute { .. } => Picker::Cards,
            M::Body::SortCards { .. } => Picker::Sort,
            _ => Picker::None,
        };
        let pool = self.known_pool(self.state.seat as i32);
        let dec = Decision::new(self.engine, payload, &pool)?;
        self.dec = Some(dec);
        self.opts.clear();
        self.resp = None;
        self.auto = None;
        self.settle_singletons()
    }

    /// `StreamView._settle_singletons`: auto-take single-option steps without recording.
    fn settle_singletons(&mut self) -> Result<(), String> {
        loop {
            let opts = self.dec.as_ref().ok_or("no pending decision")?.options();
            if opts.is_empty() {
                let t = self.dec.as_ref().map(|d| d.msg_type()).unwrap_or(-1);
                return Err(format!("no legal option for decision {t}"));
            }
            if opts.len() > 1 {
                self.opts = opts;
                self.opts.truncate(MAX_OPTIONS);
                return Ok(());
            }
            self.side_effects(&opts[0]);
            let resp = self.apply_and_choose(0, &opts)?;
            if let Some(resp) = resp {
                self.opts.clear();
                self.resp = Some(resp.clone());
                self.auto = Some(resp); // no agent involved: the room client flushes it via take_auto
                if self.clear_deck_after {
                    self.state.demote_deck();
                    self.clear_deck_after = false;
                }
                return Ok(());
            }
        }
    }

    /// `StreamView.take`: record our pick and advance; the core response once the decision is complete.
    pub fn take(&mut self, index: usize) -> Result<Option<Vec<u8>>, String> {
        if self.dec.is_none() || self.resp.is_some() {
            return Err("no pending decision to take".into());
        }
        let opts = self.dec.as_ref().unwrap().options();
        let opt = opts.get(index).cloned().ok_or_else(|| format!("option {index} of {}", opts.len()))?;
        let (msg_type, step) = {
            let d = self.dec.as_ref().unwrap();
            (d.msg_type(), d.step())
        };
        let board = Board::new(&self.state);
        self.history.push(board.history_entry(&opt, msg_type, step, self.state.turn, self.state.phase));
        self.side_effects(&opt);
        self.auto = None;
        let mut resp = self.apply_and_choose(index, &opts)?;
        while resp.is_none() {
            // Multi-step decisions: single-option steps take themselves, unrecorded.
            let opts = self.dec.as_ref().unwrap().options();
            if opts.len() != 1 {
                self.opts = opts;
                self.opts.truncate(MAX_OPTIONS);
                return Ok(None);
            }
            self.side_effects(&opts[0]);
            resp = self.apply_and_choose(0, &opts)?;
        }
        self.resp = resp.clone();
        if self.clear_deck_after {
            // A deck SORT's response reorders the top: drop positions, keep statuses.
            self.state.demote_deck();
            self.clear_deck_after = false;
        }
        Ok(resp)
    }

    /// The next completed singleton response, if any (`StreamView.take_auto`).
    pub fn take_auto(&mut self) -> Option<Vec<u8>> {
        self.auto.take()
    }

    /// `Decision.choose` plus the `selected` refs `StreamView.obs` reads (PickCards/Sort append the pick).
    fn apply_and_choose(&mut self, index: usize, opts: &[Opt]) -> Result<Option<Vec<u8>>, String> {
        if let Some(opt) = opts.get(index) {
            let appends = match self.picker {
                Picker::Cards => opt.kind == 15, // Kind.SELECT
                Picker::Sort => opt.kind == 25,  // Kind.SORT
                Picker::None => false,
            };
            if appends && opt.has_card != 0 {
                self.selected.push(M::CardRef {
                    code: opt.code,
                    controller: opt.controller as u8,
                    location: opt.location,
                    sequence: opt.sequence,
                    position: opt.position,
                });
            }
        }
        self.dec.as_mut().ok_or("no pending decision")?.choose(index as i32)
    }

    /// `StreamView._side_effects`: core state changes the engine applies on a pick, before any message.
    fn side_effects(&mut self, opt: &Opt) {
        if opt.has_card == 0 {
            return;
        }
        let r = M::CardRef {
            code: opt.code,
            controller: opt.controller as u8,
            location: opt.location,
            sequence: opt.sequence,
            position: opt.position,
        };
        if opt.kind == 1 || opt.kind == 2 {
            // SUMMON / SPSUMMON
            self.state.summon_revert(&r, self.cards);
        }
        if opt.kind == 6 {
            // ACTIVATE
            self.state.set_status(r.controller as u32, r.location, r.sequence, C::STATUS_CHAINING, true);
        }
    }

    /// `StreamView._learn_select`: learn true deck sequences named by our select (and the SORT reorder).
    fn learn_select(&mut self, msg: &M::Message) {
        let refs: Vec<M::CardRef> = match &msg.body {
            M::Body::SortCards { cards, .. } => {
                self.state.learn_deck_seqs(cards);
                if cards.iter().any(|r| {
                    r.controller as u32 == self.state.seat && r.location == C::LOCATION_DECK
                }) {
                    self.clear_deck_after = true;
                }
                return;
            }
            M::Body::SelectCard { cards, .. } => cards.clone(),
            M::Body::SelectTribute { cards, .. } => cards.iter().map(|(c, _)| *c).collect(),
            M::Body::SelectSum { must, cards, .. } => {
                must.iter().chain(cards.iter()).map(|(c, _)| *c).collect()
            }
            M::Body::SelectUnselectCard { selectable, unselectable, .. } => {
                selectable.iter().chain(unselectable.iter()).copied().collect()
            }
            _ => Vec::new(),
        };
        self.state.learn_deck_seqs(&refs);
    }

    /// `StreamView._known_pool`: ANNOUNCE_CARD pool (our deck list, visible codes, public history codes).
    fn known_pool(&self, p: i32) -> Vec<u32> {
        let mut codes: BTreeSet<u32> = self.state.deck_list.keys().copied().collect();
        codes.extend(self.state.extra_list.iter().copied());
        codes.extend(Board::new(&self.state).visible_codes());
        for h in &self.history {
            if h.actor == p || h.public {
                let c = h.row[2];
                if c > 0 {
                    codes.insert(c as u32);
                }
            }
        }
        codes.remove(&0);
        codes.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a(data: &[u8]) -> u64 {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01B3);
        }
        h
    }

    /// FNV-1a over the `Obs` bytes in field order (`scripts/app/stream_obs_parity.py --fixtures` writes the
    /// expected digests from Python's `StreamView.obs()` / `build_obs`).
    fn digest(o: &Obs) -> u64 {
        // SAFETY: integer arrays only; the same bytes Python hashes field by field.
        fnv1a(unsafe { std::slice::from_raw_parts(o as *const Obs as *const u8, std::mem::size_of::<Obs>()) })
    }

    fn field_bytes(o: &Obs) -> Vec<(&'static str, Vec<u8>)> {
        fn b<T>(v: &T) -> Vec<u8> {
            // SAFETY: plain integer arrays.
            unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }.to_vec()
        }
        vec![
            ("cards", b(&o.cards)),
            ("card_mask", b(&o.card_mask)),
            ("card_known", b(&o.card_known)),
            ("known_code", b(&o.known_code)),
            ("priv_code", b(&o.priv_code)),
            ("global", b(&o.global)),
            ("chain", b(&o.chain)),
            ("chain_mask", b(&o.chain_mask)),
            ("actions", b(&o.actions)),
            ("action_mask", b(&o.action_mask)),
            ("history", b(&o.history)),
            ("history_mask", b(&o.history_mask)),
            ("hist_long", b(&o.hist_long)),
            ("hist_long_mask", b(&o.hist_long_mask)),
            ("obs_history", b(&o.obs_history)),
            ("obs_history_mask", b(&o.obs_history_mask)),
        ]
    }

    /// Per-field comparison first (a name is a much better failure message than one number), then the whole one.
    fn assert_matches_python(obs: &Obs, f: &serde_json::Value) {
        let mut bad = Vec::new();
        for (name, bytes) in field_bytes(obs) {
            let want = u64_field(&f["fields"][name]);
            if fnv1a(&bytes) != want {
                bad.push(name);
            }
        }
        assert!(bad.is_empty(), "Obs fields differ from Python's: {bad:?}");
        assert_eq!(digest(obs), u64_field(&f["digest"]), "whole-Obs digest differs from Python's");
    }

    fn fixtures() -> serde_json::Value {
        serde_json::from_str(include_str!("fixtures/stream_obs.json")).expect("fixtures json")
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn u64_field(v: &serde_json::Value) -> u64 {
        u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
    }

    fn card(code: u32, controller: u32, location: u32, sequence: u32, position: u32) -> M::CardRef {
        M::CardRef { code, controller: controller as u8, location, sequence, position }
    }

    fn opt(v: &serde_json::Value) -> Opt {
        let a: Vec<i64> = v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
        Opt {
            kind: a[0] as i32,
            has_card: a[1] as i32,
            controller: if a[1] != 0 { a[2] as u32 } else { 0 },
            location: if a[1] != 0 { a[3] as u32 } else { 0 },
            sequence: if a[1] != 0 { a[4] as u32 } else { 0 },
            position: if a[1] != 0 { a[5] as u32 } else { 0 },
            opt_code: a[6] as u32,
            desc: a[7] as u64,
            arg: a[8],
            code: if a[1] != 0 { a[6] as u32 } else { 0 },
        }
    }

    fn repo_cards() -> BTreeMap<u32, CardData> {
        let cdb = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../third_party/BabelCDB");
        decklight_cards::load_cards(&decklight_cards::default_cdbs(&cdb, &[])).expect("cards")
    }

    #[test]
    fn build_obs_matches_python_on_a_fixed_stream() {
        let fx = fixtures();
        let f = fx["fixtures"].as_array().unwrap().iter().find(|f| f["name"] == "board_options").unwrap();
        let cards = repo_cards();
        let main: Vec<u32> =
            f["deck_main"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let extra: Vec<u32> =
            f["deck_extra"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let seat = f["seat"].as_u64().unwrap() as u32;
        let mut state = StreamState::new(&main, &extra, &cards, seat);
        for p in f["packets"].as_array().unwrap() {
            state.feed(&unhex(p.as_str().unwrap())).unwrap();
        }
        let board = Board::new(&state);
        let opts: Vec<Opt> = f["options"].as_array().unwrap().iter().map(opt).collect();
        let history: Vec<HistoryRow> = f["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let mut row = [0i32; 10];
                for (i, v) in h["row"].as_array().unwrap().iter().enumerate() {
                    row[i] = v.as_i64().unwrap() as i32;
                }
                HistoryRow {
                    row,
                    actor: h["actor"].as_i64().unwrap() as i32,
                    turn: h["turn"].as_i64().unwrap() as i32,
                    phase: h["phase"].as_i64().unwrap() as i32,
                    public: h["public"].as_bool().unwrap(),
                }
            })
            .collect();
        let msg_type = f["msg_type"].as_i64().unwrap() as i32;
        let step = f["step"].as_i64().unwrap() as i32;
        let selected = [card(89631139, 0, C::LOCATION_MZONE, 0, C::POS_FACEUP_ATTACK)];
        let obs = build_obs(&board, msg_type, step, &selected, &opts, &history, &state);
        assert_eq!(obs.card_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_cards"].as_u64().unwrap() as usize);
        assert_eq!(obs.action_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_actions"].as_u64().unwrap() as usize);
        assert_eq!(obs.chain_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_chain"].as_u64().unwrap() as usize);
        assert_eq!(obs.history_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_history"].as_u64().unwrap() as usize);
        assert_eq!(obs.hist_long_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_hist_long"].as_u64().unwrap() as usize);
        assert_eq!(obs.card_known.iter().sum::<u8>() as u64,
                   f["obs_summary"]["card_known"].as_u64().unwrap());
        assert_matches_python(&obs, f);
    }

    #[test]
    fn stream_obs_decision_matches_python() {
        let fx = fixtures();
        let f = fx["fixtures"].as_array().unwrap().iter().find(|f| f["name"] == "select_pending").unwrap();
        let cards = BTreeMap::new();
        let mut engine = Engine::new();
        engine.set_script(
            "constant.lua",
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../third_party/CardScripts/constant.lua")
                .to_string_lossy(),
        );
        engine.finalize();
        let seat = f["seat"].as_u64().unwrap() as u32;
        let mut view = StreamObs::new(&[], &[], &cards, seat, &engine);
        for p in f["packets"].as_array().unwrap() {
            view.feed(&unhex(p.as_str().unwrap())).unwrap();
        }
        assert!(view.needs_answer(), "the select must leave a pending decision");
        assert_eq!(view.opts().len() as u64, f["n_options"].as_u64().unwrap());
        assert_eq!(view.decision(), Some((f["msg_type"].as_i64().unwrap() as i32, seat as i32)));
        let obs = view.obs().expect("obs");
        assert_eq!(obs.card_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_cards"].as_u64().unwrap() as usize);
        assert_eq!(obs.action_mask.iter().filter(|&&m| m != 0).count(),
                   f["obs_summary"]["n_actions"].as_u64().unwrap() as usize);
        assert_matches_python(&obs, f);
        // `build_waiting_obs`: the seat's encoder inputs while the other seat decides.
        let w = view.waiting_obs();
        let mut bad = Vec::new();
        for (name, bytes) in field_bytes(&w) {
            if fnv1a(&bytes) != u64_field(&f["waiting_fields"][name]) {
                bad.push(name);
            }
        }
        assert!(bad.is_empty(), "waiting Obs fields differ from Python's: {bad:?}");
        assert_eq!(digest(&w), u64_field(&f["waiting_digest"]));
        assert_eq!(w.action_mask.iter().filter(|&&m| m != 0).count(), 0);
        assert_eq!(w.global[21], WAITING_MSG);
    }
}
