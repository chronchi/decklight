//! Web state frame over the Rust env: `build_view`, `build_prompt`, `build_events`, `build_cues` and `DuelStats`
//! (behaviour-for-behaviour ports of `src/decklight/web/view.py`, `cues.py`, `stats.py`).

pub mod cues;
pub mod msg;
pub mod obs;
pub mod stats;
pub mod stream;

use std::collections::HashMap;

use decklight_cards::texts::{Stats, Texts};
use decklight_core::constants as C;
use decklight_core::messages::{self as M, Body};
use decklight_core::query::{self as Q, CardState, ChainLink};
use msg::attach;
use serde_json::{Value, json};
use ygoenv_sys::{CardRef as EnvRef, DecisionState, DuelState, Env};

pub use cues::{build_cues, cues_for_trace};
pub use msg::{English, Text};
pub use obs::{Board as ObsBoard, StreamObs, build_obs, build_waiting_obs};
pub use stats::DuelStats;
pub use stream::{HistoryRow, StreamSource, StreamState, history_from_message};

pub const MAX_CARDS: usize = 160;

/// The duel timing/result fields the builders read (the subset of `DuelState` they use).
#[derive(Clone, Copy, Debug, Default)]
pub struct DuelView {
    pub turn: i32,
    pub phase: i32,
    pub turn_player: i32,
    pub first_player: i32,
    pub winner: i32,
}

/// Everything `build_view`, `build_prompt`, `build_events`, `build_cues` and `DuelStats` read.
///
/// Implemented by the local Rust `Env` (bot duels, unchanged behaviour) and by the stream source
/// (a network/local client's seat). `field_state` returns LP already sign-extended, exactly as the
/// old `build_view` did after reading `query.lps`.
pub trait ViewSource {
    fn duel_view(&self) -> DuelView;
    fn query_location(&self, player: i32, location: u32) -> Vec<Option<CardState>>;
    fn field_state(&self) -> ((i64, i64), Vec<ChainLink>);
    fn trace(&self) -> Vec<Vec<u8>>;
    /// Number of messages in the trace (no copy).
    fn trace_len(&self) -> usize {
        self.trace().len()
    }
    /// One message of the trace (copies just that message).
    fn trace_msg(&self, i: usize) -> Vec<u8> {
        self.trace().get(i).cloned().unwrap_or_default()
    }
    fn history(&self) -> Vec<[i32; 14]>;
    fn decision(&self) -> Option<DecisionState>;
    fn pending_msg(&self) -> Vec<u8>;
    fn done(&self) -> bool;
    fn player(&self) -> i32;
}

fn signed(v: u32) -> i64 {
    if v >= 1 << 31 { v as i64 - (1i64 << 32) } else { v as i64 }
}

impl ViewSource for Env<'_> {
    fn duel_view(&self) -> DuelView {
        let d = self.duel_state().unwrap_or(DuelState {
            turn: 0,
            turn_player: 0,
            first_player: 0,
            phase: 0,
            winner: 0,
            win_reason: 0,
            select_hint: 0,
        });
        DuelView {
            turn: d.turn,
            phase: d.phase,
            turn_player: d.turn_player,
            first_player: d.first_player,
            winner: d.winner,
        }
    }

    fn query_location(&self, player: i32, location: u32) -> Vec<Option<CardState>> {
        if !(0..2).contains(&player) {
            return Vec::new();
        }
        self.query_location(player as u8, location, Q::CARD_FLAGS)
            .ok()
            .and_then(|b| Q::parse_location(&b, player as u32, location).ok())
            .unwrap_or_default()
    }

    fn field_state(&self) -> ((i64, i64), Vec<ChainLink>) {
        let field = self.query_field().unwrap_or_default();
        let lp = Q::lps(&field).unwrap_or((0, 0));
        let chain = Q::parse_chain(&field).unwrap_or_default();
        ((signed(lp.0), signed(lp.1)), chain)
    }

    fn trace(&self) -> Vec<Vec<u8>> {
        (0..Env::trace_len(self)).map(|i| Env::trace_msg(self, i)).collect()
    }

    fn trace_len(&self) -> usize {
        Env::trace_len(self)
    }

    fn trace_msg(&self, i: usize) -> Vec<u8> {
        Env::trace_msg(self, i)
    }

    fn history(&self) -> Vec<[i32; 14]> {
        self.history_log()
    }

    fn decision(&self) -> Option<DecisionState> {
        Env::decision(self)
    }

    fn pending_msg(&self) -> Vec<u8> {
        Env::pending_msg(self)
    }

    fn done(&self) -> bool {
        Env::done(self)
    }

    fn player(&self) -> i32 {
        Env::player(self)
    }
}

pub struct Ctx {
    pub texts: Texts,
    pub card_types: std::collections::BTreeMap<u32, u32>,
    pub lp0: i64,
}

impl Ctx {
    pub fn new(texts: Texts, card_types: std::collections::BTreeMap<u32, u32>, lp0: i64) -> Ctx {
        Ctx { texts, card_types, lp0 }
    }

    pub(crate) fn name_or(&self, code: i64) -> String {
        if (0..=u32::MAX as i64).contains(&code)
            && let Some(n) = self.texts.names().get(&(code as u32))
        {
            return n.clone();
        }
        format!("#{code}")
    }

    pub(crate) fn stats_of(&self, code: i64) -> Option<Stats> {
        if !(0..=u32::MAX as i64).contains(&code) {
            return None;
        }
        self.texts.stats_of(code as u32).copied()
    }

    pub(crate) fn card_type(&self, code: u32) -> u32 {
        if let Some(t) = self.card_types.get(&code) {
            return *t;
        }
        self.texts.stats_of(code).map(|s| s.5).unwrap_or(0)
    }

    pub(crate) fn desc_text(&self, hi: i64, lo: i64) -> String {
        self.texts.desc_text(hi, lo)
    }

    // ------------------------------------------------------------------ view

    pub fn build_view(&self, source: &dyn ViewSource, human_seat: i32, reveal_all: bool) -> Value {
        let duel = source.duel_view();
        let mut q: HashMap<(i32, u32), Vec<Option<CardState>>> = HashMap::new();
        for p in 0..2i32 {
            for loc in [
                C::LOCATION_HAND,
                C::LOCATION_MZONE,
                C::LOCATION_SZONE,
                C::LOCATION_GRAVE,
                C::LOCATION_REMOVED,
                C::LOCATION_EXTRA,
                C::LOCATION_DECK,
            ] {
                q.insert((p, loc), source.query_location(p, loc));
            }
        }
        let (lp, chain) = source.field_state();
        let me = human_seat;

        let empty = Vec::new();
        let get = |p: i32, loc: u32| q.get(&(p, loc)).unwrap_or(&empty);

        let side = |p: i32| -> Value {
            let mine = reveal_all || p == me;
            let mut hand = Vec::new();
            for c in get(p, C::LOCATION_HAND) {
                if let Some(c) = c {
                    hand.push(if mine || public(c) {
                        self.state_card(c, true)
                    } else {
                        Value::Null
                    });
                }
            }
            let mz = get(p, C::LOCATION_MZONE);
            let mzone: Vec<Value> = pad_slots(mz, 0, 5).iter().map(|c| self.slot(c.as_ref(), mine)).collect();
            let emz: Vec<Value> = pad_slots(mz, 5, 7).iter().map(|c| self.slot(c.as_ref(), mine)).collect();
            let sz = get(p, C::LOCATION_SZONE);
            let szone: Vec<Value> = pad_slots(sz, 0, 5).iter().map(|c| self.slot(c.as_ref(), mine)).collect();
            let fcard = if sz.len() > 5 { self.slot(sz[5].as_ref(), mine) } else { Value::Null };
            let gy: Vec<Value> = get(p, C::LOCATION_GRAVE)
                .iter()
                .flatten()
                .map(|c| self.state_card(c, true))
                .collect();
            let mut ban = Vec::new();
            for c in get(p, C::LOCATION_REMOVED) {
                if let Some(c) = c {
                    ban.push(if mine || public(c) { self.state_card(c, true) } else { Value::Null });
                }
            }
            let extra_all: Vec<&CardState> = get(p, C::LOCATION_EXTRA).iter().flatten().collect();
            let extra: Vec<Value> = if mine {
                extra_all.iter().map(|c| self.state_card(c, true)).collect()
            } else {
                extra_all
                    .iter()
                    .filter(|c| c.position & C::POS_FACEUP != 0)
                    .map(|c| self.state_card(c, true))
                    .collect()
            };
            let deck_n = get(p, C::LOCATION_DECK).iter().flatten().count();
            let lpv = if p == 0 { lp.0 } else { lp.1 };
            json!({
                "lp": lpv.max(0),
                "deck": deck_n,
                "extra_count": extra_all.len(),
                "hand": hand,
                "mzone": mzone,
                "emz": emz,
                "szone": szone,
                "field": fcard,
                "gy": gy,
                "banished": ban,
                "extra": extra,
            })
        };

        let mut chain_out = Vec::new();
        for ch in &chain {
            let mut found: Option<&CardState> = None;
            for p in 0..2i32 {
                for loc in [
                    C::LOCATION_MZONE,
                    C::LOCATION_SZONE,
                    C::LOCATION_HAND,
                    C::LOCATION_GRAVE,
                    C::LOCATION_REMOVED,
                ] {
                    for c in get(p, loc) {
                        if let Some(c) = c
                            && c.controller == ch.controller as u32
                            && c.location == ch.location as u32
                            && c.sequence == ch.sequence
                            && c.code == ch.code
                        {
                            found = Some(c);
                        }
                    }
                }
            }
            let card = match found {
                Some(c) => self.state_card(c, true),
                None => self.named_card(
                    ch.code as i64,
                    uid(ch.controller as i64, ch.location as i64, ch.sequence as i64, ch.code as i64),
                ),
            };
            chain_out.push(json!({
                "card": card,
                "controller": if ch.controller as i32 == me { "you" } else { "bot" },
            }));
        }
        let phase = phase_name(duel.phase).unwrap_or("main1");
        json!({
            "turn": duel.turn,
            "phase": phase,
            "turn_player": if duel.turn_player == me { "you" } else { "bot" },
            "you": side(me),
            "bot": side(1 - me),
            "chain": chain_out,
        })
    }

    fn slot(&self, c: Option<&CardState>, mine: bool) -> Value {
        match c {
            None => Value::Null,
            Some(c) => self.state_card(c, mine || public(c)),
        }
    }

    /// `web.replay._fallback_label`: the label of a choice at a position with no multi-option prompt.
    pub fn fallback_label(&self, source: &dyn ViewSource, seat: i32, index: usize) -> String {
        self.fallback_english(source, seat, index).text
    }

    /// `fallback_label` with its message, for the server frame that shows it (V20/V21).
    pub fn fallback_english(&self, source: &dyn ViewSource, seat: i32, index: usize) -> English {
        let option_fallback = || {
            English::new(format!("Option {index}"), Text::new("view.label.option_fallback").int("index", index as i64))
        };
        let Some(dec) = source.decision() else { return option_fallback() };
        let Some(opt) = dec.options.get(index) else { return option_fallback() };
        let board = Board::new(source, seat);
        let card = self.ref_card(seat, opt.has_card != 0, &env_ref(opt), Some(&board));
        let where_ = where_ref(opt.has_card != 0, &env_ref(opt), seat);
        let effect = self.effect(opt);
        // The pending message still names the prompt kind when there is no multi-option prompt.
        let prompt_kind = M::parse_one(&source.pending_msg()).ok().map(|m| prompt_kind(&m.body));
        let label = label_english(
            opt,
            card.as_ref(),
            where_.as_ref(),
            effect.as_deref(),
            seat,
            dec.player,
            prompt_kind,
        );
        if !label.text.is_empty() {
            return label;
        }
        let kind = kind_lower(kind_of(opt.kind));
        if kind.is_empty() {
            return label;
        }
        English::new(kind.to_uppercase(), Text::new("view.label.kind_upper").string("kind", kind))
    }

    // ---------------------------------------------------------------- prompt

    pub fn build_prompt(&self, source: &dyn ViewSource, human_seat: i32, prompt_id: i64) -> Option<Value> {
        if source.done() || source.player() != human_seat {
            return None;
        }
        let dec = source.decision()?;
        let opts = &dec.options;
        if opts.len() <= 1 {
            return None;
        }
        let view = self.build_view(source, human_seat, false);
        let board = Board::new(source, human_seat);
        let raw = source.pending_msg();
        let msg = M::parse_one(&raw).ok()?;
        let kind = prompt_kind(&msg.body);
        let mut options = Vec::new();
        for (i, opt) in opts.iter().enumerate() {
            let card = self.ref_card(human_seat, opt.has_card != 0, &env_ref(opt), Some(&board));
            let where_ = where_ref(opt.has_card != 0, &env_ref(opt), human_seat);
            let effect = self.effect(opt);
            let label = label_english(
                opt,
                card.as_ref(),
                where_.as_ref(),
                effect.as_deref(),
                human_seat,
                dec.player,
                Some(kind),
            );
            let position = option_position(opt);
            let value = json!({
                "index": i,
                "verb": verb(opt),
                "label": label.text.clone(),
                "card": card,
                "where": where_,
                "effect": effect,
                "position": position,
            });
            options.push(attach(value, &label));
        }
        let (min_n, max_n) = msg_min_max(&msg.body);
        let text = self.prompt_english(source, human_seat, kind, &view, &msg.body);
        let mut prompt = json!({
            "id": prompt_id,
            "kind": kind,
            "text": text.text.clone(),
            "card": self.prompt_card(source, human_seat, kind, &view, &msg.body),
            "options": options,
            "min": min_n,
            "max": max_n,
        });
        if kind == "card" {
            // Pure data so the client never parses the English ` (pick …)` suffix (consumer C5).
            prompt["pick"] = json!({"min": min_n, "max": max_n});
        }
        Some(attach(prompt, &text))
    }

    /// The prompt's English (kept byte-identical) alone.
    #[cfg(test)]
    fn prompt_text(&self, source: &dyn ViewSource, human_seat: i32, kind: &str, view: &Value, body: &Body) -> String {
        self.prompt_english(source, human_seat, kind, view, body).text
    }

    /// The prompt's English plus the `{msg, args}` that renders it.
    fn prompt_english(&self, source: &dyn ViewSource, human_seat: i32, kind: &str, view: &Value, body: &Body) -> English {
        match kind {
            "idle" => {
                let phase = view["phase"].as_str().unwrap_or("main1").to_string();
                English::new(
                    format!("Your move — {}", phase_label(&phase)),
                    Text::new("view.prompt.idle").string("phase", &phase),
                )
            }
            "battle" => English::new("Battle Phase — choose your attack", Text::new("view.prompt.battle")),
            "chain" => {
                // Name the event being answered: walk back over the chain-resolution/quiet rows (Battle Phase,
                // Main 2, End, a pass, a decline, a zone placement) to the first public event; hidden opponent rows
                // are skipped so the prompt never leaks a card the viewer cannot see. The chain's last card is not
                // used here (the event is the useful sentence).
                for e in source.history().iter().rev() {
                    if matches!(e[0], 8 | 9 | 10 | 11 | 13 | 19) {
                        continue;
                    }
                    let visible = e[13] != 0 || e[10] == human_seat;
                    if !visible {
                        continue;
                    }
                    let said = self.event_english(kind_of(e[0]), e[2] as i64, e[13] != 0, e[10] == human_seat);
                    let say = said.text.trim();
                    if say.is_empty() {
                        continue;
                    }
                    let mine = e[10] == human_seat;
                    let (who_text, who) = if mine { ("You", "you") } else { ("Opponent", "opponent") };
                    let msg = said
                        .msg
                        .map(|said| Text::new("view.prompt.chain").string("who", who).message("said", &said));
                    return English::maybe(
                        format!("{who_text}: {}. Chain?", say.trim_end_matches('.')),
                        msg,
                    );
                }
                English::new("Respond to the chain?", Text::new("view.prompt.chain_plain"))
            }
            "effectyn" => {
                let ref_ = message_card_ref(body);
                let board = Board::new(source, human_seat);
                let card = ref_.and_then(|r| self.ref_card_m(human_seat, r, &board));
                let name = card
                    .as_ref()
                    .and_then(|c| c.get("name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty());
                let code = card
                    .as_ref()
                    .and_then(|c| c.get("code"))
                    .and_then(Value::as_i64)
                    .or_else(|| ref_.map(|r| r.code as i64))
                    .unwrap_or(0);
                let nm = name.unwrap_or("this card").to_string();
                let (hi, lo) = description(body).map(|d| ((d >> 20) as i64, (d & 0xFFFFF) as i64)).unwrap_or((0, 0));
                let loc = loc_word(ref_);
                // An unnamed card keeps "this card": a card arg is a passcode and the frozen `en`
                // entry assumes a named card, so that frame stays text-only.
                let named = name.is_some();
                let where_key = ref_.map(|r| loc_key(r.location)).unwrap_or("");
                let (text, msg) = if hi <= 0 && (lo == 0 || lo == 221) {
                    if loc.is_empty() {
                        (format!("Use {nm}'s effect?"), named.then(|| Text::new("view.prompt.effectyn").card(code)))
                    } else {
                        (
                            format!("Use {nm}'s effect in the {loc}?"),
                            named.then(|| Text::new("view.prompt.effectyn_in").card(code).string("zone", where_key)),
                        )
                    }
                } else {
                    let d = fill(&self.desc_text(hi, lo), &nm, &loc);
                    if d.is_empty() {
                        (format!("Use {nm}'s effect?"), named.then(|| Text::new("view.prompt.effectyn").card(code)))
                    } else {
                        (
                            format!("Use {nm}'s effect? (\"{d}\")"),
                            named.then(|| Text::new("view.prompt.effectyn_text").card(code).string("text", &d)),
                        )
                    }
                };
                English::maybe(text, msg)
            }
            "yesno" => {
                let d = description(body)
                    .map(|v| fill(&self.desc_text((v >> 20) as i64, (v & 0xFFFFF) as i64), "", ""))
                    .unwrap_or_default();
                if d.is_empty() {
                    English::new("Answer yes or no", Text::new("view.prompt.yesno"))
                } else {
                    English::new(d.clone(), Text::new("view.prompt.yesno_text").string("text", &d))
                }
            }
            "option" => English::new("Choose one of the effect's options", Text::new("view.prompt.option")),
            "card" => {
                let hint = self.select_hint(source, human_seat);
                let (base, base_msg) = if hint.is_empty() {
                    ("Select the card(s)".to_string(), Text::new("view.prompt.card"))
                } else {
                    (hint.clone(), Text::new("view.prompt.card_hint").string("text", &hint))
                };
                let (mn, mx) = msg_min_max(body);
                if mx > mn {
                    English::new(
                        format!("{base} (pick {mn}–{mx})"),
                        Text::new("view.prompt.card_pick_range")
                            .message("prompt", &base_msg)
                            .int("min", mn)
                            .int("max", mx),
                    )
                } else if mn == 1 && mx == 1 {
                    English::new(
                        format!("{base} (pick 1)"),
                        Text::new("view.prompt.card_pick_one").message("prompt", &base_msg),
                    )
                } else {
                    English::new(base, base_msg)
                }
            }
            "place" => {
                let nm = self.place_card_name(source, human_seat);
                if nm.is_empty() {
                    English::new("Choose a zone", Text::new("view.prompt.place"))
                } else {
                    let code = self.place_card_code(source, human_seat).unwrap_or(0);
                    English::new(format!("Choose a zone for {nm}"), Text::new("view.prompt.place_card").card(code))
                }
            }
            "position" => {
                // Name the monster when the DB knows its passcode; an unnamed card keeps the old sentence
                // (the frozen `en` entry assumes a named card, so that frame stays text-only like place).
                if let Body::SelectPosition { code, .. } = body {
                    let code = *code as i64;
                    if code != 0
                        && let Some(name) = self.texts.names().get(&(code as u32))
                    {
                        return English::new(
                            format!("Choose a battle position for {name}"),
                            Text::new("view.prompt.position_card").card(code),
                        );
                    }
                }
                English::new("Choose a battle position", Text::new("view.prompt.position"))
            }
            "announce" => {
                if matches!(body, Body::AnnounceCard { .. }) {
                    English::new("Declare a card", Text::new("view.prompt.announce_card"))
                } else {
                    English::new("Make your declaration", Text::new("view.prompt.announce"))
                }
            }
            "sort" => English::new("Order the cards", Text::new("view.prompt.sort")),
            _ => English::new("Choose", Text::new("view.prompt.choose")),
        }
    }

    fn prompt_card(&self, source: &dyn ViewSource, human_seat: i32, kind: &str, view: &Value, body: &Body) -> Option<Value> {
        if kind == "effectyn" {
            let board = Board::new(source, human_seat);
            return message_card_ref(body).and_then(|r| self.ref_card_m(human_seat, r, &board));
        }
        if let Body::SelectPosition { code, .. } = body {
            if *code != 0 {
                return Some(self.named_card(*code as i64, format!("pos:{code}")));
            }
        }
        if kind == "place" {
            return None;
        }
        view["chain"]
            .as_array()
            .and_then(|a| a.last())
            .and_then(|c| c.get("card"))
            .cloned()
    }

    fn effect(&self, opt: &ygoenv_sys::Opt) -> Option<String> {
        let k = opt.kind;
        if !matches!(k, 6 | 14 | 12 | 13) || opt.desc == 0 {
            return None;
        }
        let hi = (opt.desc >> 20) as i64;
        let lo = (opt.desc & 0xFFFFF) as i64;
        if hi <= 0 && (lo == 0 || lo == 221) && matches!(k, 12 | 13) {
            return None;
        }
        let nm = if opt.has_card != 0 { self.name_or(opt.code as i64) } else { String::new() };
        let loc = if opt.has_card != 0 { loc_word_loc(opt.location) } else { String::new() };
        let s = fill(&self.desc_text(hi, lo), &nm, &loc);
        if s.is_empty() { None } else { Some(s) }
    }

    fn ref_card_m(&self, human_seat: i32, r: &M::CardRef, board: &Board) -> Option<Value> {
        let env_ref = EnvRef {
            code: r.code,
            controller: r.controller as u32,
            location: r.location,
            sequence: r.sequence,
            position: r.position,
        };
        self.ref_card(human_seat, true, &env_ref, Some(board))
    }

    fn ref_card(&self, human: i32, has_card: bool, r: &EnvRef, board: Option<&Board>) -> Option<Value> {
        if !has_card {
            return None;
        }
        let board = board;
        if let Some(board) = board
            && let Some((row_card, visible)) = board.row_of_env(r)
        {
            let mut d = self.state_card(row_card, *visible);
            if d["code"].as_u64().unwrap_or(0) != 0
                && r.location != C::LOCATION_MZONE
                && r.location != C::LOCATION_SZONE
                && let Some(o) = d.as_object_mut()
            {
                o.insert("faceup".into(), Value::Bool(true));
            }
            return Some(d);
        }
        if r.controller as i32 == human || r.location == C::LOCATION_DECK || r.location == C::LOCATION_EXTRA {
            return Some(self.named_card(
                r.code as i64,
                uid(r.controller as i64, r.location as i64, r.sequence as i64, r.code as i64),
            ));
        }
        let mut d = blank_card(uid(r.controller as i64, r.location as i64, r.sequence as i64, 0));
        if let Some(o) = d.as_object_mut() {
            o.insert("pos".into(), Value::String("set".into()));
        }
        Some(d)
    }

    fn select_hint(&self, source: &dyn ViewSource, human_seat: i32) -> String {
        for i in (0..source.trace_len()).rev() {
            let raw = source.trace_msg(i);
            if raw.len() < 11 || raw[0] as u32 != C::MSG_HINT || raw[1] as u32 != C::HINT_SELECTMSG
                || raw[2] as i32 != human_seat
            {
                continue;
            }
            let data = u64::from_le_bytes(raw[3..11].try_into().unwrap());
            return fill(&self.desc_text((data >> 20) as i64, (data & 0xFFFFF) as i64), "", "");
        }
        String::new()
    }

    fn place_card_name(&self, source: &dyn ViewSource, human_seat: i32) -> String {
        self.place_card_hint(source, human_seat)
            .and_then(|code| self.texts.names().get(&code).cloned())
            .unwrap_or_default()
    }

    /// The passcode a pending `SelectPlace` moves (the `{card}` arg of `view.prompt.place_card`).
    fn place_card_code(&self, source: &dyn ViewSource, human_seat: i32) -> Option<i64> {
        self.place_card_hint(source, human_seat).filter(|c| *c != 0).map(|c| c as i64)
    }

    fn place_card_hint(&self, source: &dyn ViewSource, human_seat: i32) -> Option<u32> {
        for i in (0..source.trace_len()).rev() {
            let raw = source.trace_msg(i);
            if raw.len() < 11 || raw[0] as u32 != C::MSG_HINT || raw[1] as u32 != C::HINT_SELECTMSG
                || raw[2] as i32 != human_seat
            {
                continue;
            }
            let data = u64::from_le_bytes(raw[3..11].try_into().unwrap());
            return Some(data as u32);
        }
        None
    }

    // ---------------------------------------------------------------- events

    pub fn build_events(&self, source: &dyn ViewSource, human_seat: i32, since: usize) -> Vec<Value> {
        let history = source.history();
        let mut out = Vec::new();
        for (idx, e) in history.iter().enumerate().skip(since) {
            out.push(self.event_from_row(idx + 1, e, human_seat));
        }
        out
    }

    /// The English and message of one history row (`event_from_row` and the chain prompt).
    fn event_english(&self, kind: Option<i32>, code: i64, is_public: bool, me: bool) -> English {
        if !me && !is_public {
            return English::new(capitalize(hidden_say(kind)), Text::new(hidden_key(kind)));
        }
        let nm = if code != 0 { self.name_or(code) } else { String::new() };
        if kind == Some(KIND_PLACE) {
            return if nm.is_empty() {
                English::new("Chooses a zone", Text::new("view.say.place_anonymous"))
            } else {
                English::new(format!("Places {nm}"), Text::new("view.say.place").card(code))
            };
        }
        if nm.is_empty() && kind.is_some_and(needs_object) {
            return English::new(capitalize(hidden_say(kind)), Text::new(hidden_key(kind)));
        }
        let (verb, key) = say_msg(kind);
        let text = capitalize(format!("{verb} {nm}").trim());
        // A card arg is a passcode; rows whose English carries a name they do not pass stay text-only.
        let takes_card = key == "view.say.plays" || kind.is_some_and(needs_object);
        let msg = if key == "view.say.declare_card" || (takes_card && !nm.is_empty()) {
            Some(Text::new(key).card(code))
        } else if nm.is_empty() && !takes_card {
            Some(Text::new(key))
        } else {
            // The English carries a name this key does not take (an announce row with a code).
            None
        };
        English::maybe(text, msg)
    }

    pub fn event_from_row(&self, n: usize, e: &[i32; 14], human_seat: i32) -> Value {
        let kind = kind_of(e[0]);
        let code = e[2] as i64;
        let me = e[10] == human_seat;
        let is_public = e[13] != 0;
        let english = self.event_english(kind, code, is_public, me);
        let card = if !me && !is_public {
            Value::Null
        } else if code != 0 {
            self.named_card(code, format!("e{n}"))
        } else {
            Value::Null
        };
        let value = json!({
            "n": n,
            "actor": if me { "you" } else { "bot" },
            "text": english.text.clone(),
            "card": card,
            "kind": kind.map(|k| kind_lower(Some(k))),
            // The view has no negation source (the client marks negations from the chain cues, C16);
            // the field is typed here so a log event always has the same shape.
            "neg": Value::Null,
        });
        attach(value, &english)
    }

    // ---------------------------------------------------------------- cards

    pub(crate) fn state_card(&self, c: &CardState, visible: bool) -> Value {
        let code = if visible { c.code as i64 } else { 0 };
        let uid = uid(c.controller as i64, c.location as i64, c.sequence as i64, code);
        if !visible {
            let mut d = blank_card(uid);
            if let Some(o) = d.as_object_mut() {
                o.insert("pos".into(), pos_of(c.location, c.position));
            }
            return d;
        }
        let overlays: Vec<Value> = c
            .overlay
            .iter()
            .enumerate()
            .map(|(i, code)| {
                self.full_card(c.controller as i64, C::LOCATION_OVERLAY as i64, i as i64, *code as i64, true, Value::Null,
                               0, 0, 0, 0, 0, Vec::new())
            })
            .collect();
        let faceup = c.location == C::LOCATION_HAND || c.position & C::POS_FACEUP != 0;
        self.full_card(
            c.controller as i64,
            c.location as i64,
            c.sequence as i64,
            c.code as i64,
            faceup,
            pos_of(c.location, c.position),
            c.attack as i64,
            c.defense as i64,
            c.level as i64,
            c.rank as i64,
            c.link as i64,
            overlays,
        )
    }

    pub(crate) fn named_card(&self, code: i64, uid: String) -> Value {
        match self.stats_of(code) {
            None => self.full_card(0, 0, 0, code, true, Value::Null, 0, 0, 0, 0, 0, Vec::new()),
            Some((atk, dfn, level, rank, link, _t)) => {
                let mut d = self.full_card(
                    0, 0, 0, code, true, Value::Null, atk as i64, dfn as i64, level as i64, rank as i64, link as i64,
                    Vec::new(),
                );
                if let Some(o) = d.as_object_mut() {
                    o.insert("uid".into(), Value::String(uid));
                }
                d
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn full_card(
        &self,
        controller: i64,
        location: i64,
        sequence: i64,
        code: i64,
        faceup: bool,
        pos: Value,
        atk: i64,
        dfn: i64,
        level: i64,
        rank: i64,
        link: i64,
        overlays: Vec<Value>,
    ) -> Value {
        json!({
            "uid": uid(controller, location, sequence, code),
            "code": code,
            "name": self.name_or(code),
            "faceup": faceup,
            "pos": pos,
            "atk": atk,
            "def": dfn,
            "level": level,
            "rank": rank,
            "link": link,
            "counters": 0,
            "overlays": overlays,
        })
    }
}

pub(crate) fn env_ref(opt: &ygoenv_sys::Opt) -> EnvRef {
    EnvRef {
        code: opt.code,
        controller: opt.controller,
        location: opt.location,
        sequence: opt.sequence,
        position: opt.position,
    }
}

pub(crate) fn uid(controller: i64, location: i64, sequence: i64, code: i64) -> String {
    format!("{controller}:{location:#x}:{sequence}:{code}")
}

pub(crate) fn blank_card(uid: String) -> Value {
    json!({
        "uid": uid,
        "code": 0,
        "name": Value::Null,
        "faceup": false,
        "pos": Value::Null,
        "atk": 0,
        "def": 0,
        "level": 0,
        "rank": 0,
        "link": 0,
        "counters": 0,
        "overlays": Vec::<Value>::new(),
    })
}

pub(crate) fn pos_of(location: u32, position: u32) -> Value {
    let fd = position & C::POS_FACEDOWN != 0;
    if location == C::LOCATION_MZONE {
        return Value::String(if fd {
            "set".into()
        } else if position & C::POS_FACEUP_ATTACK != 0 {
            "atk".into()
        } else {
            "def".into()
        });
    }
    if location == C::LOCATION_SZONE && fd {
        return Value::String("set".into());
    }
    Value::Null
}

pub(crate) fn public(c: &CardState) -> bool {
    if c.location == C::LOCATION_GRAVE || c.location == C::LOCATION_OVERLAY {
        return true;
    }
    c.public || (c.position & C::POS_FACEUP != 0 && c.location != C::LOCATION_HAND)
}

pub fn phase_name(phase: i32) -> Option<&'static str> {
    Some(match phase as u32 {
        C::PHASE_DRAW => "draw",
        C::PHASE_STANDBY => "standby",
        C::PHASE_MAIN1 => "main1",
        C::PHASE_BATTLE_START | C::PHASE_BATTLE_STEP | C::PHASE_DAMAGE | C::PHASE_DAMAGE_CAL | C::PHASE_BATTLE => {
            "battle"
        }
        C::PHASE_MAIN2 => "main2",
        C::PHASE_END => "end",
        _ => return None,
    })
}

fn phase_label(phase: &str) -> &str {
    match phase {
        "draw" => "Draw Phase",
        "standby" => "Standby Phase",
        "main1" => "Main Phase 1",
        "battle" => "Battle Phase",
        "main2" => "Main Phase 2",
        "end" => "End Phase",
        other => other,
    }
}

fn description(body: &Body) -> Option<u64> {
    match body {
        Body::SelectEffectYn { description, .. } | Body::SelectYesNo { description, .. } => Some(*description),
        _ => None,
    }
}

fn message_card_ref(body: &Body) -> Option<&M::CardRef> {
    match body {
        Body::SelectEffectYn { card, .. } => Some(card),
        _ => None,
    }
}

fn msg_min_max(body: &Body) -> (i64, i64) {
    match body {
        Body::SelectCard { min, max, .. }
        | Body::SelectUnselectCard { min, max, .. }
        | Body::SelectTribute { min, max, .. }
        | Body::SelectSum { min, max, .. } => (*min as i64, *max as i64),
        _ => (0, 0),
    }
}

fn prompt_kind(body: &Body) -> &'static str {
    match body {
        Body::SelectIdleCmd { .. } => "idle",
        Body::SelectBattleCmd { .. } => "battle",
        Body::SelectChain { .. } => "chain",
        Body::SelectEffectYn { .. } => "effectyn",
        Body::SelectYesNo { .. } => "yesno",
        Body::SelectOption { .. } => "option",
        Body::SelectCard { .. } | Body::SelectTribute { .. } | Body::SelectSum { .. }
        | Body::SelectUnselectCard { .. } => "card",
        Body::SelectPlace { .. } => "place",
        Body::SelectPosition { .. } => "position",
        Body::AnnounceNumber { .. } | Body::AnnounceRace { .. } | Body::AnnounceAttrib { .. }
        | Body::AnnounceCard { .. } | Body::RockPaperScissors { .. } => "announce",
        Body::SortCards { .. } => "sort",
        Body::SelectCounter { .. } => "counter",
        _ => "card",
    }
}

pub(crate) fn loc_word(r: Option<&M::CardRef>) -> String {
    r.map(|r| loc_word_loc(r.location)).unwrap_or_default()
}

pub(crate) fn loc_word_loc(location: u32) -> String {
    let s = match location {
        C::LOCATION_HAND => "hand",
        C::LOCATION_GRAVE => "GY",
        C::LOCATION_REMOVED => "banishment",
        C::LOCATION_EXTRA => "Extra Deck",
        C::LOCATION_DECK => "Deck",
        C::LOCATION_MZONE => "Monster Zone",
        C::LOCATION_SZONE => "Spell & Trap Zone",
        C::LOCATION_OVERLAY => "Xyz Materials",
        _ => "",
    };
    s.to_string()
}

/// The location as an enum token (`view.loc.*`), `""` for a location with no word.
pub(crate) fn loc_key(location: u32) -> &'static str {
    match location {
        C::LOCATION_HAND => "hand",
        C::LOCATION_GRAVE => "gy",
        C::LOCATION_REMOVED => "banished",
        C::LOCATION_EXTRA => "extra",
        C::LOCATION_DECK => "deck",
        C::LOCATION_MZONE => "mzone",
        C::LOCATION_SZONE => "szone",
        C::LOCATION_OVERLAY => "overlay",
        _ => "",
    }
}

/// `view._fill`: fill EDOPro printf placeholders, never leaking a raw `%`.
pub(crate) fn fill(text: &str, name: &str, loc: &str) -> String {
    if text.is_empty() || !text.contains('%') {
        return text.to_string();
    }
    let args = [name, loc];
    let mut ai = 0usize;
    let mut out = String::with_capacity(text.len());
    let b: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == '%' {
            let mut j = i + 1;
            if j < b.len() && b[j] == 'l' {
                j += 1;
            }
            if j < b.len() {
                let c = b[j];
                if matches!(c, 's' | 'd' | 'u' | 'x' | 'X') {
                    if ai < args.len() {
                        out.push_str(args[ai]);
                        ai += 1;
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(b[i]);
        i += 1;
    }
    out.replace("\"\"", "").replace("[]", "").replace("  ", " ").trim().to_string()
}

/// The typed zone a place option names (V44): the English and the client's picker data.
struct ZoneInfo {
    /// `you|opp`, the side as the human reads it.
    side: &'static str,
    /// `mzone|szone|field|pendulum|emz`.
    zone: &'static str,
    /// 0-based slot in that side's own orientation (the client's `zp[side][m|s]` index).
    seq: Option<i64>,
    /// The 1-5 the user reads.
    col: Option<i64>,
    /// `left|right` for the extra monster and pendulum zones.
    slot: Option<&'static str>,
}

fn zone_info(arg: i64, human_seat: i32, selecting_player: i32) -> ZoneInfo {
    let (rel, loc, seq) = zone_bit(arg);
    let mine = (selecting_player ^ rel) == human_seat;
    let side = if mine { "you" } else { "opp" };
    if loc == C::LOCATION_MZONE as i64 {
        if seq >= 5 {
            let slot = if (seq == 5) == mine { "left" } else { "right" };
            return ZoneInfo { side, zone: "emz", seq: None, col: None, slot: Some(slot) };
        }
        let col = if mine { seq + 1 } else { 5 - seq };
        return ZoneInfo { side, zone: "mzone", seq: Some(seq), col: Some(col), slot: None };
    }
    if seq <= 4 {
        let col = if mine { seq + 1 } else { 5 - seq };
        return ZoneInfo { side, zone: "szone", seq: Some(seq), col: Some(col), slot: None };
    }
    if seq == 5 {
        return ZoneInfo { side, zone: "field", seq: None, col: None, slot: None };
    }
    let slot = if (seq == 6) == mine { "left" } else { "right" };
    ZoneInfo { side, zone: "pendulum", seq: None, col: None, slot: Some(slot) }
}

fn zone_label(arg: i64, human_seat: i32, selecting_player: i32) -> String {
    let z = zone_info(arg, human_seat, selecting_player);
    let who = if z.side == "you" { "Your" } else { "Opponent's" };
    match (z.zone, z.col, z.slot) {
        ("mzone", Some(col), _) => format!("{who} Monster Zone {col}"),
        ("szone", Some(col), _) => format!("{who} Spell & Trap Zone {col}"),
        ("field", _, _) => format!("{who} Field Zone"),
        ("emz", _, Some(slot)) => format!("Extra Monster Zone ({slot})"),
        ("pendulum", _, Some(slot)) => format!("{who} Pendulum Zone ({slot})"),
        _ => String::new(),
    }
}

fn zone_text(arg: i64, human_seat: i32, selecting_player: i32) -> Text {
    let z = zone_info(arg, human_seat, selecting_player);
    let key = match z.zone {
        "mzone" => "view.zone.mzone",
        "szone" => "view.zone.szone",
        "field" => "view.zone.field",
        "emz" => "view.zone.emz",
        _ => "view.zone.pendulum",
    };
    let mut text = Text::new(key).string("side", z.side).string("zone", z.zone);
    text = match z.seq {
        Some(n) => text.int("seq", n),
        None => text.null("seq"),
    };
    text = match z.col {
        Some(n) => text.int("col", n),
        None => text.null("col"),
    };
    match z.slot {
        Some(s) => text.string("slot", s),
        None => text.null("slot"),
    }
}

pub(crate) fn zone_bit(zone: i64) -> (i32, i64, i64) {
    let rel = (zone >> 4) as i32;
    let z = zone & 15;
    if z >= 8 {
        (rel, C::LOCATION_SZONE as i64, z - 8)
    } else {
        (rel, C::LOCATION_MZONE as i64, z)
    }
}

fn verb(opt: &ygoenv_sys::Opt) -> &'static str {
    match opt.kind {
        7 => {
            if opt.arg != 0 {
                "direct"
            } else {
                "attack"
            }
        }
        _ => match opt.kind {
            1 => "normal",
            2 => "special",
            3 => "position",
            4 => "set",
            5 => "set_spell",
            6 => "activate",
            8 => "to_battle",
            9 => "to_main2",
            10 => "end_turn",
            11 => "pass",
            12 => "yes",
            13 => "no",
            14 => "option",
            15 => "select",
            16 => "unselect",
            17 => "finish",
            18 => "cancel",
            19 => "place",
            20 => "position",
            21 | 22 | 23 | 24 => "announce",
            25 => "sort",
            26 => "select",
            27 => "select",
            _ => "option",
        },
    }
}

fn where_ref(has_card: bool, r: &EnvRef, human_seat: i32) -> Option<Value> {
    if !has_card {
        return None;
    }
    let zone = if r.location == C::LOCATION_MZONE {
        if r.sequence < 5 { "mzone" } else { "emz" }
    } else if r.location == C::LOCATION_SZONE {
        if r.sequence == 5 { "field" } else { "szone" }
    } else {
        match r.location {
            C::LOCATION_HAND => "hand",
            C::LOCATION_GRAVE => "gy",
            C::LOCATION_REMOVED => "banished",
            C::LOCATION_EXTRA => "extra",
            C::LOCATION_DECK => "deck",
            C::LOCATION_OVERLAY => "extra",
            _ => "deck",
        }
    };
    Some(json!({
        "side": if r.controller as i32 == human_seat { "you" } else { "bot" },
        "zone": zone,
        "seq": r.sequence,
    }))
}

fn label_english(
    opt: &ygoenv_sys::Opt,
    card: Option<&Value>,
    where_: Option<&Value>,
    effect: Option<&str>,
    human_seat: i32,
    selecting_player: i32,
    prompt_kind: Option<&str>,
) -> English {
    let raw_name = card.and_then(|c| c.get("name")).and_then(Value::as_str).filter(|s| !s.is_empty());
    let code = card.and_then(|c| c.get("code")).and_then(Value::as_i64).unwrap_or(0);
    let mut nm = raw_name.map(str::to_string).unwrap_or_default();
    if nm.is_empty() && card.is_some() {
        nm = "a face-down card".to_string();
    }
    // A card arg is a passcode; the frozen `en` entry assumes a named card, so the unnamed
    // fallback ("a face-down card") keeps the English and carries no msg.
    let named = raw_name.is_some();
    let with_card = |msg: &'static str| named.then(|| Text::new(msg).card(code));
    let k = opt.kind;
    // A chain window's decline is the engine's PASS (kind 11); a kind 13 there would be the same answer.
    let on_chain = prompt_kind == Some("chain");
    let dont_chain = || English::new("Don't chain", Text::new("view.label.dont_chain"));
    match k {
        11 => {
            if on_chain {
                dont_chain()
            } else {
                English::new("Pass", Text::new("view.label.pass"))
            }
        }
        12 => {
            if nm.is_empty() {
                English::new("Yes", Text::new("view.label.yes"))
            } else {
                English::maybe(format!("Yes — use {nm}"), with_card("view.label.yes_card"))
            }
        }
        13 => {
            if nm.is_empty() {
                if on_chain {
                    dont_chain()
                } else {
                    English::new("No", Text::new("view.label.no"))
                }
            } else {
                English::maybe(format!("No — decline {nm}"), with_card("view.label.decline"))
            }
        }
        17 => English::new("Done", Text::new("view.label.done")),
        18 => English::new("Cancel", Text::new("view.label.cancel")),
        8 => English::new("Go to Battle Phase", Text::new("view.label.to_battle")),
        9 => English::new("Go to Main Phase 2", Text::new("view.label.to_main2")),
        10 => English::new("End the turn", Text::new("view.label.end_turn")),
        7 => {
            if opt.arg != 0 {
                English::maybe(format!("Direct attack with {nm}"), with_card("view.label.direct_attack"))
            } else {
                English::maybe(format!("Attack with {nm}"), with_card("view.label.attack"))
            }
        }
        1 => English::maybe(format!("Normal Summon {nm}"), with_card("view.label.normal_summon")),
        2 => English::maybe(format!("Special Summon {nm}"), with_card("view.label.special_summon")),
        4 => English::maybe(format!("Set {nm} (monster)"), with_card("view.label.set_monster")),
        5 => English::maybe(format!("Set {nm}"), with_card("view.label.set_spell")),
        6 => {
            let base = format!("Activate {nm}");
            match effect {
                Some(e) if !e.is_empty() => English::maybe(
                    format!("{base} (\"{e}\")"),
                    named.then(|| Text::new("view.label.activate_effect").card(code).string("effect", e)),
                ),
                _ => English::maybe(base, with_card("view.label.activate")),
            }
        }
        3 => English::maybe(format!("Change {nm}'s position"), with_card("view.label.change_position")),
        20 => {
            let (text, key) = match opt.arg {
                1 => ("Attack Position", "view.label.pos_attack"),
                2 => ("Face-down Attack", "view.label.pos_fd_attack"),
                4 => ("Defense Position", "view.label.pos_defense"),
                8 => ("Face-down Defense", "view.label.pos_fd_defense"),
                _ => ("Choose a position", "view.label.pos_choose"),
            };
            English::new(text, Text::new(key))
        }
        21 => English::new(format!("Declare {}", opt.arg), Text::new("view.label.declare_number").int("n", opt.arg)),
        22 | 23 => {
            let code = format!("{:#x}", opt.arg);
            English::new(format!("Declare ({code})"), Text::new("view.label.declare_code").string("code", &code))
        }
        24 => {
            if nm.is_empty() {
                English::new("Declare a card", Text::new("view.prompt.announce_card"))
            } else {
                // V38: a named declaration is a card name, data (the client renders it from `card`).
                English::plain(nm)
            }
        }
        25 => English::maybe(format!("Put {nm} next"), with_card("view.label.put_next")),
        14 => match effect {
            Some(e) if !e.is_empty() => {
                English::new(e.to_string(), Text::new("view.label.option_effect").string("effect", e))
            }
            _ => English::new(
                format!("Option {}", opt.arg + 1),
                Text::new("view.label.option").int("n", opt.arg + 1),
            ),
        },
        15 => {
            // `hand`/`deck` carry no zone suffix: the label is the card name alone, data (V38).
            let zone = where_
                .and_then(|w| w.get("zone"))
                .and_then(Value::as_str)
                .filter(|z| *z != "hand" && *z != "deck");
            if nm.is_empty() {
                English::new("Select a face-down card", Text::new("view.label.select_face_down"))
            } else {
                let text = match zone {
                    Some(z) => format!("{nm} ({z})"),
                    None => nm.clone(),
                };
                match (named, zone) {
                    (true, Some(z)) => {
                        English::new(text, Text::new("view.label.card_zone").card(code).string("zone", z))
                    }
                    _ => English::plain(text),
                }
            }
        }
        16 => {
            if nm.is_empty() {
                English::new("Unselect", Text::new("view.label.unselect"))
            } else {
                English::maybe(format!("Unselect {nm}"), with_card("view.label.unselect_card"))
            }
        }
        19 => English::new(zone_label(opt.arg, human_seat, selecting_player), zone_text(opt.arg, human_seat, selecting_player)),
        26 => {
            if nm.is_empty() {
                English::new("Remove a counter", Text::new("view.label.remove_counter"))
            } else {
                English::maybe(format!("Remove from {nm}"), with_card("view.label.remove_from"))
            }
        }
        _ => {
            let base = kind_lower(Some(k));
            let text = format!("{base} {nm}").trim().to_string();
            let msg = (named && !base.is_empty())
                .then(|| Text::new("view.label.kind").string("kind", base).card(code));
            English::maybe(text, msg)
        }
    }
}

/// The typed battle position of a position option (`atk|def|fd_attack|fd_defense`), consumer C4.
fn option_position(opt: &ygoenv_sys::Opt) -> Option<&'static str> {
    if opt.kind != 20 {
        return None;
    }
    match opt.arg {
        1 => Some("atk"),
        2 => Some("fd_attack"),
        4 => Some("def"),
        8 => Some("fd_defense"),
        _ => None,
    }
}

pub(crate) const KIND_PLACE: i32 = 19;

pub(crate) fn kind_of(k: i32) -> Option<i32> {
    (1..=27).contains(&k).then_some(k)
}

pub(crate) fn kind_lower(k: Option<i32>) -> &'static str {
    match k {
        Some(1) => "summon",
        Some(2) => "spsummon",
        Some(3) => "repos",
        Some(4) => "mset",
        Some(5) => "sset",
        Some(6) => "activate",
        Some(7) => "attack",
        Some(8) => "to_battle",
        Some(9) => "to_main2",
        Some(10) => "to_end",
        Some(11) => "pass",
        Some(12) => "yes",
        Some(13) => "no",
        Some(14) => "option",
        Some(15) => "select",
        Some(16) => "unselect",
        Some(17) => "finish",
        Some(18) => "cancel",
        Some(19) => "place",
        Some(20) => "position",
        Some(21) => "number",
        Some(22) => "attribute",
        Some(23) => "race",
        Some(24) => "declare",
        Some(25) => "sort",
        Some(26) => "counter",
        Some(27) => "rps",
        _ => "",
    }
}

/// A duel-log verb and its message key (V55-V80, V83).
fn say_msg(k: Option<i32>) -> (&'static str, &'static str) {
    match k {
        Some(1) => ("Normal Summons", "view.say.summon"),
        Some(2) => ("Special Summons", "view.say.spsummon"),
        Some(3) => ("changes the position of", "view.say.repos"),
        Some(4) => ("sets a monster", "view.say.mset"),
        Some(5) => ("sets a spell/trap", "view.say.sset"),
        Some(6) => ("activates", "view.say.activate"),
        Some(7) => ("attacks with", "view.say.attack"),
        Some(8) => ("enters the Battle Phase", "view.say.to_battle"),
        Some(9) => ("goes to Main Phase 2", "view.say.to_main2"),
        Some(10) => ("ends the turn", "view.say.end_turn"),
        Some(11) => ("passes", "view.say.pass"),
        Some(12) => ("uses the effect of", "view.say.effect_yes"),
        Some(13) => ("declines the effect of", "view.say.effect_no"),
        Some(14) => ("chooses", "view.say.choose"),
        Some(15) => ("selects", "view.say.select"),
        Some(16) => ("unselects", "view.say.unselect"),
        Some(17) => ("finishes the selection", "view.say.finish"),
        Some(18) => ("cancels", "view.say.cancel"),
        Some(19) => ("places in", "view.say.place_in"),
        Some(20) => ("chooses position for", "view.say.position_for"),
        Some(21) => ("declares the number", "view.say.declare_number"),
        Some(22) => ("declares the attribute", "view.say.declare_attribute"),
        Some(23) => ("declares the type", "view.say.declare_type"),
        Some(24) => ("declares the card", "view.say.declare_card"),
        Some(25) => ("orders", "view.say.order"),
        Some(26) => ("removes counters from", "view.say.remove_counters"),
        Some(27) => ("plays rock-paper-scissors", "view.say.rock_paper_scissors"),
        _ => ("plays", "view.say.plays"),
    }
}

fn hidden_say(kind: Option<i32>) -> &'static str {
    match kind {
        Some(6) => "activates a face-down card",
        Some(15) => "selects a card",
        Some(16) => "selects a card",
        Some(1) => "summons a monster",
        Some(2) => "special summons a monster",
        Some(4) => "sets a monster",
        Some(5) => "sets a spell/trap",
        Some(3) => "changes a monster's position",
        Some(20) => "chooses a position",
        Some(12) => "uses a hidden effect",
        Some(13) => "declines a hidden effect",
        Some(14) => "chooses an effect",
        Some(7) => "attacks with a hidden monster",
        Some(19) => "chooses a zone",
        _ => "makes a hidden move",
    }
}

fn hidden_key(kind: Option<i32>) -> &'static str {
    match kind {
        Some(6) => "view.hidden.activate",
        Some(15) => "view.hidden.select",
        Some(16) => "view.hidden.select",
        Some(1) => "view.hidden.summon",
        Some(2) => "view.hidden.spsummon",
        Some(4) => "view.hidden.mset",
        Some(5) => "view.hidden.sset",
        Some(3) => "view.hidden.repos",
        Some(20) => "view.hidden.position",
        Some(12) => "view.hidden.effect_yes",
        Some(13) => "view.hidden.effect_no",
        Some(14) => "view.hidden.option",
        Some(7) => "view.hidden.attack",
        Some(19) => "view.hidden.place",
        _ => "view.hidden.other",
    }
}

fn needs_object(k: i32) -> bool {
    matches!(k, 1 | 2 | 3 | 4 | 5 | 6 | 7 | 12 | 13 | 14 | 15 | 16 | 20 | 25 | 26)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

/// The zone layout view: exactly `hi - lo` slots, empty ones `None` (Python's list slice + pad).
pub(crate) fn pad_slots(cards: &[Option<CardState>], lo: usize, hi: usize) -> Vec<Option<CardState>> {
    let mut out: Vec<Option<CardState>> =
        cards.get(lo..hi.min(cards.len())).map(|s| s.to_vec()).unwrap_or_default();
    out.resize(hi - lo, None);
    out
}

// ---------------------------------------------------------------- board index

pub(crate) struct Board {
    index: HashMap<(u32, u32, u32, u32), (CardState, bool)>,
}

impl Board {
    fn new(source: &dyn ViewSource, me: i32) -> Board {
        let mut q: HashMap<(i32, u32), Vec<Option<CardState>>> = HashMap::new();
        for p in 0..2i32 {
            for loc in Q::QUERY_LOCATIONS {
                q.insert((p, loc), source.query_location(p, loc));
            }
        }
        let empty = Vec::new();
        let get = |p: i32, loc: u32| q.get(&(p, loc)).unwrap_or(&empty);
        let mut rows: Vec<(CardState, bool)> = Vec::new();
        for p in [me, 1 - me] {
            let mine = p == me;
            for loc in [
                C::LOCATION_HAND,
                C::LOCATION_MZONE,
                C::LOCATION_SZONE,
                C::LOCATION_GRAVE,
                C::LOCATION_REMOVED,
                C::LOCATION_EXTRA,
            ] {
                for c in get(p, loc) {
                    let Some(c) = c else { continue };
                    if loc == C::LOCATION_EXTRA && !mine && c.position & C::POS_FACEUP == 0 {
                        continue;
                    }
                    rows.push((c.clone(), mine || public(c)));
                }
            }
            for c in get(p, C::LOCATION_MZONE) {
                let Some(c) = c else { continue };
                for (i, code) in c.overlay.iter().enumerate() {
                    let mut overlay = CardState {
                        controller: p as u32,
                        location: C::LOCATION_OVERLAY,
                        sequence: c.sequence,
                        code: *code,
                        public: true,
                        overlay_index: i as u32,
                        ..Default::default()
                    };
                    overlay.overlay.clear();
                    rows.push((overlay, true));
                }
            }
        }
        let mut deck: Vec<CardState> = get(me, C::LOCATION_DECK).iter().flatten().cloned().collect();
        deck.sort_by_key(|c| (c.code, c.sequence));
        rows.extend(deck.into_iter().map(|c| (c, true)));
        rows.truncate(MAX_CARDS);
        let mut index = HashMap::new();
        for (c, visible) in rows {
            index.insert((c.controller, c.location, c.sequence, c.overlay_index), (c, visible));
        }
        Board { index }
    }

    fn row_of_env(&self, r: &EnvRef) -> Option<&(CardState, bool)> {
        let key = if r.location & C::LOCATION_OVERLAY != 0 {
            (r.controller, C::LOCATION_OVERLAY, r.sequence, r.position)
        } else {
            (r.controller, r.location, r.sequence, 0)
        };
        self.index.get(&key)
    }

    /// Codes this viewer can see (`Board.visible_codes`).
    pub(crate) fn visible_codes(&self) -> std::collections::BTreeSet<u32> {
        self.index.values().filter(|(_, visible)| *visible).map(|(c, _)| c.code).filter(|c| *c != 0).collect()
    }

    fn row_of_opt(&self, opt: &ygoenv_sys::Opt) -> Option<&(CardState, bool)> {
        if opt.has_card == 0 {
            return None;
        }
        let key = if opt.location & C::LOCATION_OVERLAY != 0 {
            (opt.controller, C::LOCATION_OVERLAY, opt.sequence, opt.position)
        } else {
            (opt.controller, opt.location, opt.sequence, 0)
        };
        self.index.get(&key)
    }

    /// `Board.option_code`: the code the viewer may see for an option's card.
    pub(crate) fn option_code(&self, opt: &ygoenv_sys::Opt, me: i32) -> i32 {
        // `opt_code` is the option's semantic code (Python `Option.code`); `opt.code` is
        // the option card's code, filled only when `has_card`.
        if opt.has_card == 0 {
            return opt.opt_code as i32;
        }
        if let Some((card, visible)) = self.row_of_opt(opt) {
            if !*visible {
                return 0;
            }
            if opt.opt_code != 0 {
                return opt.opt_code as i32;
            }
            return card.code as i32;
        }
        let own_or_revealed = opt.controller as i32 == me
            || opt.location == C::LOCATION_DECK
            || opt.location == C::LOCATION_EXTRA;
        if own_or_revealed { opt.opt_code as i32 } else { 0 }
    }

    fn card_is_public(c: &CardState) -> bool {
        if c.location == C::LOCATION_GRAVE || c.location == C::LOCATION_OVERLAY {
            return true;
        }
        c.public || (c.position & C::POS_FACEUP != 0 && c.location != C::LOCATION_HAND)
    }

    /// `history_entry(option)` from the viewer's board: the option row, actor and public flag.
    pub(crate) fn history_entry(
        &self, opt: &ygoenv_sys::Opt, me: i32, msg_type: i32, step: i32, turn: i32, phase: i32,
    ) -> crate::stream::HistoryRow {
        let has_card = opt.has_card != 0;
        let mut row = [0i32; 10];
        row[0] = opt.kind;
        row[1] = -1;
        row[2] = self.option_code(opt, me);
        row[3] = ((opt.desc >> 20) & 0xFFFF_FFFF) as i32;
        row[4] = (opt.desc & 0xF_FFFF) as i32;
        row[5] = opt.arg as u64 as u32 as i32;
        row[6] = msg_type;
        row[7] = if has_card { crate::stream::loc_id(opt.location) } else { 0 };
        row[8] = if has_card { (opt.controller as i32) ^ me } else { -1 };
        row[9] = step;
        const REVEALING: [i32; 5] = [6, 1, 2, 3, 7];
        let public = if REVEALING.contains(&opt.kind) {
            true
        } else if !has_card {
            !(opt.kind == 20 && (opt.arg as u32 & C::POS_FACEDOWN) != 0)
        } else if opt.controller as i32 != me {
            true
        } else {
            self.row_of_opt(opt).map(|(c, _)| Self::card_is_public(c)).unwrap_or(false)
        };
        crate::stream::HistoryRow { row, actor: me, turn, phase, public }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::DuelStats;

    fn ctx() -> Ctx {
        Ctx::new(Texts::default(), std::collections::BTreeMap::new(), 8000)
    }

    /// A minimal in-memory `ViewSource`: the builders must read only through the trait.
    struct FakeSource {
        locs: HashMap<(i32, u32), Vec<Option<CardState>>>,
        trace: Vec<Vec<u8>>,
        history: Vec<[i32; 14]>,
        decision: Option<DecisionState>,
        pending: Vec<u8>,
        player: i32,
        phase: i32,
    }

    impl FakeSource {
        fn new(locs: HashMap<(i32, u32), Vec<Option<CardState>>>, trace: Vec<Vec<u8>>, history: Vec<[i32; 14]>) -> FakeSource {
            FakeSource {
                locs,
                trace,
                history,
                decision: None,
                pending: Vec::new(),
                player: -1,
                phase: C::PHASE_MAIN1 as i32,
            }
        }
    }

    impl ViewSource for FakeSource {
        fn duel_view(&self) -> DuelView {
            DuelView { turn: 2, phase: self.phase, turn_player: 0, first_player: 0, winner: 0 }
        }
        fn query_location(&self, player: i32, location: u32) -> Vec<Option<CardState>> {
            self.locs.get(&(player, location)).cloned().unwrap_or_default()
        }
        fn field_state(&self) -> ((i64, i64), Vec<ChainLink>) {
            ((6400, 8000), Vec::new())
        }
        fn trace(&self) -> Vec<Vec<u8>> {
            self.trace.clone()
        }
        fn history(&self) -> Vec<[i32; 14]> {
            self.history.clone()
        }
        fn decision(&self) -> Option<DecisionState> {
            self.decision.clone()
        }
        fn pending_msg(&self) -> Vec<u8> {
            self.pending.clone()
        }
        fn done(&self) -> bool {
            false
        }
        fn player(&self) -> i32 {
            self.player
        }
    }

    #[test]
    fn builders_read_the_view_source() {
        let mut locs = HashMap::new();
        locs.insert(
            (0, C::LOCATION_HAND),
            vec![Some(CardState {
                controller: 0,
                location: C::LOCATION_HAND,
                sequence: 0,
                code: 7,
                position: C::POS_FACEUP,
                ..Default::default()
            })],
        );
        let mut row = [0i32; 14];
        row[0] = 1;
        row[2] = 7;
        row[10] = 0;
        row[13] = 1;
        let src = FakeSource::new(locs, Vec::new(), vec![row]);
        let view = ctx().build_view(&src, 0, false);
        assert_eq!(view["turn"], 2);
        assert_eq!(view["you"]["lp"], 6400);
        assert_eq!(view["you"]["hand"][0]["code"], 7);
        let events = ctx().build_events(&src, 0, 0);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["kind"], "summon");
    }

    fn loc_info(out: &mut Vec<u8>, ctrl: u8, loc: u32, seq: u32, pos: u32) {
        out.push(ctrl);
        out.push(loc as u8);
        out.extend(seq.to_le_bytes());
        out.extend(pos.to_le_bytes());
    }

    fn draw(p: u8, cards: &[(u32, u32)]) -> Vec<u8> {
        let mut raw = vec![C::MSG_DRAW as u8, p];
        raw.extend((cards.len() as u32).to_le_bytes());
        for (code, pos) in cards {
            raw.extend(code.to_le_bytes());
            raw.extend(pos.to_le_bytes());
        }
        raw
    }

    fn move_msg(code: u32, from: (u8, u32, u32, u32), to: (u8, u32, u32, u32), reason: u32) -> Vec<u8> {
        let mut raw = vec![C::MSG_MOVE as u8];
        raw.extend(code.to_le_bytes());
        loc_info(&mut raw, from.0, from.1, from.2, from.3);
        loc_info(&mut raw, to.0, to.1, to.2, to.3);
        raw.extend(reason.to_le_bytes());
        raw
    }

    fn chaining(code: u32, ctrl: u8, loc: u32, seq: u32, pos: u32, desc: u64, link: u32) -> Vec<u8> {
        let mut raw = vec![C::MSG_CHAINING as u8];
        raw.extend(code.to_le_bytes());
        loc_info(&mut raw, ctrl, loc, seq, pos);
        raw.extend([0u8, 0u8]);
        raw.extend(0u32.to_le_bytes());
        raw.extend(desc.to_le_bytes());
        raw.extend(link.to_le_bytes());
        raw
    }

    #[test]
    fn state_card_keeps_overlays_and_link_fields() {
        let c = CardState {
            controller: 0,
            location: C::LOCATION_MZONE,
            sequence: 2,
            code: 42,
            position: C::POS_FACEUP_ATTACK,
            attack: 1500,
            defense: 1200,
            level: 4,
            link: 2,
            overlay: vec![7, 8],
            ..Default::default()
        };
        let v = ctx().state_card(&c, true);
        assert_eq!(v["code"], 42);
        assert_eq!(v["link"], 2);
        assert_eq!(v["faceup"], true);
        assert_eq!(v["overlays"].as_array().unwrap().len(), 2);
        assert_eq!(v["overlays"][0]["uid"], "0:0x80:0:7");
        assert_eq!(v["overlays"][0]["code"], 7);
    }

    fn chain_body() -> Body {
        Body::SelectChain {
            player: 0,
            spe_count: 0,
            forced: false,
            hint_timing: 0,
            hint_timing_other: 0,
            chains: Vec::new(),
        }
    }

    fn row(kind: i32, actor: i32, code: i32, public: bool) -> [i32; 14] {
        let mut row = [0i32; 14];
        row[0] = kind;
        row[2] = code;
        row[10] = actor;
        row[13] = public as i32;
        row
    }

    #[test]
    fn chain_prompt_names_the_public_event_behind_the_quiet_rows() {
        let ctx = ctx();
        let src = FakeSource::new(
            HashMap::new(),
            Vec::new(),
            vec![
                row(1, 1, 7, true), // the opponent's Normal Summon
                row(6, 1, 7, true), // its trigger (the chain link being answered is on the field)
                row(11, 0, 0, true), // passes are quiet
                row(19, 0, 0, true), // zone placements are quiet
                row(13, 0, 0, true), // a decline is quiet
            ],
        );
        let text = ctx.prompt_text(&src, 0, "chain", &json!({}), &chain_body());
        assert_eq!(text, "Opponent: Activates #7. Chain?", "the last public event is the trigger");
    }

    #[test]
    fn chain_prompt_skips_a_hidden_opponent_row_and_falls_back() {
        let ctx = ctx();
        let src = FakeSource::new(HashMap::new(), Vec::new(), vec![row(1, 1, 7, false), row(11, 0, 0, true)]);
        let text = ctx.prompt_text(&src, 0, "chain", &json!({}), &chain_body());
        assert_eq!(text, "Respond to the chain?", "no viewer-visible event to name");
        // A public summon with quiet rows after it names the summon.
        let src = FakeSource::new(
            HashMap::new(),
            Vec::new(),
            vec![row(2, 1, 12345, true), row(9, 1, 0, true), row(11, 0, 0, true)],
        );
        let text = ctx.prompt_text(&src, 0, "chain", &json!({}), &chain_body());
        assert_eq!(text, "Opponent: Special Summons #12345. Chain?");
    }

    #[test]
    fn hidden_opponent_cards_never_leak() {
        let ctx = ctx();
        let trace = vec![draw(1, &[(123, 0)]), draw(0, &[(123, 0)])];
        let (cues, len, _) = cues_for_trace(&ctx, &trace, 0, 0, false, 8000);
        assert_eq!(len, 2);
        assert_eq!(cues[0]["cards"][0]["code"], 0);
        assert_eq!(cues[0]["cards"][0]["name"], "");
        assert_eq!(cues[1]["cards"][0]["code"], 123);
        assert_eq!(cues[1]["cards"][0]["name"], "#123");
    }

    #[test]
    fn face_down_set_and_empty_zone_slots() {
        let ctx = ctx();
        let raw = move_msg(
            55,
            (1, C::LOCATION_HAND, 0, 0),
            (1, C::LOCATION_SZONE, 3, C::POS_FACEDOWN_DEFENSE),
            0,
        );
        let (cues, _, _) = cues_for_trace(&ctx, &[raw], 0, 0, false, 8000);
        assert_eq!(cues[0]["t"], "move");
        assert_eq!(cues[0]["card"]["code"], 0);
        assert_eq!(cues[0]["reason"], "set");
        assert_eq!(cues[0]["to"]["loc"], "szone");
        assert_eq!(cues[0]["to"]["seq"], 3);
        let hidden = CardState {
            controller: 1,
            location: C::LOCATION_SZONE,
            sequence: 3,
            code: 55,
            position: C::POS_FACEDOWN_DEFENSE,
            ..Default::default()
        };
        let v = ctx.state_card(&hidden, false);
        assert_eq!(v["code"], 0);
        assert_eq!(v["name"], Value::Null);
        assert_eq!(v["pos"], "set");
    }

    #[test]
    fn place_event_is_public_only_when_announced() {
        let ctx = ctx();
        let mut row = [0i32; 14];
        row[0] = 19;
        row[2] = 12345;
        row[10] = 0;
        row[13] = 1;
        let e = ctx.event_from_row(1, &row, 0);
        assert_eq!(e["kind"], "place");
        assert_eq!(e["text"], "Places #12345");
        row[10] = 1;
        row[13] = 0;
        let e = ctx.event_from_row(2, &row, 0);
        assert_eq!(e["text"], "Chooses a zone");
        assert_eq!(e["card"], Value::Null);
    }

    #[test]
    fn chain_cues_and_stats_negation() {
        let ctx = ctx();
        let trace = vec![
            chaining(100, 1, C::LOCATION_HAND, 0, 0, 5, 1),
            vec![C::MSG_CHAIN_SOLVING as u8, 1],
            vec![C::MSG_CHAIN_NEGATED as u8, 1],
            vec![C::MSG_CHAIN_END as u8],
        ];
        let (cues, _, _) = cues_for_trace(&ctx, &trace, 0, 0, false, 8000);
        let types: Vec<&str> = cues.iter().map(|c| c["t"].as_str().unwrap()).collect();
        assert_eq!(types, ["activate", "chain_solving", "chain_negated", "chain_end"]);
        assert_eq!(cues[0]["card"]["code"], 100);
        assert_eq!(cues[0]["link"], 1);
        let mut st = DuelStats::new(0, 8000);
        st.feed_cues(&cues);
        let msg = st.stats_message(false);
        assert_eq!(msg["neg_were_bot"], 1);
        assert_eq!(msg["neg_bot"], 1);
        assert_eq!(msg["moments"][0]["kind"], "negation");
        assert_eq!(msg["moments"][0]["text"], "Bot's #100 was negated");
    }

    #[test]
    fn chain_solved_records_the_activation_as_used() {
        let ctx = ctx();
        let trace = vec![
            chaining(100, 0, C::LOCATION_HAND, 0, 0, 0, 1),
            vec![C::MSG_CHAIN_SOLVING as u8, 1],
            vec![C::MSG_CHAIN_SOLVED as u8, 1],
            vec![C::MSG_CHAIN_END as u8],
        ];
        let (cues, _, _) = cues_for_trace(&ctx, &trace, 0, 0, false, 8000);
        let mut st = DuelStats::new(0, 8000);
        st.feed_cues(&cues);
        let msg = st.stats_message(false);
        assert_eq!(msg["you_used"][0]["code"], 100);
        assert_eq!(msg["you_used"][0]["count"], 1);
        st.note_chain_window(true, true);
        assert_eq!(st.stats_message(false)["windows_used"], 1);
    }

    #[test]
    fn fill_zone_bits_and_labels() {
        assert_eq!(fill("a  b", "", ""), "a  b");
        assert_eq!(fill("a  %ls b", "x", ""), "a x b");
        assert_eq!(fill("x %ls y", "N", ""), "x N y");
        assert_eq!(fill("no placeholders", "N", "hand"), "no placeholders");
        assert_eq!(zone_bit(0), (0, C::LOCATION_MZONE as i64, 0));
        assert_eq!(zone_bit(8), (0, C::LOCATION_SZONE as i64, 0));
        assert_eq!(zone_bit(16 + 5), (1, C::LOCATION_MZONE as i64, 5));
        assert_eq!(zone_label(0, 0, 0), "Your Monster Zone 1");
        assert_eq!(zone_label(16, 0, 0), "Opponent's Monster Zone 5");
        assert_eq!(zone_label(8, 0, 0), "Your Spell & Trap Zone 1");
        assert_eq!(zone_label(13, 0, 0), "Your Field Zone");
        assert_eq!(zone_label(14, 0, 0), "Your Pendulum Zone (left)");
    }

    #[test]
    fn empty_zones_pad_to_the_full_layout() {
        assert_eq!(pad_slots(&[], 0, 5), vec![None, None, None, None, None]);
        let c = CardState { code: 9, ..Default::default() };
        let cards = vec![None, Some(c.clone()), None];
        let out = pad_slots(&cards, 0, 5);
        assert_eq!(out.len(), 5);
        assert!(out[0].is_none());
        assert_eq!(out[1].as_ref().unwrap().code, 9);
        assert!(out[3].is_none() && out[4].is_none());
        assert_eq!(pad_slots(&cards, 5, 7), vec![None, None]);
    }
    // ---------------------------------------------------------------- i18n message cases (P0-1)

    /// `key \t args \t en` rows; the JS parity test asserts `t(key, args) === en`.
    type Cases = Vec<(String, String, String)>;

    fn record(cases: &mut Cases, value: &Value) {
        let Some(key) = value.get("msg").and_then(Value::as_str) else { return };
        let args = value.get("args").cloned().unwrap_or_else(|| json!({}));
        let en = value
            .get("text")
            .or_else(|| value.get("label"))
            .or_else(|| value.get("phase"))
            .and_then(Value::as_str)
            .unwrap_or("");
        cases.push((key.to_string(), args.to_string(), en.to_string()));
    }

    fn record_moment(cases: &mut Cases, moment: &Value) {
        record(cases, moment);
        if let Some(key) = moment.get("sub_msg").and_then(Value::as_str) {
            let args = moment.get("sub_args").cloned().unwrap_or_else(|| json!({}));
            let en = moment.get("sub").and_then(Value::as_str).unwrap_or("");
            cases.push((key.to_string(), args.to_string(), en.to_string()));
        }
    }

    fn record_prompt(cases: &mut Cases, prompt: &Value) {
        record(cases, prompt);
        for option in prompt["options"].as_array().into_iter().flatten() {
            record(cases, option);
        }
    }

    fn u32b(out: &mut Vec<u8>, v: u32) {
        out.extend(v.to_le_bytes());
    }

    fn card_info_bytes(out: &mut Vec<u8>, code: u32, ctrl: u8, loc: u32, seq: u32, pos: u32) {
        u32b(out, code);
        out.push(ctrl);
        out.push(loc as u8);
        u32b(out, seq);
        u32b(out, pos);
    }

    fn head(ty: u32) -> Vec<u8> {
        vec![ty as u8, 0]
    }

    fn select_card_bytes(min: u32, max: u32) -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_CARD);
        b.push(0);
        u32b(&mut b, min);
        u32b(&mut b, max);
        u32b(&mut b, 0);
        b
    }

    fn select_effectyn_bytes(code: u32, loc: u32, desc: u64) -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_EFFECTYN);
        card_info_bytes(&mut b, code, 0, loc, 0, 0);
        b.extend(desc.to_le_bytes());
        b
    }

    fn select_yesno_bytes(desc: u64) -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_YESNO);
        b.extend(desc.to_le_bytes());
        b
    }

    fn select_idle_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_IDLECMD);
        for _ in 0..6 {
            u32b(&mut b, 0);
        }
        b.extend([0u8, 0, 0]);
        b
    }

    fn select_battle_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_BATTLECMD);
        u32b(&mut b, 0);
        u32b(&mut b, 0);
        b.extend([0u8, 0]);
        b
    }

    fn select_chain_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_CHAIN);
        b.extend([0u8, 0, 0]);
        u32b(&mut b, 0);
        u32b(&mut b, 0);
        u32b(&mut b, 0);
        b
    }

    fn select_option_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_OPTION);
        b.push(2);
        b.extend(0u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b
    }

    fn select_place_bytes(count: u8, flag: u32) -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_PLACE);
        b.push(count);
        u32b(&mut b, flag);
        b
    }

    fn select_position_bytes(code: u32, positions: u8) -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_POSITION);
        u32b(&mut b, code);
        b.push(positions);
        b
    }

    fn announce_number_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_ANNOUNCE_NUMBER);
        b.push(2);
        b.extend(1u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b
    }

    fn announce_card_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_ANNOUNCE_CARD);
        b.push(1);
        b.extend(0u64.to_le_bytes());
        b
    }

    fn sort_cards_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SORT_CARD);
        u32b(&mut b, 0);
        b
    }

    fn select_counter_bytes() -> Vec<u8> {
        let mut b = head(C::MSG_SELECT_COUNTER);
        b.extend(0u16.to_le_bytes());
        b.extend(2u16.to_le_bytes());
        u32b(&mut b, 0);
        b
    }

    fn phase_bytes(phase: u32) -> Vec<u8> {
        let mut b = vec![C::MSG_NEW_PHASE as u8];
        b.extend((phase as u16).to_le_bytes());
        b
    }

    fn plain_opt(kind: i32) -> ygoenv_sys::Opt {
        ygoenv_sys::Opt {
            kind,
            has_card: 0,
            code: 0,
            controller: 0,
            location: 0,
            sequence: 0,
            position: 0,
            opt_code: 0,
            desc: 0,
            arg: 0,
        }
    }

    fn card_opt(kind: i32, code: u32, loc: u32) -> ygoenv_sys::Opt {
        ygoenv_sys::Opt { has_card: 1, code, location: loc, ..plain_opt(kind) }
    }

    fn card_opt_ctrl(kind: i32, code: u32, controller: u32, loc: u32) -> ygoenv_sys::Opt {
        ygoenv_sys::Opt { has_card: 1, code, controller, location: loc, ..plain_opt(kind) }
    }

    fn arg_opt(kind: i32, arg: i64) -> ygoenv_sys::Opt {
        ygoenv_sys::Opt { arg, ..plain_opt(kind) }
    }

    fn board() -> HashMap<(i32, u32), Vec<Option<CardState>>> {
        let card = |location: u32, sequence: u32, code: u32, position: u32| {
            Some(CardState { controller: 0, location, sequence, code, position, ..Default::default() })
        };
        let mut locs = HashMap::new();
        locs.insert((0, C::LOCATION_HAND), vec![card(C::LOCATION_HAND, 0, 100, C::POS_FACEUP)]);
        locs.insert((0, C::LOCATION_MZONE), vec![card(C::LOCATION_MZONE, 0, 101, C::POS_FACEUP_ATTACK)]);
        locs.insert((0, C::LOCATION_GRAVE), vec![card(C::LOCATION_GRAVE, 0, 102, C::POS_FACEUP)]);
        locs.insert(
            (1, C::LOCATION_SZONE),
            vec![Some(CardState {
                controller: 1,
                location: C::LOCATION_SZONE,
                sequence: 0,
                code: 103,
                position: C::POS_FACEDOWN,
                ..Default::default()
            })],
        );
        locs
    }

    fn prompt_case(
        ctx: &Ctx,
        locs: &HashMap<(i32, u32), Vec<Option<CardState>>>,
        history: Vec<[i32; 14]>,
        phase: i32,
        pending: Vec<u8>,
        options: Vec<ygoenv_sys::Opt>,
    ) -> Option<Value> {
        let mut source = FakeSource::new(locs.clone(), Vec::new(), history);
        source.pending = pending;
        source.player = 0;
        source.phase = phase;
        source.decision =
            Some(DecisionState { msg_type: 0, player: 0, step: 0, selected: Vec::new(), options });
        ctx.build_prompt(&source, 0, 1)
    }

    /// Keys the fixture `Texts` cannot reach: engine description text (`{text}`/`{effect}`) and a
    /// card name read from a `HINT_SELECTMSG` record or the card DB. They carry `msg`/`args` in the
    /// code and exist in `web/i18n/en/view.json`; only real card data exercises them.
    const NEEDS_ENGINE_TEXT: &[&str] = &[
        "view.prompt.card_hint",
        "view.prompt.place_card",
        "view.prompt.position_card",
        "view.prompt.effectyn_text",
        "view.prompt.yesno_text",
        "view.label.activate_effect",
        "view.label.option_effect",
    ];

    /// Keys no frame can carry: the place event has its own sentence, and the uppercase kind is
    /// only reached from an empty label.
    const UNREACHABLE: &[&str] = &["view.say.place_in", "view.label.kind_upper"];

    #[test]
    fn dump_view_cases() {
        let ctx = ctx();
        let locs = board();
        let mut cases: Cases = Vec::new();

        // Every prompt kind (V1-V19), with the labels its options carry.
        let idle = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_idle_bytes(),
            vec![card_opt(1, 100, C::LOCATION_HAND), card_opt(2, 100, C::LOCATION_HAND), card_opt(4, 100, C::LOCATION_HAND), card_opt(5, 100, C::LOCATION_HAND), card_opt(6, 100, C::LOCATION_HAND), plain_opt(8), plain_opt(10)],
        );
        assert!(idle.is_some(), "idle prompt");
        record_prompt(&mut cases, idle.as_ref().unwrap());
        let battle = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_battle_bytes(),
            vec![card_opt(7, 101, C::LOCATION_MZONE), arg_opt(7, 1), plain_opt(9), plain_opt(10)],
        );
        record_prompt(&mut cases, battle.as_ref().unwrap());
        let chain_history = vec![row(1, 1, 100, true), row(6, 1, 100, true), row(11, 0, 0, true)];
        let chain = prompt_case(
            &ctx,
            &locs,
            chain_history,
            C::PHASE_MAIN1 as i32,
            select_chain_bytes(),
            vec![card_opt(12, 101, C::LOCATION_MZONE), card_opt(13, 101, C::LOCATION_MZONE)],
        );
        record_prompt(&mut cases, chain.as_ref().unwrap());
        let chain_plain = prompt_case(
            &ctx,
            &locs,
            vec![row(1, 1, 100, false)],
            C::PHASE_MAIN1 as i32,
            select_chain_bytes(),
            vec![plain_opt(12), plain_opt(13)],
        );
        record_prompt(&mut cases, chain_plain.as_ref().unwrap());

        // effectyn: a named card in each location (the `{zone}` select branches), plus no location.
        for loc in [
            C::LOCATION_HAND,
            C::LOCATION_GRAVE,
            C::LOCATION_REMOVED,
            C::LOCATION_EXTRA,
            C::LOCATION_DECK,
            C::LOCATION_MZONE,
            C::LOCATION_SZONE,
            C::LOCATION_OVERLAY,
        ] {
            let prompt = prompt_case(
                &ctx,
                &locs,
                Vec::new(),
                C::PHASE_MAIN1 as i32,
                select_effectyn_bytes(100, loc, 0),
                vec![plain_opt(12), plain_opt(13)],
            );
            record_prompt(&mut cases, prompt.as_ref().unwrap());
        }
        let effectyn = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_effectyn_bytes(100, 0, 0),
            vec![plain_opt(12), plain_opt(13)],
        );
        record_prompt(&mut cases, effectyn.as_ref().unwrap());

        let yesno = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_yesno_bytes(0),
            vec![plain_opt(12), plain_opt(13)],
        );
        record_prompt(&mut cases, yesno.as_ref().unwrap());
        let option = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_option_bytes(),
            vec![arg_opt(14, 0), arg_opt(14, 1)],
        );
        record_prompt(&mut cases, option.as_ref().unwrap());

        // One card prompt carries every label arm (V22-V46); the other two carry `pick`.
        let zone_args: Vec<i64> = vec![0, 2, 4, 5, 6, 8, 12, 13, 14, 15, 16, 18, 20, 21, 22, 24, 28, 29, 30, 31];
        let mut label_options = vec![
            plain_opt(11),
            plain_opt(12),
            card_opt(12, 100, C::LOCATION_HAND),
            plain_opt(13),
            card_opt(13, 100, C::LOCATION_HAND),
            plain_opt(17),
            plain_opt(18),
            plain_opt(8),
            plain_opt(9),
            plain_opt(10),
            card_opt(7, 101, C::LOCATION_MZONE),
            {
                let mut opt = card_opt(7, 101, C::LOCATION_MZONE);
                opt.arg = 1;
                opt
            },
            card_opt(1, 100, C::LOCATION_HAND),
            card_opt(2, 100, C::LOCATION_HAND),
            card_opt(4, 100, C::LOCATION_HAND),
            card_opt(5, 100, C::LOCATION_HAND),
            card_opt(6, 100, C::LOCATION_HAND),
            card_opt(3, 100, C::LOCATION_HAND),
            arg_opt(20, 1),
            arg_opt(20, 2),
            arg_opt(20, 4),
            arg_opt(20, 8),
            arg_opt(20, 0),
            arg_opt(21, 3),
            arg_opt(22, 0x1f),
            arg_opt(23, 0x1f),
            plain_opt(24),
            card_opt(24, 100, C::LOCATION_HAND),
            card_opt(25, 100, C::LOCATION_HAND),
            arg_opt(14, 0),
            plain_opt(15),
            card_opt(15, 100, C::LOCATION_HAND),
            card_opt(15, 101, C::LOCATION_MZONE),
            plain_opt(16),
            card_opt(16, 100, C::LOCATION_HAND),
            plain_opt(26),
            card_opt(26, 100, C::LOCATION_HAND),
            card_opt(27, 100, C::LOCATION_HAND),
            // A face-down card on the opponent's side: the "a face-down card" text stays text-only.
            card_opt_ctrl(1, 103, 1, C::LOCATION_SZONE),
        ];
        for zone in &zone_args {
            label_options.push(arg_opt(19, *zone));
        }
        let labels = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_card_bytes(2, 3),
            label_options,
        );
        assert_eq!(labels.as_ref().unwrap()["pick"], json!({"min": 2, "max": 3}));
        record_prompt(&mut cases, labels.as_ref().unwrap());
        let pick_one = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_card_bytes(1, 1),
            vec![card_opt(15, 100, C::LOCATION_HAND), plain_opt(16)],
        );
        assert_eq!(pick_one.as_ref().unwrap()["pick"], json!({"min": 1, "max": 1}));
        record_prompt(&mut cases, pick_one.as_ref().unwrap());
        let card_plain = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_card_bytes(2, 2),
            vec![card_opt(15, 100, C::LOCATION_HAND), plain_opt(16)],
        );
        record_prompt(&mut cases, card_plain.as_ref().unwrap());

        let place = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_place_bytes(1, 0x1f),
            zone_args.iter().map(|z| arg_opt(19, *z)).collect(),
        );
        // The typed zone fields the client's picker reads instead of the label (consumer C1).
        let place_options = place.as_ref().unwrap()["options"].as_array().unwrap();
        let your_zone_3 = place_options
            .iter()
            .find(|o| o["args"]["side"] == "you" && o["args"]["col"] == 3 && o["args"]["zone"] == "mzone")
            .expect("a place option with the typed zone 3");
        assert_eq!(your_zone_3["args"]["seq"], 2);
        assert_eq!(your_zone_3["args"]["slot"], Value::Null);
        assert_eq!(your_zone_3["label"], "Your Monster Zone 3");
        let your_emz = place_options
            .iter()
            .find(|o| o["args"]["zone"] == "emz" && o["args"]["side"] == "you")
            .expect("an extra monster zone option");
        assert_eq!(your_emz["args"]["slot"], "left");
        assert_eq!(your_emz["args"]["col"], Value::Null);
        record_prompt(&mut cases, place.as_ref().unwrap());
        let position = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_position_bytes(101, 0x0f),
            vec![arg_opt(20, 1), arg_opt(20, 2), arg_opt(20, 4), arg_opt(20, 8)],
        );
        assert_eq!(position.as_ref().unwrap()["options"][0]["position"], "atk");
        assert_eq!(position.as_ref().unwrap()["options"][1]["position"], "fd_attack");
        assert_eq!(position.as_ref().unwrap()["options"][2]["position"], "def");
        assert_eq!(position.as_ref().unwrap()["options"][3]["position"], "fd_defense");
        record_prompt(&mut cases, position.as_ref().unwrap());
        let announce = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            announce_card_bytes(),
            vec![plain_opt(24), card_opt(24, 100, C::LOCATION_HAND)],
        );
        record_prompt(&mut cases, announce.as_ref().unwrap());
        let announce_number = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            announce_number_bytes(),
            vec![arg_opt(21, 1), arg_opt(21, 2)],
        );
        record_prompt(&mut cases, announce_number.as_ref().unwrap());
        let sort = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            sort_cards_bytes(),
            vec![card_opt(25, 100, C::LOCATION_HAND), card_opt(25, 101, C::LOCATION_MZONE)],
        );
        record_prompt(&mut cases, sort.as_ref().unwrap());
        let counter = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            select_counter_bytes(),
            vec![card_opt(26, 101, C::LOCATION_MZONE), plain_opt(26)],
        );
        record_prompt(&mut cases, counter.as_ref().unwrap());
        let rps = prompt_case(
            &ctx,
            &locs,
            Vec::new(),
            C::PHASE_MAIN1 as i32,
            head(C::MSG_ROCK_PAPER_SCISSORS),
            vec![arg_opt(27, 1), arg_opt(27, 2)],
        );
        record_prompt(&mut cases, rps.as_ref().unwrap());

        // The idle prompt's `{phase}` select: one case per phase word.
        for phase in [
            C::PHASE_DRAW,
            C::PHASE_STANDBY,
            C::PHASE_MAIN1,
            C::PHASE_BATTLE_START,
            C::PHASE_MAIN2,
            C::PHASE_END,
        ] {
            let prompt = prompt_case(
                &ctx,
                &locs,
                Vec::new(),
                phase as i32,
                select_idle_bytes(),
                vec![card_opt(1, 100, C::LOCATION_HAND), plain_opt(8)],
            );
            record_prompt(&mut cases, prompt.as_ref().unwrap());
        }

        // `fallback_label` with no decision: the "Option {index}" arm.
        let mut bare = FakeSource::new(locs.clone(), Vec::new(), Vec::new());
        bare.player = 0;
        let fallback = ctx.fallback_english(&bare, 0, 4);
        assert_eq!(fallback.text, "Option 4");
        cases.push((
            fallback.msg.as_ref().unwrap().msg.to_string(),
            Value::Object(fallback.msg.as_ref().unwrap().args.clone()).to_string(),
            fallback.text,
        ));

        // Events: every history kind public (with and without a code) and hidden (V55-V98).
        for kind in 0..=27 {
            for (n, code, actor, public) in [(1usize, 100i32, 0i32, true), (2, 0, 0, true), (3, 100, 1, false)] {
                let e = row(kind, actor, code, public);
                let value = ctx.event_from_row(n, &e, 0);
                assert!(value.get("neg").is_some(), "a log event carries the typed neg field");
                record(&mut cases, &value);
            }
        }

        // Cues: the six short phase words.
        for phase in [
            C::PHASE_DRAW,
            C::PHASE_STANDBY,
            C::PHASE_MAIN1,
            C::PHASE_BATTLE_START,
            C::PHASE_MAIN2,
            C::PHASE_END,
        ] {
            let (cues, _, _) = cues_for_trace(&ctx, &[phase_bytes(phase)], 0, 0, false, 8000);
            for cue in &cues {
                record(&mut cases, cue);
            }
        }

        // Stats: every moment arm, the win-chance join and the chart labels.
        // Each group is read right after it is fed: `stats_message` keeps only the last five.
        let mut stats = DuelStats::new(0, 8000);
        let latest = |cases: &mut Cases, stats: &DuelStats| {
            let message = stats.stats_message(true);
            if let Some(moment) = message["moments"].as_array().and_then(|a| a.first()) {
                record_moment(cases, moment);
            }
        };
        stats.feed_cues(&[json!({"t": "turn", "n": 1, "turn": 1, "player": "me"})]);
        stats.note_winchance(2, 0.5);
        // Negation with a cause: the sub is `by {card}` (joined with the win-chance span).
        stats.feed_cues(&[
            json!({"t": "activate", "n": 1, "card": {"code": 200, "name": "#200", "owner": "opp"}, "link": 1}),
            json!({"t": "activate", "n": 2, "card": {"code": 100, "name": "#100", "owner": "me"}, "link": 2}),
            json!({"t": "chain_solving", "n": 3, "link": 2}),
            json!({"t": "chain_negated", "n": 4, "link": 1}),
            json!({"t": "chain_end", "n": 5}),
        ]);
        stats.note_winchance(3, 0.55);
        latest(&mut cases, &stats);
        // The same cause alone (no win chance) so `view.stats.by` is its own row.
        let mut plain = DuelStats::new(0, 8000);
        plain.feed_cues(&[
            json!({"t": "activate", "n": 1, "card": {"code": 200, "name": "#200", "owner": "opp"}, "link": 1}),
            json!({"t": "activate", "n": 2, "card": {"code": 100, "name": "#100", "owner": "me"}, "link": 2}),
            json!({"t": "chain_solving", "n": 3, "link": 2}),
            json!({"t": "chain_negated", "n": 4, "link": 1}),
            json!({"t": "chain_end", "n": 5}),
        ]);
        latest(&mut cases, &plain);
        // Negation of an unnamed card, each owner, and the disabled variant.
        for (card, disabled) in [
            (json!({"code": 0, "name": "", "owner": "me"}), false),
            (json!({"code": 0, "name": "", "owner": "opp"}), false),
            (json!({"code": 100, "name": "#100"}), false),
            (json!({"code": 0, "name": ""}), false),
            (json!({"code": 100, "name": "#100", "owner": "me"}), true),
        ] {
            stats.feed_cues(&[
                json!({"t": "activate", "n": 10, "card": card, "link": 1}),
                json!({"t": "chain_solving", "n": 11, "link": 1}),
                json!({"t": "chain_end", "n": 12}),
                json!({"t": "activate", "n": 13, "card": card, "link": 1}),
                json!({"t": "chain_solving", "n": 14, "link": 1}),
                json!({"t": if disabled { "chain_disabled" } else { "chain_negated" }, "n": 15, "link": 1}),
                json!({"t": "chain_end", "n": 16}),
            ]);
            latest(&mut cases, &stats);
        }
        // Damage with no attack context, first for the bot then for you.
        stats.feed_cues(&[json!({"t": "damage", "n": 5, "player": "opp", "amount": 1100, "lp_after": 6900})]);
        latest(&mut cases, &stats);
        stats.feed_cues(&[json!({"t": "damage", "n": 6, "player": "me", "amount": 1300, "lp_after": 6700})]);
        latest(&mut cases, &stats);
        // Attacks and damage with an attacker: yours, then the bot's.
        stats.feed_cues(&[json!({"t": "attack", "n": 20, "attacker": {"code": 101, "name": "#101", "owner": "me"}, "target": null})]);
        stats.feed_cues(&[json!({"t": "damage", "n": 21, "player": "opp", "amount": 1200, "lp_after": 6800})]);
        latest(&mut cases, &stats);
        stats.feed_cues(&[json!({"t": "attack", "n": 30, "attacker": {"code": 200, "name": "#200", "owner": "opp"}, "target": null})]);
        stats.feed_cues(&[json!({"t": "damage", "n": 31, "player": "me", "amount": 1100, "lp_after": 5500})]);
        latest(&mut cases, &stats);
        // Field wipes, one per side.
        for (atk_code, atk_owner, from_side) in [(200u32, "opp", "me"), (101, "me", "opp")] {
            stats.feed_cues(&[json!({"t": "attack", "n": 70, "attacker": {"code": atk_code, "name": "#x", "owner": atk_owner}, "target": null})]);
            for i in 0..3 {
                stats.feed_cues(&[json!({
                    "t": "move", "n": 71 + i,
                    "card": {"code": 100, "name": "#100", "owner": from_side},
                    "from": {"side": from_side, "loc": "mzone", "seq": 0},
                    "to": {"side": from_side, "loc": "grave"},
                    "reason": "destroyed",
                })]);
            }
            latest(&mut cases, &stats);
        }
        for (turn, p) in [(4, 0.61), (5, 0.7)] {
            stats.note_winchance(turn, p);
        }
        let message = stats.stats_message(true);
        for label in message["chart_labels"].as_array().into_iter().flatten() {
            record(&mut cases, label);
        }
        // The wipe moment has no sub: the win-chance span alone.
        if let Some(moment) = message["moments"].as_array().and_then(|a| a.first()) {
            record_moment(&mut cases, moment);
        }

        // Same key + same args must always produce the same English.
        let mut seen: std::collections::BTreeMap<(String, String), String> = std::collections::BTreeMap::new();
        for (key, args, en) in &cases {
            if let Some(previous) = seen.insert((key.clone(), args.clone()), en.clone()) {
                assert_eq!(&previous, en, "{key} with {args} renders two English strings");
            }
        }
        let mut rows = cases.clone();
        rows.sort();
        rows.dedup();
        assert!(rows.len() >= 100, "only {} cases were dumped", rows.len());

        let dumped: std::collections::BTreeSet<String> = rows.iter().map(|r| r.0.clone()).collect();
        let missing: Vec<&str> = crate::msg::KEYS
            .iter()
            .copied()
            .filter(|key| !dumped.contains(*key) && !NEEDS_ENGINE_TEXT.contains(key) && !UNREACHABLE.contains(key))
            .collect();
        assert!(missing.is_empty(), "keys with no dump case: {missing:?}");
        for key in &dumped {
            assert!(crate::msg::KEYS.contains(&key.as_str()), "dumped a key outside KEYS: {key}");
        }

        let mut out = String::from("key\targs\ten\n");
        for (key, args, en) in &rows {
            out.push_str(&format!("{key}\t{args}\t{en}\n"));
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../config/i18n/view_cases.tsv");
        std::fs::write(&path, out).expect("write config/i18n/view_cases.tsv");
    }

    #[test]
    fn every_emitted_key_exists_in_the_english_catalog() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../web/i18n/en/view.json");
        let text = std::fs::read_to_string(&path).expect("read web/i18n/en/view.json");
        let catalog: Value = serde_json::from_str(&text).expect("parse view.json");
        let map = catalog.as_object().expect("view.json is an object");
        for key in crate::msg::KEYS {
            assert!(map.contains_key(*key), "web/i18n/en/view.json lacks {key}");
        }
        for key in NEEDS_ENGINE_TEXT {
            assert!(map.contains_key(*key), "web/i18n/en/view.json lacks {key}");
        }
    }

}
