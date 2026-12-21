//! The one seat-view path (`docs/design/analysis-v1.md` §2, plan v2): a seat always sees a **filtered
//! message stream** folded into [`decklight_view::stream::StreamState`].
//!
//! - `kind:"seat"` records store exactly that stream (`messages`);
//! - MyCard `full` records store both seats' streams (`views`, `view_responses`), captured as the importer fed
//!   each seat's `StreamView`;
//! - our engine and `.yrpX` `full` records are replayed and filtered per seat here, with the same before/after
//!   refresh packets the host sends (`decklight_edopro::filter`).
//!
//! Everything the reading tools print is derived from this stream, so a card the seat never saw never carries a
//! code or a name (`CardMention::seen == "hidden"`).

use std::collections::{BTreeMap, BTreeSet};

use decklight_core::constants as C;
use decklight_core::messages as M;
use decklight_core::query::CardState;
use decklight_edopro::filter;
use decklight_view::msg::Text;
use decklight_view::stream::{StreamSource, StreamState};
use serde::Serialize;
use serde_json::{Map, Value, json};
use ygoenv_sys::{Decision, DuelConfig, Env, Obs};

use crate::record::{hex_decode, hex_encode, Opt, Record, Row, StepId};
use crate::table::{Ctx, opt_rows};

/// The work budget of one response inversion. A response inside a select with a large card list can need
/// tens of thousands of trial picks (`bot-yrpx-009.json.gz` and `bot-seat-009-0.json.gz` exceed 20,000);
/// the table rebuild (`table.rs` `SEARCH_BUDGET`) uses 1,000,000 and replays them, so the seat-view paths
/// use the same budget instead of giving up on a record the table can rebuild.
const SEARCH_BUDGET: i64 = 1_000_000;

/// The stream one seat received, in order, plus the response of each of its selects.
#[derive(Clone, Debug, Default)]
pub struct SeatFeed {
    pub messages: Vec<Vec<u8>>,
    pub responses: Vec<Vec<u8>>,
    /// The option indices each select took (empty = a select outside our action space); MyCard only.
    pub picks: Vec<Vec<i64>>,
}

fn hex_list(items: &[String], what: &str) -> Result<Vec<Vec<u8>>, String> {
    items
        .iter()
        .enumerate()
        .map(|(i, h)| hex_decode(h).map_err(|e| format!("{what}[{i}]: {e}")))
        .collect()
}

/// The deck as stored for `seat`: full records keep both (`decks[seat]`); a `kind:"seat"` record keeps only
/// the viewer's list (`decks[0]`), whatever its seat number is.
pub fn deck_of(rec: &Record, seat: u32) -> Result<&crate::record::Deck, String> {
    if rec.kind == "seat" {
        return rec
            .decks
            .first()
            .ok_or_else(|| "a seat record needs the viewer's deck in decks[0]".to_string());
    }
    rec.decks
        .get(seat as usize)
        .ok_or_else(|| format!("the record has no deck for seat {seat}"))
}

/// The seat's filtered message stream (`analysis-v1.md` §2: the seat view is this stream, never a second
/// representation).
pub fn seat_feed(rec: &Record, seat: u32, ctx: &Ctx) -> Result<SeatFeed, String> {
    if seat > 1 {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    if rec.kind == "seat" {
        if rec.viewer != Some(seat as i64) {
            return Err(format!(
                "{}: this is a seat record of seat {}; ask for that seat's view",
                rec.id.as_deref().unwrap_or("<record>"),
                rec.viewer.map(|v| v.to_string()).unwrap_or_else(|| "unknown".into())
            ));
        }
        return Ok(SeatFeed {
            messages: hex_list(&rec.messages, "messages")?,
            responses: rec
                .responses
                .iter()
                .map(|r| hex_decode(&r.r).map_err(|e| format!("response {:?}: {e}", r.r)))
                .collect::<Result<_, _>>()?,
            picks: Vec::new(),
        });
    }
    if rec.source == "mycard" {
        let views = rec.views.as_ref().ok_or_else(|| {
            format!(
                "{}: this MyCard record has no `views` (both seats' filtered streams); re-import it with step 3b's importer",
                rec.id.as_deref().unwrap_or("<record>")
            )
        })?;
        if views.len() != 2 {
            return Err(format!("views has {} seats, not 2", views.len()));
        }
        let responses = rec.view_responses.as_ref().map_or(Ok(Vec::new()), |v| {
            if v.len() != 2 {
                Err(format!("view_responses has {} seats, not 2", v.len()))
            } else {
                hex_list(&v[seat as usize], "view_responses")
            }
        })?;
        let picks = rec
            .view_picks
            .as_ref()
            .map(|p| {
                if p.len() != 2 {
                    Err(format!("view_picks has {} seats, not 2", p.len()))
                } else {
                    Ok(p[seat as usize].clone())
                }
            })
            .transpose()?
            .unwrap_or_default();
        return Ok(SeatFeed { messages: hex_list(&views[seat as usize], "views")?, responses, picks });
    }
    if rec.kind == "full" {
        return Ok(SeatFeed { messages: full_messages(rec, seat as u8, ctx)?, responses: Vec::new(), picks: Vec::new() });
    }
    Err(format!("kind {:?} is neither full nor seat; fix the record", rec.kind))
}

/// Replay a `full` record of ours (engine/yrpx/converted) and return seat `viewer`'s filtered messages:
/// each core message the host sends, with the before/after refresh packets (`host.rs` `pump`).
pub fn full_messages(rec: &Record, viewer: u8, ctx: &Ctx) -> Result<Vec<Vec<u8>>, String> {
    Ok(full_messages_bounded(rec, viewer, ctx)?.0)
}

/// Same replay, plus the message boundary of every response: `bounds[k]` is the number of messages the
/// viewer had received when response `k` was the pending decision (the select is included, its effects are
/// not).
pub fn full_messages_bounded(
    rec: &Record, viewer: u8, ctx: &Ctx,
) -> Result<(Vec<Vec<u8>>, Vec<usize>), String> {
    match rec.source.as_str() {
        "engine" | "yrpx" | "converted" => {}
        other => {
            return Err(format!(
                "source {other:?} replays only in its own core ({}); it needs stored views",
                rec.engine.core
            ));
        }
    }
    let cfg: DuelConfig = decklight_edopro::record::config_of(&raw_value(rec))
        .map_err(|e| format!("this game cannot be replayed: {e}"))?;
    let responses: Vec<Vec<u8>> = rec
        .responses
        .iter()
        .map(|r| hex_decode(&r.r).map_err(|e| format!("response {:?}: {e}", r.r)))
        .collect::<Result<_, _>>()?;
    if responses.is_empty() {
        return Err("the record has no responses; a full record needs its replay".into());
    }
    let mut env = Env::new(&ctx.engine, &cfg, false).map_err(|e| format!("could not start the replay: {e}"))?;
    env.set_record_trace(true);
    let mut obs = Obs::zeroed();
    let mut pending = env.reset(&mut obs).map_err(|e| format!("could not start the replay: {e}"))?;
    // The host sends a synthetic START (with both decks' sizes) and the Extra Deck refreshes before the
    // core's trace (`host.rs` `start_duel`): without them the seat's deck/extra counts are zero.
    let mut out: Vec<Vec<u8>> = vec![decklight_edopro::protocol::build_start(
        cfg.lp,
        cfg.main0.len() as u32,
        cfg.extra0.len() as u32,
        cfg.main1.len() as u32,
        cfg.extra1.len() as u32,
        viewer,
    )];
    for player in 0..2u8 {
        let refresh = filter::Refresh::Loc { player, location: C::LOCATION_EXTRA };
        if let Some(p) = filter::refresh_packet(&env, refresh, viewer)? {
            out.push(p);
        }
    }
    let mut bounds: Vec<usize> = Vec::with_capacity(responses.len());
    let mut sent = 0usize;
    pump(&env, viewer, &mut sent, &mut out)?;
    let mut k = 0usize;
    while pending && k < responses.len() {
        // The select this response answers is already in `out`: this is the state at that decision.
        bounds.push(out.len());
        let want = &responses[k];
        let dec = Decision::from_env(&env)?
            .ok_or_else(|| format!("response {k}: the duel has no pending decision to answer"))?;
        let mut budget = SEARCH_BUDGET;
        let path = match &rec.responses[k].opt {
            Some(o) => o.clone(),
            None => crate::table::match_path_public(&dec, want, 8, &mut budget)?
                .ok_or_else(|| format!("response {k} ({}): no option reproduces it", hex_encode(want)))?,
        };
        for &i in &path {
            pending = env
                .step(i as i32, &mut obs)
                .map_err(|e| format!("response {k} option {i}: the replay failed: {e}"))?;
            pump(&env, viewer, &mut sent, &mut out)?;
            if !pending {
                break;
            }
        }
        k = env.num_responses();
    }
    Ok((out, bounds))
}

fn pump(env: &Env<'_>, viewer: u8, sent: &mut usize, out: &mut Vec<Vec<u8>>) -> Result<(), String> {
    let n = env.trace_len();
    for i in *sent..n {
        let raw = env.trace_msg(i);
        for r in filter::before_refreshes(&raw)? {
            if let Some(p) = filter::refresh_packet(env, r, viewer)? {
                out.push(p);
            }
        }
        if let Some(m) = filter::filtered_message(&raw, viewer)? {
            out.push(m);
        }
        for r in filter::after_refreshes(&raw)? {
            if let Some(p) = filter::refresh_packet(env, r, viewer)? {
                out.push(p);
            }
        }
    }
    *sent = n;
    Ok(())
}

fn raw_value(rec: &Record) -> Value {
    if rec.raw.is_null() {
        serde_json::to_value(rec).unwrap_or(Value::Null)
    } else {
        rec.raw.clone()
    }
}

/// A card as one seat sees it. `hidden` never carries a code or a name (`analysis-v1.md` §2).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CardMention {
    pub seen: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub controller: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl CardMention {
    pub fn hidden() -> CardMention {
        CardMention {
            seen: "hidden".into(),
            controller: None,
            location: None,
            sequence: None,
            position: None,
            code: None,
            name: None,
        }
    }
}

/// A card mention from a message's `loc_info`, with the same `seen` rule as [`CardInstance`]: public
/// face-up field/GY/banished/extra, own in a private place, an opponent private card only when the
/// message shows it (revealed), and no code or name for anything hidden.
fn mention_at(
    ctx: &Ctx, code: u32, controller: u8, location: u32, sequence: u32, position: u32, seat: u32,
) -> CardMention {
    let card = CardState {
        controller: controller as u32,
        location,
        sequence,
        code,
        position,
        ..Default::default()
    };
    let name = (code != 0).then(|| ctx.texts.name(code).to_string()).filter(|n| !n.is_empty());
    CardMention {
        seen: seen_of(&card, seat).to_string(),
        controller: Some(controller as u32),
        location: Some(location),
        sequence: Some(sequence),
        position: Some(position),
        code: (code != 0).then_some(code),
        name,
    }
}

/// One timeline line (a phase change, a public action, an LP change or a decision).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Line {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<StepId>,
    pub text: String,
    /// The `ask.analysis.line.*`/`ask.analysis.decide` key that renders `text` (i18n Phase 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub msg: Option<&'static str>,
    /// The key's typed arguments; a card is a passcode, `0` = hidden (`{card, select, 0 {…}}`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub args: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cards: Vec<CardMention>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub player: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lp: Option<[i64; 2]>,
}

/// Attach the message that renders a line's English (`msg` + `args` beside `text`).
fn say(mut line: Line, msg: Text) -> Line {
    line.msg = Some(msg.msg);
    line.args = Some(msg.args);
    line
}

/// A card argument: its passcode, `0` when the seat cannot see it (`describe` then says "a hidden card").
fn card_code(c: &CardMention) -> i64 {
    c.code.map(i64::from).unwrap_or(0)
}

/// Every `ask.analysis.*` key this module writes on a frame (i18n Phase 0, schema §3.7 N1-N6).
/// The test below asserts each exists in `web/i18n/en/ask.json`; `analysis_cases.tsv` dumps their English.
pub const KEYS: &[&str] = &[
    "ask.analysis.board_note",
    "ask.analysis.decide",
    "ask.analysis.line.activate",
    "ask.analysis.line.attack",
    "ask.analysis.line.chain_resolve",
    "ask.analysis.line.damage",
    "ask.analysis.line.damage_from",
    "ask.analysis.line.draws",
    "ask.analysis.line.draws_hidden",
    "ask.analysis.line.flipsummon",
    "ask.analysis.line.lp_becomes",
    "ask.analysis.line.no_source",
    "ask.analysis.line.no_source_while",
    "ask.analysis.line.pays",
    "ask.analysis.line.recovers",
    "ask.analysis.line.set",
    "ask.analysis.line.spsummon",
    "ask.analysis.line.summon",
    "ask.analysis.line.wins",
    "ask.analysis.lp_source_note",
    "ask.analysis.step.response",
    "ask.analysis.step.turn_end",
    "ask.analysis.step.turn_start",
    "ask.analysis.summary.activated",
    "ask.analysis.summary.answered",
    "ask.analysis.summary.attacked",
    "ask.analysis.summary.damage",
    "ask.analysis.summary.none",
    "ask.analysis.summary.set",
    "ask.analysis.summary.summoned",
    "ask.analysis.summary.unseen",
];

#[derive(Clone, Debug, Serialize)]
pub struct Turn {
    pub turn: i64,
    pub turn_player: i64,
    pub lp_start: [i64; 2],
    pub lp_end: [i64; 2],
    pub lines: Vec<Line>,
}

fn rd_u8(b: &[u8], p: usize) -> Option<u8> {
    b.get(p).copied()
}
fn rd_u32(b: &[u8], p: usize) -> Option<u32> {
    b.get(p..p + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap()))
}

/// The phase's name (`MSG_NEW_PHASE` values).
pub fn phase_name(phase: i64) -> &'static str {
    match phase {
        0x01 => "draw",
        0x02 => "standby",
        0x04 => "main1",
        0x08 => "battle",
        0x10 => "main2",
        0x20 => "end",
        _ => "phase",
    }
}

/// The seat's `visible` codes: every code its stream ever showed it in the opponent's zones, and every
/// non-hidden card mention (a revealed draw or search). Used by `identify` to show only what the seat saw.
pub fn seen_codes(rec: &Record, seat: i64, ctx: &Ctx) -> Result<BTreeSet<u32>, String> {
    let feed = seat_feed(rec, seat as u32, ctx)?;
    let deck = deck_of(rec, seat as u32)?;
    let mut state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, seat as u32);
    let mut out: BTreeSet<u32> = BTreeSet::new();
    for (i, msg) in feed.messages.iter().enumerate() {
        state.feed(msg).map_err(|e| format!("message {i}: {e}"))?;
        // opponent cards visible anywhere in the seat's state (field, GY, banished, revealed hand, extra)
        let other = 1 - seat as u32;
        for loc in [
            C::LOCATION_HAND,
            C::LOCATION_GRAVE,
            C::LOCATION_REMOVED,
            C::LOCATION_MZONE,
            C::LOCATION_SZONE,
            C::LOCATION_EXTRA,
        ] {
            for c in state.query_location(other, loc).into_iter().flatten() {
                if c.code != 0 {
                    out.insert(c.code);
                }
            }
        }
        for c in revealed_codes(msg) {
            out.insert(c);
        }
    }
    Ok(out)
}

/// Cards a message reveals to everyone (a face-up draw, a shuffle with codes, a public look).
fn revealed_codes(msg: &[u8]) -> Vec<u32> {
    let t = match msg.first() {
        Some(t) => *t as u32,
        None => return Vec::new(),
    };
    let mut out = Vec::new();
    if t == C::MSG_DRAW {
        let n = rd_u32(msg, 2).unwrap_or(0) as usize;
        for i in 0..n {
            if let (Some(code), Some(pos)) = (rd_u32(msg, 6 + 8 * i), rd_u32(msg, 10 + 8 * i))
                && pos & C::POS_FACEUP != 0
                && code != 0
            {
                out.push(code);
            }
        }
    } else if t == C::MSG_SHUFFLE_HAND {
        let n = rd_u32(msg, 2).unwrap_or(0) as usize;
        for i in 0..n {
            if let Some(code) = rd_u32(msg, 6 + 4 * i)
                && code != 0
            {
                out.push(code);
            }
        }
    }
    out
}

/// The rows of `seat` in the stored table, in engine order.
pub fn seat_rows(rec: &Record, seat: i64) -> Vec<Row> {
    let mut rows: Vec<Row> = rec.table.iter().filter(|r| r.seat == seat).cloned().collect();
    rows.sort_by_key(|r| r.k);
    rows
}

fn options_of(ctx: &Ctx, msg: &[u8], pool: &[u32]) -> Vec<Opt> {
    match Decision::new(&ctx.engine, msg, pool) {
        Ok(d) => {
            let mut o = d.options();
            o.truncate(ygoenv_sys::MAX_OPTIONS);
            opt_rows(&o)
        }
        Err(_) => Vec::new(),
    }
}

fn known_pool(state: &StreamState<'_>) -> Vec<u32> {
    let mut codes: BTreeSet<u32> = state.deck_list.keys().copied().collect();
    codes.extend(state.extra_list.iter().copied());
    for cards in state.slots.values() {
        for c in cards.iter().flatten() {
            if c.code != 0 {
                codes.insert(c.code);
            }
        }
    }
    for cards in state.lists.values() {
        for c in cards {
            if c.code != 0 {
                codes.insert(c.code);
            }
        }
    }
    codes.remove(&0);
    codes.into_iter().collect()
}

/// `timeline <record> --seat S`: per turn, the turn player, phases, LP at start/end and every public action
/// of the seat's filtered stream. A line carries its step id when it answers a decision.
pub fn timeline(rec: &Record, seat: i64, ctx: &Ctx) -> Result<Vec<Turn>, String> {
    let deck = deck_of(rec, seat as u32)?;
    let feed = seat_feed(rec, seat as u32, ctx)?;
    let mut state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, seat as u32);
    let rows = seat_rows(rec, seat);
    let mut ri = 0usize;
    let mut turns: Vec<Turn> = Vec::new();
    let mut cur: Option<Turn> = None;
    let mut step: Option<StepId> = None;
    let mut chain: Vec<(u32, u8)> = Vec::new();
    let mut resolving: Option<(u32, u8)> = None;
    // The card of the last activation/summon: context for an LP change whose message names no source (never
    // presented as its source: a continuous effect of another card may have dealt it).
    let mut last_source: Option<(u32, u8)> = None;

    let ensure = |cur: &mut Option<Turn>, state: &StreamState<'_>| {
        if cur.is_none() {
            *cur = Some(Turn {
                turn: state.turn.max(1) as i64,
                turn_player: state.turn_player as i64,
                lp_start: state.lp,
                lp_end: state.lp,
                lines: Vec::new(),
            });
        }
    };

    for (mi, msg) in feed.messages.iter().enumerate() {
        state.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
        let t = match msg.first() {
            Some(t) => *t as u32,
            None => continue,
        };
        if t == C::MSG_NEW_TURN {
            // The opening draws arrive before the first NEW_TURN: they belong to turn 1, not a turn 0.
            if let Some(open) = cur.as_mut()
                && open.turn == state.turn.max(1) as i64
            {
                open.turn_player = state.turn_player as i64;
                continue;
            }
            if let Some(mut done) = cur.take() {
                done.lp_end = state.lp;
                turns.push(done);
            }
            cur = Some(Turn {
                turn: state.turn.max(1) as i64,
                turn_player: state.turn_player as i64,
                lp_start: state.lp,
                lp_end: state.lp,
                lines: Vec::new(),
            });
            step = None;
            chain.clear();
            resolving = None;
            last_source = None;
            continue;
        }
        ensure(&mut cur, &state);
        let turn = cur.as_mut().expect("ensure created a turn");
        match t {
            C::MSG_NEW_PHASE => {
                let phase = u16::from_le_bytes([msg[1], msg[2]]) as i64;
                turn.lines.push(Line {
                    kind: "phase".into(),
                    text: phase_name(phase).into(),
                    ..Default::default()
                });
            }
            C::MSG_SUMMONING | C::MSG_SPSUMMONING | C::MSG_FLIPSUMMONING => {
                let code = rd_u32(msg, 1).unwrap_or(0);
                let con = rd_u8(msg, 5).unwrap_or(2);
                let loc = rd_u8(msg, 6).unwrap_or(0) as u32;
                let seq = rd_u32(msg, 7).unwrap_or(0);
                let pos = rd_u32(msg, 11).unwrap_or(0);
                let card = mention_at(ctx, code, con, loc, seq, pos, seat as u32);
                if code != 0 {
                    last_source = Some((code, con));
                }
                let verb = if t == C::MSG_SUMMONING {
                    "summons"
                } else if t == C::MSG_SPSUMMONING {
                    "special summons"
                } else {
                    "flip summons"
                };
                let key = if t == C::MSG_SUMMONING {
                    "ask.analysis.line.summon"
                } else if t == C::MSG_SPSUMMONING {
                    "ask.analysis.line.spsummon"
                } else {
                    "ask.analysis.line.flipsummon"
                };
                let line = Line {
                    kind: "summon".into(),
                    step,
                    text: format!("{verb} {}", describe(&card)),
                    cards: vec![card.clone()],
                    ..Default::default()
                };
                turn.lines.push(say(line, Text::new(key).card(card_code(&card))));
            }
            C::MSG_SET => {
                // The server zeroes a set card's code even for its owner's opponents; the seat itself knows
                // its own set card, but the line still reads "sets a card" (the code is in the view).
                let code = rd_u32(msg, 1).unwrap_or(0);
                let con = rd_u8(msg, 5).unwrap_or(2);
                let loc = rd_u8(msg, 6).unwrap_or(0) as u32;
                let seq = rd_u32(msg, 7).unwrap_or(0);
                let pos = rd_u32(msg, 11).unwrap_or(0);
                let known = con as u32 == seat as u32 && code != 0;
                let card = mention_at(ctx, if known { code } else { 0 }, con, loc, seq, pos, seat as u32);
                let line = Line {
                    kind: "set".into(),
                    step,
                    text: if known {
                        format!("sets {}", describe(&card))
                    } else {
                        "sets a set card".into()
                    },
                    cards: vec![card.clone()],
                    ..Default::default()
                };
                turn.lines.push(say(line, Text::new("ask.analysis.line.set").card(card_code(&card))));
            }
            C::MSG_CHAINING => {
                let code = rd_u32(msg, 1).unwrap_or(0);
                let con = rd_u8(msg, 5).unwrap_or(2);
                let loc = rd_u8(msg, 6).unwrap_or(0) as u32;
                let seq = rd_u32(msg, 7).unwrap_or(0);
                let pos = rd_u32(msg, 11).unwrap_or(0);
                let card = mention_at(ctx, code, con, loc, seq, pos, seat as u32);
                let n = chain.len() + 1;
                chain.push((code, con));
                if code != 0 {
                    last_source = Some((code, con));
                }
                let line = Line {
                    kind: "activation".into(),
                    step,
                    text: format!("activates {} (chain {n})", describe(&card)),
                    cards: vec![card.clone()],
                    ..Default::default()
                };
                turn.lines.push(say(
                    line,
                    Text::new("ask.analysis.line.activate").card(card_code(&card)).int("link", n as i64),
                ));
            }
            C::MSG_CHAIN_SOLVING => {
                let idx = rd_u8(msg, 1).unwrap_or(1) as usize;
                resolving = chain.get(idx.saturating_sub(1)).copied();
                let line = Line {
                    kind: "chain".into(),
                    step,
                    text: format!("chain link {idx} resolves"),
                    ..Default::default()
                };
                turn.lines.push(say(line, Text::new("ask.analysis.line.chain_resolve").int("link", idx as i64)));
            }
            C::MSG_CHAIN_END => {
                chain.clear();
                resolving = None;
            }
            C::MSG_ATTACK => {
                let code = rd_u32(msg, 1).unwrap_or(0);
                let con = rd_u8(msg, 5).unwrap_or(2);
                let card = mention_at(
                    ctx,
                    code,
                    con,
                    rd_u8(msg, 6).unwrap_or(0) as u32,
                    rd_u32(msg, 7).unwrap_or(0),
                    rd_u32(msg, 11).unwrap_or(0),
                    seat as u32,
                );
                let target = rd_u32(msg, 11).unwrap_or(0);
                let tcon = rd_u8(msg, 15).unwrap_or(2);
                let tcard = mention_at(
                    ctx,
                    target,
                    tcon,
                    rd_u8(msg, 16).unwrap_or(0) as u32,
                    rd_u32(msg, 17).unwrap_or(0),
                    rd_u32(msg, 21).unwrap_or(0),
                    seat as u32,
                );
                let mut cards = vec![card.clone()];
                if tcard.seen != "hidden" {
                    cards.push(tcard.clone());
                }
                let line = Line {
                    kind: "attack".into(),
                    step,
                    text: format!("{} attacks {}", describe(&card), describe(&tcard)),
                    cards,
                    ..Default::default()
                };
                turn.lines.push(say(
                    line,
                    Text::new("ask.analysis.line.attack")
                        .card(card_code(&card))
                        .arg("target", json!(card_code(&tcard))),
                ));
            }
            C::MSG_DAMAGE | C::MSG_PAY_LPCOST | C::MSG_RECOVER => {
                let player = rd_u8(msg, 1).unwrap_or(2) as i64;
                let amount = rd_u32(msg, 2).unwrap_or(0) as i64;
                let mut cards = Vec::new();
                let mut text = match t {
                    C::MSG_DAMAGE => format!("{amount} damage to seat {player}"),
                    C::MSG_PAY_LPCOST => format!("seat {player} pays {amount} LP"),
                    _ => format!("seat {player} recovers {amount} LP"),
                };
                let mut line_msg = match t {
                    C::MSG_DAMAGE => {
                        Text::new("ask.analysis.line.damage").int("n", amount).int("seat", player)
                    }
                    C::MSG_PAY_LPCOST => {
                        Text::new("ask.analysis.line.pays").int("seat", player).int("n", amount)
                    }
                    _ => Text::new("ask.analysis.line.recovers").int("seat", player).int("n", amount),
                };
                if t == C::MSG_DAMAGE && msg.len() >= 20 {
                    // newer cores append the damaging card's loc_info after the amount: a source the message names
                    let code = rd_u32(msg, 6).unwrap_or(0);
                    let con = rd_u8(msg, 10).unwrap_or(2);
                    let card = mention_at(
                        ctx,
                        code,
                        con,
                        rd_u8(msg, 11).unwrap_or(0) as u32,
                        rd_u32(msg, 12).unwrap_or(0),
                        rd_u32(msg, 16).unwrap_or(0),
                        seat as u32,
                    );
                    if code != 0 && card.seen != "hidden" {
                        text += &format!(" from {}", describe(&card));
                        line_msg = Text::new("ask.analysis.line.damage_from")
                            .int("n", amount)
                            .int("seat", player)
                            .card(card_code(&card));
                        cards.push(card);
                    }
                }
                if cards.is_empty() {
                    // EDOPro's message names no source. Never attribute it: a continuous effect (e.g. an opponent's
                    // Enneacraft floodgates) deals damage while one's own card resolves. Give the context.
                    let said = line_msg;
                    text += " (the message names no source";
                    line_msg = Text::new("ask.analysis.line.no_source").message("said", &said);
                    if let Some((code, con)) = resolving.or(last_source) {
                        let card = mention_at(ctx, code, con, 0, 0, 0, seat as u32);
                        if card.seen != "hidden" {
                            text += &format!("; it happened while {} was resolving or had just been used", describe(&card));
                            line_msg = Text::new("ask.analysis.line.no_source_while")
                                .message("said", &said)
                                .card(card_code(&card));
                        }
                    }
                    text += ")";
                }
                let line = Line {
                    kind: if t == C::MSG_DAMAGE { "damage" } else { "lp" }.into(),
                    step,
                    text,
                    cards,
                    player: Some(player),
                    amount: Some(amount),
                    lp: Some(state.lp),
                    ..Default::default()
                };
                turn.lines.push(say(line, line_msg));
            }
            C::MSG_LPUPDATE => {
                let player = rd_u8(msg, 1).unwrap_or(2) as i64;
                let lp = state.lp.get(player as usize).copied().unwrap_or(0);
                let line = Line {
                    kind: "lp".into(),
                    step,
                    text: format!("seat {player} LP becomes {lp}"),
                    player: Some(player),
                    lp: Some(state.lp),
                    ..Default::default()
                };
                turn.lines.push(say(
                    line,
                    Text::new("ask.analysis.line.lp_becomes").int("seat", player).int("lp", lp),
                ));
            }
            C::MSG_DRAW => {
                let player = rd_u8(msg, 1).unwrap_or(2) as i64;
                let n = rd_u32(msg, 2).unwrap_or(0) as i64;
                let mut cards = Vec::new();
                let (text, key) = if player == seat {
                    for i in 0..n as usize {
                        let code = rd_u32(msg, 6 + 8 * i).unwrap_or(0);
                        if code != 0 {
                            cards.push(mention_at(
                                ctx,
                                code,
                                player as u8,
                                C::LOCATION_HAND,
                                0,
                                rd_u32(msg, 10 + 8 * i).unwrap_or(0),
                                seat as u32,
                            ));
                        }
                    }
                    (format!("seat {player} draws {n}"), "ask.analysis.line.draws")
                } else {
                    // an opponent's draw is a count; a face-up draw is the exception the message reveals
                    for i in 0..n as usize {
                        let code = rd_u32(msg, 6 + 8 * i).unwrap_or(0);
                        let pos = rd_u32(msg, 10 + 8 * i).unwrap_or(0);
                        if code != 0 && pos & C::POS_FACEUP != 0 {
                            cards.push(mention_at(
                                ctx,
                                code,
                                1 - seat as u8,
                                C::LOCATION_HAND,
                                0,
                                pos,
                                seat as u32,
                            ));
                        }
                    }
                    (format!("seat {player} draws {n} (codes hidden)"), "ask.analysis.line.draws_hidden")
                };
                let line = Line {
                    kind: "draw".into(),
                    step,
                    text,
                    cards,
                    player: Some(player),
                    ..Default::default()
                };
                turn.lines.push(say(line, Text::new(key).int("seat", player).int("n", n)));
            }
            C::MSG_WIN => {
                let winner = rd_u8(msg, 1).unwrap_or(2) as i64;
                let line = Line {
                    kind: "end".into(),
                    text: format!("seat {winner} wins"),
                    ..Default::default()
                };
                turn.lines.push(say(line, Text::new("ask.analysis.line.wins").int("seat", winner)));
            }
            _ => {}
        }
        // A select for this seat is a decision: pick it up from the stored table in order (opts must match, so a
        // forced/outside select the table does not keep does not consume a row).
        if M::is_select_type(t)
            && rd_u8(msg, 1).map(u32::from) == Some(seat as u32)
            && let Some(row) = rows.get(ri)
            && row.msg == t as i64
            && row.turn == state.turn as i64
        {
            let pool = known_pool(&state);
            if options_of(ctx, msg, &pool) == row.opts {
                ri += 1;
                step = Some(StepId { turn: row.turn, seat: row.seat, k: row.k });
                let picked: Vec<String> = row
                    .pick
                    .as_list()
                    .into_iter()
                    .filter_map(|i| row.opts.get(i as usize))
                    .map(|o| {
                        let name = if o.1 != 0 { ctx.texts.name(o.1 as u32).to_string() } else { String::new() };
                        format!("{} {}", o.0, if name.is_empty() { format!("#{}", o.1) } else { name })
                    })
                    .collect();
                let picks = if picked.is_empty() { "-".to_string() } else { picked.join(" + ") };
                let line = Line {
                    kind: "decision".into(),
                    step,
                    text: format!(
                        "decides: {} ({} options), picks {}",
                        row.window,
                        row.opts.len(),
                        picks
                    ),
                    ..Default::default()
                };
                turn.lines.push(say(
                    line,
                    Text::new("ask.analysis.decide")
                        .string("window", &row.window)
                        .int("n", row.opts.len() as i64)
                        .string("picks", &picks),
                ));
            }
        }
        turn.lp_end = state.lp;
    }
    if let Some(mut done) = cur.take() {
        done.lp_end = state.lp;
        turns.push(done);
    }
    Ok(turns)
}

/// One part of a turn summary: its English and the message that renders it (i18n Phase 0).
#[derive(Clone, Debug, Serialize)]
pub struct SummaryPart {
    pub text: String,
    pub msg: &'static str,
    pub args: Map<String, Value>,
}

/// A turn's summary sentence: the unchanged English `text` and the parts a catalog can render
/// (`ask.analysis.summary.*`), joined by the client in the reader's language.
#[derive(Clone, Debug, Serialize)]
pub struct Summary {
    pub text: String,
    pub parts: Vec<SummaryPart>,
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

impl std::ops::Deref for Summary {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

impl PartialEq<&str> for Summary {
    fn eq(&self, other: &&str) -> bool {
        self.text == *other
    }
}

/// A turn summary names at most this many cards before `+N more` (`turn_summary`).
const SUMMARY_SHOW: usize = 3;

/// The shown names, joined for the frozen English `text` (the catalog message joins `name1..3` instead).
fn summary_names(list: &[(String, u32)]) -> String {
    let shown = list.iter().take(SUMMARY_SHOW).map(|(n, _)| n.clone()).collect::<Vec<_>>().join(", ");
    if list.len() > SUMMARY_SHOW { format!("{shown} +{} more", list.len() - SUMMARY_SHOW) } else { shown }
}

/// The list as message arguments: nothing is joined here, the catalog does it (`ask.analysis.summary.*`).
fn summary_list_args(msg: Text, list: &[(String, u32)]) -> Text {
    let mut t = msg
        .int("n", list.len() as i64)
        .arg("cards", json!(list.iter().map(|(_, c)| *c).collect::<Vec<_>>()))
        .int("more", (list.len() - SUMMARY_SHOW.min(list.len())) as i64);
    for i in 0..SUMMARY_SHOW {
        if let Some((name, _)) = list.get(i) {
            t = t.string(&format!("name{}", i + 1), name);
        }
    }
    t
}

/// One line in words for a turn (the Turns lane, `timeline`'s `summary`): the turn player's summons, other
/// activations, sets, attacks and damage dealt, then the other side's activations, in order and by name. Built from
/// the turn's lines only, so it names what the viewer saw: a hidden card is counted, never named.
pub fn turn_summary(t: &Turn, seat: i64) -> Summary {
    fn push(list: &mut Vec<(String, u32)>, card: &CardMention) {
        let Some(name) = card.name.clone() else { return };
        if !list.iter().any(|(n, _)| *n == name) {
            list.push((name, card.code.unwrap_or(0)));
        }
    }
    fn part(text: String, msg: Text) -> SummaryPart {
        SummaryPart { text, msg: msg.msg, args: msg.args }
    }
    let tp = t.turn_player as u32;
    let named = |c: &CardMention| match (&c.code, &c.name) {
        (Some(_), Some(_)) => true,
        _ => false,
    };
    let (mut summoned, mut activated, mut answered) = (Vec::new(), Vec::new(), Vec::new());
    let (mut sets, mut hidden_acts, mut attacks, mut dealt) = (0usize, 0usize, 0usize, 0i64);
    for l in &t.lines {
        if l.kind == "damage" && l.player.is_some_and(|p| p != t.turn_player) {
            dealt += l.amount.unwrap_or(0);
        }
        let Some(c) = l.cards.first() else { continue };
        let mine = c.controller.map_or(true, |p| p == tp);
        match l.kind.as_str() {
            "summon" if mine => {
                if named(c) {
                    push(&mut summoned, c);
                }
            }
            "set" if mine => sets += 1,
            "attack" if mine => attacks += 1,
            "activation" => match (named(c), mine) {
                (true, true) if !summoned.iter().any(|(n, _)| Some(n) == c.name.as_ref()) => {
                    push(&mut activated, c)
                }
                (true, false) => push(&mut answered, c),
                (false, false) => hidden_acts += 1,
                _ => {}
            },
            _ => {}
        }
    }
    let mut parts = Vec::new();
    if !summoned.is_empty() {
        let names = summary_names(&summoned);
        parts.push(part(
            format!("summoned {names}"),
            summary_list_args(Text::new("ask.analysis.summary.summoned"), &summoned),
        ));
    }
    if !activated.is_empty() {
        let names = summary_names(&activated);
        parts.push(part(
            format!("activated {names}"),
            summary_list_args(Text::new("ask.analysis.summary.activated"), &activated),
        ));
    }
    if sets > 0 {
        parts.push(part(
            format!("set {sets} card{}", if sets == 1 { "" } else { "s" }),
            Text::new("ask.analysis.summary.set").int("n", sets as i64),
        ));
    }
    if attacks > 0 {
        parts.push(part(
            format!("attacked {attacks} time{}", if attacks == 1 { "" } else { "s" }),
            Text::new("ask.analysis.summary.attacked").int("n", attacks as i64),
        ));
    }
    if dealt > 0 {
        parts.push(part(
            format!("dealt {dealt} damage"),
            Text::new("ask.analysis.summary.damage").int("n", dealt),
        ));
    }
    let other = if t.turn_player == seat { "Opponent" } else { "You" };
    if !answered.is_empty() || hidden_acts > 0 {
        let names_only = summary_names(&answered);
        let unseen = (hidden_acts > 0).then(|| {
            Text::new("ask.analysis.summary.unseen").int("n", hidden_acts as i64)
        });
        let full = if hidden_acts > 0 {
            let h = format!("{hidden_acts} unseen card{}", if hidden_acts == 1 { "" } else { "s" });
            if names_only.is_empty() { h } else { format!("{names_only}, {h}") }
        } else {
            names_only.clone()
        };
        let msg = summary_list_args(Text::new("ask.analysis.summary.answered"), &answered)
            .string("other", &other.to_lowercase())
            .arg("has", json!(i64::from(!answered.is_empty())))
            .int("hidden", hidden_acts as i64);
        let msg = match &unseen {
            Some(u) => msg.message("unseen", u),
            None => msg,
        };
        parts.push(part(format!("{} answered with {full}", other.to_lowercase()), msg));
    }
    if parts.is_empty() {
        return Summary {
            text: "No public plays.".into(),
            parts: vec![SummaryPart {
                text: "No public plays.".into(),
                msg: "ask.analysis.summary.none",
                args: Map::new(),
            }],
        };
    }
    let mut text = parts.iter().map(|p| p.text.clone()).collect::<Vec<_>>().join("; ");
    if let Some(f) = text.get_mut(0..1) {
        f.make_ascii_uppercase();
    }
    text.push('.');
    Summary { text, parts }
}

fn describe(c: &CardMention) -> String {
    match (&c.code, &c.name) {
        (Some(_), Some(name)) => name.clone(),
        (Some(code), None) => format!("#{code}"),
        _ => "a hidden card".into(),
    }
}

/// The options of the viewer's rows, labelled for `decisions` (`analysis-v1.md` §2 columns + names).
#[derive(Clone, Debug, Serialize)]
pub struct DecisionRow {
    pub k: i64,
    pub turn: i64,
    pub seat: i64,
    pub tp: i64,
    pub window: String,
    pub msg: i64,
    pub chain: i64,
    pub lp: [i64; 2],
    pub count: [[i64; 7]; 2],
    pub opts: Vec<OptionLabel>,
    pub pick: Value,
    pub valid: crate::record::Valid,
    pub forced: bool,
    pub judgeable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OptionLabel {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub loc: i64,
    pub seq: i64,
    pub controller: i64,
    /// The option card's position bits at that step (face-up = `0x5`); `None` for a non-card option.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub position: Option<u32>,
    pub seen: String,
}

pub fn loc_name(loc: i64) -> &'static str {
    match loc as u32 {
        0x01 => "deck",
        0x02 => "hand",
        0x04 => "mzone",
        0x08 => "szone",
        0x10 => "grave",
        0x20 => "removed",
        0x40 => "extra",
        _ => "zone",
    }
}

/// One option as the seat sees it at the select it received: kind and card from the pending `Decision`
/// built from the seat's filtered message, `seen` from the card's instance in its stream (the same
/// `seen_of` rule as `board`, §2). A code the seat cannot see is hidden, with no code and no name.
fn option_label(ctx: &Ctx, seat: u32, state: &StreamState<'_>, o: &ygoenv_sys::Opt) -> OptionLabel {
    let kind = opt_rows(std::slice::from_ref(o))
        .into_iter()
        .next()
        .map_or_else(|| "other".to_string(), |r| r.0);
    let raw = (if o.has_card != 0 { o.code } else { o.opt_code }) & 0x7FFF_FFFF;
    if o.has_card == 0 {
        // Not a card (a position, a number, an option index): a code is printed only when it names a
        // card (ANNOUNCE_CARD's pool, which the seat's message carries); anything else stays hidden.
        let name = (raw != 0).then(|| ctx.texts.name(raw).to_string()).filter(|n| !n.is_empty());
        return match name {
            Some(name) => OptionLabel {
                kind,
                code: Some(raw),
                name: Some(name),
                loc: 0,
                seq: 0,
                controller: 0,
                position: None,
                seen: "own".into(),
            },
            None => OptionLabel {
                kind,
                code: None,
                name: None,
                loc: 0,
                seq: 0,
                controller: 0,
                position: None,
                seen: "hidden".into(),
            },
        };
    }
    // The seat's message carries the code for a card it can see; the filter zeroes an opponent card's
    // code even when it is face-up, so fall back to the card the seat's own stream holds at that
    // location (public or revealed). A face-down hidden card has code 0 there too. The stream also has
    // the field card's position: attack/set options carry none (`card_seq8`), and `seen_of` needs it.
    let mut card = CardState {
        controller: o.controller,
        location: o.location,
        sequence: o.sequence,
        code: raw,
        position: o.position,
        ..Default::default()
    };
    let state_card = if o.location & C::LOCATION_OVERLAY != 0 || o.location == C::LOCATION_DECK {
        // Overlays and the deck (unordered in the stream) keep the option's own fields.
        None
    } else if o.location == C::LOCATION_HAND && o.controller != seat {
        // The opponent's hand is remembered as slots (`HandMemory`), the same rule `board` uses:
        // only a slot the seat can point at carries a code.
        let p = o.controller as usize;
        let slot = o.sequence as usize;
        let known = state.memory.known.get(p).and_then(|v| v.get(slot)).copied().unwrap_or(false)
            && state.memory.slot.get(p).and_then(|v| v.get(slot)).copied().unwrap_or(false);
        known.then(|| CardState {
            controller: o.controller,
            location: C::LOCATION_HAND,
            sequence: o.sequence,
            code: state.memory.codes.get(p).and_then(|v| v.get(slot)).copied().unwrap_or(0),
            ..Default::default()
        })
    } else {
        state.query_location(o.controller, o.location).get(o.sequence as usize).cloned().flatten()
    };
    if let Some(c) = state_card {
        if card.code == 0 {
            card.code = c.code;
        }
        if matches!(o.location, C::LOCATION_MZONE | C::LOCATION_SZONE) {
            card.position = c.position;
        }
    }
    let code = (card.code != 0).then(|| ctx.canon(card.code));
    let name = code.and_then(|c| {
        let n = ctx.texts.name(c);
        (!n.is_empty()).then(|| n.to_string())
    });
    let seen = if code.is_some() { seen_of(&card, seat) } else { "hidden" };
    OptionLabel {
        kind,
        code,
        name,
        loc: o.location as i64,
        seq: o.sequence as i64,
        controller: o.controller as i64,
        position: Some(card.position),
        seen: seen.to_string(),
    }
}

fn labels_of(
    ctx: &Ctx, seat: u32, state: &StreamState<'_>, opts: &[ygoenv_sys::Opt],
) -> Vec<OptionLabel> {
    opts.iter().map(|o| option_label(ctx, seat, state, o)).collect()
}

/// The label of every row of a MyCard record, from `views[seat]` and its stored picks (the same walk as
/// [`table_from_views`], keyed by the stored row's `k`).
fn mycard_labels(
    rec: &Record, seat: u32, ctx: &Ctx, feed: &SeatFeed,
) -> Result<BTreeMap<i64, Vec<OptionLabel>>, String> {
    let deck = deck_of(rec, seat)?;
    let stored = seat_rows(rec, seat as i64);
    let mut labels: BTreeMap<i64, Vec<OptionLabel>> = BTreeMap::new();
    if stored.is_empty() {
        return Ok(labels);
    }
    let mut src = StreamSource::new(&deck.main, &deck.extra, &ctx.cards, seat, &ctx.engine);
    let mut si = 0usize;
    let mut k = 0usize;
    for (mi, msg) in feed.messages.iter().enumerate() {
        if msg.is_empty() {
            continue;
        }
        src.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
        while src.needs_answer() {
            let picks = feed.picks.get(k).ok_or_else(|| {
                format!("message {mi}: the stream asks for select {k} but the view has only {}", feed.picks.len())
            })?;
            let state = src
                .pending_state()
                .ok_or_else(|| format!("message {mi}: a pending select has no state"))?
                .clone();
            if picks.is_empty() {
                // a select outside our action space (idle shuffle-hand, sort keep-order): not a table row
                src.abandon();
                k += 1;
                continue;
            }
            let opts = canonical_opts(ctx, &opt_rows(&state.options));
            let is_row = stored.get(si).is_some_and(|r| {
                r.msg == state.msg_type as i64 && r.turn == src.state.turn as i64 && r.opts == opts
            });
            if is_row {
                labels.insert(stored[si].k, labels_of(ctx, seat, &src.state, &state.options));
                si += 1;
            }
            let mut pi = 0usize;
            while src.needs_answer() {
                // `StreamView.take` auto-takes singleton steps of a multi-step response; the recorded picks
                // name only the steps that offered a choice, and an old replay sometimes recorded a singleton
                // pick too. Skip it instead of failing on an option the step does not have.
                while src.needs_answer()
                    && src.n_opts() == 1
                    && picks.get(pi).is_none_or(|&i| i as usize >= src.n_opts())
                {
                    src.take(0).map_err(|e| format!("message {mi}: {e}"))?;
                    if picks.get(pi) == Some(&0) && src.n_opts() != 1 {
                        pi += 1;
                    }
                }
                let Some(&i) = picks.get(pi) else {
                    if !src.needs_answer() {
                        break;
                    }
                    return Err(format!(
                        "message {mi}: the stored picks {picks:?} did not complete the decision ({} options left)",
                        src.n_opts()
                    ));
                };
                if i as usize >= src.n_opts() {
                    return Err(format!(
                        "message {mi}: pick {i} of {} options at this step of {picks:?}",
                        src.n_opts()
                    ));
                }
                src.take(i as usize).map_err(|e| format!("message {mi}: {e}"))?;
                pi += 1;
            }
            k += 1;
        }
    }
    Ok(labels)
}

/// The label of every row of a seat record (or of a `full` record of ours replayed for `seat`), from
/// the select messages that seat's filtered stream received. `outs[k]` answers the stream's select `k`
/// (its response bytes and, when the record kept it, its option path); `global[k]` is that select's
/// index in the record's `responses` (the row's `k`).
#[allow(clippy::too_many_arguments)]
fn stream_labels(
    deck_main: &[u32], deck_extra: &[u32], auto_single: bool, messages: &[Vec<u8>],
    outs: &[(Vec<u8>, Option<Vec<i64>>)], global: &[i64], seat: u32, ctx: &Ctx,
) -> Result<BTreeMap<i64, Vec<OptionLabel>>, String> {
    let mut source: Option<StreamSource<'_>> = None;
    let mut labels: BTreeMap<i64, Vec<OptionLabel>> = BTreeMap::new();
    let mut k = 0usize;
    for (mi, msg) in messages.iter().enumerate() {
        if msg.is_empty() {
            continue;
        }
        if msg[0] as u32 == C::MSG_START {
            let mut src = StreamSource::new(deck_main, deck_extra, &ctx.cards, seat, &ctx.engine);
            src.feed(msg).map_err(|e| format!("message {mi} (start): {e}"))?;
            source = Some(src);
            continue;
        }
        let Some(src) = source.as_mut() else { continue };
        src.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
        if auto_single {
            // A captured client stream answers every single-option step itself; those consume responses
            // but are not table rows (`table_from_seat`).
            while src.needs_answer() && src.n_opts() == 1 {
                if src.take(0).map_err(|e| format!("message {mi}: {e}"))?.is_some() {
                    k += 1;
                }
            }
        }
        while src.needs_answer() {
            if k >= outs.len() {
                break;
            }
            let state = src
                .pending_state()
                .ok_or_else(|| format!("message {mi}: a pending select has no state"))?
                .clone();
            labels.insert(global[k], labels_of(ctx, seat, &src.state, &state.options));
            let path: Vec<i64> = match &outs[k].1 {
                Some(p) if !p.is_empty() => p.clone(),
                Some(_) | None => {
                    let dec = src
                        .pending_decision()
                        .map_err(|e| format!("message {mi}: {e}"))?
                        .ok_or_else(|| format!("message {mi}: a pending select has no decision"))?;
                    let mut budget = SEARCH_BUDGET;
                    crate::table::match_path_public(&dec, &outs[k].0, 6, &mut budget)?.ok_or_else(|| {
                        format!(
                            "message {mi}: no option reproduces response {} of seat {seat}'s stream",
                            global[k]
                        )
                    })?
                }
            };
            for &i in &path {
                if !src.needs_answer() {
                    break;
                }
                src.take(i as usize).map_err(|e| format!("message {mi}: {e}"))?;
            }
            if src.needs_answer() {
                return Err(format!(
                    "message {mi}: response {} did not complete seat {seat}'s decision",
                    global[k]
                ));
            }
            k += 1;
        }
    }
    Ok(labels)
}

/// Every row's option labels from the seat's select messages (`analysis-v1.md` §2), keyed by `Row::k`.
/// MyCard records use their stored views; a `kind:"seat"` record its stored messages; a `full` record
/// of ours its replay filtered for the seat.
fn decision_labels(
    rec: &Record, seat: u32, ctx: &Ctx,
) -> Result<BTreeMap<i64, Vec<OptionLabel>>, String> {
    let feed = seat_feed(rec, seat, ctx)?;
    if !feed.picks.is_empty() {
        return mycard_labels(rec, seat, ctx, &feed);
    }
    if rec.source == "mycard" {
        return Err(format!(
            "{}: this MyCard record stores no view picks; re-import it with step 3b's importer",
            rec.id.as_deref().unwrap_or("<record>")
        ));
    }
    let deck = deck_of(rec, seat)?;
    let outs: Vec<(Vec<u8>, Option<Vec<i64>>)> = rec
        .responses
        .iter()
        .map(|r| {
            hex_decode(&r.r)
                .map(|bytes| (bytes, r.opt.clone()))
                .map_err(|e| format!("response {:?}: {e}", r.r))
        })
        .collect::<Result<_, _>>()?;
    // A captured seat stream holds the viewer's responses only; a full record holds both seats', so
    // map this seat's select order to the record's `k`.
    let (global, seat_outs) = if rec.kind == "seat" {
        ((0..outs.len() as i64).collect::<Vec<i64>>(), outs)
    } else {
        let idx: Vec<usize> = rec
            .responses
            .iter()
            .enumerate()
            .filter(|(_, r)| r.seat == seat as i64)
            .map(|(i, _)| i)
            .collect();
        (
            idx.iter().map(|&i| i as i64).collect::<Vec<i64>>(),
            idx.iter().map(|&i| outs[i].clone()).collect::<Vec<_>>(),
        )
    };
    stream_labels(
        &deck.main,
        &deck.extra,
        rec.kind == "seat",
        &feed.messages,
        &seat_outs,
        &global,
        seat,
        ctx,
    )
}

/// `decisions <record> --seat S [--turn T]`: only S's rows, every option labelled from the select
/// message the seat actually received; a row with a false `valid` flag is marked not judgeable and
/// never read as a mistake.
pub fn decisions(rec: &Record, seat: i64, turn: Option<i64>, ctx: &Ctx) -> Result<Vec<DecisionRow>, String> {
    if !(0..2).contains(&seat) {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    let rows: Vec<crate::record::Row> = seat_rows(rec, seat)
        .into_iter()
        .filter(|r| turn.is_none_or(|t| r.turn == t))
        .collect();
    if rows.is_empty() {
        // A seat the record holds no decisions for (MyCard stores one seat's view): nothing to label.
        return Ok(Vec::new());
    }
    let labels = decision_labels(rec, seat as u32, ctx)?;
    rows.into_iter()
        .map(|r| {
            let opts = labels.get(&r.k).cloned().ok_or_else(|| {
                format!(
                    "row k={} (turn {}, msg {:#x}) has no select in seat {seat}'s stream; the record's table and stream disagree",
                    r.k, r.turn, r.msg
                )
            })?;
            if opts.len() != r.opts.len() {
                // Our action space caps a select at `MAX_OPTIONS` (`cpp/ygoenv/env.cpp` `Env::settle_fast`
                // truncates `opts_`; `StreamSource` does the same), while the Python table keeps the core's
                // full list. A select over a large Graveyard can offer more (`bot-yrpx-036.json.gz` row
                // 1350: 84). The seat's select exposes the prefix, so label exactly that; any other
                // disagreement is still an error.
                let cap = ygoenv_sys::MAX_OPTIONS as usize;
                if !(r.opts.len() > cap && opts.len() == cap) {
                    return Err(format!(
                        "row k={} (turn {}, msg {:#x}): {} options in the table, {} in seat {seat}'s select",
                        r.k,
                        r.turn,
                        r.msg,
                        r.opts.len(),
                        opts.len()
                    ));
                }
            }
            let judgeable = r.valid.opts && r.valid.board && r.valid.codes;
            let step = r.step_id();
            Ok(DecisionRow {
                k: r.k,
                turn: r.turn,
                seat: r.seat,
                tp: r.tp,
                window: r.window.clone(),
                msg: r.msg,
                chain: r.chain,
                lp: r.lp,
                count: r.count,
                opts,
                pick: serde_json::to_value(&r.pick).unwrap_or(Value::Null),
                valid: r.valid,
                forced: r.forced,
                judgeable,
                step: Some(step),
            })
        })
        .collect()
}

/// The seat's options at each of its decisions, rebuilt from its filtered stream (`table_from_views`).
///
/// This is the parity check of the seat-view path: for a MyCard record, folding `views[seat]` and answering
/// each select with `view_responses[seat]` must produce the stored table's rows for that seat.
pub fn table_from_views(rec: &Record, seat: u32, ctx: &Ctx) -> Result<Vec<Row>, String> {
    let deck = deck_of(rec, seat)?;
    let feed = seat_feed(rec, seat, ctx)?;
    let stored = seat_rows(rec, seat as i64);
    if stored.is_empty() {
        return Ok(Vec::new());
    }
    if feed.picks.is_empty() {
        return Err(format!(
            "seat {seat} has no stored view picks; re-import the record with step 3b's importer"
        ));
    }
    let mut src = StreamSource::new(&deck.main, &deck.extra, &ctx.cards, seat, &ctx.engine);
    let mut si = 0usize;
    let mut rows: Vec<Row> = Vec::new();
    let mut k = 0usize;
    let mut extra_left = deck.extra.len() as i64;
    for (mi, msg) in feed.messages.iter().enumerate() {
        if msg.is_empty() {
            continue;
        }
        let t = msg[0] as u32;
        if t == C::MSG_MOVE && msg.len() == 1 + 4 + 10 + 10 + 4 {
            let (from_con, from_loc) = (msg[5], msg[6]);
            let (to_con, to_loc) = (msg[15], msg[16]);
            if from_con as u32 == seat && from_loc as u32 == C::LOCATION_EXTRA {
                extra_left -= 1;
            }
            if to_con as u32 == seat && to_loc as u32 == C::LOCATION_EXTRA {
                extra_left += 1;
            }
        }
        src.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
        while src.needs_answer() {
            let picks = feed.picks.get(k).ok_or_else(|| {
                format!("message {mi}: the stream asks for select {k} but the view has only {}", feed.picks.len())
            })?;
            let state = src
                .pending_state()
                .ok_or_else(|| format!("message {mi}: a pending select has no state"))?
                .clone();
            if picks.is_empty() {
                // a select outside our action space (idle shuffle-hand, sort keep-order): not a table row
                src.abandon();
                k += 1;
                continue;
            }
            let pick = if picks.len() > 1 {
                crate::record::Pick::Many(picks.clone())
            } else {
                crate::record::Pick::One(picks[0])
            };
            let opts = canonical_opts(ctx, &opt_rows(&state.options));
            // `k` is the index into the record's responses, not this seat's select counter: take it from the
            // stored row this select produces (a kept decision), which also drops outside-space selects.
            let is_row = stored.get(si).is_some_and(|r| {
                r.msg == state.msg_type as i64 && r.turn == src.state.turn as i64 && r.opts == opts
            });

            if is_row {
                let kk = stored[si].k;
                rows.push(crate::table::row(
                    kk,
                    src.state.turn as i64,
                    src.state.seat as i64,
                    src.state.turn_player as i64,
                    src.state.phase as i64,
                    state.msg_type as i64,
                    src.state.chain.len() as i64,
                    src.state.lp,
                    stream_counts(&src.state, extra_left),
                    opts,
                    pick,
                    crate::record::Valid::all_true(),
                    state.options.len() == 1,
                ));
                si += 1;
            }
            let mut pi = 0usize;
            while src.needs_answer() {
                // `StreamView.take` auto-takes singleton steps of a multi-step response; the recorded picks
                // name only the steps that offered a choice, and an old replay sometimes recorded a singleton
                // pick too. Skip it instead of failing on an option the step does not have.
                while src.needs_answer()
                    && src.n_opts() == 1
                    && picks.get(pi).is_none_or(|&i| i as usize >= src.n_opts())
                {
                    src.take(0).map_err(|e| format!("message {mi}: {e}"))?;
                    if picks.get(pi) == Some(&0) && src.n_opts() != 1 {
                        pi += 1;
                    }
                }
                let Some(&i) = picks.get(pi) else {
                    if !src.needs_answer() {
                        break;
                    }
                    return Err(format!(
                        "message {mi}: the stored picks {picks:?} did not complete the decision ({} options left)",
                        src.n_opts()
                    ));
                };
                if i as usize >= src.n_opts() {
                    return Err(format!(
                        "message {mi}: pick {i} of {} options at this step of {picks:?}",
                        src.n_opts()
                    ));
                }
                src.take(i as usize).map_err(|e| format!("message {mi}: {e}"))?;
                pi += 1;
            }
            k += 1;
        }
    }
    Ok(rows)
}

/// MyCard's stream carries the server's raw codes; the table stores our canonical ones (`analysis-v1.md` §1).
fn canonical_opts(ctx: &Ctx, opts: &[Opt]) -> Vec<Opt> {
    opts.iter()
        .map(|o| Opt(o.0.clone(), ctx.canon(o.1 as u32) as i64, o.2, o.3))
        .collect()
}

fn stream_counts(state: &StreamState<'_>, extra_left: i64) -> [[i64; 7]; 2] {
    let list = |p: u32, loc: u32| state.lists.get(&(p, loc)).map_or(0, Vec::len) as i64;
    let slots = |p: u32, loc: u32| {
        state.slots.get(&(p, loc)).map_or(0, |v| v.iter().filter(|c| c.is_some()).count()) as i64
    };
    let mut out = [[0i64; 7]; 2];
    for p in 0..2u32 {
        let extra = if p == state.seat { extra_left } else { list(p, C::LOCATION_EXTRA) };
        out[p as usize] = [
            list(p, C::LOCATION_HAND),
            state.deck_count[p as usize] as i64,
            extra,
            list(p, C::LOCATION_GRAVE),
            list(p, C::LOCATION_REMOVED),
            slots(p, C::LOCATION_MZONE),
            slots(p, C::LOCATION_SZONE),
        ];
    }
    out
}

// ------------------------------------------------------------------ step addressing

/// Where a reading is taken (`analysis-v1.md` §2): the state at response `k` (the decision is pending,
/// its effects are not applied yet), or a turn boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The state at response `k` (index into the record's `responses`).
    K(i64),
    /// The state just before the seat's first decision of turn `T`.
    TurnStart(i64),
    /// The state after turn `T`'s last message.
    TurnEnd(i64),
}

/// The message limit a [`Step`] names, plus what it was.
#[derive(Clone, Debug)]
pub struct StepPoint {
    pub limit: usize,
    pub kind: &'static str,
    pub k: Option<i64>,
    pub turn: Option<i64>,
    pub note: String,
    /// `ask.analysis.step.*` and its arguments (i18n Phase 0).
    pub note_msg: &'static str,
    pub note_args: Map<String, Value>,
}

/// A [`StepPoint`] whose note carries the message that renders it.
fn step_note(
    limit: usize, kind: &'static str, k: Option<i64>, turn: Option<i64>, text: String, msg: Text,
) -> StepPoint {
    StepPoint { limit, kind, k, turn, note: text, note_msg: msg.msg, note_args: msg.args }
}

/// One turn: first message, first decision of `seat` (a select for it), last message.
type TurnSlots = (usize, Option<usize>, usize);

/// Per turn, its [`TurnSlots`], and the highest turn the stream carries.
fn turn_scan(messages: &[Vec<u8>], seat: u32) -> (BTreeMap<i64, TurnSlots>, i64) {
    let mut turn = 1i64;
    let mut seen_new_turn = false;
    let mut map: BTreeMap<i64, TurnSlots> = BTreeMap::new();
    for (i, msg) in messages.iter().enumerate() {
        if msg.is_empty() {
            continue;
        }
        let t = msg[0] as u32;
        if t == C::MSG_NEW_TURN {
            // The core sends NEW_TURN at the start of turn 1 too; only the second one starts turn 2.
            if seen_new_turn {
                turn += 1;
            }
            seen_new_turn = true;
        }
        let e = map.entry(turn).or_insert((i, None, i));
        e.2 = i;
        if M::is_select_type(t) && msg.get(1).map(|b| *b as u32) == Some(seat) && e.1.is_none() {
            e.1 = Some(i);
        }
    }
    (map, turn)
}

/// Response index -> message limit where that response is the pending decision.
fn response_bounds(
    rec: &Record, seat: u32, feed: &SeatFeed, ctx: &Ctx,
) -> Result<BTreeMap<i64, usize>, String> {
    if rec.source == "mycard" {
        let picks = feed.picks.len();
        if picks == 0 {
            return Err(format!(
                "{}: this MyCard record has no stored view picks; re-import it with step 3b's importer",
                rec.id.as_deref().unwrap_or("<record>")
            ));
        }
        let local = mycard_bounds(rec, seat, ctx)?;
        let ks: Vec<i64> = rec
            .responses
            .iter()
            .enumerate()
            .filter(|(_, r)| r.seat as u32 == seat)
            .map(|(k, _)| k as i64)
            .collect();
        return Ok(local
            .into_iter()
            .zip(ks)
            .map(|(limit, k)| (k, limit))
            .collect());
    }
    if rec.kind == "seat" {
        let bounds = seat_bounds(rec, seat, ctx)?;
        return Ok(bounds.into_iter().enumerate().map(|(k, b)| (k as i64, b)).collect());
    }
    let (_, bounds) = full_messages_bounded(rec, seat as u8, ctx)?;
    Ok(bounds.into_iter().enumerate().map(|(k, b)| (k as i64, b)).collect())
}

/// A captured seat stream: the response boundaries, answering every select with the stored bytes (auto
/// singleton steps consume response slots exactly as `table_from_seat`).
fn seat_bounds(rec: &Record, seat: u32, ctx: &Ctx) -> Result<Vec<usize>, String> {
    let deck = deck_of(rec, seat)?;
    let outs: Vec<Vec<u8>> = rec
        .responses
        .iter()
        .map(|r| hex_decode(&r.r).map_err(|e| format!("response {:?}: {e}", r.r)))
        .collect::<Result<_, _>>()?;
    let mut source: Option<StreamSource<'_>> = None;
    let mut bounds: Vec<usize> = Vec::new();
    let mut k = 0usize;
    for (mi, hex) in rec.messages.iter().enumerate() {
        let p = hex_decode(hex).map_err(|e| format!("message {mi}: {e}"))?;
        if p.is_empty() {
            continue;
        }
        if p[0] as u32 == C::MSG_START {
            let mut src = StreamSource::new(&deck.main, &deck.extra, &ctx.cards, seat, &ctx.engine);
            src.feed(&p).map_err(|e| format!("message {mi} (start): {e}"))?;
            source = Some(src);
            continue;
        }
        let Some(src) = source.as_mut() else { continue };
        src.feed(&p).map_err(|e| format!("message {mi}: {e}"))?;
        loop {
            if !src.needs_answer() || src.n_opts() != 1 {
                break;
            }
            src.take(0).map_err(|e| format!("message {mi}: {e}"))?;
            bounds.push(mi + 1);
            k += 1;
            if k >= outs.len() {
                break;
            }
        }
        while src.needs_answer() {
            if k >= outs.len() {
                break;
            }
            let want = &outs[k];
            let dec = src
                .pending_decision()
                .map_err(|e| format!("message {mi}: {e}"))?
                .ok_or_else(|| format!("message {mi}: a pending select has no decision"))?;
            let mut budget = SEARCH_BUDGET;
            let picks = crate::table::match_path_public(&dec, want, 6, &mut budget)?
                .ok_or_else(|| format!("message {mi}: no option reproduces response {k}"))?;
            for &i in &picks {
                if !src.needs_answer() {
                    break;
                }
                src.take(i as usize).map_err(|e| format!("message {mi}: {e}"))?;
            }
            bounds.push(mi + 1);
            k += 1;
        }
    }
    Ok(bounds)
}

/// MyCard's stored view: the message limit of each of the seat's stored picks (same walk as
/// `table_from_views`).
fn mycard_bounds(rec: &Record, seat: u32, ctx: &Ctx) -> Result<Vec<usize>, String> {
    let deck = deck_of(rec, seat)?;
    let feed = seat_feed(rec, seat, ctx)?;
    if feed.picks.is_empty() {
        return Err(format!(
            "seat {seat} has no stored view picks; re-import the record with step 3b's importer"
        ));
    }
    let mut src = StreamSource::new(&deck.main, &deck.extra, &ctx.cards, seat, &ctx.engine);
    let mut bounds: Vec<usize> = Vec::new();
    let mut k = 0usize;
    for (mi, msg) in feed.messages.iter().enumerate() {
        if msg.is_empty() {
            continue;
        }
        src.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
        while src.needs_answer() {
            let Some(picks) = feed.picks.get(k) else {
                return Err(format!(
                    "message {mi}: the stream asks for select {k} but the view has only {}",
                    feed.picks.len()
                ));
            };
            if picks.is_empty() {
                src.abandon();
                bounds.push(mi + 1);
                k += 1;
                continue;
            }
            let mut pi = 0usize;
            while src.needs_answer() {
                while src.needs_answer()
                    && src.n_opts() == 1
                    && picks.get(pi).is_none_or(|&i| i as usize >= src.n_opts())
                {
                    src.take(0).map_err(|e| format!("message {mi}: {e}"))?;
                    if picks.get(pi) == Some(&0) && src.n_opts() != 1 {
                        pi += 1;
                    }
                }
                let Some(&i) = picks.get(pi) else {
                    if !src.needs_answer() {
                        break;
                    }
                    return Err(format!(
                        "message {mi}: the stored picks {picks:?} did not complete the decision ({} options left)",
                        src.n_opts()
                    ));
                };
                if i as usize >= src.n_opts() {
                    return Err(format!(
                        "message {mi}: pick {i} of {} options at this step of {picks:?}",
                        src.n_opts()
                    ));
                }
                src.take(i as usize).map_err(|e| format!("message {mi}: {e}"))?;
                pi += 1;
            }
            bounds.push(mi + 1);
            k += 1;
        }
    }
    Ok(bounds)
}

fn step_point(rec: &Record, seat: u32, feed: &SeatFeed, step: Step, ctx: &Ctx) -> Result<StepPoint, String> {
    let (turns, max_turn) = turn_scan(&feed.messages, seat);
    match step {
        Step::K(k) => {
            if k < 0 {
                return Err(format!("--k {k} is negative; k indexes the record's responses (0..={})", rec.responses.len().saturating_sub(1)));
            }
            let bounds = response_bounds(rec, seat, feed, ctx)?;
            let Some(&limit) = bounds.get(&k) else {
                if rec.source == "mycard" {
                    let mine: Vec<i64> = {
                        let mut v: Vec<i64> = bounds.keys().copied().collect();
                        v.sort_unstable();
                        v
                    };
                    return Err(format!(
                        "--k {k} is not a response this seat's view can address: this MyCard record stores only seat {seat}'s view, whose k are {mine:?}"
                    ));
                }
                return Err(format!(
                    "--k {k} is outside 0..{} (the record has {} responses)",
                    rec.responses.len().saturating_sub(1),
                    rec.responses.len()
                ));
            };
            Ok(step_note(
                limit,
                "response",
                Some(k),
                None,
                format!("at response {k}"),
                Text::new("ask.analysis.step.response").int("k", k),
            ))
        }
        Step::TurnStart(t) => {
            if t < 1 || t > max_turn {
                return Err(format!("--turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
            }
            let Some((_, Some(first), _)) = turns.get(&t) else {
                let have: Vec<i64> = turns.iter().filter(|(_, e)| e.1.is_some()).map(|(t, _)| *t).collect();
                return Err(format!(
                    "turn {t} has no decision for seat {seat}; turns with one: {have:?}"
                ));
            };
            Ok(step_note(
                *first,
                "turn_start",
                None,
                Some(t),
                format!("before the first decision of turn {t}"),
                Text::new("ask.analysis.step.turn_start").int("turn", t),
            ))
        }
        Step::TurnEnd(t) => {
            if t < 1 || t > max_turn {
                return Err(format!("--turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
            }
            let Some((_, _, last)) = turns.get(&t) else {
                return Err(format!("turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
            };
            Ok(step_note(
                last + 1,
                "turn_end",
                None,
                Some(t),
                format!("after turn {t}'s last message"),
                Text::new("ask.analysis.step.turn_end").int("turn", t),
            ))
        }
    }
}

/// The seat's stream folded up to a [`Step`], plus the messages (a second pass can inspect history).
fn state_and_feed<'a>(
    rec: &Record, seat: i64, step: Step, ctx: &'a Ctx,
) -> Result<(StreamState<'a>, StepPoint, Vec<Vec<u8>>), String> {
    if !(0..2).contains(&seat) {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    let deck = deck_of(rec, seat as u32)?;
    let feed = seat_feed(rec, seat as u32, ctx)?;
    let point = step_point(rec, seat as u32, &feed, step, ctx)?;
    let mut state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, seat as u32);
    for (i, msg) in feed.messages.iter().take(point.limit).enumerate() {
        state.feed(msg).map_err(|e| format!("message {i}: {e}"))?;
    }
    Ok((state, point, feed.messages))
}

// ------------------------------------------------------------------ card instances

/// One card as the seat sees it at a step (`analysis-v1.md` §2). A hidden card never carries a code or
/// a name.
#[derive(Clone, Debug, Serialize)]
pub struct CardInstance {
    pub controller: u32,
    pub location: u32,
    pub sequence: u32,
    pub position: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub seen: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zone: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlays: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub overlay_cards: Vec<CardInstance>,
}

fn is_public(c: &CardState) -> bool {
    if c.location & C::LOCATION_OVERLAY != 0 {
        return true;
    }
    match c.location {
        C::LOCATION_GRAVE => true,
        C::LOCATION_MZONE | C::LOCATION_SZONE | C::LOCATION_REMOVED | C::LOCATION_EXTRA => {
            c.position & C::POS_FACEUP != 0
        }
        _ => false,
    }
}

fn seen_of(c: &CardState, seat: u32) -> &'static str {
    if c.code == 0 {
        "hidden"
    } else if is_public(c) {
        "public"
    } else if c.controller == seat {
        "own"
    } else {
        "revealed"
    }
}

fn instance_of(ctx: &Ctx, seat: u32, c: &CardState, zone: Option<&str>) -> CardInstance {
    let code = (c.code != 0).then_some(c.code);
    let name = code.and_then(|code| {
        let n = ctx.texts.name(code);
        (!n.is_empty()).then(|| n.to_string())
    });
    CardInstance {
        controller: c.controller,
        location: c.location,
        sequence: c.sequence,
        position: c.position,
        code,
        name,
        seen: seen_of(c, seat).to_string(),
        zone: zone.map(str::to_string),
        overlays: None,
        overlay_cards: Vec::new(),
    }
}

fn monster_zone(seq: u32) -> &'static str {
    if seq >= 5 { "extra_monster" } else { "main_monster" }
}

fn spell_zone(seq: u32) -> &'static str {
    if seq == 5 {
        "field"
    } else if seq >= 6 {
        "pendulum"
    } else {
        "spell_trap"
    }
}

fn monster_instance(ctx: &Ctx, seat: u32, c: &CardState) -> CardInstance {
    let mut out = instance_of(ctx, seat, c, Some(monster_zone(c.sequence)));
    out.overlays = Some(c.overlay.len());
    out.overlay_cards = c
        .overlay
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, code)| *code != 0)
        .map(|(i, code)| {
            let overlay = CardState {
                controller: c.controller,
                location: C::LOCATION_OVERLAY,
                sequence: i as u32,
                code,
                position: C::POS_FACEUP,
                ..Default::default()
            };
            instance_of(ctx, seat, &overlay, Some("overlay"))
        })
        .collect();
    out
}

fn slot_instances(
    ctx: &Ctx, state: &StreamState<'_>, seat: u32, player: u32, loc: u32,
) -> Vec<CardInstance> {
    state
        .slots
        .get(&(player, loc))
        .map(|cards| {
            cards
                .iter()
                .flatten()
                .map(|c| {
                    if loc == C::LOCATION_MZONE {
                        monster_instance(ctx, seat, c)
                    } else {
                        instance_of(ctx, seat, c, Some(spell_zone(c.sequence)))
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn list_instances(
    ctx: &Ctx, state: &StreamState<'_>, seat: u32, player: u32, loc: u32,
) -> Vec<CardInstance> {
    state
        .lists
        .get(&(player, loc))
        .map(|cards| cards.iter().map(|c| instance_of(ctx, seat, c, None)).collect())
        .unwrap_or_default()
}

/// The opponent's hand as the seat knows it: one instance per hand slot, a code only for a slot the
/// seat can point at (HandMemory's `known && slot`); everything else is hidden.
fn opponent_hand(ctx: &Ctx, state: &StreamState<'_>, seat: u32, count: usize) -> Vec<CardInstance> {
    let opp = (1 - seat) as usize;
    (0..count)
        .map(|i| {
            let known = state.memory.known[opp].get(i).copied().unwrap_or(false)
                && state.memory.slot[opp].get(i).copied().unwrap_or(false);
            // A card that is a chain link from the hand is public while the chain is open (the chain message
            // names its code and slot; the engine clears the flag when the link resolves). HandMemory keeps
            // lasting knowledge, not this transient reveal, so read it from the open chain.
            let chained = state
                .chain
                .iter()
                .enumerate()
                .filter(|(idx, _)| Some(*idx) != state.resolving)
                .rev()
                .map(|(_, c)| c)
                .find(|c| {
                    c.controller as usize == opp
                        && c.location as u32 == C::LOCATION_HAND
                        && c.sequence == i as u32
                });
            let code = if known {
                state.memory.codes[opp].get(i).copied().unwrap_or(0)
            } else {
                chained.map_or(0, |c| c.code)
            };
            let card = CardState {
                controller: opp as u32,
                location: C::LOCATION_HAND,
                sequence: i as u32,
                code,
                ..Default::default()
            };
            instance_of(ctx, seat, &card, Some("hand"))
        })
        .collect()
}

/// `board <record> --seat S <step>`: the board as the seat sees it, plus the face-up cards whose
/// continuous effects apply now (with their full text).
pub fn board(rec: &Record, seat: i64, step: Step, ctx: &Ctx) -> Result<Value, String> {
    let (state, point, _) = state_and_feed(rec, seat, step, ctx)?;
    Ok(board_value(rec, seat, &state, &point, ctx))
}

/// The seat's stream and the response boundaries from one replay of a `full` record (engine/yrpx/converted);
/// other sources take the two paths they already have. `boards_at_steps` needs both and must not replay twice.
fn feed_and_bounds(
    rec: &Record, seat: u32, ctx: &Ctx,
) -> Result<(SeatFeed, BTreeMap<i64, usize>), String> {
    if rec.kind == "full" && matches!(rec.source.as_str(), "engine" | "yrpx" | "converted") {
        let (messages, bounds) = full_messages_bounded(rec, seat as u8, ctx)?;
        let bounds = bounds.into_iter().enumerate().map(|(k, b)| (k as i64, b)).collect();
        return Ok((SeatFeed { messages, responses: Vec::new(), picks: Vec::new() }, bounds));
    }
    let feed = seat_feed(rec, seat, ctx)?;
    let bounds = response_bounds(rec, seat, &feed, ctx)?;
    Ok((feed, bounds))
}

/// Many boards in one pass: the seat's stream is replayed and folded once, and each [`Step`]'s board is captured
/// when the fold reaches its message limit. [`board`] replays the whole game for every step, which is unusable
/// for a check over every decision (Watch vs the library); the boards are identical.
pub fn boards_at_steps(rec: &Record, seat: i64, steps: &[Step], ctx: &Ctx) -> Result<Vec<Value>, String> {
    if !(0..2).contains(&seat) {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    let deck = deck_of(rec, seat as u32)?;
    let (feed, bounds) = feed_and_bounds(rec, seat as u32, ctx)?;
    let (turns, max_turn) = turn_scan(&feed.messages, seat as u32);
    let mut points: Vec<(usize, usize, StepPoint)> = Vec::with_capacity(steps.len());
    for (i, step) in steps.iter().enumerate() {
        let point = match step {
            Step::K(k) => {
                if *k < 0 {
                    return Err(format!(
                        "--k {k} is negative; k indexes the record's responses (0..={})",
                        rec.responses.len().saturating_sub(1)
                    ));
                }
                let Some(&limit) = bounds.get(k) else {
                    return Err(format!(
                        "--k {k} is outside 0..{} (the record has {} responses)",
                        rec.responses.len().saturating_sub(1),
                        rec.responses.len()
                    ));
                };
                step_note(
                    limit,
                    "response",
                    Some(*k),
                    None,
                    format!("at response {k}"),
                    Text::new("ask.analysis.step.response").int("k", *k),
                )
            }
            Step::TurnStart(t) => {
                if *t < 1 || *t > max_turn {
                    return Err(format!("--turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
                }
                let Some((_, Some(first), _)) = turns.get(t) else {
                    return Err(format!("turn {t} has no decision for seat {seat}"));
                };
                step_note(
                    *first,
                    "turn_start",
                    None,
                    Some(*t),
                    format!("before the first decision of turn {t}"),
                    Text::new("ask.analysis.step.turn_start").int("turn", *t),
                )
            }
            Step::TurnEnd(t) => {
                if *t < 1 || *t > max_turn {
                    return Err(format!("--turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
                }
                let Some((_, _, last)) = turns.get(t) else {
                    return Err(format!("turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
                };
                step_note(
                    last + 1,
                    "turn_end",
                    None,
                    Some(*t),
                    format!("after turn {t}'s last message"),
                    Text::new("ask.analysis.step.turn_end").int("turn", *t),
                )
            }
        };
        points.push((point.limit, i, point));
    }
    points.sort_by_key(|(limit, i, _)| (*limit, *i));
    let mut state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, seat as u32);
    let mut out: Vec<Option<Value>> = vec![None; steps.len()];
    let mut pi = 0usize;
    for i in 0..=feed.messages.len() {
        while pi < points.len() && points[pi].0 == i {
            let (_, idx, point) = &points[pi];
            out[*idx] = Some(board_value(rec, seat, &state, point, ctx));
            pi += 1;
        }
        if i == feed.messages.len() {
            break;
        }
        state.feed(&feed.messages[i]).map_err(|e| format!("message {i}: {e}"))?;
    }
    if pi != points.len() {
        return Err(format!("internal: {} of {} steps were not reached", pi, points.len()));
    }
    Ok(out.into_iter().map(|v| v.expect("every step was captured above")).collect())
}

/// Every requested turn end, in one pass over the seat's stream: the corpus checks read many steps and
/// must not re-fold the stream (or replay the game) for each one.
pub fn boards_at_turn_ends(
    rec: &Record, seat: i64, turns: &[i64], ctx: &Ctx,
) -> Result<Vec<(i64, Value)>, String> {
    if !(0..2).contains(&seat) {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    let deck = deck_of(rec, seat as u32)?;
    let feed = seat_feed(rec, seat as u32, ctx)?;
    let (scan, max_turn) = turn_scan(&feed.messages, seat as u32);
    let mut targets: Vec<(usize, i64)> = Vec::new();
    for &t in turns {
        if t < 1 || t > max_turn {
            return Err(format!("--turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
        }
        let Some((_, _, last)) = scan.get(&t) else {
            return Err(format!("turn {t} is outside 1..={max_turn} (the turns this stream carries)"));
        };
        targets.push((last + 1, t));
    }
    targets.sort_unstable();
    let mut state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, seat as u32);
    let mut out: BTreeMap<i64, Value> = BTreeMap::new();
    let mut ti = 0usize;
    for i in 0..feed.messages.len() {
        while ti < targets.len() && targets[ti].0 == i {
            let (limit, turn) = targets[ti];
            let point = step_note(
                limit,
                "turn_end",
                None,
                Some(turn),
                format!("after turn {turn}'s last message"),
                Text::new("ask.analysis.step.turn_end").int("turn", turn),
            );
            out.insert(turn, board_value(rec, seat, &state, &point, ctx));
            ti += 1;
        }
        state.feed(&feed.messages[i]).map_err(|e| format!("message {i}: {e}"))?;
    }
    while ti < targets.len() {
        let (limit, turn) = targets[ti];
        if limit != feed.messages.len() {
            return Err(format!("turn {turn}: the stream ended before its last message"));
        }
        let point = step_note(
            limit,
            "turn_end",
            None,
            Some(turn),
            format!("after turn {turn}'s last message"),
            Text::new("ask.analysis.step.turn_end").int("turn", turn),
        );
        out.insert(turn, board_value(rec, seat, &state, &point, ctx));
        ti += 1;
    }
    Ok(turns.iter().map(|t| (*t, out[t].clone())).collect())
}

fn board_value(rec: &Record, seat: i64, state: &StreamState<'_>, point: &StepPoint, ctx: &Ctx) -> Value {
    let me = seat as u32;
    let mut players = Vec::new();
    for p in 0..2u32 {
        let monsters = slot_instances(ctx, state, me, p, C::LOCATION_MZONE);
        let spells = slot_instances(ctx, state, me, p, C::LOCATION_SZONE);
        let grave = list_instances(ctx, state, me, p, C::LOCATION_GRAVE);
        let banished = list_instances(ctx, state, me, p, C::LOCATION_REMOVED);
        let extra_all = list_instances(ctx, state, me, p, C::LOCATION_EXTRA);
        let extra_count = state.lists.get(&(p, C::LOCATION_EXTRA)).map_or(0, Vec::len);
        let extra_up: Vec<CardInstance> =
            extra_all.into_iter().filter(|c| c.seen == "public").collect();
        let hand_count = state.lists.get(&(p, C::LOCATION_HAND)).map_or(0, Vec::len);
        let hand = if p == me {
            list_instances(ctx, state, me, p, C::LOCATION_HAND)
        } else {
            opponent_hand(ctx, state, me, hand_count)
        };
        players.push(json!({
            "seat": p,
            "monsters": monsters,
            "monster_count": monsters.len(),
            "spells": spells,
            "spell_count": spells.len(),
            "hand": {"count": hand_count, "cards": hand},
            "grave": grave,
            "banished": banished,
            "extra": {"count": extra_count, "face_up": extra_up},
            "deck_count": state.deck_count[p as usize],
        }));
    }
    let chain: Vec<Value> = state
        .chain
        .iter()
        .enumerate()
        .map(|(i, ch)| {
            let card = CardState {
                controller: ch.controller as u32,
                location: ch.location as u32,
                sequence: ch.sequence,
                code: ch.code,
                position: ch.position,
                ..Default::default()
            };
            json!({"link": i + 1, "card": instance_of(ctx, me, &card, None)})
        })
        .collect();
    let mut continuous = Vec::new();
    for p in 0..2u32 {
        for (loc, kind) in [(C::LOCATION_MZONE, "monster"), (C::LOCATION_SZONE, "spell_trap")] {
            if let Some(cards) = state.slots.get(&(p, loc)) {
                for c in cards.iter().flatten() {
                    if c.code == 0 || c.position & C::POS_FACEUP == 0 {
                        continue;
                    }
                    let inst = if loc == C::LOCATION_MZONE {
                        monster_instance(ctx, me, c)
                    } else {
                        instance_of(ctx, me, c, Some(spell_zone(c.sequence)))
                    };
                    let text = ctx.texts.effect_text(c.code);
                    continuous.push(json!({
                        "seat": p,
                        "zone": kind,
                        "sequence": c.sequence,
                        "card": inst,
                        "text": text,
                        "text_source": if text.is_empty() { "missing" } else { "db" },
                    }));
                }
            }
        }
    }
    json!({
        "record": rec.id,
        "seat": seat,
        "step": {
            "kind": point.kind,
            "k": point.k,
            "turn": point.turn,
            "note": point.note,
            "note_msg": point.note_msg,
            "note_args": point.note_args,
            "limit": point.limit,
        },
        "turn": state.turn.max(1),
        "phase": state.phase,
        "phase_name": phase_name(state.phase as i64),
        "turn_player": state.turn_player,
        "first_player": state.first_player,
        "lp": [state.lp[0], state.lp[1]],
        "chain": chain,
        "players": players,
        "continuous": continuous,
    })
}

/// Codes the seat can identify among the opponent's cards in one state (public cards plus remembered
/// hand cards), with multiplicity. `seen_so_far` takes the maximum over the game so far.
fn visible_opponent(state: &StreamState<'_>, seat: u32) -> BTreeMap<u32, i64> {
    let opp = 1 - seat;
    let mut out: BTreeMap<u32, i64> = BTreeMap::new();
    for loc in [
        C::LOCATION_MZONE,
        C::LOCATION_SZONE,
        C::LOCATION_GRAVE,
        C::LOCATION_REMOVED,
        C::LOCATION_EXTRA,
    ] {
        for c in state.query_location(opp, loc).into_iter().flatten() {
            if c.code != 0 && is_public(&c) {
                *out.entry(c.code).or_insert(0) += 1;
            }
        }
    }
    let p = opp as usize;
    for i in 0..state.memory.codes[p].len() {
        if state.memory.known[p].get(i).copied().unwrap_or(false)
            && state.memory.slot[p].get(i).copied().unwrap_or(false)
        {
            let code = state.memory.codes[p][i];
            if code != 0 {
                *out.entry(code).or_insert(0) += 1;
            }
        }
    }
    for code in state.memory.floating(p) {
        if code != 0 {
            *out.entry(code).or_insert(0) += 1;
        }
    }
    out
}

fn revealing_message(t: u32) -> bool {
    matches!(
        t,
        C::MSG_MOVE
            | C::MSG_DRAW
            | C::MSG_CONFIRM_CARDS
            | C::MSG_POS_CHANGE
            | C::MSG_SHUFFLE_HAND
            | C::MSG_SWAP
            | C::MSG_REMOVE_CARDS
            | C::MSG_SWAP_GRAVE_DECK
            | C::MSG_SHUFFLE_DECK
            | C::MSG_REVERSE_DECK
            | C::MSG_CHAINING
    )
}

/// `belief <record> --seat S <step>`: what S knows of the opponent's hand (`HandMemory`: known slots,
/// floating codes, maybe codes) and every opponent card it has seen so far. Never the opponent's deck.
pub fn belief(rec: &Record, seat: i64, step: Step, ctx: &Ctx) -> Result<Value, String> {
    let (state, point, messages) = state_and_feed(rec, seat, step, ctx)?;
    let me = seat as u32;
    let opp = (1 - me) as usize;
    let count = state.lists.get(&((1 - me), C::LOCATION_HAND)).map_or(0, Vec::len);
    let mut slots = Vec::new();
    let mut known = 0usize;
    for i in 0..count {
        let is_known = state.memory.known[opp].get(i).copied().unwrap_or(false)
            && state.memory.slot[opp].get(i).copied().unwrap_or(false);
        let code = if is_known {
            state.memory.codes[opp].get(i).copied().unwrap_or(0)
        } else {
            0
        };
        if code != 0 {
            known += 1;
        }
        let name = if code == 0 {
            Value::Null
        } else {
            let n = ctx.texts.name(code);
            if n.is_empty() { Value::Null } else { json!(n) }
        };
        slots.push(json!({
            "sequence": i,
            "knowledge": if code != 0 { "known" } else { "unknown" },
            "code": if code != 0 { json!(code) } else { Value::Null },
            "name": name,
        }));
    }
    let floating: Vec<Value> = state
        .memory
        .floating(opp)
        .into_iter()
        .filter(|code| *code != 0)
        .map(|code| {
            let n = ctx.texts.name(code);
            json!({"code": code, "name": if n.is_empty() { Value::Null } else { json!(n) }})
        })
        .collect();
    let maybe: Vec<Value> = state
        .memory
        .maybe_codes(opp)
        .into_iter()
        .filter(|code| *code != 0)
        .map(|code| {
            let n = ctx.texts.name(code);
            json!({"code": code, "name": if n.is_empty() { Value::Null } else { json!(n) }})
        })
        .collect();

    // Every opponent card the seat has identified at any moment so far, by the largest number of copies
    // visible at once (a card that left a public place is still something the seat saw).
    let deck = deck_of(rec, me)?;
    let mut seen_state = StreamState::new(&deck.main, &deck.extra, &ctx.cards, me);
    let mut seen: BTreeMap<u32, i64> = BTreeMap::new();
    let update = |st: &StreamState<'_>, seen: &mut BTreeMap<u32, i64>| {
        for (code, n) in visible_opponent(st, me) {
            let e = seen.entry(code).or_insert(0);
            *e = (*e).max(n);
        }
    };
    update(&seen_state, &mut seen);
    for (i, msg) in messages.iter().take(point.limit).enumerate() {
        if msg.is_empty() {
            continue;
        }
        seen_state.feed(msg).map_err(|e| format!("message {i}: {e}"))?;
        if revealing_message(msg[0] as u32) {
            update(&seen_state, &mut seen);
        }
    }
    let seen_so_far: Vec<Value> = seen
        .into_iter()
        .map(|(code, n)| {
            let name = ctx.texts.name(code);
            json!({
                "code": code,
                "name": if name.is_empty() { Value::Null } else { json!(name) },
                "count": n,
            })
        })
        .collect();

    Ok(json!({
        "record": rec.id,
        "seat": seat,
        "step": {
            "kind": point.kind,
            "k": point.k,
            "turn": point.turn,
            "note": point.note,
            "note_msg": point.note_msg,
            "note_args": point.note_args,
            "limit": point.limit,
        },
        "opponent_hand": {
            "count": count,
            "known_slots": known,
            "unknown_slots": count.saturating_sub(known),
            "slots": slots,
            "floating": floating,
            "maybe": maybe,
        },
        "seen_so_far": seen_so_far,
        "not_known": "the opponent's deck list (only cards this seat saw are listed)",
    }))
}

/// Every code the seat's stream ever showed it (`identify --seat`'s "cards S saw"), as `(code, count)`.
pub fn seen_counts(rec: &Record, seat: i64, ctx: &Ctx) -> Result<BTreeMap<u32, i64>, String> {
    let mut out: BTreeMap<u32, i64> = BTreeMap::new();
    for code in seen_codes(rec, seat, ctx)? {
        *out.entry(code).or_insert(0) += 1;
    }
    Ok(out)
}

// ------------------------------------------------------------------ V metrics

/// The turn-1 player from the stored table (the `tp` of the first turn-1 decision).
fn first_turn_player(rec: &Record) -> Option<i64> {
    rec.table.iter().find(|r| r.turn == 1).map(|r| r.tp)
}

/// A card instance the way the opponent of its controller sees it: a face-down or private card keeps its
/// place but loses its code and name (§2: hidden cards never carry a code).
fn as_the_opponent_sees_it(card: &Value) -> Value {
    if card.get("seen").and_then(Value::as_str) == Some("public") {
        return card.clone();
    }
    let mut out = serde_json::Map::new();
    for key in ["controller", "location", "sequence", "position", "zone"] {
        if let Some(v) = card.get(key) {
            out.insert(key.to_string(), v.clone());
        }
    }
    out.insert("seen".to_string(), json!("hidden"));
    Value::Object(out)
}

/// `t1_end_board`: at the end of turn 1, the turn-1 player's field as the opponent sees it, plus hand, GY
/// and banished counts (`analysis-v1.md` §3). Read through [`board`] at `--turn 1 --end`; when the viewer
/// is the turn-1 player, only public instances keep their code (their face-down cards are hidden to the
/// opponent).
pub fn t1_end_board(rec: &Record, seat: i64, ctx: &Ctx) -> Result<Value, String> {
    if !(0..2).contains(&seat) {
        return Err(format!("seat {seat} is not 0 or 1"));
    }
    let Some(tp) = first_turn_player(rec) else {
        return Err("no turn-1 decision rows in this record; the turn-1 end board cannot be read".into());
    };
    let board = board(rec, seat, Step::TurnEnd(1), ctx)?;
    let player = board["players"]
        .as_array()
        .and_then(|a| a.get(tp as usize))
        .ok_or_else(|| format!("the board has no entry for the turn-1 player (seat {tp})"))?;
    let instances = |key: &str| -> Vec<Value> {
        player[key]
            .as_array()
            .map(|a| a.iter().map(as_the_opponent_sees_it).collect())
            .unwrap_or_default()
    };
    let monsters = instances("monsters");
    let spells = instances("spells");
    let len = |key: &str| player[key].as_array().map_or(0, Vec::len);
    let last_step = rec
        .table
        .iter()
        .rev()
        .find(|r| r.turn == 1 && r.seat == tp)
        .map(Row::step_id);
    Ok(json!({
        "turn_player": tp,
        "viewer": seat,
        "step": {
            "turn": 1,
            "kind": "turn_end",
            "note": "after turn 1's last message",
            "note_msg": "ask.analysis.step.turn_end",
            "note_args": {"turn": 1},
        },
        "last_step": last_step,
        "monsters": monsters,
        "monster_count": len("monsters"),
        "spells": spells,
        "spell_count": len("spells"),
        "hand_count": player["hand"]["count"],
        "grave_count": len("grave"),
        "banished_count": len("banished"),
        "note": format!(
            "the turn-1 player's field as seat {seat} sees it; a card that is not public has no code"
        ),
        "note_msg": "ask.analysis.board_note",
        "note_args": {"seat": seat},
    }))
}

/// `lp_lost_own_turn`: per seat and turn, the LP the turn player lost during their own turn, each loss with
/// the step it belongs to, the before/after LP, its source when the message names one, and the timeline's
/// own text (which says "the message names no source" when it does not; `analysis-v1.md` §3, g21).
pub fn lp_lost_own_turn(rec: &Record, seat: i64, ctx: &Ctx) -> Result<Value, String> {
    let turns = timeline(rec, seat, ctx)?;
    let mut by_seat: [Vec<Value>; 2] = [Vec::new(), Vec::new()];
    for turn in &turns {
        let tp = turn.turn_player;
        if !(0..2).contains(&tp) {
            return Err(format!("turn {} has no turn player; fix the record", turn.turn));
        }
        let idx = tp as usize;
        let mut prev = turn.lp_start[idx];
        let mut lost = 0i64;
        let mut losses = Vec::new();
        for line in &turn.lines {
            let Some(lp) = line.lp else {
                continue;
            };
            let now = lp[idx];
            if line.player == Some(tp) && now < prev {
                let amount = prev - now;
                lost += amount;
                losses.push(json!({
                    "step": line.step,
                    "amount": amount,
                    "before": prev,
                    "after": now,
                    "source": line.cards.first(),
                    "text": line.text,
                    "msg": line.msg,
                    "args": line.args,
                }));
            }
            prev = now;
        }
        by_seat[idx].push(json!({
            "turn": turn.turn,
            "turn_player": tp,
            "lost": lost,
            "losses": losses,
        }));
    }
    Ok(json!({
        "viewer": seat,
        "by_seat": by_seat,
        "note": "a source is named only when the damage message carries one",
        "note_msg": "ask.analysis.lp_source_note",
        "note_args": {},
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `key \t args \t en` rows; `tests/js/i18n_parity.test.mjs` asserts `t(key, args) === en`.
    type Cases = Vec<(String, String, String)>;

    fn record(cases: &mut Cases, key: &str, args: Map<String, Value>, en: &str) {
        cases.push((key.to_string(), Value::Object(args).to_string(), en.to_string()));
    }

    fn record_text(cases: &mut Cases, text: &Text, en: &str) {
        record(cases, text.msg, text.args.clone(), en);
    }

    fn record_line(cases: &mut Cases, line: &Line) {
        if let (Some(msg), Some(args)) = (line.msg, line.args.clone()) {
            record(cases, msg, args, &line.text);
        }
    }

    /// A card the seat can see; no name, so the English is the crate's `#<code>` fallback (the TSV's resolver).
    fn seen(code: u32) -> CardMention {
        CardMention {
            seen: "public".into(),
            controller: Some(0),
            location: Some(C::LOCATION_MZONE),
            sequence: Some(0),
            position: Some(1),
            code: Some(code),
            name: None,
        }
    }

    fn line(kind: &str, text: String, msg: Text) -> Line {
        say(Line { kind: kind.into(), text, ..Default::default() }, msg)
    }

    /// The synthetic frames the crate can produce, with the same args `timeline`/`turn_summary` build.
    fn cases() -> Cases {
        let mut c: Cases = Vec::new();
        let card = seen(100);
        let target = seen(200);
        let hidden = CardMention::hidden();
        for (key, card, en) in [
            ("ask.analysis.line.summon", &card, "summons #100"),
            ("ask.analysis.line.summon", &hidden, "summons a hidden card"),
            ("ask.analysis.line.spsummon", &card, "special summons #100"),
            ("ask.analysis.line.flipsummon", &card, "flip summons #100"),
            ("ask.analysis.line.activate", &card, "activates #100 (chain 1)"),
            ("ask.analysis.line.activate", &hidden, "activates a hidden card (chain 1)"),
        ] {
            let msg = if key == "ask.analysis.line.activate" {
                Text::new(key).card(card_code(card)).int("link", 1)
            } else {
                Text::new(key).card(card_code(card))
            };
            record_line(&mut c, &line("summon", en.into(), msg));
        }
        record_line(
            &mut c,
            &line("set", "sets #100".into(), Text::new("ask.analysis.line.set").card(100)),
        );
        record_line(
            &mut c,
            &line("set", "sets a set card".into(), Text::new("ask.analysis.line.set").card(0)),
        );
        record_line(
            &mut c,
            &line("chain", "chain link 2 resolves".into(), Text::new("ask.analysis.line.chain_resolve").int("link", 2)),
        );
        for (target, en) in [(&target, "#100 attacks #200"), (&hidden, "#100 attacks a hidden card")] {
            record_line(
                &mut c,
                &line(
                    "attack",
                    en.into(),
                    Text::new("ask.analysis.line.attack").card(100).arg("target", json!(card_code(target))),
                ),
            );
        }
        record_line(
            &mut c,
            &line("attack", "a hidden card attacks #200".into(), Text::new("ask.analysis.line.attack").card(0).arg("target", json!(200))),
        );
        let damage = Text::new("ask.analysis.line.damage").int("n", 1200).int("seat", 1);
        record_line(&mut c, &line("damage", "1200 damage to seat 1".into(), damage.clone()));
        record_line(
            &mut c,
            &line("damage", "1200 damage to seat 1 from #200".into(), Text::new("ask.analysis.line.damage_from").int("n", 1200).int("seat", 1).card(200)),
        );
        record_line(
            &mut c,
            &line("lp", "seat 0 pays 500 LP".into(), Text::new("ask.analysis.line.pays").int("seat", 0).int("n", 500)),
        );
        record_line(
            &mut c,
            &line("lp", "seat 1 recovers 500 LP".into(), Text::new("ask.analysis.line.recovers").int("seat", 1).int("n", 500)),
        );
        record_line(
            &mut c,
            &line("damage", "1200 damage to seat 1 (the message names no source)".into(), Text::new("ask.analysis.line.no_source").message("said", &damage)),
        );
        let pays = Text::new("ask.analysis.line.pays").int("seat", 0).int("n", 500);
        record(
            &mut c,
            "ask.analysis.line.no_source",
            json!({"said": pays.to_json()}).as_object().unwrap().clone(),
            "seat 0 pays 500 LP (the message names no source)",
        );
        record_line(
            &mut c,
            &line(
                "damage",
                "1200 damage to seat 1 (the message names no source; it happened while #200 was resolving or had just been used)".into(),
                Text::new("ask.analysis.line.no_source_while").message("said", &damage).card(200),
            ),
        );
        record_line(
            &mut c,
            &line("lp", "seat 0 LP becomes 6800".into(), Text::new("ask.analysis.line.lp_becomes").int("seat", 0).int("lp", 6800)),
        );
        record_line(
            &mut c,
            &line("draw", "seat 0 draws 1".into(), Text::new("ask.analysis.line.draws").int("seat", 0).int("n", 1)),
        );
        record_line(
            &mut c,
            &line("draw", "seat 1 draws 2 (codes hidden)".into(), Text::new("ask.analysis.line.draws_hidden").int("seat", 1).int("n", 2)),
        );
        record_line(
            &mut c,
            &line("end", "seat 1 wins".into(), Text::new("ask.analysis.line.wins").int("seat", 1)),
        );
        record_line(
            &mut c,
            &line("decision", "decides: own_main (3 options), picks -".into(), Text::new("ask.analysis.decide").string("window", "own_main").int("n", 3).string("picks", "-")),
        );
        record_line(
            &mut c,
            &line("decision", "decides: own_main (3 options), picks activate #100 + summon #200".into(), Text::new("ask.analysis.decide").string("window", "own_main").int("n", 3).string("picks", "activate #100 + summon #200")),
        );

        // The summary parts (`turn_summary`), joined by the client: each part is a whole phrase.
        fn record_list(c: &mut Cases, key: &'static str, names: &[(&str, u32)], en: &str) {
            let list: Vec<(String, u32)> = names.iter().map(|(n, code)| ((*n).to_string(), *code)).collect();
            let msg = summary_list_args(Text::new(key), &list);
            record(c, msg.msg, msg.args, en);
        }
        record_list(
            &mut c,
            "ask.analysis.summary.summoned",
            &[("#100", 100), ("#200", 200)],
            "summoned #100, #200",
        );
        record_list(
            &mut c,
            "ask.analysis.summary.summoned",
            &[("#100", 100), ("#200", 200), ("#300", 300), ("#400", 400)],
            "summoned #100, #200, #300 +1 more",
        );
        record_list(&mut c, "ask.analysis.summary.activated", &[("#100", 100)], "activated #100");
        record(&mut c, "ask.analysis.summary.set", json!({"n": 1}).as_object().unwrap().clone(), "set 1 card");
        record(&mut c, "ask.analysis.summary.set", json!({"n": 2}).as_object().unwrap().clone(), "set 2 cards");
        record(&mut c, "ask.analysis.summary.attacked", json!({"n": 1}).as_object().unwrap().clone(), "attacked 1 time");
        record(&mut c, "ask.analysis.summary.damage", json!({"n": 2800}).as_object().unwrap().clone(), "dealt 2800 damage");
        let unseen = Text::new("ask.analysis.summary.unseen").int("n", 2);
        record_text(&mut c, &unseen, "2 unseen cards");
        record(&mut c, "ask.analysis.summary.none", Map::new(), "No public plays.");
        for (other, names, hidden, en) in [
            ("you", vec![], 1i64, "you answered with 1 unseen card"),
            ("opponent", vec![("#100", 100u32)], 0, "opponent answered with #100"),
            ("you", vec![("#100", 100u32), ("#200", 200)], 2, "you answered with #100, #200, 2 unseen cards"),
        ] {
            let list: Vec<(String, u32)> = names.iter().map(|(n, code)| ((*n).to_string(), *code)).collect();
            let msg = summary_list_args(Text::new("ask.analysis.summary.answered"), &list)
                .string("other", other)
                .arg("has", json!(i64::from(!list.is_empty())))
                .int("hidden", hidden);
            let msg = if hidden > 0 {
                msg.message("unseen", &Text::new("ask.analysis.summary.unseen").int("n", hidden))
            } else {
                msg
            };
            record(&mut c, msg.msg, msg.args, en);
        }

        record(&mut c, "ask.analysis.board_note", json!({"seat": 0}).as_object().unwrap().clone(), "the turn-1 player's field as seat 0 sees it; a card that is not public has no code");
        record(&mut c, "ask.analysis.lp_source_note", Map::new(), "a source is named only when the damage message carries one");
        record(&mut c, "ask.analysis.step.response", json!({"k": 3}).as_object().unwrap().clone(), "at response 3");
        record(&mut c, "ask.analysis.step.turn_start", json!({"turn": 2}).as_object().unwrap().clone(), "before the first decision of turn 2");
        record(&mut c, "ask.analysis.step.turn_end", json!({"turn": 2}).as_object().unwrap().clone(), "after turn 2's last message");
        record(&mut c, "ask.analysis.criterion.1", Map::new(), "every activation window on the opponent's turn was used");
        record(&mut c, "ask.analysis.criterion.2", Map::new(), "the last activation was followed by a chain window that offered no activation");
        record(&mut c, "ask.analysis.criterion.3", json!({"prev": 8000, "now": 6800}).as_object().unwrap().clone(), "first own-turn LP loss (8000 -> 6800)");
        record(&mut c, "ask.analysis.criterion.4", Map::new(), "the main phase ended while a summon or a hand activation was legal");
        record(&mut c, "ask.analysis.criterion.5", Map::new(), "the decision is shown, not judged");
        c
    }

    /// The `ask.analysis.*` key literals in the crate's source, so a key added to a producer is never missed.
    fn literal_keys(source: &str) -> std::collections::BTreeSet<String> {
        let mut out = std::collections::BTreeSet::new();
        let mut rest = source;
        while let Some(i) = rest.find("\"ask.analysis.") {
            let tail = &rest[i + 1..];
            if let Some(j) = tail.find('"') {
                let key = &tail[..j];
                if !key.ends_with('.') {
                    out.insert(key.to_string());
                }
            }
            rest = &rest[i + 14..];
        }
        out
    }

    #[test]
    fn dump_analysis_cases() {
        let cases = cases();
        let mut seen: std::collections::BTreeMap<(String, String), String> = std::collections::BTreeMap::new();
        for (key, args, en) in &cases {
            if let Some(previous) = seen.insert((key.clone(), args.clone()), en.clone()) {
                assert_eq!(&previous, en, "{key} with {args} renders two English strings");
            }
        }
        let mut rows = cases.clone();
        rows.sort();
        rows.dedup();
        let dumped: std::collections::BTreeSet<String> = rows.iter().map(|r| r.0.clone()).collect();
        let mut expected: std::collections::BTreeSet<String> =
            KEYS.iter().chain(crate::metrics::KEYS.iter()).map(|k| k.to_string()).collect();
        let missing: Vec<&String> = expected.iter().filter(|k| !dumped.contains(*k)).collect();
        assert!(missing.is_empty(), "keys with no dump case: {missing:?}");
        for key in &dumped {
            assert!(expected.remove(key), "dumped a key outside the interface: {key}");
        }
        assert!(expected.is_empty(), "interface keys not dumped: {expected:?}");

        let mut out = String::from("key\targs\ten\n");
        for (key, args, en) in &rows {
            out.push_str(&format!("{key}\t{args}\t{en}\n"));
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../config/i18n/analysis_cases.tsv");
        std::fs::write(&path, out).expect("write config/i18n/analysis_cases.tsv");
    }

    #[test]
    fn every_emitted_key_exists_in_the_english_catalog() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../web/i18n/en/ask.json");
        let text = std::fs::read_to_string(&path).expect("read web/i18n/en/ask.json");
        let catalog: Value = serde_json::from_str(&text).expect("parse ask.json");
        let map = catalog.as_object().expect("ask.json is an object");
        let mut emitted = literal_keys(include_str!("view.rs"));
        emitted.extend(literal_keys(include_str!("metrics.rs")));
        for key in &emitted {
            assert!(map.contains_key(key), "web/i18n/en/ask.json lacks {key}");
        }
        // The key list is exactly what the source writes (a stale entry is as wrong as a missing one).
        let mut listed: std::collections::BTreeSet<String> =
            KEYS.iter().chain(crate::metrics::KEYS.iter()).map(|k| k.to_string()).collect();
        for key in &listed {
            assert!(emitted.contains(key), "KEYS lists {key} but no producer writes it");
        }
        listed.extend(emitted);
        for key in &listed {
            assert!(map.contains_key(key), "web/i18n/en/ask.json lacks {key}");
        }
    }
}

