//! The saved online-room duel (`kind:"seat"`): one viewer's filtered stream folded into the play screen's frames and
//! the text export (plan `2026-12-11-online-rooms.md` §8.2, gate G7).
//!
//! `replay::open` replays a `full` record through the engine. A seat record has neither the engine's seed state nor the
//! app's option picks (`responses[].opt` is null by design), but it stores exactly the messages its viewer received, so
//! `decklight_analysis::view::seat_feed` is the one source: the same `StreamSource` the analysis tools fold, driven
//! through the same `build_view` / `build_events` / `build_cues` / `build_prompt` the live screen uses. Watch, the game
//! page and text export take the frames/turn log from here, so the web UI gets one shape and never asks for the kind.

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use decklight_analysis::view;
use decklight_analysis::Record as AnalysisRecord;
use decklight_core::constants as C;
use decklight_view::stream::StreamSource;
use decklight_view::DuelStats;

use crate::i18n;
use crate::server::App;

use super::replay::{self, event_line, TurnLog, QUIET};

/// The response inversion budget (`view.rs` `SEARCH_BUDGET`): the same one the analysis paths use, so a decision the
/// table can rebuild is a decision Watch can show.
const SEARCH_BUDGET: i64 = 1_000_000;

/// A saved online duel, opened from one viewer's seat stream.
pub(super) struct SeatGame {
    pub(super) id: String,
    pub(super) rec: Value,
    pub(super) me: i32,
    pub(super) turns: Vec<TurnLog>,
    pub(super) final_lp: (i64, i64),
    pub(super) last_turn: i32,
    /// Play-screen `state` frames, one per response of the viewer plus the end board (built when the caller asks).
    pub(super) frames: Vec<Value>,
    /// The first player: the record's `first`, else the stream's own start message.
    first: Option<i64>,
    /// (turn, 1-based decision number) for every decision with more than one option, in game order.
    multi: Vec<(i32, usize)>,
}

impl SeatGame {
    /// Fold the record's seat stream once. `want_frames` builds the play-screen frames (Watch); the page and the text
    /// export only need the header and the turn log and pass false. `reveal` is Watch's opponent-hand switch.
    pub(super) fn open(
        app: &App,
        rec: Value,
        typed: AnalysisRecord,
        cancel: &AtomicBool,
        want_frames: bool,
        reveal: bool,
    ) -> Result<SeatGame, String> {
        let id = rec["id"].as_str().unwrap_or("seat").to_string();
        let seat = super::analysis::seat_of(app, &typed);
        if seat < 0 {
            return Err("that game has no seat of yours (bot against bot); pick one of your games from the list".into());
        }
        let seat = seat as i32;
        let deck = view::deck_of(&typed, seat as u32)?;
        let feed = view::seat_feed(&typed, seat as u32, app.analysis)?;
        let names = [
            rec["decks"][0]["name"].as_str().map(str::to_string).unwrap_or_else(|| i18n::export_fallbacks("you").text),
            i18n::export_fallbacks("them").text,
        ];
        let mut src: Option<StreamSource<'_>> = None;
        let mut turns: Vec<TurnLog> = Vec::new();
        let mut pending: Vec<Value> = Vec::new();
        let mut frames: Vec<Value> = Vec::new();
        let (mut seen, mut cue_sent) = (0usize, 0usize);
        let mut stats = DuelStats::new(seat, 8000);
        let mut answer = 0usize;
        let mut multi: Vec<(i32, usize)> = Vec::new();
        let mut prev_turn = -1i32;
        let mut max_turn = 0i32;

        'messages: for (mi, msg) in feed.messages.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            if msg.is_empty() {
                continue;
            }
            if msg[0] as u32 == C::MSG_START {
                let mut s = StreamSource::new(
                    &deck.main,
                    &deck.extra,
                    &app.analysis.cards,
                    seat as u32,
                    &app.analysis.engine,
                );
                s.feed(msg).map_err(|e| format!("message {mi} (start): {e}"))?;
                src = Some(s);
                continue;
            }
            let Some(s) = src.as_mut() else { continue };
            s.feed(msg).map_err(|e| format!("message {mi}: {e}"))?;
            max_turn = max_turn.max(s.state.turn);
            flush(app, s, seat, &mut seen, &mut turns, &mut pending);
            while s.needs_answer() {
                // A stream that stops before a response (kill, disconnect) opens up to its last decodable line
                // (plan §8.3-8.4): the recorded responses end there, so the fold does too.
                let Some(want) = feed.responses.get(answer) else { break 'messages };
                let k = answer;
                let turn = s.state.turn.max(1);
                let dec = s
                    .pending_decision()
                    .map_err(|e| format!("response {k}: {e}"))?
                    .ok_or_else(|| format!("response {k}: the stream has a pending select with no decision"))?;
                // A one-option select is answered with option 0 (the recorded bytes may be a cancel marker): the
                // same rule `seat_bounds` uses to walk a stored stream.
                let single = s.n_opts() == 1;
                let picks = if single {
                    vec![0i64]
                } else {
                    let mut budget = SEARCH_BUDGET;
                    decklight_analysis::match_path_public(&dec, want, 6, &mut budget)
                        .map_err(|e| format!("response {k}: {e}"))?
                        .ok_or_else(|| {
                            format!(
                                "response {k} of {} matches no option of this stream: the record cannot be shown",
                                feed.responses.len()
                            )
                        })?
                };
                if want_frames {
                    let (label, msg, args) = caption(app, s, seat, k, picks.first().copied().unwrap_or(0) as usize);
                    let view = app.ctx.build_view(&*s, seat, reveal);
                    let log: Vec<Value> = pending
                        .iter()
                        .filter(|e| !matches!(e["kind"].as_str().unwrap_or("").to_lowercase().as_str(), "select" | "position"))
                        .cloned()
                        .collect();
                    let played = pending.iter().any(|e| !QUIET.iter().any(|q| e["kind"] == *q));
                    let (cues, clen) = decklight_view::build_cues(&*s, &app.ctx, seat, cue_sent, reveal);
                    cue_sent = clen;
                    stats.feed_cues(&cues);
                    stats.note_view(Some(&view));
                    let caption = if k == 0 {
                        Value::Null
                    } else {
                        let mut c = json!({"actor": names[0], "text": label});
                        if let Some(m) = msg {
                            c["msg"] = m;
                            c["args"] = args;
                        }
                        c
                    };
                    frames.push(json!({"t": "state", "view": view, "prompt": null, "log": log, "cues": cues,
                        "stats": stats.stats_message(false), "thinking": null, "result": null, "caption": caption,
                        "names": names, "turn": turn, "choice": k, "stop": played || prev_turn != turn}));
                }
                prev_turn = turn;
                pending.clear();
                for &i in &picks {
                    if !s.needs_answer() {
                        break;
                    }
                    s.take(i as usize).map_err(|e| format!("response {k}: {e}"))?;
                }
                if !single {
                    multi.push((turn, multi.len() + 1));
                }
                answer += 1;
                flush(app, s, seat, &mut seen, &mut turns, &mut pending);
            }
        }
        let Some(s) = src.as_ref() else {
            return Err("this seat record has no start message: it cannot be shown".into());
        };
        flush(app, s, seat, &mut seen, &mut turns, &mut pending);
        max_turn = max_turn.max(s.state.turn).max(typed.result.turns as i32);
        let last_turn = turns.last().map_or(max_turn, |t| t.turn).max(max_turn).max(1);
        let final_lp = if seat == 0 {
            (s.state.lp[0], s.state.lp[1])
        } else {
            (s.state.lp[1], s.state.lp[0])
        };
        // The win message is not a history row (`StreamSource.feed` keeps it out of the log), so the turn it ends in
        // still needs its text line (the same header/turn shape a full record exports).
        if turns.last().is_none_or(|t| t.turn < last_turn) {
            turns.push(TurnLog {
                turn: last_turn,
                yours: s.state.turn_player == seat,
                lp: final_lp,
                events: Vec::new(),
            });
        }
        let first = typed.first.or(s.state.first_player.map(|v| v as i64));
        // The result frame: the stream's MSG_WIN when it has one, else the record's own (a surrender may not reach
        // the core's win message). An incomplete record has neither and keeps a plain end board.
        let winner = s
            .winner()
            .or_else(|| typed.result.winner.map(|w| w as i32))
            .filter(|w| (0..2).contains(w));
        if want_frames {
            let log: Vec<Value> = pending
                .iter()
                .filter(|e| !matches!(e["kind"].as_str().unwrap_or("").to_lowercase().as_str(), "select" | "position"))
                .cloned()
                .collect();
            let view = app.ctx.build_view(&*s, seat, reveal);
            let (cues, _) = decklight_view::build_cues(&*s, &app.ctx, seat, cue_sent, reveal);
            stats.feed_cues(&cues);
            stats.note_view(Some(&view));
            let (caption, result) = match winner {
                Some(w) => {
                    let who = names[if w == seat { 0 } else { 1 }].clone();
                    let how = if typed.end.as_ref().is_some_and(|e| e.kind == "surrender") {
                        "surrender"
                    } else {
                        "win"
                    };
                    (
                        json!({"actor": who, "text": i18n::caption_win().text, "msg": "view.caption.win", "args": {}}),
                        json!({"winner": who, "reason": how}),
                    )
                }
                None => (Value::Null, Value::Null),
            };
            frames.push(json!({"t": "state", "view": view, "prompt": null, "log": log, "cues": cues,
                "stats": stats.stats_message(false), "thinking": null, "result": result, "caption": caption,
                "names": names, "turn": last_turn, "choice": answer, "stop": true}));
        }
        let rec = rec;
        let me = seat;
        Ok(SeatGame { id, rec, me, turns, final_lp, last_turn, frames, first, multi })
    }

    /// The game header: the same keys as `Game::header`, with the opponent's deck name unknown in a seat record.
    pub(super) fn header(&self) -> Value {
        let you = self.rec["decks"][0]["name"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| i18n::export_fallbacks("you").text);
        let them = i18n::export_fallbacks("them").text;
        let first = self.first;
        let winner = self.rec["result"]["winner"].as_i64();
        let result = match winner {
            Some(w) if w == self.me as i64 => "you won",
            Some(_) => "you lost",
            None => "not decided",
        };
        let how = match self.rec["end"]["kind"].as_str() {
            Some("surrender") => Some("surrender"),
            Some("incomplete") => Some("incomplete"),
            Some("no_response" | "timeout") => Some("disconnect"),
            _ => None,
        };
        let mut out = json!({
            "id": self.id,
            "when": self.rec["created"],
            "mode": self.rec["mode"],
            "your_deck": you,
            "opponent_deck": them,
            "opponent": self.rec["seats"][(1 - self.me) as usize]["type"],
            "you_went": match first {
                Some(f) if f == self.me as i64 => "first",
                Some(_) => "second",
                None => "unknown",
            },
            "result": result,
            "ended_by": how,
            "turns": self.rec["result"]["turns"],
            "final_lp": {"you": self.final_lp.0, "opponent": self.final_lp.1},
            "your_decisions": self.multi.len(),
        });
        // A capability, not the record's kind: the page and the Export sheet read it (the .yrpX file needs a full
        // record, plan §8.2), so the screens never branch on "seat".
        out["seat"] = json!(true);
        out
    }

    pub(super) fn summary(&self) -> Value {
        let turns: Vec<Value> = self
            .turns
            .iter()
            .map(|t| {
                let n = t.events.len();
                let mut events: Vec<Value> = t.events.iter().take(replay::EVENTS_PER_TURN).map(|s| json!(s)).collect();
                if n > replay::EVENTS_PER_TURN {
                    events.push(json!(format!(
                        "... {} more (replay with turn {} shows all)",
                        n - replay::EVENTS_PER_TURN,
                        t.turn
                    )));
                }
                json!({
                    "turn": t.turn,
                    "player": if t.yours { "you" } else { "opponent" },
                    "lp_at_start": [t.lp.0, t.lp.1],
                    "events": events,
                    "your_decisions": self.decision_numbers(t.turn),
                })
            })
            .collect();
        let mut out = self.header();
        out["log"] = json!(turns);
        out
    }

    /// Life points (you, opponent) at the start of each turn, then at the end (the list's sparkline).
    pub(super) fn lp_series(&self) -> Vec<[i64; 2]> {
        let mut v: Vec<[i64; 2]> = self.turns.iter().map(|t| [t.lp.0, t.lp.1]).collect();
        v.push([self.final_lp.0, self.final_lp.1]);
        v
    }

    fn decision_numbers(&self, turn: i32) -> Option<String> {
        let ks: Vec<usize> = self.multi.iter().filter(|(t, _)| *t == turn).map(|(_, n)| *n).collect();
        match ks[..] {
            [] => None,
            [a] => Some(a.to_string()),
            _ => Some(format!("{}-{}", ks[0], ks[ks.len() - 1])),
        }
    }
}

/// `games:watch` on a seat record: the frames already have the play screen's shape, so only the turn range is applied
/// here (the same validation and the same reply as a full record's).
pub(super) fn watch(args: &Value, s: &SeatGame) -> Result<Value, String> {
    let last = s.last_turn;
    let from = replay::whole_arg(args, "from_turn")?.map_or(1, |n| n as i32);
    let to = replay::whole_arg(args, "to_turn")?.map_or(last, |n| n as i32);
    if from > to {
        return Err(format!("from turn {from} is after to turn {to}: pick the turns again"));
    }
    if to > last {
        return Err(format!("the game has turns 1 to {last}; turn {to} is not one of them"));
    }
    let mut frames: Vec<Value> = s
        .frames
        .iter()
        .filter(|f| f["turn"].as_i64().is_some_and(|t| t >= from as i64 && t <= to as i64))
        .cloned()
        .collect();
    if frames.is_empty() {
        return Err(format!("turns {from} to {to} have no plays"));
    }
    // The side panel's stats ride on the range's last frame only (a whole game's are megabytes), as on a full record.
    let n = frames.len();
    for f in &mut frames[..n - 1] {
        f["stats"] = Value::Null;
    }
    Ok(replay::watch_result(&s.id, &s.header(), last, frames))
}

/// The caption of the choice taken at response `k`: the chosen option's label with its `{msg, args}` (C23), else the
/// fallback label of a single-option select. The same rule `watch` uses on a full record's replay.
fn caption(app: &App, s: &StreamSource<'_>, seat: i32, k: usize, pick: usize) -> (String, Option<Value>, Value) {
    if let Some((label, msg, args)) = app.ctx.build_prompt(s, seat, k as i64).and_then(|p| {
        let o = p["options"].as_array()?.iter().find(|o| o["index"].as_u64() == Some(pick as u64))?;
        Some((o["label"].as_str()?.to_string(), o.get("msg").cloned(), o.get("args").cloned().unwrap_or_else(|| json!({}))))
    }) {
        return (label, msg, args);
    }
    let fb = app.ctx.fallback_english(s, seat, pick);
    let (msg, args) = fb.msg.map_or((None, json!({})), |m| (Some(json!(m.msg)), Value::Object(m.args)));
    (fb.text, msg, args)
}

/// Put the events since `seen` into the turn log and the next frame's log buffer.
fn flush(
    app: &App,
    s: &StreamSource<'_>,
    seat: i32,
    seen: &mut usize,
    turns: &mut Vec<TurnLog>,
    pending: &mut Vec<Value>,
) {
    // One clone of the history rows per flush (the full `build_events` would clone them once and we would read the
    // length again); only the rows after `seen` become events.
    let rows = s.history_rows();
    if rows.len() <= *seen {
        return;
    }
    let events: Vec<Value> = rows[*seen..]
        .iter()
        .enumerate()
        .map(|(i, e)| app.ctx.event_from_row(*seen + i + 1, e, seat))
        .collect();
    *seen = rows.len();
    let turn = s.state.turn.max(1);
    if turns.last().is_none_or(|t| t.turn != turn) {
        // The stream's LP are in absolute seat order; the turn log and the export want (you, opponent).
        let (a, b) = (s.state.lp[0], s.state.lp[1]);
        turns.push(TurnLog {
            turn,
            yours: s.state.turn_player == seat,
            lp: if seat == 0 { (a, b) } else { (b, a) },
            events: Vec::new(),
        });
    }
    let log = turns.last_mut().expect("pushed above");
    for e in &events {
        if !QUIET.iter().any(|q| e["kind"] == *q) {
            log.events.push(event_line(e));
        }
    }
    pending.extend(events);
}
