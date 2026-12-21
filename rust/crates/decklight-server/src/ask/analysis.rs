//! The game-analysis Ask tools (`config/ask/tools.v1.json`): `board`, `belief`, `timeline`, `decisions`,
//! `game_metrics` and `key_turns` over a saved game, read from one seat's information set.
//!
//! Every tool is a thin read over `decklight_analysis` (`docs/design/analysis-v1.md` §2, `view.rs` and
//! `metrics.rs`): the seat is always the user's (the seat the user played; for an imported record its `viewer`),
//! the step id is the library's `(turn, seat, k)`, and a refusal from the library (a seat record asked for the
//! other seat, a MyCard record without views, a step out of range) reaches the model as its message plus the
//! action. Nothing here re-parses the game or re-derives a seat view.
//!
//! Results are `{summary, ref, block}`: `summary` is compact JSON (lists capped at `limits.rows_per_result` = 20; a
//! screen may pass `limit`, up to 2000, to show one turn whole, and `options_limit` (same range) to show every option
//! of one decision, while the model's default stays 20 for both), `ref` names the record, the seat and the step ids so
//! the model can follow up with `board`, and `block` is the address the app's screen will draw (step 3e-3).

use serde_json::{Value, json};

use super::Fail;
use crate::i18n;

use decklight_analysis::record::Record;
use decklight_analysis::{metrics, view};

use crate::server::App;

/// `limits.rows_per_result` in config/ask/tools.v1.json.
const ROWS: usize = 20;

/// The most rows a screen may ask for with `limit`. A turn longer than this cannot be shown whole; the refusal
/// names the cap so the screen can say so.
const MAX_ROWS: usize = 2000;

/// A list capped at `limit`, with a last string saying how many were left out.
fn capped_n(items: Vec<Value>, limit: usize) -> Value {
    let n = items.len();
    let mut out: Vec<Value> = items.into_iter().take(limit).collect();
    if n > limit {
        out.push(json!(format!("... {} more", n - limit)));
    }
    json!(out)
}

/// A list capped at [`ROWS`] (the model's default).
fn capped(items: Vec<Value>) -> Value {
    capped_n(items, ROWS)
}

/// `limit`: how many rows the caller wants, `ROWS` by default, at most [`MAX_ROWS`]. The screen passes a turn's own
/// count so a long turn is shown whole; the model's default stays [`ROWS`].
fn limit_arg(args: &Value) -> Result<usize, String> {
    limit_arg_named(args, "limit")
}

/// A count argument with the same rule as `limit`: a whole number of rows from 1 to [`MAX_ROWS`], [`ROWS`] when
/// absent. `options_limit` uses it to lift the per-decision option cap for a screen showing every option.
fn limit_arg_named(args: &Value, name: &str) -> Result<usize, String> {
    match args.get(name) {
        None | Some(Value::Null) => Ok(ROWS),
        Some(v) => super::host::whole(v)
            .filter(|n| (1..=MAX_ROWS as u64).contains(n))
            .map(|n| n as usize)
            .ok_or_else(|| format!("`{name}` must be a whole number of rows from 1 to {MAX_ROWS}, got {v}")),
    }
}

/// The same cap, applied recursively to every array: a library value is bounded before it reaches the model.
fn compact(v: &Value) -> Value {
    match v {
        Value::Array(a) => {
            let mut out: Vec<Value> = a.iter().take(ROWS).map(compact).collect();
            if a.len() > ROWS {
                out.push(json!(format!("... {} more", a.len() - ROWS)));
            }
            json!(out)
        }
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| (k.clone(), compact(x))).collect()),
        other => other.clone(),
    }
}

/// The record of game `id` (as `replay` takes it) and the user's seat in it.
pub(super) fn open(app: &App, id: &str) -> Result<(Record, i64), Fail> {
    let path = super::replay::record_path(app, id).map_err(super::replay::path_failure)?;
    let rec = Record::load(&path).map_err(|e| Fail::from(format!("cannot read the saved game: {e}")))?;
    let seat = seat_of(app, &rec);
    if seat < 0 {
        return Err(Fail::from("that game has no seat of yours (bot against bot); pick one of your games from the list"));
    }
    Ok((rec, seat))
}

/// The seat the record is read from: a seat record's viewer, a sample game's sample player, else this install's
/// seat (the same rule `replay` uses, so every tool and every screen read one view).
pub(super) fn seat_of(app: &App, rec: &Record) -> i64 {
    if let Some(v) = rec.viewer {
        return v;
    }
    if rec.raw["sample"] == true {
        super::replay::sample_seat(&rec.raw)
    } else {
        app.records.my_seat(&rec.raw)
    }
}

/// The step a reading is taken at: `step` (a response index, the `k` of a step id) or `turn` + `when`
/// (`start` before the seat's first decision, `end` after the turn's last message).
fn step_arg(args: &Value) -> Result<view::Step, String> {
    let step = args.get("step").filter(|v| !v.is_null());
    let turn = args.get("turn").filter(|v| !v.is_null());
    let when = args.get("when").and_then(Value::as_str).unwrap_or("start");
    match (step, turn) {
        (Some(_), Some(_)) => Err("give `step` or `turn`, not both".to_string()),
        (Some(v), None) => {
            let k = super::host::whole(v)
                .filter(|n| *n <= i64::MAX as u64)
                .ok_or_else(|| format!("`step` must be the whole `k` of a step id from decisions or key_turns, got {v}"))?;
            Ok(view::Step::K(k as i64))
        }
        (None, Some(v)) => {
            let t = super::host::whole(v)
                .filter(|n| (1..=i64::MAX as u64).contains(n))
                .ok_or_else(|| format!("`turn` must be a whole turn number from 1, got {v}"))? as i64;
            match when {
                "start" => Ok(view::Step::TurnStart(t)),
                "end" => Ok(view::Step::TurnEnd(t)),
                other => Err(format!("`when` must be start or end, got {other:?}")),
            }
        }
        (None, None) => Err("give a step: `step` (a k from decisions or key_turns) or `turn` (+ `when`: start or end)".to_string()),
    }
}

/// The unknown-argument check every tool runs first: a misspelled argument is refused, never ignored.
fn only(args: &Value, known: &[&str], tool: &str) -> Result<(), String> {
    if let Some(k) = args.as_object().and_then(|o| o.keys().find(|k| !known.contains(&k.as_str()))) {
        return Err(format!("unknown argument `{k}`; {tool} takes {}", known.join(", ")));
    }
    Ok(())
}

fn record_arg(args: &Value, tool: &str) -> Result<String, String> {
    super::replay::text_arg(args, "record")?.ok_or_else(|| {
        format!("`record` is required: a game id from replay's list (or \"last\"); {tool} reads one saved game")
    })
}

/// One step id as the model sees it.
fn step_json(id: &decklight_analysis::StepId) -> Value {
    json!({"turn": id.turn, "seat": id.seat, "k": id.k})
}

/// The seat's decision step ids, optionally limited to one turn (capped).
fn steps_of(rec: &Record, seat: i64, turn: Option<i64>) -> Value {
    let ids: Vec<Value> = rec
        .table
        .iter()
        .filter(|r| r.seat == seat && turn.is_none_or(|t| r.turn == t))
        .map(|r| step_json(&r.step_id()))
        .collect();
    capped(ids)
}

fn block(kind: &str, id: &str, seat: i64, extra: Value) -> Value {
    let mut b = json!({"kind": kind, "record": id, "seat": seat, "screen": "step 3e-3"});
    if let Some(e) = extra.as_object() {
        for (k, v) in e {
            b[k] = v.clone();
        }
    }
    b
}

/// One card as the summary shows it: its name when the seat can identify it, else what is visible of it, never a
/// code the seat has not seen. A known card keeps its code so a screen can open the app's card sheet; a hidden one
/// never carries a code or a name.
fn card_line(c: &Value) -> Value {
    let name = c["name"].as_str().filter(|_| c["code"].as_u64().is_some_and(|x| x != 0));
    let mut out = match name {
        Some(n) => json!({"name": n, "seen": c["seen"], "code": c["code"]}),
        None => json!({"hidden": true, "seen": c["seen"]}),
    };
    if let Some(zone) = c["zone"].as_str() {
        out["zone"] = json!(zone);
    }
    match name {
        Some(_) => {
            if let Some(n) = c["overlays"].as_u64().filter(|n| *n > 0) {
                out["overlays"] = json!(n);
            }
        }
        // A face-down card on the field: a spell or trap is set, a monster sits face-down (its identity is
        // unknown). A hidden card in a hand or deck has no position.
        None => {
            if let Some(z) = c["zone"].as_str()
                && matches!(z, "main_monster" | "extra_monster" | "spell_trap" | "field" | "pendulum")
            {
                let set = matches!(z, "spell_trap" | "field" | "pendulum");
                out["position"] = json!(if set { "set" } else { "face-down" });
            }
        }
    }
    out
}

fn card_list(v: &Value) -> Value {
    capped(v.as_array().into_iter().flatten().filter(|c| !c.is_null()).map(card_line).collect())
}

/// One player's side of the board, compact.
fn side(p: &Value, mine: bool) -> Value {
    let mut out = json!({
        "monsters": card_list(&p["monsters"]),
        "spells": card_list(&p["spells"]),
        "grave": card_list(&p["grave"]),
        "banished": card_list(&p["banished"]),
        "deck": p["deck_count"],
        "extra": p["extra"]["count"],
    });
    if mine {
        out["hand"] = card_list(&p["hand"]["cards"]);
    } else {
        // A count plus the slots: a card the seat knows carries its name, an unknown slot is hidden and has no code.
        out["hand"] = json!({"count": p["hand"]["count"], "cards": card_list(&p["hand"]["cards"])});
    }
    out
}

/// The `board` tool: the seat's board at a step, from the library's seat view.
pub fn board(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record", "step", "turn", "when"], "board")?;
    let id = record_arg(args, "board")?;
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let step = step_arg(args)?;
    let value = view::board(&rec, seat, step, app.analysis_ctx())?;
    let players = value["players"].as_array().cloned().unwrap_or_default();
    let mine = players.get(seat as usize).cloned().unwrap_or(Value::Null);
    let theirs = players.get((1 - seat) as usize).cloned().unwrap_or(Value::Null);
    let chain: Vec<Value> = value["chain"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|l| json!({"link": l["link"], "card": card_line(&l["card"])}))
        .collect();
    let continuous: Vec<Value> = value["continuous"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|c| json!({"seat": c["seat"], "zone": c["zone"], "sequence": c["sequence"], "card": card_line(&c["card"]), "text": c["text"]}))
        .collect();
    let turn = value["turn"].as_i64().unwrap_or(1);
    let step_ref = match step {
        view::Step::K(k) => json!({"turn": turn, "seat": seat, "k": k}),
        view::Step::TurnStart(t) => json!({"turn": t, "at": "start"}),
        view::Step::TurnEnd(t) => json!({"turn": t, "at": "end"}),
    };
    Ok(json!({
        "summary": {
            "record": id, "seat": seat,
            "step": value["step"].clone(),
            "turn": turn,
            "phase": value["phase_name"],
            "turn_player": value["turn_player"],
            "lp": value["lp"],
            "you": side(&mine, true),
            "opponent": side(&theirs, false),
            "chain": capped(chain),
            "continuous": capped(continuous),
            "note": i18n::note_hidden_card().text,
            "note_msg": "ask.analysis.note.hidden_card", "note_args": {},
        },
        "ref": {"record": id, "seat": seat, "step": step_ref, "steps": steps_of(&rec, seat, Some(turn))},
        "block": block("analysis_board", &id, seat, json!({"step": step_ref})),
    }))
}

/// The `belief` tool: what the seat knows of the opponent's hand at a step.
pub fn belief(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record", "step", "turn", "when"], "belief")?;
    let id = record_arg(args, "belief")?;
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let step = step_arg(args)?;
    let value = view::belief(&rec, seat, step, app.analysis_ctx())?;
    Ok(json!({
        "summary": {
            "record": id, "seat": seat,
            "step": value["step"].clone(),
            "opponent_hand": compact(&value["opponent_hand"]),
            "seen_so_far": capped(value["seen_so_far"].as_array().cloned().unwrap_or_default()),
            "not_known": value["not_known"],
        },
        "ref": {"record": id, "seat": seat, "step": value["step"].clone()},
        "block": block("analysis_belief", &id, seat, json!({})),
    }))
}

/// The `timeline` tool: per turn in `from_turn..=to_turn` (or one `turn`), the phases, LP and public actions with
/// their step ids. `limit` raises the row cap for a screen showing one long turn whole.
pub fn timeline(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record", "from_turn", "to_turn", "turn", "limit", "lines"], "timeline")?;
    let id = record_arg(args, "timeline")?;
    // `lines` caps each turn's lines separately (the app's Turns lane sends 0: it reads LP and `summary` only).
    let line_limit = match args.get("lines") {
        None | Some(Value::Null) => None,
        Some(v) => Some(super::host::whole(v).ok_or_else(|| format!("`lines` must be a whole number of lines per turn, got {v}"))? as usize),
    };
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let limit = limit_arg(args)?;
    let turns = view::timeline(&rec, seat, app.analysis_ctx())?;
    let last = turns.last().map(|t| t.turn).unwrap_or(0);
    let turn = match args.get("turn") {
        None | Some(Value::Null) => None,
        Some(v) => Some(super::host::whole(v).filter(|n| (1..=u64::MAX).contains(n)).ok_or_else(|| format!("`turn` must be a whole turn number from 1, got {v}"))? as i64),
    };
    if turn.is_some() && (args.get("from_turn").is_some_and(|v| !v.is_null()) || args.get("to_turn").is_some_and(|v| !v.is_null())) {
        return Err(Fail::from("give `turn`, or `from_turn` and `to_turn`, not both"));
    }
    let from = match turn {
        Some(t) => t,
        None => match args.get("from_turn") {
            None | Some(Value::Null) => 1,
            Some(v) => super::host::whole(v).filter(|n| (1..=u64::MAX).contains(n)).ok_or_else(|| format!("`from_turn` must be a whole turn number from 1, got {v}"))? as i64,
        },
    };
    let to = match turn {
        Some(t) => t,
        None => match args.get("to_turn") {
            None | Some(Value::Null) => last,
            Some(v) => super::host::whole(v).filter(|n| (1..=u64::MAX).contains(n)).ok_or_else(|| format!("`to_turn` must be a whole turn number from 1, got {v}"))? as i64,
        },
    };
    if from > to {
        return Err(Fail::from(format!("from turn {from} is after to turn {to}: pick the turns again")));
    }
    if to > last {
        return Err(Fail::from(format!("the game has turns 1 to {last}; turn {to} is not one of them")));
    }
    let mut steps: Vec<Value> = Vec::new();
    let rows: Vec<Value> = turns
        .iter()
        .filter(|t| (from..=to).contains(&t.turn))
        .map(|t| {
            let lines: Vec<Value> = t
                .lines
                .iter()
                .map(|l| {
                    if let Some(s) = &l.step
                        && steps.len() < limit
                    {
                        steps.push(step_json(s));
                    }
                    serde_json::to_value(l).unwrap_or(Value::Null)
                })
                .collect();
            // The full counts, so a screen asks for exactly its turn's rows (the lists above may be capped).
            let line_count = lines.len();
            let decision_count = rec.table.iter().filter(|r| r.seat == seat && r.turn == t.turn).count();
            json!({
                "turn": t.turn, "turn_player": t.turn_player, "lp_start": t.lp_start, "lp_end": t.lp_end,
                "summary": view::turn_summary(t, seat),
                "lines": capped_n(lines, line_limit.unwrap_or(limit)), "line_count": line_count, "decision_count": decision_count,
            })
        })
        .collect();
    if rows.is_empty() {
        return Err(Fail::from(format!("turns {from} to {to} carry no lines; the game has turns 1 to {last}")));
    }
    Ok(json!({
        "summary": {"record": id, "seat": seat, "from_turn": from, "to_turn": to, "turns": capped_n(rows, limit)},
        "ref": {"record": id, "seat": seat, "steps": steps},
        "block": block("analysis_timeline", &id, seat, json!({"from_turn": from, "to_turn": to})),
    }))
}

/// The `decisions` tool: the seat's decisions with every option labelled (`view::decisions`). `limit` caps the
/// decisions (the model's 20 by default, a screen's turn count up to 2000); `options_limit` caps each decision's
/// options (20 by default, up to 2000 so a screen can show every one).
pub fn decisions(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record", "turn", "step", "limit", "options_limit"], "decisions")?;
    let id = record_arg(args, "decisions")?;
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let limit = limit_arg(args)?;
    let options_limit = limit_arg_named(args, "options_limit")?;
    let (turn, step) = if args["turn"].is_null() && args["step"].is_null() {
        (None, None)
    } else {
        match step_arg(args)? {
            view::Step::K(k) => {
                let row = rec.table.iter().find(|r| r.k == k && r.seat == seat)
                    .ok_or_else(|| i18n::ask_analysis_no_step(seat, k))?;
                (Some(row.turn), Some(k))
            }
            view::Step::TurnStart(t) | view::Step::TurnEnd(t) => (Some(t), None),
        }
    };
    let mut rows = view::decisions(&rec, seat, turn, app.analysis_ctx())?;
    if let Some(k) = step {
        rows.retain(|r| r.k == k);
    }
    let steps: Vec<Value> = rows.iter().filter_map(|r| r.step.map(|s| step_json(&s))).collect();
    let out: Vec<Value> = rows.iter().map(|r| decision_json(r, options_limit)).collect();
    if out.is_empty() {
        return Err(match turn {
            Some(t) => i18n::ask_analysis_no_turn(seat, t).into(),
            None => i18n::ask_analysis_no_game(seat).into(),
        });
    }
    Ok(json!({
        "summary": {"record": id, "seat": seat, "turn": turn, "rows": capped_n(out, limit)},
        "ref": {"record": id, "seat": seat, "steps": capped_n(steps, limit)},
        "block": block("analysis_decisions", &id, seat, json!({"turn": turn})),
    }))
}

/// One decision with its options capped at `options_limit`, the label and mark the page draws.
fn decision_json(r: &view::DecisionRow, options_limit: usize) -> Value {
    let opts: Vec<Value> = r
        .opts
        .iter()
        .map(|o| {
            let mut v = json!({"kind": o.kind, "seen": o.seen});
            match o.name.as_deref() {
                Some(n) if o.code.is_some() => v["name"] = json!(n),
                _ => v["hidden"] = json!(true),
            }
            if let Some(c) = o.code {
                v["code"] = json!(c);
            }
            if o.loc != 0 {
                v["loc"] = json!(view::loc_name(o.loc));
            }
            v
        })
        .collect();
    json!({
        "k": r.k, "step": r.step.map(|s| step_json(&s)), "turn": r.turn, "window": r.window,
        "chain": r.chain, "lp": r.lp, "options": capped_n(opts, options_limit), "pick": r.pick,
        "forced": r.forced, "judgeable": r.judgeable,
    })
}

/// The `game_metrics` tool: the T1 metrics of §3 for the game, read from the user's seat.
pub fn game_metrics(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record"], "game_metrics")?;
    let id = record_arg(args, "game_metrics")?;
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let m = metrics::all_metrics(&rec);
    let t1_end = view::t1_end_board(&rec, seat, app.analysis_ctx())?;
    let lp = view::lp_lost_own_turn(&rec, seat, app.analysis_ctx())?;
    let value = serde_json::to_value(&m).map_err(|e| format!("cannot write the metrics: {e}"))?;
    let mut steps: Vec<Value> = Vec::new();
    collect_steps(&value, &mut steps);
    Ok(json!({
        "summary": {
            "record": id, "seat": seat,
            "metrics": compact(&value),
            "t1_end_board": compact(&t1_end),
            "lp_lost_own_turn": compact(&lp),
            "note": i18n::note_step_ids().text,
            "note_msg": "ask.analysis.note.step_ids", "note_args": {},
        },
        "ref": {"record": id, "seat": seat, "steps": capped(steps)},
        "block": block("analysis_metrics", &id, seat, json!({})),
    }))
}

/// Every step id nested in a serialized metrics value (`{turn, seat, k}` objects), in order, without repeats.
fn collect_steps(v: &Value, out: &mut Vec<Value>) {
    match v {
        Value::Array(a) => a.iter().for_each(|x| collect_steps(x, out)),
        Value::Object(o) => {
            if o.get("turn").and_then(Value::as_i64).is_some()
                && o.get("seat").and_then(Value::as_i64).is_some()
                && o.get("k").and_then(Value::as_i64).is_some()
            {
                let s = step_json(&decklight_analysis::StepId {
                    turn: o["turn"].as_i64().unwrap_or(0),
                    seat: o["seat"].as_i64().unwrap_or(0),
                    k: o["k"].as_i64().unwrap_or(0),
                });
                if !out.contains(&s) {
                    out.push(s);
                }
            }
            o.values().for_each(|x| collect_steps(x, out));
        }
        _ => {}
    }
}

/// The `key_turns` tool: the five key-turn criteria for the user's seat, each hit with its step ids.
pub fn key_turns(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record"], "key_turns")?;
    let id = record_arg(args, "key_turns")?;
    let (rec, seat) = open(app, &id)?;
    // Pin follow-up calls to the game selected even if a new game becomes "last".
    let id = if id == "last" { rec.id.as_deref().unwrap_or(&id) } else { &id };
    let kt = match metrics::key_turns(&rec, seat) {
        metrics::Seat::Value(v) => v,
        metrics::Seat::Refused(r) => return Err(Fail::from(format!("{}; {}", r.refused, r.action))),
    };
    let steps: Vec<Value> = kt.hits.iter().flat_map(|h| h.steps.iter()).map(step_json).collect();
    Ok(json!({
        "summary": {
            "record": id, "seat": seat, "sample": rec.raw["sample"] == true,
            "hits": capped(kt.hits.iter().map(|h| json!({
                "criterion": h.criterion, "turn": h.turn,
                "steps": capped(h.steps.iter().map(step_json).collect()),
                "note": h.note,
            })).collect()),
            "invalid_steps": capped(kt.invalid_steps.iter().map(step_json).collect()),
            "note": i18n::note_criteria().text,
            "note_msg": "ask.analysis.note.criteria", "note_args": {},
        },
        "ref": {"record": id, "seat": seat, "steps": capped(steps)},
        "block": block("analysis_key_turns", id, seat, json!({})),
    }))
}

/// The analysis tools `ask_data` can run, named in every refusal.
pub const TOOLS: [&str; 7] = ["board", "belief", "timeline", "decisions", "game_metrics", "key_turns", "step_choice"];

/// `ask_data {what: "analysis", args: {record, tool, ...}}`: the same function as the Ask tool named by `tool`, so
/// the analysis page and the model read one JSON. `step_choice` is the page's own read: the Watch frame for a step.
pub fn route(app: &App, args: &Value) -> Result<Value, Fail> {
    if args["record"] == "last" {
        return Err(crate::i18n::storage_text("server.storage.analysis_unlinked").into());
    }
    let tool = args["tool"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| Fail::from(format!("`tool` is required: one of {}", TOOLS.join(", "))))?;
    // The tool's own arguments, without the name (each tool refuses an argument it does not know).
    let rest = match args.as_object() {
        Some(o) => Value::Object(o.iter().filter(|(k, _)| k.as_str() != "tool").map(|(k, v)| (k.clone(), v.clone())).collect()),
        None => return Err(Fail::from(format!("give the tool and its arguments: {tool} takes a record and its own arguments"))),
    };
    match tool {
        "board" => board(app, &rest),
        "belief" => belief(app, &rest),
        "timeline" => timeline(app, &rest),
        "decisions" => decisions(app, &rest),
        "game_metrics" => game_metrics(app, &rest),
        "key_turns" => key_turns(app, &rest),
        "step_choice" => step_choice(app, &rest),
        other => Err(Fail::from(format!("unknown analysis tool {other:?}: use one of {}", TOOLS.join(", ")))),
    }
}

/// `step_choice`: the Watch `choice` that opens a step id (its `k` indexes the record's responses). `games:watch`
/// replays every response of both seats and emits a frame per pick, so the frame at step `k` is the picks of the
/// earlier responses whatever seat the step belongs to; the same sum works for the user's and the opponent's steps.
pub fn step_choice(app: &App, args: &Value) -> Result<Value, Fail> {
    only(args, &["record", "k"], "step_choice")?;
    let id = record_arg(args, "step_choice")?;
    let (rec, _seat) = open(app, &id)?;
    let k = args
        .get("k")
        .filter(|v| !v.is_null())
        .and_then(super::host::whole)
        .filter(|n| *n <= i64::MAX as u64)
        .ok_or(Fail::from("`k` is required: the `k` of an analysis step id from key_turns, decisions or game_metrics"))? as i64;
    let row = rec
        .table
        .iter()
        .find(|r| r.k == k)
        .ok_or_else(|| Fail::from(format!("the game has no step {k}: use a step id from key_turns, decisions or game_metrics")))?;
    // The Watch frame at response k comes after every pick of the responses before it (both seats' picks). A seat
    // record carries one frame per response of its viewer, so its `choice` is the response index itself.
    let choice: i64 = if rec.kind == "seat" {
        k
    } else {
        rec.responses.iter().take(k as usize).map(|r| r.opt.as_ref().map_or(0, Vec::len) as i64).sum()
    };
    Ok(json!({"tool": "step_choice", "record": id, "k": k, "turn": row.turn, "choice": choice}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ask::replay::tests::{app, play_and_save};

    fn sample(app: &App, id: &str) -> Record {
        let path = app.root.join(super::super::replay::SAMPLES_DIR).join(format!("{id}.match.json.gz"));
        Record::load(&path).unwrap()
    }

    /// Every step id in a `ref.steps` list is a row of the record's decision table.
    fn assert_steps(rec: &Record, steps: &Value) {
        let ids = steps.as_array().unwrap();
        assert!(!ids.is_empty(), "a ref carries at least one step id");
        for s in ids {
            if s.is_string() {
                continue; // the "... N more" marker
            }
            let (turn, seat, k) = (s["turn"].as_i64().unwrap(), s["seat"].as_i64().unwrap(), s["k"].as_i64().unwrap());
            assert!(
                rec.table.iter().any(|r| r.turn == turn && r.seat == seat && r.k == k),
                "step id {s} is not a decision-table row"
            );
        }
    }

    /// A hidden card never carries a code or a name (the seat never saw it).
    fn assert_no_hidden_code(c: &Value) {
        if c.get("hidden").and_then(Value::as_bool) == Some(true) || c["seen"] == "hidden" {
            assert!(c.get("code").is_none(), "a hidden card carries a code: {c}");
            assert!(c.get("name").is_none(), "a hidden card carries a name: {c}");
        }
    }

    #[test]
    fn board_reads_the_users_seat_and_never_a_hidden_code() {
        let dir = std::env::temp_dir().join(format!("ask-analysis-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let b = board(&app, &json!({"record": "sample-1", "turn": 1, "when": "end"})).unwrap();
        let s = &b["summary"];
        assert_eq!(s["seat"], 0, "the sample player's seat");
        assert_eq!(s["turn"], 1);
        assert!(s["lp"].is_array() && s["you"]["monsters"].is_array() && s["opponent"]["grave"].is_array());
        assert!(s["you"]["hand"].is_array(), "the user's hand is shown");
        assert!(s["opponent"]["hand"]["count"].as_u64().is_some(), "the opponent's hand is a count");
        let mut hidden = 0usize;
        for side in ["you", "opponent"] {
            for zone in ["monsters", "spells", "grave", "banished"] {
                for c in s[side][zone].as_array().unwrap() {
                    assert_no_hidden_code(c);
                    hidden += (c.get("hidden").is_some()) as usize;
                }
            }
        }
        for c in s["opponent"]["hand"]["cards"].as_array().unwrap() {
            assert_no_hidden_code(c);
            hidden += (c.get("hidden").is_some()) as usize;
        }
        assert!(hidden > 0, "the end of turn 1 has a face-down card to check: {s}");
        assert_steps(&rec, &b["ref"]["steps"]);
        // The step-id form: k addresses the same board again.
        let k = b["summary"]["step"]["k"].as_u64();
        let _ = k;
        let at = board(&app, &json!({"record": "sample-1", "step": 0})).unwrap();
        assert_eq!(at["summary"]["step"]["kind"], "response");
        assert_eq!(at["summary"]["step"]["k"], 0);
        assert!(at["ref"]["step"].get("k").is_some());
    }

    #[test]
    fn belief_shows_known_slots_and_never_an_unknown_code() {
        let dir = std::env::temp_dir().join(format!("ask-belief-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let d = decisions(&app, &json!({"record": "sample-1", "turn": 1})).unwrap();
        let k = d["summary"]["rows"][0]["k"].as_u64().unwrap();
        let b = belief(&app, &json!({"record": "sample-1", "step": k})).unwrap();
        let hand = &b["summary"]["opponent_hand"];
        assert!(hand["count"].as_u64().is_some());
        assert!(hand["known_slots"].as_u64().unwrap() <= hand["count"].as_u64().unwrap());
        for slot in hand["slots"].as_array().unwrap() {
            if slot["knowledge"] == "unknown" {
                assert!(slot["code"].is_null() && slot["name"].is_null(), "an unknown slot carries a card: {slot}");
            }
        }
        for c in b["summary"]["seen_so_far"].as_array().unwrap() {
            assert!(c["code"].as_u64().is_some_and(|n| n > 0), "a seen card has a code: {c}");
        }
        let _ = rec;
    }

    #[test]
    fn timeline_reads_a_turn_range() {
        let dir = std::env::temp_dir().join(format!("ask-timeline-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let t = timeline(&app, &json!({"record": "sample-1", "from_turn": 1, "to_turn": 1})).unwrap();
        let turns = t["summary"]["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0]["turn"], 1);
        assert!(turns[0]["lines"].as_array().is_some_and(|l| !l.is_empty()));
        // The summary is the analysis crate's structure: the English `text` beside its parts (P0-3/N1).
        let line = turns[0]["summary"]["text"].as_str().unwrap();
        assert!(line.ends_with('.') && !line.contains("a hidden card"), "{line}");
        assert_steps(&rec, &t["ref"]["steps"]);
        let e = timeline(&app, &json!({"record": "sample-1", "from_turn": 3, "to_turn": 2})).unwrap_err();
        assert!(e.contains("pick the turns again"), "{e}");
        assert!(timeline(&app, &json!({"record": "sample-1", "to_turn": 999})).is_err());
    }

    #[test]
    fn decisions_label_every_option_with_its_step() {
        let dir = std::env::temp_dir().join(format!("ask-decisions-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let d = decisions(&app, &json!({"record": "sample-1", "turn": 1})).unwrap();
        let rows = d["summary"]["rows"].as_array().unwrap();
        assert!(!rows.is_empty());
        let mut hidden = 0usize;
        for r in rows {
            if r.is_string() {
                continue; // the "... N more" marker
            }
            assert_eq!(r["turn"], 1);
            assert!(r["step"].get("k").is_some(), "a row has its step id: {r}");
            assert!(r["options"].as_array().is_some_and(|o| !o.is_empty()));
            for o in r["options"].as_array().unwrap() {
                if o.get("hidden").and_then(Value::as_bool) == Some(true) {
                    assert!(o.get("code").is_none() && o.get("name").is_none(), "a hidden option carries a card: {o}");
                    hidden += 1;
                }
            }
        }
        assert_steps(&rec, &d["ref"]["steps"]);
        assert!(hidden > 0 || rows.iter().all(|r| r["options"].as_array().unwrap().len() < 20));
    }

    #[test]
    fn game_metrics_carries_the_t1_metrics_and_step_ids() {
        let dir = std::env::temp_dir().join(format!("ask-metrics-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let m = game_metrics(&app, &json!({"record": "sample-1"})).unwrap();
        let s = &m["summary"];
        assert_eq!(s["seat"], 0);
        for k in ["termination", "t1_length", "t1_plays", "t2_interaction", "interaction", "held_unused",
                  "ended_with_plays", "attack_when_able", "resources", "kill_turn", "cards_used", "key_turns"] {
            assert!(s["metrics"].get(k).is_some(), "missing metric {k}");
        }
        assert!(s["metrics"]["termination"]["end"].is_object(), "a complete record has its honest end");
        // The turn-2 counts carry the glossary's field names (config/names.json), the same the record metrics use.
        let t2 = &s["metrics"]["t2_interaction"]["t2"];
        assert!(t2["t2_interruptions"].is_array(), "t2_interruptions");
        assert!(t2["t2_handtraps"].is_array(), "t2_handtraps");
        assert!(t2["first_window_interruptions"].is_i64(), "first_window_interruptions");
        assert!(s["t1_end_board"].is_object(), "the turn-1 end board");
        assert!(s["lp_lost_own_turn"]["by_seat"].is_array(), "the LP lost on your own turns");
        assert_steps(&rec, &m["ref"]["steps"]);
    }

    #[test]
    fn key_turns_lists_each_hit_with_its_steps() {
        let dir = std::env::temp_dir().join(format!("ask-keyturns-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let id = play_and_save(&app, 7);
        let rec = Record::load(&app.records.root.join(format!("{id}.match.json.gz"))).unwrap();
        let k = key_turns(&app, &json!({"record": "last"})).unwrap();
        assert_eq!(k["ref"]["record"], id);
        assert!(k["summary"].get("end").is_none() && k["summary"].get("result").is_none(), "{k}");
        let hits = k["summary"]["hits"].as_array().unwrap();
        assert!(!hits.is_empty(), "a random game has a key turn: {k}");
        for h in hits {
            if h.is_string() {
                continue; // the "... N more" marker
            }
            let c = h["criterion"].as_u64().unwrap();
            assert!((1..=5).contains(&c), "{h}");
            assert_steps(&rec, &h["steps"]);
        }
        assert_steps(&rec, &k["ref"]["steps"]);
    }

    /// The tool results for a sample game, for the report and for checking the screens by hand:
    /// `cargo test -p decklight-server prints_tool_results -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn prints_tool_results() {
        let dir = std::env::temp_dir().join(format!("ask-print-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let calls = [
            ("board", json!({"record": "sample-1", "turn": 1, "when": "end"})),
            ("belief", json!({"record": "sample-1", "turn": 1})),
            ("timeline", json!({"record": "sample-1"})),
            ("decisions", json!({"record": "sample-1", "turn": 1})),
            ("game_metrics", json!({"record": "sample-1"})),
            ("key_turns", json!({"record": "sample-1"})),
        ];
        for (name, mut a) in calls {
            a["tool"] = json!(name);
            match route(&app, &a) {
                Ok(v) => println!("--- {name}\n{}", serde_json::to_string_pretty(&v).unwrap()),
                Err(e) => println!("--- {name} ERROR\n{e}"),
            }
        }
        println!("--- steps\n{}", serde_json::to_string_pretty(&steps_of(&sample(&app, "sample-1"), 0, None)).unwrap());
        // The page's own read: the first key turn's step as a Watch frame.
        let kt = key_turns(&app, &json!({"record": "sample-1"})).unwrap();
        let k = kt["summary"]["hits"].as_array().and_then(|h| h.first()).and_then(|h| h["steps"].as_array()?.first()?.get("k")?.as_i64());
        if let Some(k) = k {
            println!("--- step_choice\n{}", serde_json::to_string_pretty(&step_choice(&app, &json!({"record": "sample-1", "k": k})).unwrap()).unwrap());
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn refusals_reach_the_model_with_an_action() {
        let dir = std::env::temp_dir().join(format!("ask-refusal-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        // A step outside the record's responses says the range and what to do.
        let e = board(&app, &json!({"record": "sample-1", "step": 99999})).unwrap_err();
        assert!(e.contains("outside 0.."), "{e}");
        // A MyCard full record without stored views cannot be read from a seat: the action is to re-import it.
        let mut rec = decklight_record::load_record(
            &app.root.join(super::super::replay::SAMPLES_DIR).join("sample-1.match.json.gz"),
        )
        .unwrap();
        rec["id"] = json!("mycard-no-views");
        rec["source"] = json!("mycard");
        rec["kind"] = json!("full");
        rec.as_object_mut().unwrap().remove("views");
        decklight_record::save_gz(&rec, &app.records.root.join("mycard-no-views.match.json.gz")).unwrap();
        let e = board(&app, &json!({"record": "mycard-no-views", "turn": 1, "when": "end"})).unwrap_err();
        assert!(e.contains("views") && e.contains("re-import"), "{e}");
        // An unknown argument is refused, never ignored.
        let e = board(&app, &json!({"record": "sample-1", "seat": 1})).unwrap_err();
        assert!(e.contains("unknown argument `seat`") && e.contains("board takes"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_analysis_route_runs_each_tool_and_names_the_valid_ones() {
        let dir = std::env::temp_dir().join(format!("ask-route-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let cases = [
            ("board", json!({"turn": 1, "when": "end"}), "analysis_board"),
            ("belief", json!({"turn": 1}), "analysis_belief"),
            ("timeline", json!({}), "analysis_timeline"),
            ("decisions", json!({"turn": 1}), "analysis_decisions"),
            ("game_metrics", json!({}), "analysis_metrics"),
            ("key_turns", json!({}), "analysis_key_turns"),
        ];
        for (tool, extra, kind) in cases {
            let mut args = json!({"record": "sample-1", "tool": tool});
            for (k, v) in extra.as_object().unwrap() {
                args[k.as_str()] = v.clone();
            }
            let v = route(&app, &args).unwrap();
            assert_eq!(v["block"]["kind"], kind, "{tool} block");
            assert_eq!(v["block"]["record"], "sample-1");
        }
        let e = route(&app, &json!({"record": "sample-1", "tool": "nope"})).unwrap_err();
        assert!(e.contains("unknown analysis tool") && e.contains("game_metrics") && e.contains("step_choice"), "{e}");
        let e = route(&app, &json!({"record": "sample-1"})).unwrap_err();
        assert!(e.contains("`tool` is required") && e.contains("board"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn step_choice_maps_both_seats_steps_to_their_watch_frame() {
        use std::sync::atomic::AtomicBool;
        let dir = std::env::temp_dir().join(format!("ask-step-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        let rec = sample(&app, "sample-1");
        let frames = super::super::replay::watch(&app, &json!({"record": "sample-1"}), &AtomicBool::new(false))
            .unwrap()["frames"]
            .as_array()
            .cloned()
            .unwrap();
        // A step opens Watch at the frame after every pick of the responses before it, whichever seat made it.
        for row in [rec.table.iter().find(|r| r.seat == 0).unwrap(), rec.table.iter().find(|r| r.seat == 1).unwrap()] {
            let want: i64 = rec.responses.iter().take(row.k as usize).map(|r| r.opt.as_ref().map_or(0, Vec::len) as i64).sum();
            let v = route(&app, &json!({"record": "sample-1", "tool": "step_choice", "k": row.k})).unwrap();
            assert_eq!(v["choice"], json!(want), "seat {} step {} lands on its frame", row.seat, row.k);
            assert_eq!(v["turn"], json!(row.turn));
            assert!(frames.iter().any(|f| f["choice"] == json!(want)), "Watch has a frame at choice {want}");
        }
        let e = step_choice(&app, &json!({"record": "sample-1", "k": 99999})).unwrap_err();
        assert!(e.contains("no step") && e.contains("key_turns"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_long_turn_is_whole_only_with_an_explicit_limit() {
        let dir = std::env::temp_dir().join(format!("ask-limit-{}", crate::record::random_hex(6)));
        let app = app(&dir);
        // The model's default still caps at 20 rows, with the "... N more" marker.
        let d = decisions(&app, &json!({"record": "sample-1", "turn": 1})).unwrap();
        let rows = d["summary"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), ROWS + 1, "20 rows and the marker");
        assert!(rows.last().unwrap().is_string());
        // The screen's limit shows the whole turn.
        let full = decisions(&app, &json!({"record": "sample-1", "turn": "1", "limit": "2000"})).unwrap();
        let all = full["summary"]["rows"].as_array().unwrap();
        assert!(all.len() > ROWS, "a long turn has more than the cap: {}", all.len());
        assert!(all.iter().all(|r| r.is_object() && r["turn"] == 1));
        let want = all.iter().find(|r| r["k"] == 76).unwrap();
        let exact = decisions(&app, &json!({"record": "sample-1", "step": "76", "limit": "100"})).unwrap();
        assert_eq!(exact["summary"]["rows"], json!([want]));
        assert_eq!(exact["ref"]["steps"], json!([want["step"]]));
        // The timeline reads one turn and carries its full counts for the screen to ask with.
        let t = timeline(&app, &json!({"record": "sample-1", "turn": 2, "limit": MAX_ROWS})).unwrap();
        let turns = t["summary"]["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 1);
        let lines = turns[0]["lines"].as_array().unwrap();
        assert!(lines.len() > ROWS, "turn 2 has more than the cap: {}", lines.len());
        assert!(lines.iter().all(|l| l.is_object()));
        assert_eq!(turns[0]["line_count"], json!(lines.len()));
        assert!(turns[0]["decision_count"].as_u64().is_some());
        let capped = timeline(&app, &json!({"record": "sample-1", "turn": 2})).unwrap();
        let capped_lines = capped["summary"]["turns"][0]["lines"].as_array().unwrap();
        assert_eq!(capped_lines.len(), ROWS + 1, "the default still caps a turn's lines");
        // The cap is named in the refusal, and `turn` and a range cannot be mixed.
        let e = decisions(&app, &json!({"record": "sample-1", "turn": 1, "limit": MAX_ROWS + 1})).unwrap_err();
        assert!(e.contains("1 to 2000"), "{e}");
        let e = decisions(&app, &json!({"record": "sample-1", "turn": 1, "options_limit": MAX_ROWS + 1})).unwrap_err();
        assert!(e.contains("`options_limit`") && e.contains("1 to 2000"), "{e}");
        let e = timeline(&app, &json!({"record": "sample-1", "turn": 1, "from_turn": 1})).unwrap_err();
        assert!(e.contains("not both"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_decision_with_more_than_20_options_is_whole_only_with_options_limit() {
        let opts: Vec<view::OptionLabel> = (0..25)
            .map(|i| view::OptionLabel {
                kind: "activate".into(),
                code: Some(1000 + i as u32),
                name: Some(format!("Option {}", i + 1)),
                loc: 0,
                seq: i as i64,
                controller: 0,
                position: None,
                seen: "own".into(),
            })
            .collect();
        let row = view::DecisionRow {
            k: 0,
            turn: 1,
            seat: 0,
            tp: 0,
            window: "own_main".into(),
            msg: 0,
            chain: 0,
            lp: [8000, 8000],
            count: [[0; 7]; 2],
            opts,
            pick: json!(0),
            valid: decklight_analysis::record::Valid::all_true(),
            forced: false,
            judgeable: true,
            step: None,
        };
        // The model's default keeps 20 options, with the marker naming the rest.
        let capped = decision_json(&row, ROWS);
        let capped_opts = capped["options"].as_array().unwrap();
        assert_eq!(capped_opts.len(), ROWS + 1, "20 options and the marker");
        assert_eq!(capped_opts.last().unwrap(), &json!("... 5 more"));
        // The screen's options_limit shows every option.
        let all = decision_json(&row, MAX_ROWS);
        let all_opts = all["options"].as_array().unwrap();
        assert_eq!(all_opts.len(), 25, "every option is shown");
        assert!(all_opts.iter().all(|o| o.is_object()));
        assert_eq!(all_opts.last().unwrap()["name"], "Option 25");
    }
}
