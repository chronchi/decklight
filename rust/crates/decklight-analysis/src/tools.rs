//! The reading tools (`docs/plans/2026-11-24-game-analysis-toolkit.md` step 3, `analysis-v1.md` §1-§2):
//! `index`/`find`, `identify`, `timeline`, `decisions` and `card`.
//!
//! Each is a library function returning a serde value; `decklight-analyze` only prints. Every T0 tool takes a
//! seat and returns that seat's view (`view.rs`), so hidden information stays hidden.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::metrics;
use crate::record::{Record, StepId};
use crate::table::Ctx;
use crate::view::{self, CardMention, DecisionRow, Line, Turn};

/// One index row: everything `find` filters on, one line per record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndexRow {
    pub path: String,
    pub id: Option<String>,
    pub game: String,
    pub source: String,
    pub kind: String,
    pub first: Option<i64>,
    pub winner: Option<i64>,
    pub end_kind: String,
    pub turns: i64,
    pub decks: Vec<DeckRow>,
    pub t1: [i64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeckRow {
    pub hash: Option<String>,
    pub main: Vec<u32>,
}

/// Build the index of every `*.json` / `*.json.gz` record in `dir` (one level). A repeated `game` is refused:
/// one key names one duel (`analysis-v1.md` §5).
pub fn build_index(dir: &Path) -> Result<Vec<IndexRow>, String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("{}: cannot read the directory: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && (p.to_string_lossy().ends_with(".json.gz") || p.to_string_lossy().ends_with(".json")))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(format!("{}: no JSON records to index", dir.display()));
    }
    let mut seen: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut out = Vec::new();
    for path in files {
        let rec = Record::load(&path)?;
        if let Some(prev) = seen.insert(rec.game.clone(), path.clone()) {
            return Err(format!(
                "game key {} names two records: {} and {}; one key is one duel",
                rec.game,
                prev.display(),
                path.display()
            ));
        }
        out.push(index_row(&path, &rec));
    }
    Ok(out)
}

fn index_row(path: &Path, rec: &Record) -> IndexRow {
    let mut t1 = [0i64; 2];
    for r in &rec.table {
        if r.turn == 1 && !r.forced && (0..2).contains(&r.seat) {
            t1[r.seat as usize] += 1;
        }
    }
    IndexRow {
        path: path.display().to_string(),
        id: rec.id.clone(),
        game: rec.game.clone(),
        source: rec.source.clone(),
        kind: rec.kind.clone(),
        first: rec
            .first
            .or_else(|| rec.table.iter().find(|r| r.turn == 1).map(|r| r.tp)),
        winner: rec.end.as_ref().and_then(|e| e.winner).or(rec.result.winner),
        end_kind: rec.end.as_ref().map(|e| e.kind.clone()).unwrap_or_default(),
        turns: rec.end.as_ref().map(|e| e.turn).unwrap_or(rec.result.turns),
        decks: rec
            .decks
            .iter()
            .map(|d| DeckRow { hash: d.hash.clone(), main: d.main.clone() })
            .collect(),
        t1,
    }
}

/// The `find` filters (`--source ... --turns-max ...`). Absent fields accept every row.
#[derive(Clone, Debug, Default)]
pub struct Filters {
    pub source: Option<String>,
    pub kind: Option<String>,
    pub end_kind: Option<String>,
    pub first: Option<i64>,
    pub winner: Option<i64>,
    pub deck_has: Option<u32>,
    pub t1_min: Option<i64>,
    pub t1_max: Option<i64>,
    pub turns_max: Option<i64>,
}

impl Filters {
    fn matches(&self, r: &IndexRow) -> bool {
        self.source.as_ref().is_none_or(|v| &r.source == v)
            && self.kind.as_ref().is_none_or(|v| &r.kind == v)
            && self.end_kind.as_ref().is_none_or(|v| &r.end_kind == v)
            && self.first.is_none_or(|v| r.first == Some(v))
            && self.winner.is_none_or(|v| r.winner == Some(v))
            && self.deck_has.is_none_or(|c| r.decks.iter().any(|d| d.main.contains(&c)))
            && self.t1_min.is_none_or(|v| r.t1.iter().any(|&x| x >= v))
            && self.t1_max.is_none_or(|v| r.t1.iter().any(|&x| x <= v))
            && self.turns_max.is_none_or(|v| r.turns <= v)
    }
}

/// Parse an index file, refusing a repeated `game` (§5).
pub fn read_index(path: &Path) -> Result<Vec<IndexRow>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("{}: cannot read the index: {e}; run `decklight-analyze index` first", path.display()))?;
    let mut out: Vec<IndexRow> = Vec::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: IndexRow = serde_json::from_str(line)
            .map_err(|e| format!("{}: line {}: not an index row: {e}", path.display(), i + 1))?;
        if let Some(prev) = seen.insert(row.game.clone(), row.path.clone()) {
            return Err(format!(
                "game key {} names two index rows: {} and {}; one key is one duel",
                row.game, prev, row.path
            ));
        }
        out.push(row);
    }
    Ok(out)
}

pub fn find(rows: &[IndexRow], f: &Filters) -> Vec<IndexRow> {
    rows.iter().filter(|r| f.matches(r)).cloned().collect()
}

/// `identify <record> [--seat S]`: what the record is, its decks, and what it cannot know.
pub fn identify(rec: &Record, seat: Option<i64>, ctx: &Ctx) -> Result<Value, String> {
    if let Some(s) = seat
        && !(0..2).contains(&s)
    {
        return Err(format!("seat {s} is not 0 or 1"));
    }
    let engine = json!({
        "core": rec.engine.core,
        "scripts": rec.engine.scripts,
        "patches": rec.engine.patches,
        "protocol": rec.engine.protocol,
    });
    let importer = rec.importer.as_ref().map(|i| json!({"name": i.name, "version": i.version}));
    let codes = rec.codes.clone().unwrap_or_else(|| json!({"remapped": 0, "unknown": []}));
    let end = rec.end.as_ref().map(|e| {
        json!({"kind": e.kind, "winner": e.winner, "lp": e.lp, "turn": e.turn, "reason": e.reason})
    });
    let seats: Vec<Value> = rec.seats.clone();
    let mut not_known: Vec<String> = Vec::new();

    let decks = match seat {
        Some(s) => {
            let mine = view::deck_of(rec, s as u32)?;
            let other = (rec.kind != "seat").then(|| rec.decks.get(1 - s as usize)).flatten();
            let mut visible: Vec<Value> = Vec::new();
            let mut unseen = 0usize;
            if let Some(o) = other {
                let seen = view::seen_codes(rec, s, ctx)?;
                for &code in o.main.iter().chain(o.extra.iter()) {
                    if seen.contains(&code) {
                        visible.push(json!({"code": code, "name": name_or_none(ctx, code)}));
                    } else {
                        unseen += 1;
                    }
                }
                not_known.push(format!(
                    "opponent's {unseen} unseen deck cards (only the {} this seat saw are listed)",
                    visible.len()
                ));
            } else {
                not_known.push("the opponent's deck list (a captured seat stream never carries it)".into());
            }
            not_known.push("opponent's hand at each step (only cards the stream revealed)".into());
            json!([
                {
                    "seat": s,
                    "own": true,
                    "main": mine.main,
                    "extra": mine.extra,
                    "side": mine.side,
                    "hash": mine.hash,
                    "name": mine.name,
                    "reveal": false,
                },
                {
                    "seat": 1 - s,
                    "own": false,
                    "reveal": false,
                    "seen_only": true,
                    "visible": visible,
                    "unseen": unseen,
                }
            ])
        }
        None => {
            let decks: Vec<Value> = rec
                .decks
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    json!({
                        "seat": i,
                        "reveal": true,
                        "main": d.main,
                        "extra": d.extra,
                        "side": d.side,
                        "hash": d.hash,
                        "name": d.name,
                    })
                })
                .collect();
            if rec.kind == "seat" {
                not_known.push("the opponent's deck list (a captured seat stream never carries it)".into());
            }
            not_known.push("hidden information: pass --seat S to read one seat's information set".into());
            Value::Array(decks)
        }
    };
    if rec.end.as_ref().is_some_and(|e| e.kind == "no_response") {
        not_known.push("how the game ended (the recording stops waiting for the next response; never a surrender)".into());
    }
    match rec.kind.as_str() {
        "seat" => not_known.push("the opponent's decisions".into()),
        "full" if rec.source == "mycard" => {
            not_known.push("our engine's what-if at any step (a MyCard game replays only in MyCard's core)".into())
        }
        _ => {}
    }

    Ok(json!({
        "id": rec.id,
        "game": rec.game,
        "source": rec.source,
        "kind": rec.kind,
        "engine": engine,
        "importer": importer,
        "format": {"kind": "not recorded", "sided": "not recorded"},
        "seats": seats,
        "first": rec.first,
        "end": end,
        "codes": codes,
        "decks": decks,
        "not_known": not_known,
    }))
}

fn name_or_none(ctx: &Ctx, code: u32) -> Option<String> {
    let n = ctx.texts.name(code);
    (!n.is_empty()).then(|| n.to_string())
}

/// `card <code> [--record R]`: the card's text and stats, or the hypothesis warning when the DB has none.
pub fn card(rec: Option<&Record>, code: u32, ctx: &Ctx) -> Value {
    let stats = ctx.cards.get(&code);
    let name = ctx.texts.name(code).to_string();
    let text = ctx.texts.effect_text(code);
    let source = if stats.is_some() && !name.is_empty() { "db" } else { "missing" };
    let mut out = json!({
        "code": code,
        "name": if name.is_empty() { Value::Null } else { json!(name) },
        "type": stats.map(|c| c.type_),
        "attribute": stats.map(|c| c.attribute),
        "level": stats.map(|c| c.level),
        "atk": stats.map(|c| c.attack),
        "def": stats.map(|c| c.defense),
        "text": text,
        "text_source": source,
        "alias": stats.map(|c| c.alias).filter(|a| *a != 0),
    });
    if let Some(rec) = rec
        && let Some(guessed) = rec.codes.as_ref().and_then(|c| c.get("guessed")).and_then(Value::as_array)
    {
        let hits: Vec<Value> = guessed
            .iter()
            .filter(|p| {
                p.as_array().is_some_and(|a| {
                    a.first().and_then(Value::as_u64) == Some(code as u64)
                        || a.get(1).and_then(Value::as_u64) == Some(code as u64)
                })
            })
            .cloned()
            .collect();
        if !hits.is_empty() {
            out["guessed_remap"] = json!({"pairs": hits, "note": "a guessed remap: treat this identity as a hypothesis"});
        }
    }
    out
}

// --- compact text forms -----------------------------------------------------------------------------------

fn card_text(c: &CardMention) -> String {
    match (&c.code, &c.name) {
        (_, Some(n)) => format!("{n} [{}]", c.seen),
        (Some(code), None) => format!("#{code} [{}]", c.seen),
        _ => "[hidden]".into(),
    }
}

pub fn timeline_text(turns: &[Turn]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for t in turns {
        let _ = writeln!(
            out,
            "turn {} (player {}) LP {} -> {}",
            t.turn, t.turn_player, fmt_lp(t.lp_start), fmt_lp(t.lp_end)
        );
        for line in &t.lines {
            let _ = writeln!(out, "  {}", line_text(line));
        }
    }
    out
}

fn fmt_lp(lp: [i64; 2]) -> String {
    format!("{},{}", lp[0], lp[1])
}

fn line_text(line: &Line) -> String {
    let step = line
        .step
        .map(|s| format!("({},{},{}) ", s.turn, s.seat, s.k))
        .unwrap_or_default();
    let cards = if line.cards.is_empty() {
        String::new()
    } else {
        format!(" | {}", line.cards.iter().map(card_text).collect::<Vec<_>>().join(", "))
    };
    format!("{step}{}{cards}", line.text)
}

pub fn decisions_text(rows: &[DecisionRow]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for r in rows {
        let opts: Vec<String> = r
            .opts
            .iter()
            .map(|o| {
                let name = o.name.clone().or_else(|| o.code.map(|c| format!("#{c}"))).unwrap_or_else(|| "-".into());
                format!("{}:{}@{}({})[{}]", o.kind, name, view::loc_name(o.loc), o.seq, o.seen)
            })
            .collect();
        let _ = writeln!(
            out,
            "({},{},{}) turn {} {}{} chain {} lp {},{} pick {} forced {} [{}]",
            r.turn,
            r.seat,
            r.k,
            r.turn,
            r.window,
            if r.judgeable { "" } else { " NOT JUDGEABLE" },
            r.chain,
            r.lp[0],
            r.lp[1],
            r.pick,
            r.forced,
            opts.join(" ")
        );
    }
    out
}

fn instance_line(v: &Value) -> String {
    let name = v["name"].as_str().map(str::to_string).or_else(|| v["code"].as_u64().map(|c| format!("#{c}")));
    let what = name.unwrap_or_else(|| "[hidden]".into());
    let mut s = format!(
        "{} (loc {} seq {}{})",
        what,
        v["location"],
        v["sequence"],
        v["zone"].as_str().map(|z| format!(" {z}")).unwrap_or_default()
    );
    s.push_str(&format!(" [{}]", v["seen"].as_str().unwrap_or("hidden")));
    if let Some(n) = v["overlays"].as_u64()
        && n > 0
    {
        let cards: Vec<String> = v["overlay_cards"]
            .as_array()
            .map(|a| a.iter().map(instance_line).collect())
            .unwrap_or_default();
        s.push_str(&format!(" overlays {n}: {}", cards.join(", ")));
    }
    s
}

fn instance_list(v: &Value) -> String {
    match v.as_array() {
        Some(a) if !a.is_empty() => a.iter().map(instance_line).collect::<Vec<_>>().join("; "),
        _ => "-".into(),
    }
}

pub fn board_text(v: &Value) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "step: {} (turn {}, {}, player {}), LP {},{}",
        v["step"]["note"].as_str().unwrap_or(""),
        v["turn"],
        v["phase_name"].as_str().unwrap_or(""),
        v["turn_player"],
        v["lp"][0],
        v["lp"][1]
    );
    let chain = v["chain"].as_array().cloned().unwrap_or_default();
    if chain.is_empty() {
        let _ = writeln!(out, "chain: -");
    } else {
        let links: Vec<String> = chain
            .iter()
            .map(|l| format!("{}: {}", l["link"], instance_line(&l["card"])))
            .collect();
        let _ = writeln!(out, "chain: {}", links.join(" | "));
    }
    if let Some(players) = v["players"].as_array() {
        for p in players {
            let _ = writeln!(out, "seat {}:", p["seat"]);
            let _ = writeln!(out, "  monsters ({}): {}", p["monster_count"], instance_list(&p["monsters"]));
            let _ = writeln!(out, "  spells ({}): {}", p["spell_count"], instance_list(&p["spells"]));
            let _ = writeln!(
                out,
                "  hand ({}): {}",
                p["hand"]["count"],
                instance_list(&p["hand"]["cards"])
            );
            let _ = writeln!(out, "  grave: {}", instance_list(&p["grave"]));
            let _ = writeln!(out, "  banished: {}", instance_list(&p["banished"]));
            let _ = writeln!(
                out,
                "  extra: {} ({} face-up{})",
                p["extra"]["count"],
                p["extra"]["face_up"].as_array().map_or(0, Vec::len),
                if p["extra"]["face_up"].as_array().is_some_and(|a| !a.is_empty()) {
                    format!(": {}", instance_list(&p["extra"]["face_up"]))
                } else {
                    String::new()
                }
            );
            let _ = writeln!(out, "  deck: {}", p["deck_count"]);
        }
    }
    let continuous = v["continuous"].as_array().cloned().unwrap_or_default();
    if continuous.is_empty() {
        let _ = writeln!(out, "continuous: -");
    } else {
        let _ = writeln!(out, "continuous:");
        for c in &continuous {
            let _ = writeln!(
                out,
                "  seat {} {} {}: {} — {}",
                c["seat"],
                c["zone"].as_str().unwrap_or("zone"),
                c["sequence"],
                instance_line(&c["card"]),
                c["text"].as_str().unwrap_or("")
            );
        }
    }
    out
}

pub fn belief_text(v: &Value) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "step: {}", v["step"]["note"].as_str().unwrap_or(""));
    let hand = &v["opponent_hand"];
    let _ = writeln!(
        out,
        "opponent hand: {} cards ({} known slots, {} unknown)",
        hand["count"], hand["known_slots"], hand["unknown_slots"]
    );
    if let Some(slots) = hand["slots"].as_array() {
        for s in slots {
            let _ = writeln!(
                out,
                "  slot {}: {}",
                s["sequence"],
                if s["knowledge"] == "known" {
                    s["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("#{}", s["code"]))
                } else {
                    "unknown".into()
                }
            );
        }
    }
    let list = |a: &Value| {
        let items: Vec<String> = a
            .as_array()
            .map(|x| {
                x.iter()
                    .map(|c| {
                        c["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("#{}", c["code"]))
                    })
                    .collect()
            })
            .unwrap_or_default();
        if items.is_empty() { "-".to_string() } else { items.join(", ") }
    };
    let _ = writeln!(out, "floating: {}", list(&hand["floating"]));
    let _ = writeln!(out, "maybe: {}", list(&hand["maybe"]));
    let seen: Vec<String> = v["seen_so_far"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| {
                    let name = c["name"].as_str().map(str::to_string).unwrap_or_else(|| format!("#{}", c["code"]));
                    format!("{name} x{}", c["count"])
                })
                .collect()
        })
        .unwrap_or_default();
    let _ = writeln!(out, "seen so far: {}", if seen.is_empty() { "-".into() } else { seen.join(", ") });
    out
}

pub fn index_line(r: &IndexRow) -> String {
    format!(
        "{} {} {} first={:?} winner={:?} end={} turns={} t1={},{} {}",
        r.source,
        r.kind,
        r.game.chars().take(12).collect::<String>(),
        r.first,
        r.winner,
        r.end_kind,
        r.turns,
        r.t1[0],
        r.t1[1],
        r.path
    )
}

// --- metrics text ------------------------------------------------------------------------------------------

fn steps_text(ids: &[StepId]) -> String {
    if ids.is_empty() {
        return "-".into();
    }
    ids.iter().map(|s| format!("({},{},{})", s.turn, s.seat, s.k)).collect::<Vec<_>>().join(" ")
}

fn step_value_text(v: &Value) -> String {
    if v.is_null() { "-".into() } else { format!("({},{},{})", v["turn"], v["seat"], v["k"]) }
}

fn seat_counted_text(v: &metrics::Seat<metrics::CountedSteps>) -> String {
    match v {
        metrics::Seat::Value(c) => format!("{} [{}]", c.count, steps_text(&c.steps)),
        metrics::Seat::Refused(r) => format!("refused: {} ({})", r.refused, r.action),
    }
}

fn plays_text(v: &metrics::Seat<metrics::T1PlaysValue>) -> String {
    match v {
        metrics::Seat::Value(p) => format!(
            "{} plays{} [{}]",
            p.plays,
            if p.bricked { " (brick)" } else { "" },
            p.picks
                .iter()
                .map(|x| {
                    format!(
                        "({},{},{}) {} #{}",
                        x.step.turn, x.step.seat, x.step.k, x.kind, x.code
                    )
                })
                .collect::<Vec<_>>()
                .join(" ")
        ),
        metrics::Seat::Refused(r) => format!("refused: {} ({})", r.refused, r.action),
    }
}

fn t2_text(v: &metrics::Seat<metrics::T2Value>) -> String {
    match v {
        metrics::Seat::Value(t) => format!(
            "{} activation windows, {} used, {} interruptions / {} hand traps, first chance {} [{}]",
            t.windows,
            t.used,
            t.t2_interruptions.len(),
            t.t2_handtraps.len(),
            t.first_window_interruptions,
            steps_text(&t.steps)
        ),
        metrics::Seat::Refused(r) => format!("refused: {} ({})", r.refused, r.action),
    }
}

fn source_text(v: &Value) -> String {
    if v.is_null() {
        return "-".into();
    }
    match (v["name"].as_str(), v["code"].as_u64()) {
        (Some(n), Some(c)) => format!("{n} #{c} [{}]", v["seen"].as_str().unwrap_or("hidden")),
        (Some(n), None) => format!("{n} [{}]", v["seen"].as_str().unwrap_or("hidden")),
        (None, Some(c)) => format!("#{c} [{}]", v["seen"].as_str().unwrap_or("hidden")),
        _ => "-".into(),
    }
}

/// Compact text of one record's T1 metrics plus the two seat-view facts.
pub fn metrics_text(
    rec: &Record, seat: i64, m: &metrics::Metrics, t1_end: &Value, lp: &Value,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "record {} (kind {}, source {}) read from seat {seat}",
        rec.id.as_deref().unwrap_or("-"),
        rec.kind,
        rec.source
    );
    match &m.termination.end {
        Some(e) => {
            let _ = writeln!(
                out,
                "termination: {} winner {:?} lp {},{} turn {}{}",
                e.kind,
                e.winner,
                e.lp[0],
                e.lp[1],
                e.turn,
                if m.termination.quit {
                    format!(" QUIT (quitter {:?})", m.termination.quitter)
                } else {
                    String::new()
                }
            );
        }
        None => {
            let _ = writeln!(out, "termination: no end recorded (quit {})", m.termination.quit);
        }
    }
    let _ = writeln!(
        out,
        "t1_length: turn player {:?}; {}; seat 0 {}; seat 1 {}",
        m.t1_length.turn_player,
        seat_counted_text(&m.t1_length.decisions),
        seat_counted_text(&m.t1_length.by_seat[0]),
        seat_counted_text(&m.t1_length.by_seat[1])
    );
    let _ = writeln!(
        out,
        "t1_plays: turn player {:?}; {}",
        m.t1_plays.turn_player,
        plays_text(&m.t1_plays.plays)
    );
    let _ = writeln!(
        out,
        "t2_interaction: turn player {:?}; {}",
        m.t2_interaction.turn_player,
        t2_text(&m.t2_interaction.t2)
    );
    let _ = writeln!(out, "interaction:");
    for (s, seat_value) in m.interaction.by_seat.iter().enumerate() {
        match seat_value {
            metrics::Seat::Value(turns) => {
                for turn in turns {
                    let windows: Vec<String> = turn
                        .windows
                        .iter()
                        .map(|w| {
                            format!(
                                "{} {}/{} [{}]",
                                w.window,
                                w.used,
                                w.offered,
                                steps_text(&w.steps)
                            )
                        })
                        .collect();
                    let _ = writeln!(out, "  seat {s} turn {}: {}", turn.turn, windows.join("; "));
                }
            }
            metrics::Seat::Refused(r) => {
                let _ = writeln!(out, "  seat {s}: refused: {} ({})", r.refused, r.action);
            }
        }
    }
    for (s, held) in m.held_unused.by_seat.iter().enumerate() {
        match held {
            metrics::Seat::Value(h) => {
                let _ = writeln!(
                    out,
                    "held_unused seat {s}: held {:?}, used {:?}, unused {:?} [{}]",
                    h.held,
                    h.used,
                    h.unused,
                    steps_text(&h.steps)
                );
            }
            metrics::Seat::Refused(r) => {
                let _ = writeln!(out, "held_unused seat {s}: refused: {}", r.refused);
            }
        }
    }
    for (s, ended) in m.ended_with_plays.by_seat.iter().enumerate() {
        let _ = writeln!(out, "ended_with_plays seat {s}: {}", seat_counted_text(ended));
    }
    for (s, attack) in m.attack_when_able.by_seat.iter().enumerate() {
        match attack {
            metrics::Seat::Value(a) => {
                let _ = writeln!(
                    out,
                    "attack_when_able seat {s}: {} / {} opportunities attacked [{}]",
                    a.attacks,
                    a.opportunities,
                    steps_text(&a.steps)
                );
            }
            metrics::Seat::Refused(r) => {
                let _ = writeln!(out, "attack_when_able seat {s}: refused: {}", r.refused);
            }
        }
    }
    for (s, turns) in m.resources.by_seat.iter().enumerate() {
        let rows: Vec<String> = turns
            .iter()
            .map(|t| {
                format!(
                    "turn {} hand {} field {} (spent {}) [{}]",
                    t.turn,
                    t.hand,
                    t.field,
                    t.spent,
                    steps_text(std::slice::from_ref(&t.step))
                )
            })
            .collect();
        let _ = writeln!(out, "resources seat {s}: {}", rows.join("; "));
    }
    let _ = writeln!(
        out,
        "kill_turn: turn {:?}, loser {:?}, LP fell {:?} [{}]",
        m.kill_turn.turn,
        m.kill_turn.loser,
        m.kill_turn.lp_fell_turns,
        steps_text(&m.kill_turn.steps)
    );
    for (s, cards) in m.cards_used.by_seat.iter().enumerate() {
        match cards {
            metrics::Seat::Value(c) => {
                let _ = writeln!(
                    out,
                    "cards_used seat {s}: {} used, {} offered combinations",
                    c.used.len(),
                    c.offered.len()
                );
                for u in &c.used {
                    let _ = writeln!(
                        out,
                        "  {} {} in {} [{}]",
                        u.kind,
                        u.code,
                        u.window,
                        steps_text(&u.steps)
                    );
                }
            }
            metrics::Seat::Refused(r) => {
                let _ = writeln!(out, "cards_used seat {s}: refused: {}", r.refused);
            }
        }
    }
    let _ = writeln!(
        out,
        "t1_end_board (viewer {seat}): turn player {}; monsters {} [{}]; spells {} [{}]; hand {}; grave {}; banished {}; last step {}",
        t1_end["turn_player"],
        t1_end["monster_count"],
        instance_list(&t1_end["monsters"]),
        t1_end["spell_count"],
        instance_list(&t1_end["spells"]),
        t1_end["hand_count"],
        t1_end["grave_count"],
        t1_end["banished_count"],
        step_value_text(&t1_end["last_step"])
    );
    let _ = writeln!(out, "lp_lost_own_turn (viewer {seat}):");
    for (s, turns) in lp["by_seat"].as_array().into_iter().flatten().enumerate() {
        for t in turns.as_array().into_iter().flatten() {
            let _ = writeln!(out, "  seat {s} turn {}: lost {}", t["turn"], t["lost"]);
            for l in t["losses"].as_array().into_iter().flatten() {
                let _ = writeln!(
                    out,
                    "    {} {} -> {} ({}) source {} | {}",
                    step_value_text(&l["step"]),
                    l["before"],
                    l["after"],
                    l["amount"],
                    source_text(&l["source"]),
                    l["text"].as_str().unwrap_or("")
                );
            }
        }
    }
    let _ = writeln!(out, "key_turns:");
    for (s, kt) in m.key_turns.seats.iter().enumerate() {
        match kt {
            metrics::Seat::Value(v) => {
                let _ = writeln!(out, "  seat {s}: {} hits", v.hits.len());
                for h in &v.hits {
                    let _ = writeln!(
                        out,
                        "    turn {} c{} {} | {}",
                        h.turn,
                        h.criterion,
                        steps_text(&h.steps),
                        h.note
                    );
                }
            }
            metrics::Seat::Refused(r) => {
                let _ = writeln!(out, "  seat {s}: refused: {}", r.refused);
            }
        }
    }
    let _ = writeln!(out, "invalid_steps: [{}]", steps_text(&m.invalid_steps));
    out
}

/// Compact text of one seat's key turns, each hit with its step ids.
pub fn key_turns_text(seat: i64, kt: &metrics::KeyTurnsSeat) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "seat {seat}: {} hits, {} invalid steps",
        kt.hits.len(),
        kt.invalid_steps.len()
    );
    for h in &kt.hits {
        let _ = writeln!(
            out,
            "  turn {} c{} {} | {}",
            h.turn,
            h.criterion,
            steps_text(&h.steps),
            h.note
        );
    }
    if !kt.invalid_steps.is_empty() {
        let _ = writeln!(out, "  invalid: {}", steps_text(&kt.invalid_steps));
    }
    out
}

fn rate_text(r: &metrics::Rate) -> String {
    match (r.rate, r.wilson95) {
        (Some(v), Some(ci)) => format!("{v:.3} (n={}, 95% CI {:.3}..{:.3})", r.n, ci[0], ci[1]),
        _ => format!("no estimate (n={})", r.n),
    }
}

fn numeric_text(n: &metrics::Numeric) -> String {
    match n.mean {
        Some(v) => format!("{v:.4} (n={})", n.n),
        None => format!("no estimate (n={})", n.n),
    }
}

/// Compact text of a corpus aggregate, with the requested window rates when given.
pub fn corpus_text(c: &metrics::Corpus, windows: &BTreeMap<String, metrics::Rate>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "{} games, {} refused seats", c.games, c.refused_seats);
    let _ = writeln!(
        out,
        "termination: {}",
        c.termination
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let _ = writeln!(out, "quit: {}", rate_text(&c.quit));
    let _ = writeln!(out, "t1_length: {}", numeric_text(&c.t1_length));
    let _ = writeln!(
        out,
        "t1_plays: {}; brick: {}",
        numeric_text(&c.t1_plays),
        rate_text(&c.brick)
    );
    let _ = writeln!(
        out,
        "t2_interaction: windows {}; used: {}",
        numeric_text(&c.t2_windows),
        rate_text(&c.t2_used)
    );
    let _ = writeln!(out, "interaction (used/offered):");
    for (w, r) in &c.interaction {
        let _ = writeln!(out, "  {w}: {}", rate_text(r));
    }
    let _ = writeln!(out, "held_unused: {}", numeric_text(&c.held_unused));
    let _ = writeln!(out, "ended_with_plays: {}", rate_text(&c.ended_with_plays));
    let _ = writeln!(out, "attack_when_able: {}", rate_text(&c.attack_when_able));
    let _ = writeln!(out, "resources (hand+field): {}", numeric_text(&c.resources));
    let _ = writeln!(out, "kill_turn: {}", numeric_text(&c.kill_turn));
    let _ = writeln!(
        out,
        "key_turns: {}",
        c.key_turns
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let _ = writeln!(out, "cards_used (used/offered):");
    for (kind, r) in &c.cards_used {
        let _ = writeln!(out, "  {kind}: {}", rate_text(r));
    }
    if !windows.is_empty() {
        let _ = writeln!(out, "requested windows:");
        for (w, r) in windows {
            let _ = writeln!(out, "  {w}: {}", rate_text(r));
        }
    }
    out
}
