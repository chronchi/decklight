//! Local scoring over validated match/2 tables. Replay substeps are a separate population.

use std::collections::BTreeMap;

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::metrics::{self, KeyHit};
use crate::record::{Record, Row, hex_decode};
use crate::{table, validate};

pub const FORMAT: &str = "decklight.score/1";
pub const PROFILE: &str = "public-core-v1";
pub const TABLE_BASIS: &str = "response_table";
pub const SCORING_BASIS: &str = "replayed_substeps";
const REGISTRY: &str = include_str!("../../../../docs/design/scoring/registry-v1.json");
const SPEC: &str = "1.0.0";
const ACTION: &str = "Supply a complete v2 record with the required evidence.";

pub fn registry() -> Vec<Value> {
    serde_json::from_str(REGISTRY).expect("the bundled scoring registry is valid JSON")
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn valid(row: &Row) -> bool {
    row.valid.opts && row.valid.board && row.valid.codes
}

/// Bind structural rows to actual response slots before any reduction.
pub fn validate_record(raw: Value) -> Result<Record, String> {
    validate::validate(&raw)?;
    let mut record = Record::from_value(raw)?;
    for (k, response) in record.responses.iter().enumerate() {
        let entry = &record.raw["responses"][k];
        let actor = entry["seat"].as_i64();
        let known_actor = matches!(actor, Some(0 | 1));
        let unknown_actor = actor == Some(-1) && record.source == "mycard" && record.kind == "full";
        if !(known_actor || unknown_actor) || !entry["r"].is_string()
            || !response.r.bytes().all(|b| b.is_ascii_hexdigit()) || response.r.len() % 2 != 0
            || (record.kind == "seat" && record.viewer != Some(response.seat))
            || response.opt.as_ref().is_some_and(|p| p.iter().any(|i| !(0..64).contains(i)))
        {
            return Err(format!("invalid response identity or reply at responses[{k}]"));
        }
    }
    let mut turns = BTreeMap::new();
    let mut previous_turn = 0;
    for row in &mut record.table {
        let response = record.responses.get(row.k as usize);
        let picks = row.pick.as_list();
        if !matches!(row.seat, 0 | 1) || !matches!(row.tp, 0 | 1) || row.turn < 1
            || row.turn < previous_turn || row.turn > record.result.turns
            || response.is_none_or(|r| r.seat != -1 && r.seat != row.seat)
            || response.and_then(|r| r.opt.as_ref()).is_some_and(|opt| !opt.is_empty() && *opt != picks)
            || (record.kind == "seat" && record.viewer != Some(row.seat))
            || (valid(row) && row.window != table::window(row.seat, row.msg, row.tp, &row.opts))
            || (valid(row) && row.forced != (row.opts.len() == 1 && picks.len() == 1))
            || picks.iter().any(|i| !(0..64).contains(i))
            || row.count.iter().flatten().any(|n| !(0..=i64::from(u32::MAX)).contains(n))
            || turns.insert(row.turn, row.tp).is_some_and(|tp| tp != row.tp)
        {
            return Err(format!("invalid decision identity or state at response {}", row.k));
        }
        if response.is_some_and(|r| r.seat == -1) {
            row.valid.opts = false;
        }
        previous_turn = row.turn;
    }
    if record.first.is_some_and(|first| !matches!(first, 0 | 1)
        || turns.get(&1).is_some_and(|tp| *tp != first))
    {
        return Err("first player conflicts with the decision table".into());
    }
    if record.end.as_ref().is_none_or(|end| {
        end.turn < 0 || end.lp.iter().any(|lp| i32::try_from(*lp).is_err())
    }) {
        return Err("invalid recorded game end".into());
    }
    Ok(record)
}

#[derive(Clone, Copy)]
struct Coverage {
    observed: usize,
    invalid: usize,
    missing_responses: usize,
}

impl Coverage {
    fn of<'a>(rows: impl Iterator<Item = &'a Row>, missing_responses: usize) -> Self {
        let (mut observed, mut invalid) = (0, 0);
        for row in rows {
            if valid(row) { observed += 1; } else { invalid += 1; }
        }
        Self { observed, invalid, missing_responses }
    }

    fn status(self) -> &'static str {
        if self.observed == 0 { "unavailable" }
        else if self.invalid > 0 || self.missing_responses > 0 { "partial" }
        else { "observed" }
    }

    fn exclusions(self) -> Value {
        json!({"invalid_rows":self.invalid,"missing_response_rows":self.missing_responses})
    }
}

fn no_value(reason: &str, coverage: Coverage) -> Value {
    json!({"status":"unavailable","value":null,"n":0,"reason":reason,"action":ACTION,
           "excluded":coverage.exclusions()})
}

fn estimate(value: impl Serialize, n: usize, coverage: Coverage) -> Value {
    if coverage.observed == 0 {
        return no_value(if coverage.invalid > 0 { "invalid_rows" } else { "missing_decision_rows" }, coverage);
    }
    json!({"status":coverage.status(),"value":value,"n":n,"excluded":coverage.exclusions()})
}

/// The full-record baseline is the explicit configured initial LP. A seat baseline comes
/// directly from its one recorded START packet. Puzzles may set LP outside the duel rules.
fn initial_lp(rec: &Record) -> Option<[i64; 2]> {
    if rec.kind == "seat" {
        let mut starts = rec.messages.iter().filter_map(|hex| {
            if !hex.is_ascii() { return None; }
            let raw = hex_decode(hex).ok()?;
            (raw.first() == Some(&(decklight_core::constants::MSG_START as u8))).then_some(raw)
        });
        let start = starts.next()?;
        if starts.next().is_some() || start.len() != 18 || Some(i64::from(start[1] & 15)) != rec.viewer {
            return None;
        }
        let read = |p| i64::from(i32::from_le_bytes(start[p..p + 4].try_into().unwrap()));
        let lp = [read(2), read(6)];
        return lp.iter().all(|n| *n > 0).then_some(lp);
    }
    if rec.mode.as_deref() == Some("puzzle") {
        return None;
    }
    let lp = rec.rules.as_ref()?.get("start_lp")?.as_i64()?;
    (lp > 0 && i32::try_from(lp).is_ok()).then_some([lp; 2])
}

struct LpEvidence {
    starting_lp: Option<[i64; 2]>,
    comparisons: usize,
    excluded: usize,
    losses: [Vec<KeyHit>; 2],
}

fn lp_evidence(rec: &Record) -> LpEvidence {
    let mut evidence = LpEvidence {
        starting_lp: initial_lp(rec), comparisons: 0, excluded: 0, losses: Default::default(),
    };
    let mut before: Option<&Row> = None;
    for row in &rec.table {
        if !valid(row) || row.lp.iter().any(|lp| i32::try_from(*lp).is_err()) {
            evidence.excluded += 1;
            before = None;
            continue;
        }
        let previous = if row.k == 0 && row.turn == 1 {
            evidence.starting_lp
        } else {
            before.filter(|prev| prev.k + 1 == row.k).map(|prev| prev.lp)
        };
        if let Some(previous) = previous {
            evidence.comparisons += 1;
            for seat in 0..2 {
                if row.lp[seat] < previous[seat] {
                    let mut steps = Vec::new();
                    if let Some(prev) = before { steps.push(prev.step_id()); }
                    steps.push(row.step_id());
                    evidence.losses[seat].push(KeyHit {
                        criterion: 3, turn: row.turn, steps,
                        note: format!("observed LP fell from {} to {}", previous[seat], row.lp[seat]),
                        note_msg: None, note_args: None,
                    });
                }
            }
        } else {
            evidence.excluded += 1;
        }
        before = Some(row);
    }
    evidence
}

fn per_seat(
    rec: &Record, missing: usize, predicate: impl Fn(&Row) -> bool,
    reduce: impl Fn(usize, Coverage) -> Value,
) -> Value {
    let values = std::array::from_fn::<_, 2, _>(|seat| {
        let coverage = Coverage::of(
            rec.table.iter().filter(|r| r.seat == seat as i64 && predicate(r)), missing,
        );
        let mut value = if rec.kind == "seat" && rec.viewer != Some(seat as i64) {
            no_value("hidden_seat", coverage)
        } else {
            reduce(seat, coverage)
        };
        value["seat"] = json!(seat);
        value
    });
    let n: u64 = values.iter().filter_map(|v| v["n"].as_u64()).sum();
    let status = if values.iter().all(|v| v["status"] == "observed") { "observed" }
        else if values.iter().all(|v| v["status"] == "unavailable") { "unavailable" }
        else { "partial" };
    json!({"status":status,"n":n,"value":if status == "unavailable" { Value::Null } else { json!(values) },
           "seat_coverage":values})
}

fn structural(rec: &Record, id: &str) -> Value {
    let missing = if rec.kind == "full" { rec.responses.len() - rec.table.len() } else { 0 };
    let all = Coverage::of(rec.table.iter(), missing);
    let opening = |r: &Row| r.turn == 1;
    let idle = |r: &Row| r.tp == r.seat && r.msg == 0xB;
    let first = rec.table.iter().find(|r| r.turn == 1).map(|r| r.tp);
    match id {
        "game_ending" => json!({"status":"observed","n":1,"value":metrics::termination(rec)}),
        "opening_decisions" => {
            let result = metrics::t1_length(rec);
            per_seat(rec, missing, opening, |s,c| estimate(&result.by_seat[s],
                rec.table.iter().filter(|r| opening(r) && r.seat == s as i64 && valid(r) && !r.forced).count(), c))
        }
        "opening_plays" | "turn_two_response_windows" => {
            let turn = if id == "opening_plays" { 1 } else { 2 };
            let Some(seat) = first else { return no_value("missing_opening_seat", all); };
            let coverage = Coverage::of(rec.table.iter().filter(|r| r.turn == turn && r.seat == seat), missing);
            let mut out = if rec.kind == "seat" && rec.viewer != Some(seat) {
                no_value("hidden_seat", coverage)
            } else if coverage.observed == 0 && coverage.invalid == 0 {
                no_value(if turn == 2 {"missing_turn_two_decisions"} else {"missing_opening_decisions"}, coverage)
            } else if turn == 1 {
                estimate(metrics::t1_plays(rec).plays, 1, coverage)
            } else {
                estimate(metrics::t2_interaction(rec).t2, 1, coverage)
            };
            out["seat"] = json!(seat);
            out
        }
        "activation_windows" => {
            let result = metrics::interaction(rec);
            per_seat(rec, missing, |_| true, |s,c| {
                let n = rec.table.iter().filter(|r| r.seat == s as i64 && valid(r)
                    && r.opts.iter().any(|o| o.0 == "activate")).count();
                estimate(&result.by_seat[s], n, c)
            })
        }
        "unused_hand_responses" => {
            let result = metrics::held_unused(rec);
            per_seat(rec, missing, |_| true, |s,c| estimate(&result.by_seat[s], 1, c))
        }
        "ended_with_plays_available" => {
            let result = metrics::ended_with_plays(rec);
            per_seat(rec, missing, idle, |s,c| estimate(&result.by_seat[s], c.observed, c))
        }
        "attack_use_rate" => {
            let result = metrics::attack_when_able(rec);
            per_seat(rec, missing, |r| r.tp == r.seat && r.msg == 0xA, |s,c| {
                if let metrics::Seat::Value(a) = &result.by_seat[s] && a.opportunities > 0 {
                    return estimate(json!({"rate":a.attacks as f64 / a.opportunities as f64,
                                          "numerator":a.attacks,"denominator":a.opportunities,
                                          "steps":a.steps,"attack_steps":a.attack_steps}),
                                    a.opportunities as usize, c);
                }
                no_value(if c.observed == 0 {"missing_battle_decisions"} else {"no_attack_opportunities"}, c)
            })
        }
        "hand_and_field_counts" | "hand_field_drop" => {
            let resources = metrics::resources(rec);
            let n = resources.by_seat.iter().map(Vec::len).sum();
            if id == "hand_field_drop" {
                let drops = resources.by_seat.map(|rows| rows.into_iter().map(|r| {
                    json!({"turn":r.turn,"drop":r.spent,"step":r.step})
                }).collect::<Vec<_>>());
                estimate(drops, n, all)
            } else {
                estimate(resources, n, all)
            }
        }
        "ending_turn_and_lp_losses" => {
            let lp = lp_evidence(rec);
            let end = rec.end.as_ref().expect("validated ending");
            let loser = end.winner.map(|winner| 1 - winner);
            let losses = if let Some(loser) = loser && lp.comparisons > 0 {
                let mut first_by_turn = BTreeMap::new();
                for loss in &lp.losses[loser as usize] {
                    first_by_turn.entry(loss.turn).or_insert(loss);
                }
                json!(first_by_turn.values().collect::<Vec<_>>())
            } else { Value::Null };
            let status = if losses.is_null() || lp.excluded > 0 || missing > 0 { "partial" } else { "observed" };
            json!({"status":status,"n":1,"value":{"turn":end.turn,"loser":loser,"lp_losses":losses,
                   "lp_coverage":{"starting_lp":lp.starting_lp,"comparisons":lp.comparisons,"excluded":lp.excluded,
                   "reason":if loser.is_none() {Some("unknown_loser")} else if lp.comparisons == 0 {
                       Some("missing_lp_transitions")
                   } else {None}}}})
        }
        "card_offers_and_picks" => {
            let result = metrics::cards_used(rec);
            per_seat(rec, missing, |_| true, |s,c| estimate(&result.by_seat[s], c.observed,c))
        }
        "turn_highlights" => {
            let lp = lp_evidence(rec);
            per_seat(rec, missing, |_| true, |s,c| {
                let metrics::Seat::Value(mut h) = metrics::key_turns(rec, s as i64) else { unreachable!() };
                h.hits.retain(|hit| {
                    hit.criterion != 3 && (!(1..=2).contains(&hit.criterion) ||
                        (missing == 0 && rec.table.iter().all(|r| r.turn != hit.turn || r.seat != s as i64 || valid(r))))
                });
                h.hits.extend(lp.losses[s].iter().find(|hit| {
                    rec.table.iter().find(|r| Some(r.k) == hit.steps.last().map(|step| step.k))
                        .is_some_and(|row| row.tp == s as i64)
                }).cloned());
                h.hits.sort_by_key(|hit| (hit.turn, hit.criterion, hit.steps.first().map(|s| s.k)));
                if c.observed == 0 && c.invalid > 0 {
                    return json!({"status":"partial","n":0,"value":h,"excluded":c.exclusions()});
                }
                let mut out = estimate(h, c.observed, c);
                out["lp_coverage"] = json!({"starting_lp":lp.starting_lp,"comparisons":lp.comparisons,
                                           "excluded":lp.excluded});
                out
            })
        }
        _ => unreachable!("only implemented registry entries reach the reducer"),
    }
}

pub fn report(rec: &Record, input_sha256: &str, metric: Option<&str>, seat: Option<i64>) -> Value {
    let mut metrics = Vec::new();
    for mut entry in registry().into_iter().filter(|e| metric.is_none_or(|id| e["id"] == id))
        .filter(|e| metric.is_some() || e["available_in_slice"] == true)
    {
        let mut result = if entry["available_in_slice"] == true {
            structural(rec, entry["id"].as_str().unwrap())
        } else {
            json!({"status":"unavailable","value":null,"n":0,"reason":"missing_replay_evidence",
                   "action":"Use a structural metric with this v2 table."})
        };
        if let Some(seat) = seat.filter(|s| matches!(s, 0 | 1)) {
            if let Some(value) = result.get("seat_coverage") {
                result = value[seat as usize].clone();
            } else if result["seat"].as_i64().is_some_and(|s| s != seat) {
                result = no_value("seat_outside_metric_population", Coverage::of(std::iter::empty(), 0));
            }
        }
        let result = result.as_object().expect("metric result is an object");
        let fields = entry.as_object_mut().unwrap();
        let seat_scope = fields.remove("seat").unwrap_or(Value::Null);
        fields.extend(result.clone());
        fields.insert("seat_scope".into(), seat_scope);
        if let Some(s) = result.get("seat").cloned().or(seat.map(|s| json!(s))) {
            fields.insert("seat".into(), s);
        } else {
            fields.insert("seat".into(), Value::Null);
        }
        for name in ["reason", "action", "excluded"] {
            fields.entry(name).or_insert(Value::Null);
        }
        if fields["status"] == "unavailable" && fields["reason"].is_null() {
            fields.insert("reason".into(), json!("no_eligible_seat"));
            fields.insert("action".into(), json!(ACTION));
        }
        fields.insert("variant".into(), json!("observed"));
        fields.insert("dimensions".into(), json!({}));
        fields.insert("games".into(), json!(1));
        fields.insert("se".into(), Value::Null);
        fields.insert("interval".into(), Value::Null);
        metrics.push(entry);
    }
    json!({
        "format":FORMAT,
        "spec":{"version":SPEC,"registry_sha256":digest(REGISTRY.as_bytes())},
        "profile":{"id":PROFILE,"sha256":digest(format!("{PROFILE}\n{SPEC}\n{REGISTRY}").as_bytes())},
        "scorer":{"version":env!("CARGO_PKG_VERSION"),"encoder":null,"inference":null},
        "inputs":[{"sha256":input_sha256,"format":rec.format,"source":rec.source,"kind":rec.kind,"viewer":rec.viewer}],
        "provenance":{"importer":rec.importer,"recorded_engine":rec.engine,"replay_status":"table_only","models":[]},
        "population":{"scope":"game","row_basis":TABLE_BASIS,"responses":rec.responses.len(),"rows":rec.table.len(),
                      "valid_rows":rec.table.iter().filter(|r| valid(r)).count(),
                      "responses_unknown_actor":rec.responses.iter().filter(|r| r.seat == -1).count()},
        "metrics":metrics,
        "diagnostics":[]
    })
}

/// Adjacent value change in the current actor's perspective.
pub fn value_change(current: f64, actor: i64, next: f64, next_actor: i64) -> Option<f64> {
    value_level(current, actor)?;
    value_level(next, next_actor)?;
    Some(50.0 * (if actor == next_actor { next } else { -next } - current))
}

pub fn value_level(value: f64, actor: i64) -> Option<f64> {
    ((-1.0..=1.0).contains(&value) && matches!(actor, 0 | 1)).then_some(50.0 * (1.0 + value))
}

/// First turn-two value for the opening player, using the first turn-two actor as fallback.
pub fn turn_two_level(first: i64, rows: &[(i64, i64, Option<f64>)]) -> Option<f64> {
    let (_, actor, value) = rows.iter().find(|(turn, actor, _)| *turn == 2 && *actor == first)
        .or_else(|| rows.iter().find(|(turn, _, _)| *turn == 2))?;
    let value = (*value)?;
    value_level(value, *actor)?;
    value_level(value * if *actor == first { 1.0 } else { -1.0 }, first)
}

#[derive(Debug, Serialize)]
pub struct Substep {
    pub substep: usize,
    #[serde(flatten)]
    pub row: Row,
    pub legal_mask: Vec<u8>,
    pub chosen_code: i64,
}

#[derive(Debug, Serialize)]
pub struct ReplayEvidence {
    pub row_basis: &'static str,
    pub responses: usize,
    pub forced_steps: usize,
    pub rows: Vec<Substep>,
    /// Pairs of indices into rows. Invalid observations cannot be used as endpoints.
    pub adjacency: Vec<[usize; 2]>,
}

/// Replay each response to get the successive option lists and masks. A merged table
/// alone cannot produce this evidence. The table's validity applies to every substep
/// unless a more specific backend check supplies it.
pub fn replay_substeps(rec: &Record, ctx: &table::Ctx) -> Result<ReplayEvidence, String> {
    if rec.kind != "full" || rec.table.len() != rec.responses.len() {
        return Err("missing replay evidence: supply a full replay with matching response rows".into());
    }
    let mut out = ReplayEvidence {
        row_basis: SCORING_BASIS, responses: rec.responses.len(),
        forced_steps: 0, rows: Vec::new(), adjacency: Vec::new(),
    };
    let mut preceding = None;
    let replayed = table::walk_full(rec, ctx, Some(&mut |substep, row, obs| {
        let mut row = row.clone();
        row.valid = rec.table[row.k as usize].valid.clone();
        if !valid(&row) {
            preceding = None;
        }
        if row.forced {
            out.forced_steps += 1;
            return;
        }
        let idx = out.rows.len();
        if let Some(prev) = preceding && valid(&row) {
            out.adjacency.push([prev, idx]);
        }
        preceding = valid(&row).then_some(idx);
        let chosen_code = row.opts[row.pick.first().unwrap() as usize].1;
        out.rows.push(Substep { substep, row, legal_mask: obs.action_mask.to_vec(), chosen_code });
    }))?;
    for (mut got, stored) in replayed.into_iter().zip(&rec.table) {
        got.valid = stored.valid.clone();
        if got != *stored || rec.responses[got.k as usize].seat != got.seat {
            return Err(format!("response {}: replay evidence disagrees with the stored decision", got.k));
        }
    }
    Ok(out)
}
