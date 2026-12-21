//! The v2 record gate (`docs/design/analysis-v1.md` §5, `records2.validate`): the schema rules the
//! invariants rely on, plus the invariants a schema cannot state. Every problem is reported at once;
//! a record is never passed silently.

use serde_json::Value;

use crate::record::FORMAT;

pub const WINDOWS: &[&str] =
    &["own_main", "battle", "own_chain", "opp_chain", "handtrap", "select", "yesno", "other"];
pub const END_KINDS: &[&str] = &[
    "lp0", "win_msg", "surrender", "disconnect", "no_response", "deck_out", "turn_limit", "incomplete",
];
const SOURCES: &[&str] = &["engine", "yrpx", "mycard", "stream", "converted"];
const KINDS: &[&str] = &["full", "seat"];
/// The app's game modes (`product`/`fast`/`random`/`stream`, the server's lobby) are real records too, so they
/// are in the enum with the corpus modes (`analysis-v1.md` §1).
const MODES: &[&str] = &[
    "practice", "match", "puzzle", "primer", "study", "lan", "online", "selfplay", "product", "fast",
    "random", "stream",
];

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The schema rules this crate can check without a JSON-Schema engine. It covers the fields the
/// decision table and the replay need; unknown fields are ignored, as the schema says.
pub fn schema_errors(rec: &Value) -> Vec<String> {
    let mut p = Vec::new();
    let obj = match rec.as_object() {
        Some(o) => o,
        None => return vec!["<root>: not a JSON object".into()],
    };
    let required = [
        "format", "id", "created", "app", "source", "engine", "importer", "cards", "kind", "game",
        "decks", "seats", "mode", "result", "end", "codes", "table",
    ];
    for k in required {
        if !obj.contains_key(k) {
            p.push(format!("{k}: required field is missing"));
        }
    }
    if let Some(v) = obj.get("format")
        && v.as_str() != Some(FORMAT)
    {
        p.push(format!("format: {v} is not {FORMAT:?}"));
    }
    if let Some(v) = obj.get("source") {
        match v.as_str() {
            Some(s) if SOURCES.contains(&s) => {}
            _ => p.push(format!("source: {v} is not one of {SOURCES:?}")),
        }
    }
    if let Some(v) = obj.get("kind") {
        match v.as_str() {
            Some(s) if KINDS.contains(&s) => {}
            _ => p.push(format!("kind: {v} is not one of {KINDS:?}")),
        }
    }
    if let Some(v) = obj.get("mode") {
        match v.as_str() {
            Some(s) if MODES.contains(&s) => {}
            _ => p.push(format!("mode: {v} is not one of {MODES:?}")),
        }
    }
    if let Some(v) = obj.get("engine")
        && v.get("core").and_then(Value::as_str).is_none()
    {
        p.push("engine: an object with a string core is required".into());
    }
    if let Some(v) = obj.get("importer") {
        for k in ["name", "version"] {
            if v.get(k).and_then(Value::as_str).is_none() {
                p.push(format!("importer.{k}: a string is required"));
            }
        }
    }
    if let Some(v) = obj.get("cards")
        && (v.get("pack").and_then(Value::as_str).is_none()
            || v.get("sha256").and_then(Value::as_str).is_none())
    {
        p.push("cards: pack and sha256 strings are required".into());
    }
    if let Some(v) = obj.get("decks") {
        match v.as_array() {
            Some(a) if (1..=2).contains(&a.len()) => {
                for (i, d) in a.iter().enumerate() {
                    for k in ["main", "extra"] {
                        if !d.get(k).is_some_and(Value::is_array) {
                            p.push(format!("decks[{i}].{k}: an array of codes is required"));
                        }
                    }
                }
            }
            _ => p.push("decks: an array of 1 or 2 decks is required".into()),
        }
    }
    if let Some(v) = obj.get("seats") {
        match v.as_array() {
            Some(a) if a.len() == 2 => {
                for (i, s) in a.iter().enumerate() {
                    if !matches!(s.get("type").and_then(Value::as_str), Some("human" | "bot" | "remote"))
                    {
                        p.push(format!("seats[{i}].type: human/bot/remote is required"));
                    }
                }
            }
            _ => p.push("seats: exactly 2 seats are required".into()),
        }
    }
    if let Some(v) = obj.get("result") {
        if !v.get("turns").is_some_and(Value::is_i64) {
            p.push("result.turns: an integer is required".into());
        }
        if let Some(w) = v.get("winner") {
            if !(w.is_null() || matches!(w.as_i64(), Some(0 | 1))) {
                p.push(format!("result.winner: {w} is not 0/1/null"));
            }
        } else {
            p.push("result.winner: 0/1/null is required".into());
        }
    }
    if let Some(v) = obj.get("end") {
        for k in ["kind", "winner", "lp", "turn"] {
            if !v.get(k).is_some() {
                p.push(format!("end.{k}: required field is missing"));
            }
        }
        if let Some(lp) = v.get("lp")
            && !lp.as_array().is_some_and(|a| a.len() == 2)
        {
            p.push("end.lp: two integers are required".into());
        }
    }
    if let Some(v) = obj.get("codes") {
        if !v.get("remapped").is_some_and(Value::is_u64) {
            p.push("codes.remapped: a non-negative integer is required".into());
        }
        if !v.get("unknown").is_some_and(Value::is_array) {
            p.push("codes.unknown: an array is required".into());
        }
        if let Some(g) = v.get("guessed") {
            let ok = g.as_array().is_some_and(|a| {
                a.iter().all(|x| x.as_array().is_some_and(|p| p.len() == 2 && p.iter().all(Value::is_u64)))
            });
            if !ok {
                p.push("codes.guessed: an array of [raw, mapped] integer pairs is required".into());
            }
        }
    }
    for field in ["views", "view_responses"] {
        if let Some(v) = obj.get(field) {
            let ok = v.as_array().is_some_and(|a| {
                a.len() == 2 && a.iter().all(|s| s.as_array().is_some_and(|m| m.iter().all(Value::is_string)))
            });
            if !ok {
                p.push(format!("{field}: two arrays of hex strings are required"));
            }
        }
    }
    if let Some(v) = obj.get("view_picks") {
        let ok = v.as_array().is_some_and(|a| {
            a.len() == 2
                && a.iter().all(|s| {
                    s.as_array().is_some_and(|m| {
                        m.iter().all(|p| p.as_array().is_some_and(|x| x.iter().all(Value::is_u64)))
                    })
                })
        });
        if !ok {
            p.push("view_picks: two arrays of option-index arrays are required".into());
        }
    }
    if !obj.get("table").is_some_and(Value::is_array) {
        p.push("table: an array is required".into());
    }
    match obj.get("kind").and_then(Value::as_str) {
        Some("full") => {
            for k in ["responses", "rules", "engine_seed"] {
                if !obj.contains_key(k) {
                    p.push(format!("a full record needs {k}"));
                }
            }
        }
        Some("seat") => {
            for k in ["messages", "responses", "viewer"] {
                if !obj.contains_key(k) {
                    p.push(format!("a seat record needs {k}"));
                }
            }
        }
        _ => {}
    }
    p
}

/// The §5 invariants, exactly as `records2.invariant_errors` checks them on a schema-valid record.
pub fn invariant_errors(rec: &Value) -> Vec<String> {
    let mut problems: Vec<String> = Vec::new();
    if rec.get("format").and_then(Value::as_str) != Some(FORMAT) {
        problems.push(format!("format {:?} != {FORMAT:?}", rec.get("format")));
    }
    let game = rec.get("game").and_then(Value::as_str).unwrap_or("");
    if !is_sha256(game) {
        problems.push(format!("game key {game:?} is not a sha256 hex digest"));
    }
    let rows = match rec.get("table").and_then(Value::as_array) {
        Some(r) => r.as_slice(),
        None => {
            problems.push("table is not a list".into());
            &[]
        }
    };
    let mut prev_k: i64 = -1;
    for (i, r) in rows.iter().enumerate() {
        let where_ = format!("table[{i}]");
        let k = r.get("k").and_then(Value::as_i64);
        match k {
            Some(k) if k < 0 => {
                problems.push(format!("{where_}: k {k} is not a non-negative integer"));
            }
            Some(k) if k <= prev_k => {
                problems.push(format!("{where_}: k {k} is not strictly increasing (previous {prev_k})"));
            }
            Some(k) => prev_k = k,
            None => {
                problems.push(format!("{where_}: k {:?} is not a non-negative integer", r.get("k")));
            }
        }
        let opts = r.get("opts").and_then(Value::as_array);
        let opts = match opts {
            Some(o) => o,
            None => {
                problems.push(format!("{where_}: opts is not a list"));
                continue;
            }
        };
        let pick = r.get("pick");
        let picks: Vec<&Value> = match pick {
            Some(Value::Array(a)) => {
                if a.is_empty() {
                    problems.push(format!("{where_}: an empty pick list"));
                }
                a.iter().collect()
            }
            Some(v) => vec![v],
            None => vec![&Value::Null],
        };
        // A multi-step response's later picks index their own step's options (the row keeps step 1's
        // opts), so only the first pick is checked against this row's options.
        if let Some(p) = picks.first() {
            match p.as_i64() {
                Some(x) if (0..opts.len() as i64).contains(&x) => {}
                _ => problems.push(format!(
                    "{where_}: pick {p} outside {} options",
                    opts.len()
                )),
            }
        }
        let window = r.get("window").and_then(Value::as_str).unwrap_or("");
        if !WINDOWS.contains(&window) {
            let mut sorted = WINDOWS.to_vec();
            sorted.sort_unstable();
            problems.push(format!("{where_}: window {window:?} is not one of {sorted:?}"));
        }
        let valid = r.get("valid");
        let flags_ok = valid.is_some_and(|v| {
            ["opts", "board", "codes"].iter().all(|f| v.get(*f).and_then(Value::as_bool).is_some())
        });
        if !flags_ok {
            problems.push(format!(
                "{where_}: valid flags missing (want opts/board/codes booleans, got {})",
                valid.map_or_else(|| "null".to_string(), Value::to_string)
            ));
        }
    }
    let end = rec.get("end");
    let res = rec.get("result");
    if let (Some(end), Some(res)) = (end.and_then(Value::as_object), res.and_then(Value::as_object)) {
        let kind = end.get("kind").and_then(Value::as_str).unwrap_or("");
        if !END_KINDS.contains(&kind) {
            let mut sorted = END_KINDS.to_vec();
            sorted.sort_unstable();
            problems.push(format!("end.kind {kind:?} is not one of {sorted:?}"));
        }
        if end.get("winner") != res.get("winner") {
            problems.push(format!(
                "end.winner {:?} != result.winner {:?}",
                end.get("winner"),
                res.get("winner")
            ));
        }
        if end.get("turn") != res.get("turns") {
            problems.push(format!(
                "end.turn {:?} != result.turns {:?}",
                end.get("turn"),
                res.get("turns")
            ));
        }
    }
    if rec.get("kind").and_then(Value::as_str) == Some("full")
        && !rec.get("responses").is_some_and(|r| r.as_array().is_some_and(|a| !a.is_empty()))
    {
        problems.push("a full record needs its responses".into());
    }
    if rec.get("kind").and_then(Value::as_str) == Some("full")
        && rec.get("decks").and_then(Value::as_array).map_or(0, Vec::len) != 2
    {
        let n = rec.get("decks").and_then(Value::as_array).map_or(0, Vec::len);
        problems.push(format!("a full record needs both decks (got {n})"));
    }
    if rec.get("kind").and_then(Value::as_str) == Some("seat")
        && !matches!(rec.get("viewer").and_then(Value::as_i64), Some(0 | 1))
    {
        problems.push(format!(
            "a seat record needs viewer 0/1 (got {:?})",
            rec.get("viewer")
        ));
    }
    problems
}

/// Every problem of a record: schema first, then the §5 invariants (as `records2.validate`).
pub fn problems(rec: &Value) -> Vec<String> {
    let mut p: Vec<String> = schema_errors(rec).into_iter().map(|s| format!("schema: {s}")).collect();
    if p.is_empty() {
        p = invariant_errors(rec);
    }
    p
}

/// `validate`: Err with every problem found (first 12 + a count), never a silent pass.
pub fn validate(rec: &Value) -> Result<(), String> {
    let problems = problems(rec);
    if problems.is_empty() {
        return Ok(());
    }
    let name = rec
        .get("id")
        .and_then(Value::as_str)
        .or_else(|| rec.get("game").and_then(Value::as_str))
        .unwrap_or("<record>");
    let shown = problems.iter().take(12).cloned().collect::<Vec<_>>().join("; ");
    let more = problems.len().saturating_sub(12);
    Err(format!("{name}: {shown}{}", if more > 0 { format!(" (+{more} more)") } else { String::new() }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn valid() -> Value {
        json!({
            "format": FORMAT,
            "id": "018f0000-0000-7000-8000-000000000000",
            "created": "2026-11-25T00:00:00Z",
            "app": "decklight-import/2",
            "source": "engine",
            "engine": {"core": "abc"},
            "importer": {"name": "x", "version": "2"},
            "cards": {"pack": "p", "sha256": "0".repeat(64)},
            "kind": "full",
            "game": "a".repeat(64),
            "decks": [{"main": [1], "extra": []}, {"main": [2], "extra": []}],
            "seats": [{"type": "human"}, {"type": "bot"}],
            "mode": "match",
            "rules": {"duel_flags": "1", "start_lp": 8000, "start_hand": 5, "draw_count": 1},
            "engine_seed": ["1", "2", "3", "4"],
            "responses": [{"seat": 0, "r": "00000000", "opt": [0]}],
            "result": {"winner": 1, "turns": 2},
            "end": {"kind": "lp0", "winner": 1, "lp": [0, 8000], "turn": 2},
            "codes": {"remapped": 0, "unknown": []},
            "table": [{
                "k": 0, "turn": 1, "seat": 0, "tp": 0, "phase": 1, "msg": 16,
                "window": "own_chain", "chain": 0, "lp": [8000, 8000],
                "count": [[5, 35, 15, 0, 0, 0, 0], [5, 35, 15, 0, 0, 0, 0]],
                "opts": [["pass", 0, 0, 0]], "pick": 0,
                "valid": {"opts": true, "board": true, "codes": true}, "forced": true
            }]
        })
    }

    #[test]
    fn a_valid_record_passes() {
        assert!(validate(&valid()).is_ok());
    }

    #[test]
    fn pick_outside_opts_is_refused() {
        let mut r = valid();
        r["table"][0]["pick"] = json!(3);
        let e = validate(&r).unwrap_err();
        assert!(e.contains("pick 3 outside 1 options"), "{e}");
    }

    #[test]
    fn k_must_strictly_increase() {
        let mut r = valid();
        let mut row = r["table"][0].clone();
        row["k"] = json!(0);
        r["table"].as_array_mut().unwrap().push(row);
        let e = validate(&r).unwrap_err();
        assert!(e.contains("not strictly increasing"), "{e}");
    }

    #[test]
    fn result_and_end_must_agree() {
        let mut r = valid();
        r["end"]["turn"] = json!(3);
        let e = validate(&r).unwrap_err();
        assert!(e.contains("end.turn"), "{e}");
    }
}
