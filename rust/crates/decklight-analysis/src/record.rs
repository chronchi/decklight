//! Match record v2 (`docs/design/schemas/match-record-v2.json`, `docs/design/analysis-v1.md` §1).
//!
//! The typed model covers every field the analysis tools read (both records and the stored decision
//! table); fields only a corpus job needs (`truth`, `events`, ...) stay in [`Record::raw`]. Loading
//! accepts a plain `.json` or a gzip-compressed `.json.gz` file, and refuses a document whose `format`
//! is not `decklight.match/2` with an action.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FORMAT: &str = "decklight.match/2";

/// The record's engine pin (`docs/design/analysis-v1.md` §1).
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct EngineInfo {
    #[serde(default)]
    pub core: String,
    #[serde(default)]
    pub scripts: Option<String>,
    #[serde(default)]
    pub patches: Option<String>,
    #[serde(default)]
    pub protocol: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Importer {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub version: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Deck {
    #[serde(default)]
    pub main: Vec<u32>,
    #[serde(default)]
    pub extra: Vec<u32>,
    #[serde(default)]
    pub side: Vec<u32>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub hash: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Response {
    #[serde(default)]
    pub seat: i64,
    #[serde(default)]
    pub r: String,
    #[serde(default)]
    pub opt: Option<Vec<i64>>,
    #[serde(default)]
    pub ms: Option<i64>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ResultInfo {
    #[serde(default)]
    pub winner: Option<i64>,
    #[serde(default)]
    pub reason: Option<i64>,
    #[serde(default)]
    pub turns: i64,
    #[serde(default)]
    pub surrendered: Option<bool>,
    #[serde(default)]
    pub disconnected: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct EndInfo {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub winner: Option<i64>,
    #[serde(default)]
    pub lp: [i64; 2],
    #[serde(default)]
    pub turn: i64,
    #[serde(default)]
    pub reason: Option<String>,
}

/// One decision-table row (`docs/design/analysis-v1.md` §2).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Row {
    pub k: i64,
    pub turn: i64,
    pub seat: i64,
    pub tp: i64,
    pub phase: i64,
    pub msg: i64,
    pub window: String,
    pub chain: i64,
    pub lp: [i64; 2],
    pub count: [[i64; 7]; 2],
    pub opts: Vec<Opt>,
    pub pick: Pick,
    pub valid: Valid,
    pub forced: bool,
}

/// A decision's stable id: `(turn, seat, k)`, where `k` indexes the record's `responses`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize)]
pub struct StepId {
    pub turn: i64,
    pub seat: i64,
    pub k: i64,
}

impl Row {
    /// This row's step id (`analysis-v1.md` §2: step id = `(turn, seat, k)` everywhere).
    pub fn step_id(&self) -> StepId {
        StepId { turn: self.turn, seat: self.seat, k: self.k }
    }
}

/// One option as `behaviour_log` writes it: `[kind, code, loc, seq]`.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Opt(pub String, pub i64, pub i64, pub i64);

/// The response's option index, or one index per step of a multi-step response.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Pick {
    One(i64),
    Many(Vec<i64>),
}

impl Pick {
    pub fn first(&self) -> Option<i64> {
        match self {
            Pick::One(x) => Some(*x),
            Pick::Many(v) => v.first().copied(),
        }
    }

    pub fn as_list(&self) -> Vec<i64> {
        match self {
            Pick::One(x) => vec![*x],
            Pick::Many(v) => v.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Valid {
    pub opts: bool,
    pub board: bool,
    pub codes: bool,
}

impl Valid {
    pub fn all_true() -> Valid {
        Valid { opts: true, board: true, codes: true }
    }
}

/// A v2 record. Fields the decision table does not read are still typed where the schema defines
/// them; the original document stays in [`Record::raw`] for the replay configuration and for corpus
/// tools that need `truth`/`events`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Record {
    pub format: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub created: Option<String>,
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub engine: EngineInfo,
    #[serde(default)]
    pub importer: Option<Importer>,
    #[serde(default)]
    pub cards: Option<Value>,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub game: String,
    #[serde(default)]
    pub decks: Vec<Deck>,
    #[serde(default)]
    pub seats: Vec<Value>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub result: ResultInfo,
    #[serde(default)]
    pub end: Option<EndInfo>,
    #[serde(default)]
    pub codes: Option<Value>,
    #[serde(default)]
    pub table: Vec<Row>,
    #[serde(default)]
    pub responses: Vec<Response>,
    #[serde(default)]
    pub messages: Vec<String>,
    /// MyCard: both seats' filtered message streams (`analysis-v1.md` §2, the one seat-view path).
    #[serde(default)]
    pub views: Option<Vec<Vec<String>>>,
    /// MyCard: the raw response of each of a seat's selects, in the same order as that seat's `views`.
    #[serde(default)]
    pub view_responses: Option<Vec<Vec<String>>>,
    /// MyCard: the option indices taken at each of that seat's selects (empty = outside our action space).
    #[serde(default)]
    pub view_picks: Option<Vec<Vec<Vec<i64>>>>,
    #[serde(default)]
    pub viewer: Option<i64>,
    #[serde(default)]
    pub engine_seed: Option<Vec<Value>>,
    #[serde(default)]
    pub seed: Option<Value>,
    #[serde(default)]
    pub rules: Option<Value>,
    #[serde(default)]
    pub first: Option<i64>,
    #[serde(default)]
    pub add_order: Option<Vec<u8>>,
    #[serde(default)]
    pub deck_add: Option<String>,
    #[serde(default)]
    pub truth: Option<Value>,

    /// The document exactly as read, so replay code can use fields this model does not type.
    #[serde(skip)]
    pub raw: Value,
}

impl Record {
    /// Parse one document into the typed model, keeping the original in [`Record::raw`].
    pub fn from_value(value: Value) -> Result<Record, String> {
        let mut rec: Record =
            serde_json::from_value(value.clone()).map_err(|e| format!("not a match record: {e}"))?;
        rec.raw = value;
        Ok(rec)
    }

    /// Load a `.json` or `.json.gz` record. A non-v2 document is refused with an action, as
    /// `records2.load` does.
    pub fn load(path: &Path) -> Result<Record, String> {
        let value = load_value(path)?;
        let format = value.get("format").and_then(Value::as_str).unwrap_or("");
        if format != FORMAT {
            return Err(format!(
                "{}: not a {FORMAT} record (format={format:?}); open a v2 record or re-import the game",
                path.display()
            ));
        }
        Record::from_value(value)
    }
}

/// Read a `.json` or `.json.gz` document as JSON. IO/parse failures name the file and an action.
pub fn load_value(path: &Path) -> Result<Value, String> {
    if path.to_string_lossy().ends_with(".gz") {
        return decklight_record::load_gz(path).map_err(|e| {
            format!("{}: cannot read the record: {e}; check the file is a valid gzip-compressed JSON record", path.display())
        });
    }
    let text = fs::read_to_string(path).map_err(|e| {
        format!("{}: cannot read the record: {e}; check the path and its permissions", path.display())
    })?;
    serde_json::from_str(&text).map_err(|e| {
        format!("{}: not valid JSON: {e}; check the record was not truncated", path.display())
    })
}

/// Decode a hex response/message (`""` is an empty byte string).
pub fn hex_decode(s: &str) -> Result<Vec<u8>, String> {
    if !s.len().is_multiple_of(2) {
        return Err(format!("{s:?}: an odd number of hex digits"));
    }
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|_| format!("{s:?}: not hex")))
        .collect()
}

pub fn hex_encode(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
