//! The Ask tools over the live tournament provider and the shared draft engine.
//!
//! `tournament_decks` (flat `search`/`show`) and `deck_draft` take the JSON a model emits,
//! normalize only what models routinely vary (whole numbers as `6.0` or `"6"`, section and op
//! case, an omitted `count` of 1), reject everything else, and return the Ask envelope
//! `{summary, ref, block}`. `summary` is the compact model view, `ref` names the records or the
//! draft base and hashes, and `block` is `null`: this slice is text-only and the app's tool trail
//! shows the argument line and the output rows.
//!
//! Live search and show are the only operations that touch the network. They go through
//! [`LiveProvider`], whose real implementation is the fixed YGOPRODeck host in [`crate::live`];
//! the tests pass a canned provider, so every argument, draft and error path runs offline. A
//! draft from an empty or saved base never calls the provider at all.
//!
//! Everything that is not the fetch is a pure function: the argument contract, the draft
//! operations and the result envelopes. A live base is identified by its provider id, name, URL
//! and `list_sha256`; a live base requires the expected `list_sha256` from a previous result, so a
//! list that changed between reading and drafting is refused as stale. Citation `references` are
//! at most [`MAX_REFERENCES`] ids plus the `list_sha256` a result showed; they are echoed, never
//! re-fetched, and the base id's hash is checked against the fetched list.
//!
//! A record's `format` is the event source's tag (`null` = not recorded), never a legality claim.
//! The draft validation is the shared structural report (`standard-structural`), and the result
//! labels it as such: no banlist, card database, alias or card-type check runs.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value, json};

use crate::{
    ArchetypeMatch, BaseContent, BaseIdentity, Change, DraftError, Format, Query, SECTIONS,
    SourceRef, draft, empty_base, list_sha256, live, saved_base,
};

/// The model's default page: `limits.rows_per_result` in `config/ask/tools.v3.json`.
pub const MAX_ROWS: usize = 20;
/// Search's default `limit`; the schema caps it at [`MAX_ROWS`].
pub const DEFAULT_LIMIT: usize = 5;
/// The plan's cap on the lists a draft may cite.
pub const MAX_REFERENCES: usize = 3;
/// Longest event/archetype filter accepted (a model that pastes a whole page is refused).
const MAX_FILTER_CHARS: usize = 120;
/// Longest saved-deck id accepted (the store's own ids are far shorter).
const MAX_ID_CHARS: usize = 120;

/// The live tournament provider the tools call. The real implementation is [`Host`]; a test
/// passes canned results so no unit test touches the network.
pub trait LiveProvider {
    /// Search the provider and return the whole `tournament_decks` envelope.
    fn search(&self, query: &Query, cancel: &AtomicBool) -> Result<Value, String>;
    /// Fetch one list by its provider id.
    fn show(&self, id: &str, cancel: &AtomicBool) -> Result<live::LiveDeck, String>;
}

/// The real provider: the fixed YGOPRODeck host, one request at a time, all bounds in [`crate::live`].
pub struct Host;

impl LiveProvider for Host {
    fn search(&self, query: &Query, cancel: &AtomicBool) -> Result<Value, String> {
        live::search(query, cancel)
    }

    fn show(&self, id: &str, cancel: &AtomicBool) -> Result<live::LiveDeck, String> {
        live::show(id, cancel)
    }
}

/// A saved deck as the server resolved it: id, display name and the exact `.ydk` text. The bytes
/// are re-parsed strictly, so the draft's identity is derived from what the file really holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedDeck {
    pub id: String,
    pub name: String,
    pub text: String,
}

/// A whole number, including the encodings models emit (`6`, `6.0`, `"6"`). The same helper guards
/// every other Ask tool (`ask::host::whole`).
pub fn whole(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
        .or_else(|| {
            value
                .as_f64()
                .filter(|f| f.fract() == 0.0 && *f >= 0.0 && *f <= u32::MAX as f64)
                .map(|f| f as u64)
        })
}

fn known_keys(object: &Map<String, Value>, allowed: &[&str], tool: &str) -> Result<(), String> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "unknown argument `{key}` for {tool}; it takes {}",
                allowed.join(", ")
            ));
        }
    }
    Ok(())
}

fn as_object<'a>(args: &'a Value, tool: &str) -> Result<&'a Map<String, Value>, String> {
    args.as_object()
        .ok_or_else(|| format!("{tool} arguments must be a JSON object"))
}

/// A string argument: absent/null is `None`, a non-string is an error, and the text is trimmed
/// (an empty string stays `Some("")` so the caller can name the field in its own error).
fn text(args: &Value, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.trim().to_string())),
        Some(v) => Err(format!("`{key}` must be text, got {v}")),
    }
}

fn required_text(args: &Value, key: &str) -> Result<String, String> {
    text(args, key)?.ok_or_else(|| format!("give `{key}`"))
}

fn integer(args: &Value, key: &str) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => whole(v)
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be a whole number, got {v}")),
    }
}

fn check_filter_len(key: &str, value: &str) -> Result<(), String> {
    if value.chars().count() > MAX_FILTER_CHARS {
        return Err(format!(
            "`{key}` is longer than {MAX_FILTER_CHARS} characters; give a shorter text"
        ));
    }
    Ok(())
}

fn stopped(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err("stopped".into())
    } else {
        Ok(())
    }
}

/// A provider id is `provider:digits` (today `ygoprodeck:<deckNum>`); anything else, including a
/// path or URL, is refused before a request is built.
fn live_id_ok(id: &str) -> bool {
    id.strip_prefix("ygoprodeck:")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// One optional `live:` prefix on a provider id; the id itself stays `provider:digits`.
fn strip_live_prefix(id: &str) -> Result<String, String> {
    let id = id.trim();
    let id = id.strip_prefix("live:").unwrap_or(id).trim();
    if id.is_empty() {
        return Err("the list id is empty; use an id from a search row".into());
    }
    if id.starts_with("live:") {
        return Err("accept one `live:` prefix only".into());
    }
    if !live_id_ok(id) {
        return Err(format!(
            "{id:?} is not a tournament list id; use the `id` from a search row (ygoprodeck:<number>)"
        ));
    }
    Ok(id.to_string())
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.chars().all(|c| c.is_ascii_hexdigit())
}

fn ensure_envelope(value: Value, id: &str) -> Value {
    match value {
        Value::Object(mut map) if map.contains_key("summary") => {
            map.entry("ref")
                .or_insert_with(|| json!({"records": [id]}));
            map.entry("block").or_insert(Value::Null);
            Value::Object(map)
        }
        other => json!({
            "summary": other,
            "ref": {"records": [id]},
            "block": Value::Null,
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// tournament_decks

fn search(
    provider: &dyn LiveProvider,
    args: &Value,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    if text(args, "id")?.is_some() {
        return Err("search does not take `id`; use `mode: \"show\"` for one list".into());
    }
    stopped(cancel)?;
    let archetype = text(args, "archetype")?;
    if let Some(value) = &archetype {
        check_filter_len("archetype", value)?;
    }
    let archetype_match = match text(args, "archetype_match")?.as_deref() {
        None | Some("") => None,
        Some(match_text) => {
            if archetype.as_deref().is_none_or(|value| value.is_empty()) {
                return Err("`archetype_match` needs `archetype`".into());
            }
            Some(match match_text.to_ascii_lowercase().as_str() {
                "exact" => ArchetypeMatch::Exact,
                "prefix" => ArchetypeMatch::Prefix,
                other => {
                    return Err(format!(
                        "`archetype_match` must be exact or prefix, got {other:?}; omit it for the provider's name-term match"
                    ));
                }
            })
        }
    };
    let format = match text(args, "format")?.as_deref() {
        None | Some("") => None,
        Some(format_text) => Some(Format::parse(format_text).ok_or_else(|| {
            format!("`format` must be tcg or ocg, got {format_text:?}; omit it to search both")
        })?),
    };
    let from = text(args, "from")?.filter(|value| !value.is_empty());
    let to = text(args, "to")?.filter(|value| !value.is_empty());
    let rank_max = integer(args, "rank_max")?
        .filter(|n| *n > 0)
        .map(|n| u32::try_from(n).map_err(|_| "`rank_max` is too large".to_string()))
        .transpose()?;
    if args.get("rank_max").is_some_and(|v| !v.is_null()) && rank_max.is_none() {
        return Err(format!(
            "`rank_max` must be a whole number from 1, got {}",
            args["rank_max"]
        ));
    }
    let event = text(args, "event")?.filter(|value| !value.is_empty());
    if let Some(value) = &event {
        check_filter_len("event", value)?;
    }
    let limit = match integer(args, "limit")? {
        None => DEFAULT_LIMIT,
        Some(n) if (1..=MAX_ROWS as u64).contains(&n) => n as usize,
        Some(n) => {
            return Err(format!(
                "`limit` must be a whole number from 1 to {MAX_ROWS}, got {n}"
            ));
        }
    };
    provider.search(
        &Query {
            archetype,
            archetype_match,
            format,
            from,
            to,
            rank_max,
            event,
            limit: Some(limit),
        },
        cancel,
    )
}

fn show(
    provider: &dyn LiveProvider,
    args: &Value,
    names: &BTreeMap<u32, String>,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    let id = strip_live_prefix(&required_text(args, "id")?)?;
    for key in [
        "archetype",
        "archetype_match",
        "format",
        "from",
        "to",
        "rank_max",
        "event",
        "limit",
    ] {
        if args.get(key).is_some_and(|value| !value.is_null()) {
            return Err(format!(
                "`mode: \"show\"` takes only `id`; `{key}` is a search filter"
            ));
        }
    }
    stopped(cancel)?;
    let deck = provider.show(&id, cancel)?;
    Ok(ensure_envelope(live::show_result(&deck, names), &deck.id))
}

/// `tournament_decks`: one live list (`show`) or bounded rows from a live provider search.
///
/// The search goes to the fixed YGOPRODeck category and is bounded by [`crate::live`]; its result
/// carries the source, fetch time, pages/rows scanned and what the scan did not cover.
pub fn tournament_decks(
    provider: &dyn LiveProvider,
    args: &Value,
    names: &BTreeMap<u32, String>,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    let object = as_object(args, "tournament_decks")?;
    known_keys(
        object,
        &[
            "mode",
            "id",
            "archetype",
            "archetype_match",
            "format",
            "from",
            "to",
            "rank_max",
            "event",
            "limit",
        ],
        "tournament_decks",
    )?;
    let mode = required_text(args, "mode")?;
    match mode.to_ascii_lowercase().as_str() {
        "search" => search(provider, args, cancel),
        "show" => show(provider, args, names, cancel),
        other => Err(format!("`mode` must be search or show, got {other:?}")),
    }
}

// ---------------------------------------------------------------------------------------------
// deck_draft

fn section_name(object: &Map<String, Value>, key: &str, index: usize) -> Result<String, String> {
    let text = object
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| format!("change {index}: `{key}` must be main, extra or side"))?;
    if !SECTIONS.contains(&text.as_str()) {
        return Err(format!(
            "change {index}: `{key}` must be main, extra or side, got {text:?}"
        ));
    }
    Ok(text)
}

fn integer_field(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
    minimum: u32,
    maximum: u32,
) -> Result<Option<u32>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let number = whole(value).ok_or_else(|| {
                format!("change {index}: `{key}` must be a whole number, got {value}")
            })?;
            if number < u64::from(minimum) || number > u64::from(maximum) {
                return Err(format!(
                    "change {index}: `{key}` must be between {minimum} and {maximum}, got {number}"
                ));
            }
            Ok(Some(number as u32))
        }
    }
}

fn change_keys(object: &Map<String, Value>, allowed: &[&str], index: usize) -> Result<(), String> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("change {index}: unknown field `{key}`"));
        }
    }
    Ok(())
}

fn change(value: &Value, index: usize) -> Result<Change, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("change {index}: must be a JSON object"))?;
    let op = object
        .get("op")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| format!("change {index}: `op` must be add, remove or move"))?;
    match op.as_str() {
        "add" | "remove" => {
            change_keys(object, &["op", "section", "code", "count"], index)?;
            let section = section_name(object, "section", index)?;
            let code = integer_field(object, "code", index, 1, u32::MAX)?
                .ok_or_else(|| format!("change {index}: give `code`"))?;
            // A model omits `count` for one copy; that is the schema's default.
            let count = integer_field(object, "count", index, 1, crate::draft::MAX_CARDS)?
                .unwrap_or(1);
            if op == "add" {
                Ok(Change::Add {
                    section,
                    code,
                    count,
                })
            } else {
                Ok(Change::Remove {
                    section,
                    code,
                    count,
                })
            }
        }
        "move" => {
            change_keys(object, &["op", "from", "to", "code", "count"], index)?;
            let from = section_name(object, "from", index)?;
            let to = section_name(object, "to", index)?;
            if from == to {
                return Err(format!(
                    "change {index}: move from and to are both {from:?}; moves change section"
                ));
            }
            let code = integer_field(object, "code", index, 1, u32::MAX)?
                .ok_or_else(|| format!("change {index}: give `code`"))?;
            let count = integer_field(object, "count", index, 1, crate::draft::MAX_CARDS)?
                .unwrap_or(1);
            Ok(Change::Move {
                from,
                to,
                code,
                count,
            })
        }
        other => Err(format!(
            "change {index}: `op` must be add, remove or move, got {other:?}"
        )),
    }
}

fn changes(args: &Value) -> Result<Vec<Change>, String> {
    let value = args
        .get("changes")
        .ok_or("`changes` is required; pass an array, possibly empty")?;
    let array = value.as_array().ok_or_else(|| {
        format!(
            "`changes` must be a JSON array of operations, got {}; pass the operations inline, not as text",
            match value {
                Value::String(_) => "a string".to_string(),
                other => other.to_string(),
            }
        )
    })?;
    if array.len() > crate::draft::MAX_CARDS as usize {
        return Err(format!(
            "a draft takes at most {} changes",
            crate::draft::MAX_CARDS
        ));
    }
    array
        .iter()
        .enumerate()
        .map(|(index, value)| change(value, index))
        .collect()
}

fn expect_sha256(args: &Value) -> Result<Option<String>, String> {
    let Some(value) = text(args, "expect_list_sha256")? else {
        return Ok(None);
    };
    if !is_sha256(&value) {
        return Err(
            "`expect_list_sha256` must be the 64-character hex `list_sha256` a previous result showed"
                .into(),
        );
    }
    Ok(Some(value))
}

/// A saved-deck id or unique name: no separators, no `..`, no `ydk:`/path shape. The store
/// resolves the key; this guard keeps a hand-crafted id from ever becoming a path.
fn check_saved_key(key: &str) -> Result<(), String> {
    if key.is_empty() {
        return Err("a saved base needs the id or name of a saved deck".into());
    }
    if key.chars().count() > MAX_ID_CHARS {
        return Err(format!(
            "a saved deck id is at most {MAX_ID_CHARS} characters; use the id from `deck`"
        ));
    }
    if key.contains('/') || key.contains('\\') || key.contains("..") || key.starts_with("ydk:") {
        return Err(
            "a file path is not accepted; use `kind: \"live\"` or the id/name of a saved deck from `deck`"
                .into(),
        );
    }
    Ok(())
}

/// The live base from one fetched list: sections, `list_sha256` and provider identity.
fn live_base(deck: live::LiveDeck) -> BaseContent {
    let list_sha256 = list_sha256(&deck.sections);
    let source = SourceRef::Live {
        id: deck.id.clone(),
        name: deck.name.clone(),
        url: deck.url.clone(),
        list_sha256: list_sha256.clone(),
    };
    BaseContent {
        sections: deck.sections,
        identity: BaseIdentity::Live {
            id: deck.id,
            name: deck.name,
            url: deck.url,
            list_sha256,
        },
        source: Some(source),
    }
}

fn base(
    provider: &dyn LiveProvider,
    args: &Value,
    expect: Option<&str>,
    resolve_saved: &dyn Fn(&str) -> Result<SavedDeck, String>,
    cancel: &AtomicBool,
) -> Result<BaseContent, String> {
    let object = args
        .get("base")
        .and_then(Value::as_object)
        .ok_or("`base` must be an object such as {\"kind\": \"empty\"}")?;
    known_keys(object, &["kind", "id"], "base")?;
    let kind = object
        .get("kind")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .ok_or("`base.kind` must be empty, saved or live")?;
    let id = match object.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => {
            let value = value.trim().to_string();
            if value.is_empty() {
                return Err("`base.id` is empty; give the id or name this base names".into());
            }
            Some(value)
        }
        Some(value) => return Err(format!("`base.id` must be text, got {value}")),
    };
    match kind.as_str() {
        "empty" => {
            if id.is_some() {
                return Err("`base.kind: \"empty\"` takes no id".into());
            }
            Ok(empty_base())
        }
        "saved" => {
            let key = id.ok_or("`base.kind: \"saved\"` needs `base.id`, a saved deck id or exact name")?;
            check_saved_key(&key)?;
            let saved = resolve_saved(&key)?;
            saved_base(&saved.id, &saved.name, &saved.text).map_err(|e| e.to_string())
        }
        "live" => {
            let id = strip_live_prefix(
                &id.ok_or("`base.kind: \"live\"` needs `base.id`, a tournament list id")?,
            )?;
            let expect = expect.ok_or(
                "a live base needs `expect_list_sha256`, the `list_sha256` the search or show result showed for this id; see the result again and retry",
            )?;
            stopped(cancel)?;
            let deck = provider.show(&id, cancel)?;
            let base = live_base(deck);
            if !expect.eq_ignore_ascii_case(base.identity.list_sha256()) {
                return Err(format!(
                    "the live list changed: its list_sha256 is {}, not the expected {expect}; read the list again and redo the draft",
                    base.identity.list_sha256()
                ));
            }
            Ok(base)
        }
        other => Err(format!(
            "`base.kind` must be empty, saved or live, got {other:?}"
        )),
    }
}

fn base_id(identity: &BaseIdentity) -> Value {
    match identity {
        BaseIdentity::Empty { list_sha256 } => json!({"kind": "empty", "list_sha256": list_sha256}),
        BaseIdentity::Catalog { id, list_sha256, .. } => {
            json!({"kind": "catalog", "id": id, "list_sha256": list_sha256})
        }
        BaseIdentity::Live {
            id,
            name,
            url,
            list_sha256,
        } => json!({"kind": "live", "id": id, "name": name, "url": url, "list_sha256": list_sha256}),
        BaseIdentity::Saved {
            id,
            name,
            list_sha256,
            ..
        } => {
            json!({"kind": "saved", "id": id, "name": name, "list_sha256": list_sha256})
        }
        BaseIdentity::Ydk { path, list_sha256, .. } => {
            json!({"kind": "ydk", "path": path, "list_sha256": list_sha256})
        }
    }
}

/// Every code in `sections` with no name in the app's card data, capped at [`MAX_ROWS`].
fn unresolved(sections: &crate::Sections, names: &BTreeMap<u32, String>) -> (Vec<u32>, usize) {
    let mut seen = BTreeSet::new();
    let mut codes = Vec::new();
    for name in SECTIONS {
        let section = sections.get(name).expect("known section");
        for (code, _) in &section.cards {
            if !names.contains_key(code) && seen.insert(*code) {
                codes.push(*code);
            }
        }
    }
    let total = codes.len();
    codes.truncate(MAX_ROWS);
    (codes, total)
}

/// Citation references: bounded provider ids with the `list_sha256` a result showed. They are
/// echoed, not re-fetched; only a reference that is the draft base itself can be (and is) checked,
/// because that list was fetched to build the base.
fn references(args: &Value, base: &BaseContent) -> Result<Vec<Value>, String> {
    let Some(value) = args.get("references").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let array = value.as_array().ok_or_else(|| {
        "`references` must be an array of {id, list_sha256} objects".to_string()
    })?;
    if array.len() > MAX_REFERENCES {
        return Err(format!(
            "`references` takes at most {MAX_REFERENCES} lists"
        ));
    }
    let mut seen = BTreeSet::new();
    array
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let object = value.as_object().ok_or_else(|| {
                format!(
                    "reference {index}: use an object {{\"id\": \"ygoprodeck:<number>\", \"list_sha256\": \"<64 hex>\"}} from a result"
                )
            })?;
            known_keys(object, &["id", "list_sha256"], "references")?;
            let id = object
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| format!("reference {index}: give `id`"))?;
            let id = strip_live_prefix(id)?;
            if !seen.insert(id.clone()) {
                return Err(format!("reference {index}: {id} is listed twice"));
            }
            let sha = object
                .get("list_sha256")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|sha| !sha.is_empty())
                .ok_or_else(|| {
                    format!(
                        "reference {index}: give `list_sha256`, the hash the result showed for {id}"
                    )
                })?;
            if !is_sha256(sha) {
                return Err(format!(
                    "reference {index}: `list_sha256` must be 64 hex characters"
                ));
            }
            if let BaseIdentity::Live {
                id: base_id,
                list_sha256: base_sha,
                ..
            } = &base.identity
                && base_id == &id
                && !base_sha.eq_ignore_ascii_case(sha)
            {
                return Err(format!(
                    "reference {id} is the draft base but its list_sha256 is {base_sha}, not {sha}; use the base's own hash"
                ));
            }
            Ok(json!({"id": id, "list_sha256": sha}))
        })
        .collect()
}

/// `deck_draft`: one inline preview from an empty, saved or live base. Nothing is written and no
/// base kind reads a path. Empty and saved bases make no network call; a live base fetches one
/// list and must match `expect_list_sha256`.
pub fn deck_draft(
    provider: &dyn LiveProvider,
    args: &Value,
    names: &BTreeMap<u32, String>,
    resolve_saved: &dyn Fn(&str) -> Result<SavedDeck, String>,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    let object = as_object(args, "deck_draft")?;
    known_keys(
        object,
        &["base", "changes", "expect_list_sha256", "references"],
        "deck_draft",
    )?;
    let expect = expect_sha256(args)?;
    let base = base(provider, args, expect.as_deref(), resolve_saved, cancel)?;
    let changes = changes(args)?;
    let references = references(args, &base)?;

    let result = draft(&base, &changes, expect.as_deref()).map_err(|error| match error {
        DraftError::Stale { expected, actual } => format!(
            "the base changed: its list_sha256 is {actual}, not the expected {expected}; read the base again and redo the draft"
        ),
        other => other.to_string(),
    })?;

    let diff_total = result.diff.cards.len();
    let diff_cards: Vec<Value> = result
        .diff
        .cards
        .iter()
        .map(|entry| {
            json!({
                "section": entry.section,
                "code": entry.code,
                "name": names.get(&entry.code),
                "from": entry.from,
                "to": entry.to,
            })
        })
        .collect();
    let (unresolved_codes, unresolved_total) = unresolved(&result.sections, names);
    let label = if result.validation.ok {
        "structurally valid (banlist, card database, aliases and card types not checked)"
    } else {
        "structural problems (banlist, card database, aliases and card types not checked)"
    };
    let summary = json!({
        "base": result.base,
        "base_list_sha256": result.base_list_sha256,
        "list_sha256": result.list_sha256,
        "counts": result.counts,
        "sections": result.sections,
        "diff": {
            "cards": diff_cards,
            "total": diff_total,
            "sections": result.diff.sections,
        },
        "validation": {
            "ruleset": result.validation.ruleset,
            "ok": result.validation.ok,
            "label": label,
            "problems": result.validation.problems,
            "coverage": result.validation.coverage,
        },
        "unresolved": unresolved_codes,
        "unresolved_total": unresolved_total,
        "references": references,
        "note": "preview only: nothing was saved, and this is not a banlist or card-database legality check",
    });
    Ok(json!({
        "summary": summary,
        "ref": {
            "base": base_id(&result.base),
            "base_list_sha256": result.base_list_sha256,
            "list_sha256": result.list_sha256,
            "ydk_sha256": result.ydk_sha256(),
        },
        "block": Value::Null,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live::LiveDeck;
    use crate::{Section, SectionState, Sections};
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicUsize;

    struct MockLive {
        response: Result<Value, String>,
        decks: BTreeMap<String, Result<LiveDeck, String>>,
        queries: RefCell<Vec<Query>>,
        shows: RefCell<Vec<String>>,
    }

    impl MockLive {
        fn new(deck: LiveDeck) -> MockLive {
            let id = deck.id.clone();
            MockLive {
                response: Ok(json!({
                    "summary": {"source": "live", "records": []},
                    "ref": {"records": [id.clone()]},
                    "block": Value::Null,
                })),
                decks: BTreeMap::from([(id, Ok(deck))]),
                queries: RefCell::new(Vec::new()),
                shows: RefCell::new(Vec::new()),
            }
        }

        fn failing(message: &str) -> MockLive {
            MockLive {
                response: Err(message.to_string()),
                decks: BTreeMap::new(),
                queries: RefCell::new(Vec::new()),
                shows: RefCell::new(Vec::new()),
            }
        }
    }

    impl LiveProvider for MockLive {
        fn search(&self, query: &Query, _cancel: &AtomicBool) -> Result<Value, String> {
            self.queries.borrow_mut().push(query.clone());
            self.response.clone()
        }

        fn show(&self, id: &str, _cancel: &AtomicBool) -> Result<LiveDeck, String> {
            self.shows.borrow_mut().push(id.to_string());
            self.decks
                .get(id)
                .cloned()
                .unwrap_or_else(|| Err(format!("no deck {id}")))
        }
    }

    fn deck() -> LiveDeck {
        let section = |state: SectionState, cards: &[(u32, u32)]| Section {
            state,
            cards: cards.to_vec(),
        };
        LiveDeck {
            id: "ygoprodeck:743591".into(),
            name: "Sky Striker".into(),
            url: "https://ygoprodeck.com/deck/sky-striker-743591".into(),
            sections: Sections {
                main: section(
                    SectionState::Present,
                    &[(14558127, 3), (26077387, 3)],
                ),
                extra: section(SectionState::Present, &[(424242, 1)]),
                side: section(SectionState::Empty, &[]),
            },
            ..Default::default()
        }
    }

    fn names() -> BTreeMap<u32, String> {
        // A few real names and one deliberate gap; the app supplies the full map.
        BTreeMap::from([
            (14558127, "Ash Blossom & Joyous Spring".to_string()),
            (26077387, "Sky Striker Mobilize - Engage!".to_string()),
        ])
    }

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../decks/meta-2026-11/sky-striker.ydk")
    }

    fn saved() -> SavedDeck {
        let text = std::fs::read_to_string(fixture()).expect("tracked Sky Striker fixture");
        SavedDeck {
            id: "sky-striker".into(),
            name: "Sky Striker".into(),
            text,
        }
    }

    fn no_saved(_: &str) -> Result<SavedDeck, String> {
        Err("no saved deck".into())
    }

    fn must_not_fetch() -> MockLive {
        MockLive {
            response: Err("network must not be used".into()),
            decks: BTreeMap::new(),
            queries: RefCell::new(Vec::new()),
            shows: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn search_passes_the_normalized_query_to_the_provider() {
        let mock = MockLive::new(deck());
        let out = tournament_decks(
            &mock,
            &json!({
                "mode": "search",
                "archetype": "Sky Striker",
                "archetype_match": "prefix",
                "format": "tcg",
                "from": "2026-09-01",
                "rank_max": 8.0,
                "event": "YCS",
                "limit": "3"
            }),
            &names(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(out["summary"]["source"], "live");
        let queries = mock.queries.borrow();
        assert_eq!(queries.len(), 1);
        let query = &queries[0];
        assert_eq!(query.archetype.as_deref(), Some("Sky Striker"));
        assert_eq!(query.archetype_match, Some(ArchetypeMatch::Prefix));
        assert_eq!(query.format, Some(Format::Tcg));
        assert_eq!(query.from.as_deref(), Some("2026-09-01"));
        assert_eq!(query.rank_max, Some(8));
        assert_eq!(query.event.as_deref(), Some("YCS"));
        assert_eq!(query.limit, Some(3));
    }

    #[test]
    fn search_defaults_are_five_rows_and_no_ceiling() {
        let mock = MockLive::new(deck());
        tournament_decks(&mock, &json!({"mode": "search"}), &names(), &AtomicBool::new(false)).unwrap();
        let queries = mock.queries.borrow();
        let query = &queries[0];
        assert_eq!(query.limit, Some(DEFAULT_LIMIT));
        assert_eq!(query.rank_max, None, "no silent Top 8");
        assert_eq!(query.archetype_match, None, "the provider's name-term match");
    }

    #[test]
    fn search_failures_are_the_provider_error_and_a_stop_is_not_a_request() {
        let mock = MockLive::failing("YGOPRODeck did not answer (offline); connect and retry");
        let error = tournament_decks(&mock, &json!({"mode": "search"}), &names(), &AtomicBool::new(false))
            .unwrap_err();
        assert!(error.contains("connect and retry"), "{error}");
        assert_eq!(mock.queries.borrow().len(), 1);

        let stopped = AtomicBool::new(true);
        let error = tournament_decks(&mock, &json!({"mode": "search"}), &names(), &stopped).unwrap_err();
        assert_eq!(error, "stopped");
        assert_eq!(mock.queries.borrow().len(), 1, "a stopped turn fetches nothing");
    }

    #[test]
    fn show_names_sections_and_the_list_hash() {
        let mock = MockLive::new(deck());
        let out = tournament_decks(
            &mock,
            &json!({"mode": "show", "id": "live:ygoprodeck:743591"}),
            &names(),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(mock.shows.borrow().as_slice(), ["ygoprodeck:743591"]);
        let summary = &out["summary"];
        assert_eq!(summary["record"]["id"], "ygoprodeck:743591");
        assert_eq!(
            summary["sections"]["main"]["cards"]
                .as_array()
                .unwrap()
                .iter()
                .any(|card| card["name"] == "Sky Striker Mobilize - Engage!"),
            true
        );
        assert_eq!(out["ref"]["records"], json!(["ygoprodeck:743591"]));
        let block = &out["block"];
        assert_eq!(block["kind"], "tournament_deck");
        assert_eq!(block["list_id"], "ygoprodeck:743591");
        assert_eq!(block["list_sha256"], out["ref"]["list_sha256"]);
        assert_eq!(block["sections"]["main"][0]["n"], 3);
        assert_eq!(block["sections"]["main"][0]["name"], "Ash Blossom & Joyous Spring");
        assert_eq!(block["sections"]["side"], json!([]));
    }

    #[test]
    fn every_search_argument_is_checked_before_any_request() {
        let mock = MockLive::new(deck());
        let cancel = AtomicBool::new(false);
        for (args, needle) in [
            (json!({}), "give `mode`"),
            (json!({"mode": "read"}), "search or show"),
            (json!({"mode": "search", "id": "ygoprodeck:1"}), "does not take `id`"),
            (json!({"mode": "search", "limit": 0}), "1 to 20"),
            (json!({"mode": "search", "limit": 21}), "1 to 20"),
            (json!({"mode": "search", "archetype_match": "prefix"}), "needs `archetype`"),
            (json!({"mode": "search", "archetype_match": "fuzzy", "archetype": "x"}), "exact or prefix"),
            (json!({"mode": "search", "format": "standard"}), "tcg or ocg"),
            (json!({"mode": "search", "rank_max": 0}), "from 1"),
            (json!({"mode": "show"}), "give `id`"),
            (json!({"mode": "show", "id": "ygoprodeck:1", "limit": 2}), "only `id`"),
            (json!({"mode": "show", "id": "/etc/passwd"}), "not a tournament list id"),
            (json!({"mode": "show", "id": "catalog:ygoprodeck:1"}), "not a tournament list id"),
            (json!({"mode": "search", "extra": 1}), "unknown argument"),
        ] {
            let error = tournament_decks(&mock, &args, &names(), &cancel).unwrap_err();
            assert!(error.contains(needle), "{args}: {error}");
        }
        assert_eq!(mock.queries.borrow().len(), 0);
        assert_eq!(mock.shows.borrow().len(), 0);
    }

    #[test]
    fn deepseek_number_and_case_encodings_are_normalized() {
        let mock = MockLive::new(deck());
        tournament_decks(
            &mock,
            &json!({"mode": "SEARCH", "archetype": "Sky Striker", "limit": "2", "rank_max": 16.0}),
            &names(),
            &AtomicBool::new(false),
        )
        .unwrap();
        let queries = mock.queries.borrow();
        assert_eq!(queries[0].limit, Some(2));
        assert_eq!(queries[0].rank_max, Some(16));
    }

    #[test]
    fn a_live_base_is_fetched_once_and_requires_its_list_hash() {
        let mock = MockLive::new(deck());
        let list = list_sha256(&deck().sections);
        let out = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "Live", "id": "live:ygoprodeck:743591"},
                "changes": [{"op": "REMOVE", "section": "Main", "code": "26077387", "count": 1.0}],
                "expect_list_sha256": list
            }),
            &names(),
            &no_saved,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(mock.shows.borrow().as_slice(), ["ygoprodeck:743591"]);
        let summary = &out["summary"];
        assert_eq!(summary["base"]["kind"], "live");
        assert_eq!(summary["base"]["url"], "https://ygoprodeck.com/deck/sky-striker-743591");
        assert_eq!(summary["base_list_sha256"], list);
        assert_eq!(summary["diff"]["cards"].as_array().unwrap().len(), 1);
        assert_eq!(summary["diff"]["cards"][0]["from"], 3);
        assert_eq!(summary["diff"]["cards"][0]["to"], 2);
        assert_eq!(summary["unresolved"], json!([424242]));
        assert!(summary["note"].as_str().unwrap().contains("nothing was saved"));
    }

    #[test]
    fn a_live_base_without_or_with_the_wrong_hash_is_refused() {
        let mock = MockLive::new(deck());
        let cancel = AtomicBool::new(false);
        let error = deck_draft(
            &mock,
            &json!({"base": {"kind": "live", "id": "ygoprodeck:743591"}, "changes": []}),
            &names(),
            &no_saved,
            &cancel,
        )
        .unwrap_err();
        assert!(error.contains("expect_list_sha256"), "{error}");

        let error = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "changes": [],
                "expect_list_sha256": "0".repeat(64)
            }),
            &names(),
            &no_saved,
            &cancel,
        )
        .unwrap_err();
        assert!(error.contains("the live list changed"), "{error}");
    }

    #[test]
    fn empty_and_saved_bases_make_no_provider_call() {
        let mock = must_not_fetch();
        let cancel = AtomicBool::new(false);
        let empty = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "empty"},
                "changes": [{"op": "add", "section": "main", "code": 14558127, "count": 4}]
            }),
            &names(),
            &no_saved,
            &cancel,
        )
        .unwrap();
        assert_eq!(empty["summary"]["base"]["kind"], "empty");

        let reads = AtomicUsize::new(0);
        let saved = saved();
        let out = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "saved", "id": "sky-striker"},
                "changes": [],
                "references": [{"id": "ygoprodeck:743591", "list_sha256": "a".repeat(64)}]
            }),
            &names(),
            &|_| {
                reads.fetch_add(1, Ordering::SeqCst);
                Ok(saved.clone())
            },
            &cancel,
        )
        .unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 1);
        assert_eq!(out["summary"]["base"]["kind"], "saved");
        assert_eq!(out["summary"]["references"][0]["id"], "ygoprodeck:743591");
    }

    #[test]
    fn references_are_bounded_hashed_and_the_base_is_checked() {
        let mock = MockLive::new(deck());
        let cancel = AtomicBool::new(false);
        let list = list_sha256(&deck().sections);
        let out = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "changes": [],
                "expect_list_sha256": list,
                "references": [{"id": "ygoprodeck:743591", "list_sha256": list}]
            }),
            &names(),
            &no_saved,
            &cancel,
        )
        .unwrap();
        assert_eq!(out["summary"]["references"].as_array().unwrap().len(), 1);

        for (args, needle) in [
            (
                json!({"base": {"kind": "empty"}, "changes": [], "references": ["ygoprodeck:1"]}),
                "use an object",
            ),
            (
                json!({"base": {"kind": "empty"}, "changes": [], "references": [
                    {"id": "ygoprodeck:1", "list_sha256": "a".repeat(64)},
                    {"id": "ygoprodeck:2", "list_sha256": "a".repeat(64)},
                    {"id": "ygoprodeck:3", "list_sha256": "a".repeat(64)},
                    {"id": "ygoprodeck:4", "list_sha256": "a".repeat(64)}
                ]}),
                "at most 3",
            ),
            (
                json!({"base": {"kind": "empty"}, "changes": [], "references": [
                    {"id": "https://example.com/x", "list_sha256": "a".repeat(64)}
                ]}),
                "not a tournament list id",
            ),
            (
                json!({"base": {"kind": "empty"}, "changes": [], "references": [
                    {"id": "ygoprodeck:1"}
                ]}),
                "give `list_sha256`",
            ),
            (
                json!({"base": {"kind": "empty"}, "changes": [], "references": [
                    {"id": "ygoprodeck:1", "list_sha256": "a".repeat(64)},
                    {"id": "ygoprodeck:1", "list_sha256": "a".repeat(64)}
                ]}),
                "listed twice",
            ),
            (
                json!({"base": {"kind": "live", "id": "ygoprodeck:743591"}, "changes": [],
                    "expect_list_sha256": list,
                    "references": [{"id": "ygoprodeck:743591", "list_sha256": "b".repeat(64)}]}),
                "is the draft base",
            ),
        ] {
            let error = deck_draft(&mock, &args, &names(), &no_saved, &cancel).unwrap_err();
            assert!(error.contains(needle), "{args}: {error}");
        }
    }

    #[test]
    fn malformed_bases_and_paths_are_refused_before_any_read() {
        let mock = must_not_fetch();
        let reads = AtomicUsize::new(0);
        let no_read = |_: &str| -> Result<SavedDeck, String> {
            reads.fetch_add(1, Ordering::SeqCst);
            Err("must not be called".into())
        };
        for (args, needle) in [
            (json!({"changes": []}), "`base` must be an object"),
            (json!({"base": {}, "changes": []}), "`base.kind` must be"),
            (json!({"base": {"kind": "catalog", "id": "ygoprodeck:1"}, "changes": []}), "must be empty, saved or live"),
            (json!({"base": {"kind": "ydk", "id": "/etc/passwd"}, "changes": []}), "must be empty, saved or live"),
            (json!({"base": {"kind": "saved", "id": "../../x"}, "changes": []}), "file path is not accepted"),
            (json!({"base": {"kind": "saved", "id": "/etc/passwd"}, "changes": []}), "file path is not accepted"),
            (json!({"base": {"kind": "saved", "id": "ydk:/tmp/x"}, "changes": []}), "file path is not accepted"),
            (json!({"base": {"kind": "empty"}, "changes": "[]"}), "must be a JSON array"),
            (json!({"base": {"kind": "empty", "id": "x"}, "changes": []}), "takes no id"),
            (json!({"base": {"kind": "empty", "extra": 1}, "changes": []}), "unknown argument"),
            (json!({"base": {"kind": "empty"}, "changes": [{"op": "add", "section": "main", "code": 0}]}), "between 1"),
            (json!({"base": {"kind": "empty"}, "changes": [{"op": "add", "section": "deck", "code": 1}]}), "main, extra or side"),
            (json!({"base": {"kind": "empty"}, "changes": [{"op": "move", "from": "main", "to": "main", "code": 1}]}), "moves change section"),
            (json!({"base": {"kind": "empty"}, "changes": [{"op": "add", "section": "main", "code": 1, "count": 0}]}), "between 1 and 200"),
            (json!({"base": {"kind": "empty"}, "changes": [{"op": "add", "section": "main", "code": 1, "source": "x"}]}), "unknown field"),
            (json!({"base": {"kind": "empty"}, "changes": [], "expect_list_sha256": "abc"}), "64-character hex"),
        ] {
            let error = deck_draft(&mock, &args, &names(), &no_read, &AtomicBool::new(false)).unwrap_err();
            assert!(error.contains(needle), "{args}: {error}");
        }
        assert_eq!(reads.load(Ordering::SeqCst), 0, "no path-shaped base reaches the store");
    }

    #[test]
    fn an_empty_base_draft_names_unresolved_codes_and_structural_problems() {
        let mock = must_not_fetch();
        let out = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "empty"},
                "changes": [
                    {"op": "add", "section": "main", "code": 14558127, "count": 4},
                    {"op": "add", "section": "main", "code": 26077387, "count": 1},
                    {"op": "add", "section": "extra", "code": 424242},
                    {"op": "move", "from": "extra", "to": "side", "code": 424242}
                ]
            }),
            &names(),
            &no_saved,
            &AtomicBool::new(false),
        )
        .unwrap();
        let summary = &out["summary"];
        assert_eq!(summary["base"]["kind"], "empty");
        assert_eq!(summary["counts"], json!({"main": 5, "extra": 0, "side": 1}));
        assert_eq!(summary["validation"]["ruleset"], "standard-structural");
        assert_eq!(summary["validation"]["ok"], false);
        assert!(summary["validation"]["label"].as_str().unwrap().starts_with("structural"));
        assert_eq!(summary["unresolved"], json!([424242]));
        assert_eq!(summary["unresolved_total"], 1);
        let diff = summary["diff"]["cards"].as_array().unwrap();
        // The add-then-move nets out of Extra, so the diff has no Extra row.
        assert_eq!(diff.len(), 3, "{}", summary["diff"]);
        assert_eq!(diff[0]["section"], "main");
        assert_eq!(diff[0]["from"], 0);
        assert_eq!(diff[0]["to"], 4);
        assert_eq!(diff[2]["section"], "side");
        assert_eq!(diff[2]["from"], 0);
        assert_eq!(diff[2]["to"], 1);
        assert_eq!(summary["diff"]["sections"].as_array().unwrap().len(), 2);
        assert!(summary["note"].as_str().unwrap().contains("nothing was saved"));
    }

    #[test]
    fn a_saved_base_identity_comes_from_the_tracked_bytes() {
        let mock = must_not_fetch();
        let path = fixture();
        let before = std::fs::read(&path).unwrap();
        let saved = saved();
        let out = deck_draft(
            &mock,
            &json!({"base": {"kind": "saved", "id": "sky-striker"}, "changes": []}),
            &names(),
            &|_| Ok(saved.clone()),
            &AtomicBool::new(false),
        )
        .unwrap();
        let summary = &out["summary"];
        assert_eq!(summary["base"]["kind"], "saved");
        assert_eq!(summary["base"]["id"], "sky-striker");
        assert_eq!(summary["base"]["name"], "Sky Striker");
        assert_eq!(summary["diff"]["cards"], json!([]));
        assert_eq!(summary["base_list_sha256"], summary["list_sha256"]);
        assert_eq!(out["ref"]["base_list_sha256"], summary["base_list_sha256"]);
        assert_eq!(out["ref"]["list_sha256"], summary["list_sha256"]);
        assert_eq!(out["ref"]["ydk_sha256"].as_str().unwrap().len(), 64);
        assert!(!summary["base"].to_string().contains("decks/"));
        assert_eq!(std::fs::read(&path).unwrap(), before, "the fixture is untouched");
    }

    #[test]
    fn a_saved_base_is_stale_when_the_hash_moved() {
        let mock = must_not_fetch();
        let fixture_deck = saved();
        let error = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "saved", "id": "sky-striker"},
                "changes": [],
                "expect_list_sha256": "0".repeat(64)
            }),
            &names(),
            &|_| Ok(fixture_deck.clone()),
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(error.contains("the base changed") && error.contains("list_sha256"), "{error}");
    }

    #[test]
    fn a_stop_before_a_live_base_fetches_nothing() {
        let mock = must_not_fetch();
        let error = deck_draft(
            &mock,
            &json!({
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "changes": [],
                "expect_list_sha256": "a".repeat(64)
            }),
            &names(),
            &no_saved,
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert_eq!(error, "stopped");
        assert_eq!(mock.shows.borrow().len(), 0);
    }
}
