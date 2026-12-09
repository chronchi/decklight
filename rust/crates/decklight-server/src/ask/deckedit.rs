//! The writing Ask deck tools (`config/ask/tools.v5.json`): `deck_save` (create from an empty or live
//! pinned list, copy a saved deck, or update an existing saved deck) and `deck_state` (Draft or Ready).
//!
//! Both go through the shared engine-free saved-deck store (`decklight_deck::store`), so the Decks
//! editor, the server's `deck_*` messages, the CLI and Ask use one lock, one revision and one journal.
//! `deck_draft` stays read-only.  The rules:
//!
//! - **Create is explicit.**  `kind: "create"` starts from `base.kind: "empty"` or a live list pinned
//!   by `expect_list_sha256`; `kind: "copy"` starts from one saved deck; `kind: "update"` names the
//!   saved deck and the revision it was read at (`expect_rev`).  A create never carries `id`, an
//!   update never carries `base`, so a model cannot turn an update into a silent create.
//! - **Ordered edits.**  `changes` is the `deck_draft` change array (`add`, `remove`, `move`) applied
//!   with the draft rules to the stored card order, so the editor's order survives a save.
//! - **A stale edit is refused, never rebased.**  The deck is read first and the target list is only
//!   built when `expect_rev` is the current revision; the store repeats the compare-and-swap under
//!   its lock.  A stale result names the current revision and writes nothing.
//! - **Ready is a transition, not a legality claim.**  Marking Ready runs the shared structural check
//!   (the same `crate::userdecks::legality` the `deck_state` message uses) inside the store lock; a
//!   failure refuses and changes nothing.  `draft` always succeeds.
//! - **Retries are deterministic.**  The operation id is `sha256(chat, stored question id, tool,
//!   normalized request)`: the stored question survives Retry and Regenerate, and the provider's
//!   tool-call id is never used.  The store remembers the newest operations per deck (the create
//!   forever), so a retried create returns the same id after later edits and a retried update is
//!   not applied a second time when its first result was dropped.
//!
//! Live provenance (list id, URL and verified hash, plus the provider's event fields) is returned
//! in the result for the chat to cite and is also stored on the saved record as typed
//! [`DeckSource`] data; it is never taken from model text.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use decklight_catalog::ask::whole;
use decklight_catalog::{Change, SECTIONS, Section, SectionState, Sections, list_sha256};
use decklight_deck::store::{Cover, DeckSource, DeckStore, State, StoreError};
use decklight_deck::{Deck, Format};

use super::chat::TurnContext;

/// The store's card cap, the same bound `deck_draft` uses (200).
const MAX_CARDS: u32 = decklight_deck::store::MAX_CARDS as u32;
/// A deck id or unique name is far shorter than this; the guard keeps a hand-crafted key from
/// becoming a path before the store ever sees it.
const MAX_ID_CHARS: usize = 120;
/// The operation id's domain tag; changing it invalidates remembered retries.
const OP_DOMAIN: &str = "decklight-ask-deck-op-v1";
/// The arguments `deck_save` accepts, shared with `config/ask/tools.v5.json`'s schema (and asserted
/// equal by the test below, so the contract cannot drift from the parser).
const SAVE_ARGS: &[&str] =
    &["kind", "base", "id", "expect_rev", "name", "changes", "cover", "expect_list_sha256", "references"];
/// The arguments `deck_state` accepts.
const STATE_ARGS: &[&str] = &["id", "state", "expect_rev"];

/// What the writing tools need from the app, without the engine: the shared store, the app's card
/// names and card data (for the structural check and unknown codes), and the live provider a
/// `create` with a live base reads (the real one in the server is [`decklight_catalog::ask::Host`]).
pub struct DeckTools<'a> {
    pub store: &'a DeckStore,
    pub names: &'a BTreeMap<u32, String>,
    pub cards: &'a BTreeMap<u32, decklight_cards::CardData>,
    pub live: &'a dyn decklight_catalog::ask::LiveProvider,
}

impl DeckTools<'_> {
    fn legality(&self, deck: &Deck) -> decklight_deck::Legality {
        crate::userdecks::legality(deck, self.cards, self.names, &Format::default())
    }

    fn check(&self) -> impl Fn(&Deck) -> Result<(), Vec<String>> + '_ {
        move |deck: &Deck| {
            let legal = self.legality(deck);
            if legal.ok {
                Ok(())
            } else {
                Err(legal.problems.iter().map(|p| p.text.clone()).collect())
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Argument contract

fn as_object<'a>(args: &'a Value, tool: &str) -> Result<&'a Map<String, Value>, String> {
    args.as_object()
        .ok_or_else(|| format!("{tool} arguments must be a JSON object"))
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

fn text(args: &Value, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.trim().to_string())),
        Some(v) => Err(format!("`{key}` must be text, got {v}")),
    }
}

fn required_text(args: &Value, key: &str) -> Result<String, String> {
    match text(args, key)? {
        Some(value) if !value.is_empty() => Ok(value),
        _ => Err(format!("give `{key}`")),
    }
}

fn expect_rev(args: &Value) -> Result<u64, String> {
    match args.get("expect_rev") {
        None | Some(Value::Null) => Err(
            "`expect_rev` is required: pass the `rev` of the saved deck from the `deck` result you read \
             (an update based on any other revision is refused)"
                .into(),
        ),
        Some(value) => whole(value).ok_or_else(|| format!("`expect_rev` must be a whole number, got {value}")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoverArg {
    Keep,
    Clear,
    Set(u32),
}

fn cover_arg(args: &Value) -> Result<CoverArg, String> {
    match args.get("cover") {
        None => Ok(CoverArg::Keep),
        Some(Value::Null) => Ok(CoverArg::Clear),
        Some(value) => match whole(value) {
            Some(n) if n > 0 && n <= u32::MAX as u64 => Ok(CoverArg::Set(n as u32)),
            _ => Err(format!("`cover` must be a card code, or null to clear it, got {value}")),
        },
    }
}

impl CoverArg {
    fn store(self) -> Cover {
        match self {
            CoverArg::Keep => Cover::Keep,
            CoverArg::Clear => Cover::Clear,
            CoverArg::Set(code) => Cover::Set(code),
        }
    }

    fn create(self) -> Option<u32> {
        match self {
            CoverArg::Set(code) => Some(code),
            CoverArg::Keep | CoverArg::Clear => None,
        }
    }

    fn seed(self) -> Value {
        match self {
            CoverArg::Keep => json!("keep"),
            CoverArg::Clear => json!("clear"),
            CoverArg::Set(code) => json!(code),
        }
    }
}

#[derive(Clone, Debug)]
struct BaseArg {
    kind: &'static str,
    id: Option<String>,
}

fn base_arg(args: &Value) -> Result<BaseArg, String> {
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
    let kind = match kind.as_str() {
        "empty" => "empty",
        "saved" => "saved",
        "live" => "live",
        other => return Err(format!("`base.kind` must be empty, saved or live, got {other:?}")),
    };
    let id = match object.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(value)) => {
            let value = value.trim().to_string();
            if value.is_empty() {
                return Err("`base.id` is empty; give the id this base names".into());
            }
            Some(value)
        }
        Some(value) => return Err(format!("`base.id` must be text, got {value}")),
    };
    if kind == "empty" && id.is_some() {
        return Err("`base.kind: \"empty\"` takes no id".into());
    }
    if kind != "empty" && id.is_none() {
        return Err(format!("`base.kind: {kind:?}` needs `base.id`"));
    }
    Ok(BaseArg { kind, id })
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.chars().all(|c| c.is_ascii_hexdigit())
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

fn live_id_ok(id: &str) -> bool {
    id.strip_prefix("ygoprodeck:")
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

/// One optional `live:` prefix, then the canonical `provider:digits` id, as `deck_draft` accepts it.
fn live_id(id: &str) -> Result<String, String> {
    let id = id.trim();
    let id = id.strip_prefix("live:").unwrap_or(id).trim();
    if id.is_empty() {
        return Err("the list id is empty; use an id from a tournament search row".into());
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

/// A saved deck key is an id or an exact unique name; a path is never accepted.
fn saved_key(key: &str) -> Result<(), String> {
    if key.is_empty() {
        return Err("a saved base needs the id or exact name of a saved deck".into());
    }
    if key.chars().count() > MAX_ID_CHARS {
        return Err(format!(
            "a saved deck id is at most {MAX_ID_CHARS} characters; use the id from `deck`"
        ));
    }
    if key.contains('/') || key.contains('\\') || key.contains("..") || key.starts_with("ydk:") {
        return Err(
            "a file path is not accepted; use `base.kind: \"live\"` or the id/name of a saved deck from `deck`"
                .into(),
        );
    }
    Ok(())
}

/// `changes`: the `deck_draft` array, normalized the way `deck_draft` normalizes it (case, whole
/// numbers written as `6.0` or `"6"`, an omitted `count` of 1) and then parsed by the shared
/// `Change` parser, which refuses every unknown field and every out-of-range value.
fn changes(args: &Value) -> Result<(Vec<Change>, Vec<Value>), String> {
    let value = match args.get("changes") {
        None | Some(Value::Null) => return Ok((Vec::new(), Vec::new())),
        Some(value) => value,
    };
    let array = value.as_array().ok_or_else(|| {
        format!(
            "`changes` must be a JSON array of operations, got {}; pass the operations inline, not as text",
            match value {
                Value::String(_) => "a string".to_string(),
                other => other.to_string(),
            }
        )
    })?;
    if array.len() > MAX_CARDS as usize {
        return Err(format!("a save takes at most {MAX_CARDS} changes"));
    }
    let mut parsed = Vec::with_capacity(array.len());
    let mut normalized = Vec::with_capacity(array.len());
    for (index, value) in array.iter().enumerate() {
        let object = value
            .as_object()
            .ok_or_else(|| format!("change {index}: must be a JSON object"))?;
        let mut clean = Map::new();
        for (key, value) in object {
            let key = key.as_str();
            let value = match key {
                "op" | "section" | "from" | "to" => match value.as_str() {
                    Some(s) => json!(s.trim().to_ascii_lowercase()),
                    None => value.clone(),
                },
                "code" | "count" => whole(value).map_or_else(|| value.clone(), |n| json!(n)),
                _ => value.clone(),
            };
            clean.insert(key.to_string(), value);
        }
        if !clean.contains_key("count") && matches!(clean.get("op").and_then(Value::as_str), Some("add" | "remove" | "move")) {
            clean.insert("count".to_string(), json!(1));
        }
        let normalized_value = Value::Object(clean);
        parsed.push(Change::parse(&normalized_value, index).map_err(|e| e.to_string())?);
        normalized.push(normalized_value);
    }
    Ok((parsed, normalized))
}

/// Up to three cited live lists; echoed, never re-fetched (the base itself is the only list checked).
fn references(args: &Value) -> Result<Vec<Value>, String> {
    let Some(value) = args.get("references").filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let array = value
        .as_array()
        .ok_or("`references` must be an array of {id, list_sha256} objects")?;
    if array.len() > decklight_catalog::ask::MAX_REFERENCES {
        return Err(format!(
            "`references` takes at most {} lists",
            decklight_catalog::ask::MAX_REFERENCES
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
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
            let id = live_id(id)?;
            if !seen.insert(id.clone()) {
                return Err(format!("reference {index}: {id} is listed twice"));
            }
            let sha = object
                .get("list_sha256")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|sha| !sha.is_empty())
                .ok_or_else(|| format!("reference {index}: give `list_sha256`"))?;
            if !is_sha256(sha) {
                return Err(format!("reference {index}: `list_sha256` must be 64 hex characters"));
            }
            Ok(json!({"id": id, "list_sha256": sha}))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Operation identity

/// Compact, key-sorted JSON: the same request must hash the same way whatever order a model wrote
/// its object fields in (`serde_json`'s object order is a build feature, so it is never trusted).
fn canonical(value: &Value) -> String {
    fn write(value: &Value, out: &mut String) {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json!(key).to_string());
                    out.push(':');
                    write(&map[key], out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    let mut out = String::new();
    write(value, &mut out);
    out
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// `sha256(chat, stored question id, tool, normalized request)`.
///
/// The stored question id is the user row: Retry and Regenerate reuse it, while the provider's
/// tool-call id is regenerated, so it can never key an operation.  `expect_rev` and `references`
/// are deliberately outside the seed: a retry that re-reads the deck and sees the new revision is
/// still the same request, and must replay instead of applying its edit again.
fn op_id(turn: &TurnContext, tool: &str, seed: &Value) -> String {
    let mut h = Sha256::new();
    h.update(OP_DOMAIN.as_bytes());
    h.update(b"\n");
    h.update(turn.chat.as_bytes());
    h.update(b"\n");
    h.update(turn.question.as_bytes());
    h.update(b"\n");
    h.update(tool.as_bytes());
    h.update(b"\n");
    h.update(canonical(seed).as_bytes());
    hex(&h.finalize())
}

// ---------------------------------------------------------------------------------------------
// Ordered edits with the draft rules

fn section<'a>(deck: &'a mut Deck, name: &str, index: usize) -> Result<&'a mut Vec<u32>, String> {
    match name {
        "main" => Ok(&mut deck.main),
        "extra" => Ok(&mut deck.extra),
        "side" => Ok(&mut deck.side),
        other => Err(format!("change {index}: unknown section {other:?}")),
    }
}

fn check_count(count: u32, index: usize) -> Result<(), String> {
    if count == 0 || count > MAX_CARDS {
        return Err(format!(
            "change {index}: count must be between 1 and {MAX_CARDS}, got {count}"
        ));
    }
    Ok(())
}

fn add_to(deck: &mut Deck, name: &str, code: u32, count: u32, index: usize) -> Result<(), String> {
    check_count(count, index)?;
    let total = deck.total();
    if total + count as usize > MAX_CARDS as usize {
        return Err(format!(
            "change {index}: add {count} × {code} to {name} would exceed the {MAX_CARDS}-card supported bound ({total} + {count})"
        ));
    }
    let list = section(deck, name, index)?;
    for _ in 0..count {
        list.push(code);
    }
    Ok(())
}

fn remove_from(deck: &mut Deck, name: &str, code: u32, count: u32, index: usize) -> Result<(), String> {
    check_count(count, index)?;
    let list = section(deck, name, index)?;
    let available = list.iter().filter(|c| **c == code).count();
    if available < count as usize {
        return Err(format!(
            "change {index}: cannot remove {count} × {code} from {name}: only {available} present"
        ));
    }
    // Remove the last copies: earlier positions (the editor's order) are left alone.
    let mut left = count as usize;
    let mut i = list.len();
    while left > 0 && i > 0 {
        i -= 1;
        if list[i] == code {
            list.remove(i);
            left -= 1;
        }
    }
    Ok(())
}

/// Apply the draft's add/remove/move rules to the stored card order.  Same refusals as
/// `decklight_catalog::draft`, including the 200-card bound and removing more copies than present.
fn apply_ordered(deck: &Deck, changes: &[Change]) -> Result<Deck, String> {
    let mut out = deck.clone();
    for (index, change) in changes.iter().enumerate() {
        match change {
            Change::Add { section, code, count } => add_to(&mut out, section, *code, *count, index)?,
            Change::Remove { section, code, count } => remove_from(&mut out, section, *code, *count, index)?,
            Change::Move { from, to, code, count } => {
                if from == to {
                    return Err(format!("change {index}: move from and to are both {from:?}"));
                }
                remove_from(&mut out, from, *code, *count, index)?;
                add_to(&mut out, to, *code, *count, index)?;
            }
        }
    }
    Ok(out)
}

/// Grouped counts in first-appearance order: `[{code, name, count}]`, the block's items.
fn grouped(codes: &[u32], names: &BTreeMap<u32, String>) -> Vec<Value> {
    let mut order: Vec<u32> = Vec::new();
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for &code in codes {
        if !counts.contains_key(&code) {
            order.push(code);
        }
        *counts.entry(code).or_default() += 1;
    }
    order
        .into_iter()
        .map(|code| {
            json!({
                "code": code,
                "name": names.get(&code).cloned().unwrap_or_else(|| code.to_string()),
                "count": counts[&code],
            })
        })
        .collect()
}

/// The list identity the draft engine reports: card multiset and section presence, no order,
/// names, cover or workflow state.
fn sections_of(deck: &Deck) -> Sections {
    let one = |codes: &[u32]| {
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for &code in codes {
            *counts.entry(code).or_default() += 1;
        }
        Section {
            state: if codes.is_empty() { SectionState::Empty } else { SectionState::Present },
            cards: counts.into_iter().collect(),
        }
    };
    Sections { main: one(&deck.main), extra: one(&deck.extra), side: one(&deck.side) }
}

fn deck_from_sections(sections: &Sections) -> Deck {
    let one = |name: &str| {
        let mut codes = Vec::new();
        if let Some(section) = sections.get(name) {
            for (code, count) in &section.cards {
                for _ in 0..*count {
                    codes.push(*code);
                }
            }
        }
        codes
    };
    Deck { main: one("main"), extra: one("extra"), side: one("side") }
}

/// The net diff in the `deck_draft` shape: per-card `from`/`to` counts and section presence moves.
fn diff(before: &Deck, after: &Deck) -> Value {
    let mut cards = Vec::new();
    let mut sections = Vec::new();
    for name in SECTIONS {
        let (b, a) = match name {
            "main" => (&before.main, &after.main),
            "extra" => (&before.extra, &after.extra),
            _ => (&before.side, &after.side),
        };
        let count = |codes: &[u32]| {
            let mut m: BTreeMap<u32, u32> = BTreeMap::new();
            for &code in codes {
                *m.entry(code).or_default() += 1;
            }
            m
        };
        let (bc, ac) = (count(b), count(a));
        let mut keys: Vec<u32> = bc.keys().chain(ac.keys()).copied().collect();
        keys.sort();
        keys.dedup();
        for code in keys {
            let from = bc.get(&code).copied().unwrap_or(0);
            let to = ac.get(&code).copied().unwrap_or(0);
            if from != to {
                cards.push(json!({"section": name, "code": code, "from": from, "to": to}));
            }
        }
        let state = |codes: &[u32]| if codes.is_empty() { "empty" } else { "present" };
        if state(b) != state(a) {
            sections.push(json!({"section": name, "from": state(b), "to": state(a)}));
        }
    }
    let total = cards.len();
    json!({"cards": cards, "total": total, "sections": sections})
}

// ---------------------------------------------------------------------------------------------
// Result envelope

fn validation(dt: &DeckTools<'_>, deck: &Deck) -> Value {
    let legal = dt.legality(deck);
    json!({
        "ruleset": "standard-structural",
        "ok": legal.ok,
        "label": "structural check with the app's card data (no banlist; not a tournament legality claim)",
        "problems": legal.problems.iter().map(|p| p.text.clone()).collect::<Vec<_>>(),
        "coverage": {
            "ruleset_source": "decklight-deck validate: Standard Main 40-60, Extra 0-15, Side 0-15, 3 copies",
            "banlist": "unavailable: no banlist is pinned or consulted",
            "names": "the app's card data names the codes it knows; unknown codes are shown as #code",
            "aliases": "the app's card data resolves alternate artworks for the copy limit",
            "card_types": "not used by this check",
            "section_types": "unavailable: Extra-deck card types are not checked",
        },
    })
}

/// The durable block the chat's art grid renders.  `id` is exactly the deck id: never a link, a
/// name or a message.
fn block(dt: &DeckTools<'_>, record: &StoreRecord) -> Value {
    json!({
        "kind": "saved_deck",
        "id": record.id,
        "rev": record.meta.rev,
        "state": record.meta.state.as_str(),
        "name": record.meta.name,
        "sections": {
            "main": grouped(&record.deck.main, dt.names),
            "extra": grouped(&record.deck.extra, dt.names),
            "side": grouped(&record.deck.side, dt.names),
        },
    })
}

type StoreRecord = decklight_deck::store::Record;

fn saved_envelope(
    dt: &DeckTools<'_>,
    record: &StoreRecord,
    mut summary: Value,
    mut reference: Value,
    replayed: bool,
) -> Value {
    let list_sha256 = list_sha256(&sections_of(&record.deck));
    let counts = json!({
        "main": record.deck.main.len(),
        "extra": record.deck.extra.len(),
        "side": record.deck.side.len(),
    });
    summary["id"] = json!(record.id);
    summary["name"] = json!(record.meta.name);
    summary["state"] = json!(record.meta.state.as_str());
    summary["rev"] = json!(record.meta.rev);
    summary["updated"] = json!(record.meta.updated);
    summary["counts"] = counts;
    summary["list_sha256"] = json!(list_sha256);
    summary["validation"] = validation(dt, &record.deck);
    summary["unknown"] = json!(crate::userdecks::unknown_codes(&record.deck, dt.cards));
    summary["editor"] = json!({"tab": "decks", "deck": record.id});
    if replayed {
        match summary.get_mut("edit").and_then(Value::as_object_mut) {
            Some(edit) => {
                edit.insert("replayed".into(), json!(true));
                edit.insert("applied".into(), json!(false));
            }
            None => summary["replayed"] = json!(true),
        }
        summary["note"] = json!(
            "this request was already applied earlier in this question; the deck is returned as it is now, and nothing was written again"
        );
    }
    reference["deck"] = json!(record.id);
    reference["rev"] = json!(record.meta.rev);
    reference["state"] = json!(record.meta.state.as_str());
    reference["list_sha256"] = json!(list_sha256);
    reference["editor"] = json!({"tab": "decks", "deck": record.id});
    json!({"summary": summary, "ref": reference, "block": block(dt, record)})
}

fn stale_message(expected: u64, current: &StoreRecord) -> String {
    format!(
        "stale_deck: this deck changed (your request was based on revision {expected}; it is now revision {} · {}); \
         nothing was written. Call deck to read the current list, then repeat the change only if the user still wants it",
        current.meta.rev,
        current.meta.state.as_str()
    )
}

fn not_ready_message(current: &StoreRecord, problems: &[String]) -> String {
    format!(
        "deck_not_ready: not marked Ready; nothing changed (revision {} · {}). The structural check found: {}. \
         Fix the list, save it, then mark it Ready again",
        current.meta.rev,
        current.meta.state.as_str(),
        problems.join("; ")
    )
}

fn store_error(error: StoreError) -> String {
    match error {
        StoreError::Stale { expected, current } => stale_message(expected, &current),
        other => other.to_string(),
    }
}

/// The live base and the deck it holds, after the pinned list hash was checked.  The returned
/// provenance is the exact provider record, so a saved import can keep its id, URL and verified
/// hash as typed source data rather than re-deriving them from a client claim.
fn live_base(
    dt: &DeckTools<'_>,
    id: &str,
    expect: Option<&str>,
    cancel: &AtomicBool,
) -> Result<(Deck, Value, DeckSource), String> {
    let id = live_id(id)?;
    let expect = expect.ok_or(
        "a live base needs `expect_list_sha256`, the `list_sha256` the tournament search or show result showed for this id",
    )?;
    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("stopped".into());
    }
    let deck = dt.live.show(&id, cancel)?;
    let sections = &deck.sections;
    let actual = list_sha256(sections);
    if !expect.eq_ignore_ascii_case(&actual) {
        return Err(format!(
            "the live list changed: its list_sha256 is {actual}, not the expected {expect}; nothing was saved. Read the list again and redo the save"
        ));
    }
    let source = DeckSource {
        kind: "live".to_string(),
        provider: deck.provider.clone(),
        id: deck.id.clone(),
        url: deck.url.clone(),
        list_sha256: actual.clone(),
        event: deck.event.clone().map(|text| text.trim().chars().take(160).collect::<String>()),
        event_date: deck.event_date.clone().map(|text| text.trim().chars().take(32).collect::<String>()),
        placement: deck.placement.clone().map(|text| text.trim().chars().take(64).collect::<String>()),
        format: deck.format.map(|f| f.as_str().to_string()),
        fetched_at: Some(deck.fetched_at.clone())
            .map(|text| text.trim().chars().take(40).collect::<String>())
            .filter(|text| !text.is_empty()),
    };
    let identity = json!({
        "kind": "live",
        "id": deck.id,
        "name": deck.name,
        "url": deck.url,
        "list_sha256": actual,
        "event": deck.event,
        "event_date": deck.event_date,
        "placement": deck.placement,
        "format": deck.format.map(|f| f.as_str()),
        "source_stored": true,
    });
    Ok((deck_from_sections(sections), identity, source))
}

// ---------------------------------------------------------------------------------------------
// deck_save

/// `deck_save`: create (`base.kind` empty or live), copy (`base.kind` saved) or update (`id` +
/// `expect_rev`).  Returns the durable `saved_deck` block and never writes on a refusal.
pub fn deck_save(
    dt: &DeckTools<'_>,
    turn: Option<&TurnContext>,
    args: &Value,
    cancel: &AtomicBool,
) -> Result<Value, String> {
    let Some(turn) = turn else {
        return Err(
            "deck_save needs an Ask chat turn; this call has no stored question to key its retry on".into(),
        );
    };
    let object = as_object(args, "deck_save")?;
    known_keys(object, SAVE_ARGS, "deck_save")?;
    let kind = required_text(args, "kind")?.to_ascii_lowercase();
    if !matches!(kind.as_str(), "create" | "copy" | "update") {
        return Err(format!(
            "`kind` must be create (from an empty or live list), copy (from a saved deck) or update (a saved deck by id), got {kind:?}"
        ));
    }
    let name = text(args, "name")?.filter(|name| !name.is_empty());
    let cover = cover_arg(args)?;
    let expect_sha = expect_sha256(args)?;
    let references = references(args)?;
    let (changes, normalized_changes) = changes(args)?;
    let id_arg = text(args, "id")?.filter(|id| !id.is_empty());
    if let Some(id) = &id_arg {
        saved_key(id)?;
    }
    let base = match kind.as_str() {
        "update" => {
            if args.get("base").is_some_and(|value| !value.is_null()) {
                return Err(
                    "`kind: \"update\"` takes no `base`: give `id` and `expect_rev` to change a saved deck".into(),
                );
            }
            None
        }
        _ => {
            if id_arg.is_some() {
                return Err(
                    "a create or copy takes no `id`: pass `base` and a `name`; update an existing deck with `kind: \"update\"`"
                        .into(),
                );
            }
            Some(base_arg(args)?)
        }
    };
    if let Some(base) = &base {
        match (kind.as_str(), base.kind) {
            ("create", "empty" | "live") => {}
            ("copy", "saved") => {}
            ("create", "saved") => {
                return Err("copying a saved deck is `kind: \"copy\"` with `base.kind: \"saved\"`".into());
            }
            ("copy", other) => {
                return Err(format!(
                    "`kind: \"copy\"` starts from a saved deck; `base.kind: {other:?}` belongs to `kind: \"create\"`"
                ));
            }
            _ => {}
        }
    }
    let expect_rev = if kind == "update" {
        if id_arg.is_none() {
            return Err("`kind: \"update\"` needs `id`, the saved deck to change".into());
        }
        Some(expect_rev(args)?)
    } else {
        if args.get("expect_rev").is_some_and(|value| !value.is_null()) {
            return Err("`expect_rev` belongs to an update; a create or copy starts a new deck".into());
        }
        None
    };
    if kind == "update" && changes.is_empty() && name.is_none() && cover == CoverArg::Keep {
        return Err("an update needs a change, a name or a cover".into());
    }

    // The normalized request, without `expect_rev` or citations: a retry that re-reads the deck at
    // a newer revision is the same request and must replay.
    let seed = json!({
        "kind": kind,
        "base": base.as_ref().map(|b| json!({"kind": b.kind, "id": b.id})),
        "id": id_arg,
        "name": name,
        "cover": cover.seed(),
        "changes": normalized_changes,
        "expect_list_sha256": expect_sha,
    });
    let op = op_id(turn, "deck_save", &seed);
    if let Some(applied) = dt.store.applied(&op).map_err(store_error)? {
        let summary = json!({"created": false, "edit": {"changes": changes.len()}});
        let reference = json!({"references": references});
        return Ok(saved_envelope(dt, &applied.record, summary, reference, true));
    }

    if kind == "update" {
        let id = id_arg.expect("checked above");
        let expect = expect_rev.expect("checked above");
        // The id first, then a unique name: the store's one resolver. The revision is the CAS key.
        let current = dt.store.resolve(&id).map_err(store_error)?;
        if current.meta.rev != expect {
            return Err(stale_message(expect, &current));
        }
        let deck = apply_ordered(&current.deck, &changes)?;
        let record = dt
            .store
            .update(&current.id, expect, name.as_deref(), &deck, cover.store(), Some(&op), &dt.check())
            .map_err(store_error)?;
        let summary = json!({
            "created": false,
            "requested": "update",
            "edit": {"applied": true, "replayed": false, "changes": changes.len(), "diff": diff(&current.deck, &record.deck)},
        });
        let reference = json!({"references": references});
        return Ok(saved_envelope(dt, &record, summary, reference, false));
    }

    let name = name.ok_or("give `name` for the new deck")?;
    let base = base.expect("create and copy have a base");
    let (base_deck, base_identity, source) = match base.kind {
        "empty" => {
            if expect_sha.is_some() {
                return Err("an empty base takes no `expect_list_sha256`".into());
            }
            (Deck::default(), json!({"kind": "empty"}), None)
        }
        "saved" => {
            let key = base.id.expect("a saved base has an id");
            saved_key(&key)?;
            let record = dt.store.resolve(&key).map_err(store_error)?;
            let actual = list_sha256(&sections_of(&record.deck));
            if let Some(expect) = &expect_sha
                && !expect.eq_ignore_ascii_case(&actual)
            {
                return Err(format!(
                    "the saved deck changed: its list_sha256 is {actual}, not the expected {expect}; nothing was saved. Read the deck again and redo the copy"
                ));
            }
            let identity = json!({
                "kind": "saved",
                "id": record.id,
                "name": record.meta.name,
                "rev": record.meta.rev,
                "state": record.meta.state.as_str(),
                "list_sha256": actual,
            });
            (record.deck, identity, None)
        }
        "live" => {
            let found = base.id.expect("a live base has an id");
            let (deck, identity, source) = live_base(dt, &found, expect_sha.as_deref(), cancel)?;
            (deck, identity, Some(source))
        }
        other => unreachable!("base kinds are checked: {other}"),
    };
    let deck = apply_ordered(&base_deck, &changes)?;
    let sources: Vec<DeckSource> = source.into_iter().collect();
    let record = dt
        .store
        .create_with_sources(&name, &deck, cover.create(), State::Draft, &sources, Some(&op))
        .map_err(store_error)?;
    let summary = json!({
        "created": true,
        "requested": kind,
        "base": base_identity,
        "edit": {"applied": true, "replayed": false, "changes": changes.len(), "diff": diff(&base_deck, &record.deck)},
    });
    let reference = json!({"base": base_identity, "references": references});
    Ok(saved_envelope(dt, &record, summary, reference, false))
}

// ---------------------------------------------------------------------------------------------
// deck_state

/// `deck_state`: mark a saved deck Ready (after the shared structural check) or move it back to
/// Draft.  A stale revision is refused and nothing is written; a failed check leaves the state
/// unchanged.
pub fn deck_state(
    dt: &DeckTools<'_>,
    turn: Option<&TurnContext>,
    args: &Value,
) -> Result<Value, String> {
    let Some(turn) = turn else {
        return Err(
            "deck_state needs an Ask chat turn; this call has no stored question to key its retry on".into(),
        );
    };
    let object = as_object(args, "deck_state")?;
    known_keys(object, STATE_ARGS, "deck_state")?;
    let id = required_text(args, "id")?;
    saved_key(&id)?;
    let state_text = required_text(args, "state")?.to_ascii_lowercase();
    let target = State::parse(&state_text)
        .ok_or_else(|| format!("`state` must be \"ready\" or \"draft\", got {state_text:?}"))?;
    let expect = expect_rev(args)?;
    let op = op_id(
        turn,
        "deck_state",
        &json!({"id": id, "state": target.as_str()}),
    );
    if let Some(applied) = dt.store.applied(&op).map_err(store_error)? {
        let summary = json!({"requested": target.as_str(), "changed": false});
        let reference = json!({});
        return Ok(saved_envelope(dt, &applied.record, summary, reference, true));
    }
    let current = dt.store.resolve(&id).map_err(store_error)?;
    if current.meta.rev != expect {
        return Err(stale_message(expect, &current));
    }
    let changed = current.meta.state != target;
    let record = match dt.store.set_state(&current.id, expect, target, Some(&op), &dt.check()) {
        Ok(record) => record,
        Err(StoreError::Stale { expected, current }) => return Err(stale_message(expected, &current)),
        Err(StoreError::Refused { problems }) => return Err(not_ready_message(&current, &problems)),
        Err(other) => return Err(other.to_string()),
    };
    let summary = json!({"requested": target.as_str(), "changed": changed});
    Ok(saved_envelope(dt, &record, summary, json!({}), false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use decklight_catalog::ask::LiveProvider;
    use decklight_catalog::live::LiveDeck;
    use decklight_deck::store::{DeckStore, Record};
    use std::cell::RefCell;
    use std::path::PathBuf;

    // ---- fixtures ----

    /// A canned live provider: `show` returns the deck registered for the id and records each call,
    /// so no test touches the network (mirrors `decklight_catalog::ask`'s own mock).
    struct MockLive {
        decks: BTreeMap<String, LiveDeck>,
        shows: RefCell<Vec<String>>,
    }

    impl MockLive {
        fn with(id: &str) -> MockLive {
            let deck = live_deck(id);
            MockLive { decks: BTreeMap::from([(id.to_string(), deck)]), shows: RefCell::new(Vec::new()) }
        }

        fn shows(&self) -> usize {
            self.shows.borrow().len()
        }
    }

    impl LiveProvider for MockLive {
        fn search(&self, _query: &decklight_catalog::Query, _cancel: &AtomicBool) -> Result<Value, String> {
            Err("search is not used by deck_save".into())
        }

        fn show(&self, id: &str, _cancel: &AtomicBool) -> Result<LiveDeck, String> {
            self.shows.borrow_mut().push(id.to_string());
            self.decks
                .get(id)
                .cloned()
                .ok_or_else(|| format!("no live deck {id}"))
        }
    }

    fn live_deck(id: &str) -> LiveDeck {
        let section = |cards: Vec<(u32, u32)>| decklight_catalog::Section {
            state: if cards.is_empty() {
                decklight_catalog::SectionState::Empty
            } else {
                decklight_catalog::SectionState::Present
            },
            cards,
        };
        LiveDeck {
            id: id.to_string(),
            name: "Sky Striker".into(),
            url: format!("https://ygoprodeck.com/deck/{id}"),
            sections: Sections {
                main: section(vec![(14558127, 3)]),
                extra: section(vec![]),
                side: section(vec![]),
            },
            ..Default::default()
        }
    }

    struct Fixture {
        root: PathBuf,
        store: DeckStore,
        names: BTreeMap<u32, String>,
        cards: BTreeMap<u32, decklight_cards::CardData>,
        live: MockLive,
    }

    impl Fixture {
        fn new(tag: &str) -> Fixture {
            let root = std::env::temp_dir().join(format!(
                "dl-deckedit-{tag}-{}-{}",
                std::process::id(),
                crate::record::random_hex(4)
            ));
            let store = DeckStore::at(&root.join("decks/user"));
            let mut cards = BTreeMap::new();
            let mut names = BTreeMap::new();
            // Only the copy limit and counts matter to the structural rules, so the card data is
            // minimal: four codes that the app's alias table reports as themselves.
            for code in [14558127u32, 26077387, 1000001, 1000002] {
                names.insert(code, format!("Card {code}"));
                cards.insert(
                    code,
                    decklight_cards::CardData {
                        code,
                        alias: 0,
                        setcodes: Vec::new(),
                        type_: 0,
                        level: 0,
                        attribute: 0,
                        race: 0,
                        attack: 0,
                        defense: 0,
                        lscale: 0,
                        rscale: 0,
                        link_marker: 0,
                    },
                );
            }
            Fixture { root, store, names, cards, live: MockLive::with("ygoprodeck:743591") }
        }

        fn tools(&self) -> DeckTools<'_> {
            DeckTools { store: &self.store, names: &self.names, cards: &self.cards, live: &self.live }
        }

        /// A legal 40-card Main, 0 Extra, 0 Side list: 40 distinct codes (the copy limit counts by
        /// alias, so one card ×40 would be illegal).
        fn legal_deck(&self) -> Deck {
            Deck { main: legal_main(), extra: vec![], side: vec![] }
        }

        fn seed(&self, name: &str, deck: &Deck, state: State) -> Record {
            self.store.create_in(name, deck, None, state, None).unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn turn() -> TurnContext {
        TurnContext { chat: "chat-1".into(), question: "question-1".into() }
    }

    fn call(dt: &DeckTools<'_>, turn: &TurnContext, args: Value) -> Result<Value, String> {
        deck_save(dt, Some(turn), &args, &AtomicBool::new(false))
    }

    fn main_of(n: u32) -> Vec<u32> {
        vec![14558127; n as usize]
    }

    /// 40 distinct codes: structurally legal (one copy each).
    fn legal_main() -> Vec<u32> {
        (0..40).map(|i| 2_000_000 + i as u32).collect()
    }

    fn legal_changes() -> Value {
        Value::Array(
            (0..40)
                .map(|i| json!({"op": "add", "section": "main", "code": 2_000_000 + i as u32, "count": 1}))
                .collect(),
        )
    }

    // ---- create / copy / update ----

    #[test]
    fn create_from_empty_saves_a_draft_with_the_exact_block() {
        let f = Fixture::new("create");
        let dt = f.tools();
        let out = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "empty"},
                "name": "Toon",
                "changes": legal_changes(),
            }),
        )
        .unwrap();
        let id = out["summary"]["id"].as_str().unwrap();
        assert!(id.starts_with("toon-"));
        assert_eq!(out["summary"]["name"], "Toon");
        assert_eq!(out["summary"]["state"], "draft");
        assert_eq!(out["summary"]["rev"], 1);
        assert_eq!(out["summary"]["created"], true);
        assert_eq!(out["summary"]["counts"], json!({"main": 40, "extra": 0, "side": 0}));
        assert_eq!(out["summary"]["validation"]["ok"], true);
        assert_eq!(out["ref"]["deck"], id);
        let block = &out["block"];
        assert_eq!(block["kind"], "saved_deck");
        assert_eq!(block["id"], id, "the block id is the deck id and nothing else");
        assert_eq!(block["rev"], 1);
        assert_eq!(block["state"], "draft");
        assert_eq!(block["name"], "Toon");
        assert_eq!(block["sections"]["main"].as_array().unwrap().len(), 40);
        assert_eq!(
            block["sections"]["main"][0],
            json!({"code": 2000000, "name": "2000000", "count": 1})
        );
        assert_eq!(block["sections"]["extra"], json!([]));
        let record = f.store.get(id).unwrap();
        assert_eq!(record.meta.state, State::Draft);
        assert_eq!(record.deck.main, legal_main());
    }

    #[test]
    fn a_copy_starts_from_a_saved_deck_and_keeps_its_name_and_revision_apart() {
        let f = Fixture::new("copy");
        let base = f.seed("Branded", &f.legal_deck(), State::Ready);
        let dt = f.tools();
        let out = call(
            &dt,
            &turn(),
            json!({
                "kind": "copy",
                "base": {"kind": "saved", "id": base.id},
                "name": "Branded test",
                "changes": [{"op": "remove", "section": "main", "code": 2000000, "count": 1}],
            }),
        )
        .unwrap();
        let id = out["summary"]["id"].as_str().unwrap();
        assert_ne!(id, base.id);
        assert_eq!(out["summary"]["rev"], 1, "a copy is a new record at revision 1");
        assert_eq!(out["summary"]["state"], "draft", "copies are Drafts");
        assert_eq!(out["summary"]["counts"]["main"], 39);
        assert_eq!(out["summary"]["base"]["id"], base.id);
        assert_eq!(out["summary"]["base"]["state"], "ready");
        assert_eq!(out["summary"]["edit"]["diff"]["total"], 1);
        assert_eq!(out["summary"]["validation"]["ok"], false);
        assert_eq!(f.store.get(&base.id).unwrap().meta.rev, 1, "the base is untouched");
    }

    #[test]
    fn update_needs_the_current_revision_and_keeps_name_and_cover() {
        let f = Fixture::new("update");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        let with_cover = f
            .store
            .update(&base.id, 1, Some("Toon"), &f.legal_deck(), Cover::Set(2_000_000), None, &|_| Ok(()))
            .unwrap();
        let dt = f.tools();
        let out = call(
            &dt,
            &turn(),
            json!({
                "kind": "update",
                "id": base.id,
                "expect_rev": 2,
                "changes": [{"op": "add", "section": "extra", "code": 26077387, "count": 1}],
            }),
        )
        .unwrap();
        assert_eq!(out["summary"]["rev"], 3);
        assert_eq!(out["summary"]["name"], "Toon", "an omitted name is kept");
        let kept = f.store.get(&base.id).unwrap();
        assert_eq!(kept.meta.cover, Some(2_000_000), "an omitted cover is kept");
        assert_eq!(kept.deck.extra, vec![26077387]);
        assert_eq!(out["summary"]["edit"]["applied"], true);
        assert_eq!(out["summary"]["edit"]["diff"]["cards"][0]["section"], "extra");
        let _ = with_cover;
    }

    #[test]
    fn a_stale_update_is_refused_and_leaves_the_deck_untouched() {
        let f = Fixture::new("stale");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        f.store
            .update(&base.id, 1, None, &Deck { main: main_of(41), extra: vec![], side: vec![] }, Cover::Keep, None, &|_| Ok(()))
            .unwrap();
        let bytes = std::fs::read(f.store.dir().join(format!("{}.ydk", base.id))).unwrap();
        let dt = f.tools();
        let err = call(
            &dt,
            &turn(),
            json!({
                "kind": "update",
                "id": base.id,
                "expect_rev": 1,
                "changes": [{"op": "remove", "section": "main", "code": 14558127, "count": 1}],
            }),
        )
        .unwrap_err();
        assert!(err.starts_with("stale_deck:"), "{err}");
        assert!(err.contains("revision 2"), "{err}");
        assert_eq!(std::fs::read(f.store.dir().join(format!("{}.ydk", base.id))).unwrap(), bytes);
        assert_eq!(f.store.get(&base.id).unwrap().deck.main, main_of(41));
    }

    #[test]
    fn a_retried_create_returns_the_same_id_after_a_later_edit() {
        let f = Fixture::new("retry-create");
        let dt = f.tools();
        let args = json!({
            "kind": "create",
            "base": {"kind": "empty"},
            "name": "Toon",
            "changes": [{"op": "add", "section": "main", "code": 14558127, "count": 40}],
        });
        let first = call(&dt, &turn(), args.clone()).unwrap();
        let id = first["summary"]["id"].as_str().unwrap().to_string();
        // A later edit, as the editor or another turn would make.
        f.store
            .update(&id, 1, None, &Deck { main: main_of(41), extra: vec![], side: vec![] }, Cover::Keep, None, &|_| Ok(()))
            .unwrap();
        // Retry of the same question and request: no second deck, the same id.
        let again = call(&dt, &turn(), args).unwrap();
        assert_eq!(again["summary"]["id"], id);
        assert_eq!(again["summary"]["created"], false);
        assert_eq!(again["summary"]["edit"]["replayed"], true);
        assert_eq!(again["summary"]["rev"], 2, "the deck as it is now, not a second create");
        assert_eq!(f.store.list().unwrap().len(), 1);
    }

    #[test]
    fn a_retried_update_is_not_applied_twice_when_the_first_result_was_dropped() {
        let f = Fixture::new("retry-update");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        let dt = f.tools();
        let args = json!({
            "kind": "update",
            "id": base.id,
            "expect_rev": 1,
            "changes": [{"op": "add", "section": "extra", "code": 26077387, "count": 1}],
        });
        let first = call(&dt, &turn(), args.clone()).unwrap();
        assert_eq!(first["summary"]["rev"], 2);
        // Retry after the first result was lost. The model re-reads the deck, so the same request
        // now carries the new revision; the operation identity ignores it.
        let mut retry = args.clone();
        retry["expect_rev"] = json!(2);
        let again = call(&dt, &turn(), retry).unwrap();
        assert_eq!(again["summary"]["edit"]["replayed"], true);
        assert_eq!(again["summary"]["rev"], 2, "nothing was written twice");
        assert_eq!(f.store.get(&base.id).unwrap().deck.extra, vec![26077387]);
    }

    #[test]
    fn a_live_base_with_a_wrong_hash_saves_nothing() {
        let f = Fixture::new("live-hash");
        let dt = f.tools();
        // No network is used: a malformed id is refused before any fetch.
        let err = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "live", "id": "not-a-list"},
                "name": "Toon",
                "expect_list_sha256": "0".repeat(64),
                "changes": [],
            }),
        )
        .unwrap_err();
        assert!(err.contains("not a tournament list id"), "{err}");
        assert!(f.store.list().unwrap().is_empty(), "nothing was saved");
        // A live base without the pinned hash is refused before any fetch.
        let err = call(
            &dt,
            &turn(),
            json!({"kind": "create", "base": {"kind": "live", "id": "ygoprodeck:743591"}, "name": "Toon"}),
        )
        .unwrap_err();
        assert!(err.contains("expect_list_sha256"), "{err}");
        assert_eq!(f.live.shows(), 0, "no fetch was made");
        // A fetched list whose list_sha256 is not the pinned one is refused and saves nothing.
        let err = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "name": "Toon",
                "expect_list_sha256": "0".repeat(64),
                "changes": [],
            }),
        )
        .unwrap_err();
        assert!(err.contains("the live list changed"), "{err}");
        assert_eq!(f.live.shows(), 1, "the pinned list was fetched once");
        assert!(f.store.list().unwrap().is_empty(), "nothing was saved");
    }

    #[test]
    fn a_live_list_is_pinned_by_its_hash_and_saved_as_a_draft() {
        let f = Fixture::new("live-ok");
        let sha = list_sha256(&live_deck("ygoprodeck:743591").sections);
        let dt = f.tools();
        let out = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "name": "Sky copy",
                "expect_list_sha256": sha,
                "changes": [{"op": "add", "section": "main", "code": 14558127, "count": 1}],
            }),
        )
        .unwrap();
        assert_eq!(out["summary"]["state"], "draft");
        assert_eq!(out["summary"]["counts"]["main"], 4);
        assert_eq!(out["summary"]["base"]["kind"], "live");
        assert_eq!(out["summary"]["base"]["id"], "ygoprodeck:743591");
        assert_eq!(out["summary"]["base"]["list_sha256"], sha);
        assert_eq!(out["summary"]["base"]["source_stored"], true, "the provider source is stored on the record");
        let saved = f.store.list().unwrap();
        let record = saved.iter().find(|record| record.id == out["summary"]["id"]).unwrap();
        assert_eq!(record.meta.sources.len(), 1);
        assert_eq!(record.meta.sources[0].id, "ygoprodeck:743591");
        assert_eq!(record.meta.sources[0].list_sha256, sha);
        assert_eq!(record.meta.sources[0].url, "https://ygoprodeck.com/deck/ygoprodeck:743591");
        assert_eq!(out["block"]["sections"]["main"][0]["count"], 4);
        assert_eq!(f.live.shows(), 1);
        // Retrying the same question and request replays without a second fetch.
        let again = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "name": "Sky copy",
                "expect_list_sha256": sha,
                "changes": [{"op": "add", "section": "main", "code": 14558127, "count": 1}],
            }),
        )
        .unwrap();
        assert_eq!(again["summary"]["id"], out["summary"]["id"]);
        assert_eq!(again["summary"]["edit"]["replayed"], true);
        assert_eq!(f.live.shows(), 1, "a retry replays the saved deck, not the network");
    }

    #[test]
    fn cancelled_live_fetch_writes_nothing() {
        let f = Fixture::new("live-cancel");
        let dt = f.tools();
        let cancel = AtomicBool::new(true);
        let err = deck_save(
            &dt,
            Some(&turn()),
            &json!({
                "kind": "create",
                "base": {"kind": "live", "id": "ygoprodeck:743591"},
                "name": "Toon",
                "expect_list_sha256": "0".repeat(64),
                "changes": [],
            }),
            &cancel,
        )
        .unwrap_err();
        assert_eq!(err, "stopped");
        assert_eq!(f.live.shows(), 0, "a Stop before dispatch never starts the fetch");
        assert!(f.store.list().unwrap().is_empty());
    }

    #[test]
    fn a_saved_base_pin_is_checked_and_an_empty_base_takes_none() {
        let f = Fixture::new("saved-pin");
        let base = f.seed("Toon", &f.legal_deck(), State::Ready);
        let dt = f.tools();
        let err = call(
            &dt,
            &turn(),
            json!({
                "kind": "copy",
                "base": {"kind": "saved", "id": base.id},
                "name": "Pinned copy",
                "expect_list_sha256": "0".repeat(64),
                "changes": [],
            }),
        )
        .unwrap_err();
        assert!(err.contains("the saved deck changed"), "{err}");
        assert_eq!(f.store.list().unwrap().len(), 1, "nothing was copied");
        let err = call(
            &dt,
            &turn(),
            json!({
                "kind": "create",
                "base": {"kind": "empty"},
                "name": "Empty",
                "expect_list_sha256": "0".repeat(64),
                "changes": [],
            }),
        )
        .unwrap_err();
        assert!(err.contains("empty base takes no"), "{err}");
        // The right pin copies the list at that content.
        let sha = list_sha256(&sections_of(&base.deck));
        let out = call(
            &dt,
            &turn(),
            json!({
                "kind": "copy",
                "base": {"kind": "saved", "id": base.id},
                "name": "Pinned copy",
                "expect_list_sha256": sha,
                "changes": [],
            }),
        )
        .unwrap();
        assert_eq!(out["summary"]["base"]["list_sha256"], sha);
        assert_eq!(out["summary"]["counts"]["main"], 40);
    }

    #[test]
    fn writing_tools_refuse_without_a_stored_turn() {
        let f = Fixture::new("no-turn");
        let dt = f.tools();
        let err = deck_save(
            &dt,
            None,
            &json!({"kind": "create", "base": {"kind": "empty"}, "name": "X", "changes": []}),
            &AtomicBool::new(false),
        )
        .unwrap_err();
        assert!(err.contains("needs an Ask chat turn"), "{err}");
        let err = deck_state(&dt, None, &json!({"id": "x", "state": "ready", "expect_rev": 1})).unwrap_err();
        assert!(err.contains("needs an Ask chat turn"), "{err}");
        assert!(f.store.list().unwrap().is_empty());
    }

    #[test]
    fn create_and_update_are_told_apart_by_their_arguments() {
        let f = Fixture::new("kinds");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        let dt = f.tools();
        assert!(call(&dt, &turn(), json!({"kind": "create", "base": {"kind": "empty"}, "id": base.id, "name": "X"})).is_err());
        assert!(call(&dt, &turn(), json!({"kind": "update", "id": base.id, "changes": []})).unwrap_err().contains("expect_rev"));
        assert!(call(
            &dt,
            &turn(),
            json!({"kind": "update", "id": base.id, "expect_rev": 1, "base": {"kind": "empty"}, "changes": []})
        )
        .unwrap_err()
        .contains("takes no `base`"));
        assert!(call(&dt, &turn(), json!({"kind": "create", "base": {"kind": "saved", "id": base.id}, "name": "X"})).is_err());
    }

    // ---- Ready / Draft ----

    #[test]
    fn ready_accepts_a_valid_deck_and_back_to_draft() {
        let f = Fixture::new("ready");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        let dt = f.tools();
        let out = deck_state(
            &dt,
            Some(&turn()),
            &json!({"id": base.id, "state": "ready", "expect_rev": 1}),
        )
        .unwrap();
        assert_eq!(out["summary"]["state"], "ready");
        assert_eq!(out["summary"]["rev"], 2);
        assert_eq!(out["summary"]["requested"], "ready");
        assert_eq!(out["summary"]["changed"], true);
        assert_eq!(out["block"]["state"], "ready");
        let back = deck_state(
            &dt,
            Some(&turn()),
            &json!({"id": base.id, "state": "draft", "expect_rev": 2}),
        )
        .unwrap();
        assert_eq!(back["summary"]["state"], "draft");
        assert_eq!(back["summary"]["rev"], 3);
        // A repeated transition in the same question replays instead of bumping the revision.
        let again = deck_state(
            &dt,
            Some(&turn()),
            &json!({"id": base.id, "state": "draft", "expect_rev": 2}),
        )
        .unwrap();
        assert_eq!(again["summary"]["state"], "draft");
        assert_eq!(again["summary"]["rev"], 3);
        assert_eq!(again["summary"]["replayed"], true);
        assert_eq!(f.store.get(&base.id).unwrap().meta.rev, 3);
    }

    #[test]
    fn ready_refuses_an_invalid_deck_and_changes_nothing() {
        let f = Fixture::new("not-ready");
        let base = f.seed("Short", &Deck { main: main_of(20), extra: vec![], side: vec![] }, State::Draft);
        let bytes = std::fs::read(f.store.dir().join(format!("{}.ydk", base.id))).unwrap();
        let dt = f.tools();
        let err = deck_state(
            &dt,
            Some(&turn()),
            &json!({"id": base.id, "state": "ready", "expect_rev": 1}),
        )
        .unwrap_err();
        assert!(err.starts_with("deck_not_ready:"), "{err}");
        assert!(err.contains("Main 20/40"), "{err}");
        assert_eq!(f.store.get(&base.id).unwrap().meta.state, State::Draft);
        assert_eq!(f.store.get(&base.id).unwrap().meta.rev, 1);
        assert_eq!(std::fs::read(f.store.dir().join(format!("{}.ydk", base.id))).unwrap(), bytes);
    }

    #[test]
    fn a_stale_state_transition_is_refused() {
        let f = Fixture::new("state-stale");
        let base = f.seed("Toon", &f.legal_deck(), State::Draft);
        f.store
            .set_state(&base.id, 1, State::Ready, None, &|_| Ok(()))
            .unwrap();
        let dt = f.tools();
        let err = deck_state(
            &dt,
            Some(&turn()),
            &json!({"id": base.id, "state": "draft", "expect_rev": 1}),
        )
        .unwrap_err();
        assert!(err.starts_with("stale_deck:"), "{err}");
        assert_eq!(f.store.get(&base.id).unwrap().meta.state, State::Ready);
    }

    // ---- ordered edits ----

    #[test]
    fn ordered_edits_follow_the_draft_rules_and_keep_the_editor_order() {
        let deck = Deck { main: vec![3, 1, 2, 1], extra: vec![9], side: vec![] };
        let changes = vec![
            Change::Add { section: "main".into(), code: 4, count: 2 },
            Change::Remove { section: "main".into(), code: 1, count: 1 },
            Change::Move { from: "extra".into(), to: "side".into(), code: 9, count: 1 },
        ];
        let out = apply_ordered(&deck, &changes).unwrap();
        assert_eq!(out.main, vec![3, 1, 2, 4, 4], "the surviving copy of 1 keeps its position");
        assert_eq!(out.extra, Vec::<u32>::new());
        assert_eq!(out.side, vec![9]);

        let too_many = vec![Change::Remove { section: "main".into(), code: 1, count: 3 }];
        assert!(apply_ordered(&deck, &too_many).unwrap_err().contains("only 2 present"));
        let big = Deck { main: main_of(200), extra: vec![], side: vec![] };
        let overflow = vec![Change::Add { section: "main".into(), code: 4, count: 1 }];
        assert!(apply_ordered(&big, &overflow).unwrap_err().contains("200-card"));
    }

    #[test]
    fn the_tool_schema_matches_the_arguments_the_tools_accept() {
        let cfg: Value = serde_json::from_str(include_str!("../../../../../config/ask/tools.v5.json"))
            .expect("tools.v5.json parses");
        let spec = |name: &str| {
            cfg["tools"]
                .as_array()
                .unwrap()
                .iter()
                .find(|tool| tool["name"] == name)
                .unwrap_or_else(|| panic!("{name} is declared"))
                .clone()
        };
        let props = |spec: &Value| {
            let mut keys: Vec<String> = spec["parameters"]["properties"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect();
            keys.sort();
            keys
        };
        let mut save = SAVE_ARGS.to_vec();
        save.sort();
        assert_eq!(props(&spec("deck_save")), save, "every accepted deck_save argument is declared");
        assert_eq!(spec("deck_save")["parameters"]["required"], json!(["kind"]));
        assert_eq!(spec("deck_save")["writes"], json!(true));
        let mut state = STATE_ARGS.to_vec();
        state.sort();
        assert_eq!(props(&spec("deck_state")), state, "every accepted deck_state argument is declared");
        assert_eq!(spec("deck_state")["parameters"]["required"], json!(["id", "state", "expect_rev"]));
        assert_eq!(spec("deck_state")["writes"], json!(true));
        // The change array is the deck_draft change contract: op + code required, count defaulted.
        let items = &spec("deck_save")["parameters"]["properties"]["changes"]["items"];
        assert_eq!(items["required"], json!(["op", "code"]));
        assert_eq!(items["properties"]["count"]["default"], json!(1));
        assert_eq!(items["properties"]["count"]["maximum"], json!(MAX_CARDS));
        // The block schema the chat renders is documented on both write tools.
        for tool in ["deck_save", "deck_state"] {
            assert!(spec(tool)["result"]["block"].as_str().unwrap().contains("\"saved_deck\""));
        }
    }

    #[test]
    fn the_block_groups_copies_in_first_appearance_order() {
        let deck = Deck { main: vec![14558127, 1000001, 14558127], extra: vec![1000002], side: vec![] };
        let f = Fixture::new("block");
        let dt = f.tools();
        let items = grouped(&deck.main, dt.names);
        assert_eq!(
            items,
            vec![
                json!({"code": 14558127, "name": "Card 14558127", "count": 2}),
                json!({"code": 1000001, "name": "Card 1000001", "count": 1}),
            ]
        );
    }

    #[test]
    fn the_operation_id_is_stable_and_never_uses_the_base_revision() {
        let t = turn();
        let a = op_id(&t, "deck_save", &json!({"id": "x", "changes": [{"op": "add"}]}));
        let b = op_id(&t, "deck_save", &json!({"changes": [{"op": "add"}], "id": "x"}));
        assert_eq!(a, b, "object field order does not change the identity");
        let other_question = TurnContext { chat: t.chat.clone(), question: "question-2".into() };
        assert_ne!(a, op_id(&other_question, "deck_save", &json!({"id": "x", "changes": [{"op": "add"}]})));
        assert_ne!(a, op_id(&t, "deck_state", &json!({"id": "x", "changes": [{"op": "add"}]})));
    }

    #[test]
    fn the_list_and_detail_identity_matches_the_draft_engine() {
        let f = Fixture::new("hash");
        let deck = f.legal_deck();
        let sections = sections_of(&deck);
        assert_eq!(list_sha256(&sections), decklight_catalog::list_sha256(&sections));
        assert_eq!(deck_from_sections(&sections), deck);
        let empty = Deck::default();
        assert_eq!(sections_of(&empty).main.state, SectionState::Empty);
    }

    #[test]
    fn names_and_cover_parsing_are_explicit() {
        assert_eq!(cover_arg(&json!({})).unwrap(), CoverArg::Keep);
        assert_eq!(cover_arg(&json!({"cover": null})).unwrap(), CoverArg::Clear);
        assert_eq!(cover_arg(&json!({"cover": 14558127})).unwrap(), CoverArg::Set(14558127));
        assert!(cover_arg(&json!({"cover": -1})).is_err());
        assert!(base_arg(&json!({"base": {"kind": "empty", "id": "x"}})).is_err());
        assert!(base_arg(&json!({"base": {"kind": "live"}})).is_err());
        assert!(live_id("live:ygoprodeck:12").is_ok());
        assert!(live_id("https://ygoprodeck.com/deck/12").is_err());
        assert!(saved_key("../../x").is_err());
    }
}
