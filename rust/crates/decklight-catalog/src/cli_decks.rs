//! Saved-deck verbs for `decklight deck`.
//!
//! These commands read and write the same engine-free store the Decks editor, the server and
//! Ask use (`decklight_deck::store`), so one id, `state` and `rev` are visible from every surface
//! and a restart changes nothing.  `list` and `show` are read-only.  `create` always creates a
//! Draft; `save`/`update` and `state` require the revision they are based on and never apply a
//! stale or refused change.  Nothing here writes a caller-named path: `--changes` and `--ydk` are
//! read, and every mutation is committed by the store under its lock and journal.
//!
//! Structural validation is the shared `decklight_deck::validate` Standard check (Main 40-60,
//! Extra/Side 0-15, 3 copies).  There is no card database, alias table or banlist in this binary,
//! and every result prints that coverage instead of claiming tournament legality.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use decklight_catalog::{
    BaseContent, BaseIdentity, Change, Section, SectionState, Sections, SourceRef, SECTIONS,
    ValidationCoverage, draft, empty_base, list_sha256, live, saved_base, ydk_base,
};
use decklight_deck::store::{Cover, DeckSource, DeckStore, Record, State, StoreError};
use decklight_deck::{Deck, Format, Legality, ParsedYdk, parse_ydk, validate};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{Failure, check_live_id, load, parse_common, print_json, take_value};

const DEFAULT_STORE: &str = "decks/user";
const LIST_SCHEMA: &str = "decklight.saved-decks/v1";
const DECK_SCHEMA: &str = "decklight.saved-deck/v1";
const SAVED_SCHEMA: &str = "decklight.saved-deck-saved/v1";

struct SavedCommon {
    catalog: PathBuf,
    store: PathBuf,
    json: bool,
}

fn parse_saved_common(args: &[String]) -> Result<SavedCommon, Failure> {
    let common = parse_common(args)?;
    let mut store = PathBuf::from(DEFAULT_STORE);
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--store" {
            store = PathBuf::from(take_value(args, &mut index, "--store")?);
        }
        index += 1;
    }
    Ok(SavedCommon {
        catalog: common.catalog,
        store,
        json: common.json,
    })
}

fn store_failure(error: StoreError) -> Failure {
    match error {
        StoreError::NotFound { key } => Failure {
            code: crate::EXIT_NOT_FOUND,
            message: format!("unknown saved deck {key:?}; run `decklight deck list`"),
        },
        StoreError::Ambiguous { name, ids } => Failure {
            code: crate::EXIT_USAGE,
            message: format!(
                "several saved decks are named {name:?} ({}); use the id from `decklight deck list`",
                ids.join(", ")
            ),
        },
        StoreError::Stale { expected, current } => Failure {
            code: crate::EXIT_STALE,
            message: format!(
                "stale deck revision {expected}: {} is now revision {} ({})",
                current.meta.name,
                current.meta.rev,
                current.meta.state.as_str()
            ),
        },
        StoreError::Refused { problems } => Failure {
            code: crate::EXIT_REFUSED,
            message: format!(
                "the deck cannot be marked ready: {}\nstructural check only: no banlist, card database, aliases or card types",
                problems.join("; ")
            ),
        },
        StoreError::Corrupt { path, message } => Failure {
            code: crate::EXIT_INTEGRITY,
            message: format!("saved-deck store {}: {message}", path.display()),
        },
        // I/O, size and operation conflicts, plus any future additive variant: a usage/edit
        // failure with the store's own actionable message.
        other => Failure::usage(other.to_string()),
    }
}

pub(crate) fn run(verb: &str, args: &[String], usage: &str) -> Result<(), Failure> {
    match verb {
        "list" => cmd_list(args),
        "show" => cmd_show(args),
        "create" => cmd_create(args),
        "save" | "update" => cmd_save(args),
        "state" => cmd_state(args),
        other => Err(Failure::usage(format!(
            "expected 'deck list|show|create|save|update|state', got {other:?}\n\n{usage}"
        ))),
    }
}

/// `deck draft --base saved:<id|name>`: resolve the store's id first, then a unique name, and
/// return the exact bytes as the pure draft base.  The store is only read.
pub(crate) fn saved_base_for_draft(store_dir: &Path, key: &str) -> Result<BaseContent, Failure> {
    let store = DeckStore::at(store_dir);
    let record = store.resolve(key).map_err(store_failure)?;
    saved_base(&record.id, &record.meta.name, &record.text).map_err(Failure::from)
}

fn cmd_list(args: &[String]) -> Result<(), Failure> {
    let common = parse_saved_common(args)?;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, "--catalog")?;
            }
            "--store" => {
                take_value(args, &mut index, "--store")?;
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown list option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "deck list takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }
    let store = DeckStore::at(&common.store);
    let records = store.list().map_err(store_failure)?;
    if common.json {
        let decks: Vec<Value> = records.iter().map(record_row).collect();
        print_json(&json!({
            "schema": LIST_SCHEMA,
            "store": common.store.display().to_string(),
            "count": decks.len(),
            "decks": decks,
        }))?;
        return Ok(());
    }
    println!(
        "saved decks in {}: {} ({})",
        common.store.display(),
        records.len(),
        if records.len() == 1 { "deck" } else { "decks" }
    );
    println!("{:<28} {:<32} {:<6} {:>4} {:>5} {:>5} {:>5}", "id", "name", "state", "rev", "main", "extra", "side");
    for record in &records {
        println!(
            "{:<28} {:<32} {:<6} {:>4} {:>5} {:>5} {:>5}",
            record.id,
            record.meta.name,
            record.meta.state.as_str(),
            record.meta.rev,
            record.deck.main.len(),
            record.deck.extra.len(),
            record.deck.side.len()
        );
    }
    println!("state is workflow intent; validation is structural only (no banlist).");
    Ok(())
}

fn cmd_show(args: &[String]) -> Result<(), Failure> {
    let common = parse_saved_common(args)?;
    let mut positionals: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--json" | "-h" | "--help" => {}
            "--catalog" => {
                take_value(args, &mut index, "--catalog")?;
            }
            "--store" => {
                take_value(args, &mut index, "--store")?;
            }
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown show option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let key = one_key(&positionals, "show")?;
    let store = DeckStore::at(&common.store);
    let record = store.resolve(key).map_err(store_failure)?;
    if common.json {
        let mut value = record_row(&record);
        value["schema"] = json!(DECK_SCHEMA);
        value["store"] = json!(common.store.display().to_string());
        value["ydk"] = json!(record.text);
        print_json(&value)?;
        return Ok(());
    }
    print_record_human(&record, &common.store);
    Ok(())
}

fn cmd_create(args: &[String]) -> Result<(), Failure> {
    let common = parse_saved_common(args)?;
    let mut from: Option<String> = None;
    let mut name: Option<String> = None;
    let mut changes_path: Option<PathBuf> = None;
    let mut expect: Option<String> = None;
    let mut cover: Option<u32> = None;
    let mut op: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" | "--store" => {
                take_value(args, &mut index, arg)?;
            }
            "--from" => from = Some(take_value(args, &mut index, arg)?),
            "--name" => name = Some(take_value(args, &mut index, arg)?),
            "--changes" => changes_path = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--expect-list-sha256" => expect = Some(take_value(args, &mut index, arg)?),
            "--cover" => cover = Some(parse_cover(take_value(args, &mut index, arg)?, arg)?),
            "--op" => op = Some(take_value(args, &mut index, arg)?),
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown create option {other:?}")));
            }
            other => {
                return Err(Failure::usage(format!(
                    "deck create takes options only, got {other:?}"
                )));
            }
        }
        index += 1;
    }
    let spec = from.ok_or_else(|| {
        Failure::usage("deck create needs --from empty|catalog:<id>|saved:<id|name>|ydk:<path>|live:<id>")
    })?;
    if let Some(expect) = &expect {
        crate::check_sha256("--expect-list-sha256", expect)?;
    }
    let changes = read_changes(changes_path.as_deref())?;
    let store = DeckStore::at(&common.store);
    let (base, default_name) =
        resolve_create_base(&spec, &common, &store, expect.as_deref())?;
    let result = draft(&base, &changes, expect.as_deref())?;
    let deck = deck_from_sections(&result.sections);
    let name = name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .unwrap_or(&default_name);
    let sources = store_sources(base.source.as_ref());
    let record = store
        .create_with_sources(name, &deck, cover, State::Draft, &sources, op.as_deref())
        .map_err(store_failure)?;
    print_saved(&record, &common.store, common.json, Some(&result), &[])
}

/// The store's typed provenance for a create.  Only a live tournament list carries one; its id,
/// public URL and verified list hash are exactly what the provider gave the draft.
fn store_sources(source: Option<&SourceRef>) -> Vec<DeckSource> {
    match source {
        Some(SourceRef::Live { id, url, list_sha256, .. }) => vec![DeckSource {
            kind: "live".to_string(),
            provider: "ygoprodeck".to_string(),
            id: id.clone(),
            url: url.clone(),
            list_sha256: list_sha256.clone(),
            ..DeckSource::default()
        }],
        _ => Vec::new(),
    }
}

fn cmd_save(args: &[String]) -> Result<(), Failure> {
    let common = parse_saved_common(args)?;
    let mut positionals: Vec<&str> = Vec::new();
    let mut rev: Option<u64> = None;
    let mut name: Option<String> = None;
    let mut changes_path: Option<PathBuf> = None;
    let mut ydk_path: Option<PathBuf> = None;
    let mut cover_arg: Option<String> = None;
    let mut op: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" | "--store" => {
                take_value(args, &mut index, arg)?;
            }
            "--rev" => rev = Some(parse_rev(take_value(args, &mut index, arg)?, "--rev")?),
            "--name" => name = Some(take_value(args, &mut index, arg)?),
            "--changes" => changes_path = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--ydk" => ydk_path = Some(PathBuf::from(take_value(args, &mut index, arg)?)),
            "--cover" => cover_arg = Some(take_value(args, &mut index, arg)?),
            "--op" => op = Some(take_value(args, &mut index, arg)?),
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown save option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let key = one_key(&positionals, "save")?;
    let rev = rev.ok_or_else(|| Failure::usage("deck save needs --rev N from `deck show`"))?;
    if changes_path.is_some() && ydk_path.is_some() {
        return Err(Failure::usage("give --changes or --ydk, not both"));
    }
    let store = DeckStore::at(&common.store);
    let current = store.resolve(key).map_err(store_failure)?;
    let mut unknown_lines: Vec<String> = Vec::new();
    let deck = if let Some(path) = changes_path {
        let base = saved_record_base(&current)?;
        let changes = read_changes(Some(&path))?;
        let result = draft(&base, &changes, None)?;
        deck_from_sections(&result.sections)
    } else if let Some(path) = ydk_path {
        let text = fs::read_to_string(&path)
            .map_err(|e| Failure::usage(format!("cannot read {}: {e}", path.display())))?;
        let parsed = parse_ydk(&text);
        unknown_lines = parsed.unknown_lines;
        parsed.deck
    } else {
        current.deck.clone()
    };
    let cover = match cover_arg.as_deref() {
        None => Cover::Keep,
        Some(value) if value.eq_ignore_ascii_case("none") => Cover::Clear,
        Some(value) => Cover::Set(parse_cover(value.to_string(), "--cover")?),
    };
    let record = store
        .update(
            &current.id,
            rev,
            name.as_deref(),
            &deck,
            cover,
            op.as_deref(),
            &structural_check,
        )
        .map_err(store_failure)?;
    print_saved(&record, &common.store, common.json, None, &unknown_lines)
}

fn cmd_state(args: &[String]) -> Result<(), Failure> {
    let common = parse_saved_common(args)?;
    let mut positionals: Vec<&str> = Vec::new();
    let mut rev: Option<u64> = None;
    let mut state: Option<String> = None;
    let mut op: Option<String> = None;
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--json" | "-h" | "--help" => {}
            "--catalog" | "--store" => {
                take_value(args, &mut index, arg)?;
            }
            "--rev" => rev = Some(parse_rev(take_value(args, &mut index, arg)?, "--rev")?),
            "--state" => state = Some(take_value(args, &mut index, arg)?),
            "--op" => op = Some(take_value(args, &mut index, arg)?),
            other if other.starts_with("--") => {
                return Err(Failure::usage(format!("unknown state option {other:?}")));
            }
            other => positionals.push(other),
        }
        index += 1;
    }
    let key = one_key(&positionals, "state")?;
    let rev = rev.ok_or_else(|| Failure::usage("deck state needs --rev N from `deck show`"))?;
    let state = state
        .as_deref()
        .and_then(State::parse)
        .ok_or_else(|| Failure::usage("deck state needs --state ready or --state draft"))?;
    let store = DeckStore::at(&common.store);
    let current = store.resolve(key).map_err(store_failure)?;
    let record = store
        .set_state(&current.id, rev, state, op.as_deref(), &structural_check)
        .map_err(|error| match error {
            StoreError::Refused { problems } => Failure {
                code: crate::EXIT_REFUSED,
                message: format!(
                    "the deck cannot be marked ready (still {} revision {}): {}\nstructural check only: no banlist, card database, aliases or card types",
                    current.meta.state.as_str(),
                    current.meta.rev,
                    problems.join("; ")
                ),
            },
            other => store_failure(other),
        })?;
    print_saved(&record, &common.store, common.json, None, &[])
}

fn one_key<'a>(positionals: &[&'a str], verb: &str) -> Result<&'a str, Failure> {
    match positionals {
        [key] => Ok(key),
        [] => Err(Failure::usage(format!(
            "deck {verb} needs a saved deck id or unique name"
        ))),
        _ => Err(Failure::usage(format!(
            "deck {verb} takes one saved deck id or unique name, got {}",
            positionals.len()
        ))),
    }
}

fn parse_rev(value: String, flag: &str) -> Result<u64, Failure> {
    value
        .parse()
        .map_err(|_| Failure::usage(format!("{flag} must be a non-negative integer, got {value:?}")))
}

fn parse_cover(value: String, flag: &str) -> Result<u32, Failure> {
    let cover: u32 = value
        .parse()
        .map_err(|_| Failure::usage(format!("{flag} must be a positive card code, got {value:?}")))?;
    if cover == 0 {
        return Err(Failure::usage(format!(
            "{flag} must be a positive card code, got {value:?}"
        )));
    }
    Ok(cover)
}

fn read_changes(path: Option<&Path>) -> Result<Vec<Change>, Failure> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let text = fs::read_to_string(path)
        .map_err(|e| Failure::usage(format!("cannot read {}: {e}", path.display())))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| Failure::usage(format!("{}: invalid JSON: {e}", path.display())))?;
    Ok(Change::parse_all(&value)?)
}

fn resolve_create_base(
    spec: &str,
    common: &SavedCommon,
    store: &DeckStore,
    expect: Option<&str>,
) -> Result<(BaseContent, String), Failure> {
    if spec == "empty" {
        return Ok((empty_base(), "Untitled deck".to_string()));
    }
    if let Some(id) = spec.strip_prefix("catalog:") {
        if id.is_empty() {
            return Err(Failure::usage("--from catalog: needs a record id"));
        }
        let catalog = load(&crate::Common {
            catalog: common.catalog.clone(),
            json: common.json,
        })?;
        let record = catalog.require(id)?;
        return Ok((catalog.base_content(id)?, record.archetype_label.clone()));
    }
    if let Some(key) = spec.strip_prefix("saved:") {
        if key.is_empty() {
            return Err(Failure::usage("--from saved: needs a saved deck id or unique name"));
        }
        let record = store.resolve(key).map_err(store_failure)?;
        let base = saved_base(&record.id, &record.meta.name, &record.text)?;
        return Ok((base, record.meta.name.clone()));
    }
    if let Some(path) = spec.strip_prefix("ydk:") {
        if path.is_empty() {
            return Err(Failure::usage("--from ydk: needs a path"));
        }
        let base = ydk_base(Path::new(path))?;
        let text = fs::read_to_string(path)
            .map_err(|e| Failure::usage(format!("cannot read {path}: {e}")))?;
        let name = parse_ydk(&text)
            .name
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| {
                let stem = Path::new(path)
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("Imported deck");
                decklight_deck::store::pretty_deck_name(stem)
            });
        return Ok((base, name));
    }
    if let Some(id) = spec.strip_prefix("live:") {
        if id.is_empty() {
            return Err(Failure::usage("--from live: needs a tournament list id"));
        }
        let expect = expect.ok_or_else(|| {
            Failure::usage(
                "a live list needs --expect-list-sha256 HEX, the list_sha256 a search or show result showed for it",
            )
        })?;
        check_live_id(id)?;
        let cancel = AtomicBool::new(false);
        let deck = live::show(id, &cancel).map_err(Failure::unavailable)?;
        if !expect.eq_ignore_ascii_case(&deck.list_sha256) {
            return Err(Failure {
                code: crate::EXIT_STALE,
                message: format!(
                    "the live list changed: its list_sha256 is {}, not the expected {expect}; read the list again",
                    deck.list_sha256
                ),
            });
        }
        let name = deck.name.clone();
        let base = BaseContent {
            identity: BaseIdentity::Live {
                id: deck.id.clone(),
                name: deck.name.clone(),
                url: deck.url.clone(),
                list_sha256: deck.list_sha256.clone(),
            },
            source: Some(SourceRef::Live {
                id: deck.id,
                name: deck.name,
                url: deck.url,
                list_sha256: deck.list_sha256,
            }),
            sections: deck.sections,
        };
        return Ok((base, name));
    }
    Err(Failure::usage(format!(
        "--from must be empty, catalog:<id>, saved:<id|name>, ydk:<path> or live:<id>, got {spec:?}"
    )))
}

fn saved_record_base(record: &Record) -> Result<BaseContent, Failure> {
    if let Ok(base) = saved_base(&record.id, &record.meta.name, &record.text) {
        return Ok(base);
    }
    // A legacy or hand-edited file may carry junk lines the strict reader refuses.  The store
    // reads it tolerantly, so editing it through `save` uses the same view the editor has.
    let parsed = parse_ydk(&record.text);
    let sections = sections_from_parsed(&parsed)?;
    Ok(BaseContent {
        identity: BaseIdentity::Saved {
            id: record.id.clone(),
            name: record.meta.name.clone(),
            source_sha256: sha256_hex(record.text.as_bytes()),
            list_sha256: list_sha256(&sections),
            presence: parsed.presence,
        },
        sections,
        source: Some(SourceRef::Saved {
            id: record.id.clone(),
            name: record.meta.name.clone(),
        }),
    })
}

fn sections_from_parsed(parsed: &ParsedYdk) -> Result<Sections, Failure> {
    let section = |name: &str, codes: &[u32], state: SectionState| -> Result<Section, Failure> {
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for code in codes {
            *counts.entry(*code).or_default() += 1;
        }
        let state = match (state, codes.is_empty()) {
            (SectionState::Present, true) => {
                return Err(Failure::usage(format!(
                    "{name} is present but the reader produced no cards"
                )));
            }
            (SectionState::Absent, false) => {
                return Err(Failure::usage(format!(
                    "{name} is absent but the reader produced cards"
                )));
            }
            (SectionState::Empty, false) => SectionState::Present,
            (state, _) => state,
        };
        Ok(Section {
            state,
            cards: counts.into_iter().collect(),
        })
    };
    Ok(Sections {
        main: section("main", &parsed.deck.main, parsed.presence.main)?,
        extra: section("extra", &parsed.deck.extra, parsed.presence.extra)?,
        side: section("side", &parsed.deck.side, parsed.presence.side)?,
    })
}

fn deck_from_sections(sections: &Sections) -> Deck {
    let expand = |section: &Section| -> Vec<u32> {
        let mut codes = Vec::new();
        for (code, count) in &section.cards {
            for _ in 0..*count {
                codes.push(*code);
            }
        }
        codes
    };
    Deck {
        main: expand(&sections.main),
        extra: expand(&sections.extra),
        side: expand(&sections.side),
    }
}

fn sections_of(deck: &Deck) -> Sections {
    let section = |codes: &[u32]| -> Section {
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for code in codes {
            *counts.entry(*code).or_default() += 1;
        }
        let state = if codes.is_empty() {
            SectionState::Empty
        } else {
            SectionState::Present
        };
        Section {
            state,
            cards: counts.into_iter().collect(),
        }
    };
    Sections {
        main: section(&deck.main),
        extra: section(&deck.extra),
        side: section(&deck.side),
    }
}

fn section_pairs(section: &Section) -> Vec<(u32, u32)> {
    section.cards.clone()
}

fn structural_check(deck: &Deck) -> Result<(), Vec<String>> {
    let legality = legality(deck);
    if legality.ok {
        Ok(())
    } else {
        Err(legality.problems.into_iter().map(|problem| problem.text).collect())
    }
}

fn legality(deck: &Deck) -> Legality {
    validate(deck, &Format::default(), |code| code.to_string(), |code| code)
}

fn legality_json(deck: &Deck) -> Value {
    let legality = legality(deck);
    json!({
        "ruleset": "standard-structural",
        "ok": legality.ok,
        "problems": legality.problems,
        "coverage": ValidationCoverage::default(),
    })
}

fn counts_json(deck: &Deck) -> Value {
    json!({
        "main": deck.main.len(),
        "extra": deck.extra.len(),
        "side": deck.side.len(),
    })
}

fn sections_json(sections: &Sections) -> Value {
    json!({
        "main": section_pairs(&sections.main),
        "extra": section_pairs(&sections.extra),
        "side": section_pairs(&sections.side),
    })
}

fn record_row(record: &Record) -> Value {
    let sections = sections_of(&record.deck);
    json!({
        "id": record.id,
        "name": record.meta.name,
        "state": record.meta.state.as_str(),
        "rev": record.meta.rev,
        "updated": record.meta.updated,
        "cover": record.meta.cover,
        "counts": counts_json(&record.deck),
        "sections": sections_json(&sections),
        "list_sha256": list_sha256(&sections),
        "legal": legality_json(&record.deck),
    })
}

fn print_saved(
    record: &Record,
    store_dir: &Path,
    json_output: bool,
    base: Option<&decklight_catalog::DraftResult>,
    unknown_lines: &[String],
) -> Result<(), Failure> {
    if json_output {
        let mut value = record_row(record);
        value["schema"] = json!(SAVED_SCHEMA);
        value["store"] = json!(store_dir.display().to_string());
        if let Some(base) = base {
            value["base"] = serde_json::to_value(&base.base)
                .map_err(|e| Failure::integrity(format!("cannot render base identity: {e}")))?;
            value["base_list_sha256"] = json!(base.base_list_sha256);
            value["source"] = serde_json::to_value(&base.source)
                .map_err(|e| Failure::integrity(format!("cannot render source: {e}")))?;
            value["diff"] = serde_json::to_value(&base.diff)
                .map_err(|e| Failure::integrity(format!("cannot render diff: {e}")))?;
        }
        if !unknown_lines.is_empty() {
            value["unknown_lines"] = json!(unknown_lines);
        }
        print_json(&value)?;
        return Ok(());
    }
    println!(
        "{} {} ({}) revision {} in {}",
        record.id,
        record.meta.name,
        record.meta.state.as_str(),
        record.meta.rev,
        store_dir.display()
    );
    println!(
        "main {} · extra {} · side {} · cover {}",
        record.deck.main.len(),
        record.deck.extra.len(),
        record.deck.side.len(),
        record
            .meta
            .cover
            .map(|cover| cover.to_string())
            .unwrap_or_else(|| "none".into())
    );
    let sections = sections_of(&record.deck);
    println!("list_sha256: {}", list_sha256(&sections));
    println!("legal: {}", legality_text(&record.deck));
    if !unknown_lines.is_empty() {
        println!(
            "unknown lines kept out of the list: {}",
            unknown_lines.join(" | ")
        );
    }
    Ok(())
}

fn print_record_human(record: &Record, store_dir: &Path) {
    println!("id: {}", record.id);
    println!("name: {}", record.meta.name);
    println!("state: {}", record.meta.state.as_str());
    println!("rev: {}", record.meta.rev);
    println!("updated: {}", record.meta.updated);
    println!(
        "cover: {}",
        record
            .meta
            .cover
            .map(|cover| cover.to_string())
            .unwrap_or_else(|| "none".into())
    );
    println!("store: {}", store_dir.display());
    for name in SECTIONS {
        let codes = match name {
            "main" => &record.deck.main,
            "extra" => &record.deck.extra,
            _ => &record.deck.side,
        };
        println!("{name}: {} cards", codes.len());
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for code in codes {
            *counts.entry(*code).or_default() += 1;
        }
        for (code, count) in counts {
            println!("  {code} x{count}");
        }
    }
    let sections = sections_of(&record.deck);
    println!("list_sha256: {}", list_sha256(&sections));
    println!("legal: {}", legality_text(&record.deck));
    println!(
        "coverage: ruleset standard-structural; banlist, card names, aliases and card types unavailable"
    );
}

fn legality_text(deck: &Deck) -> String {
    let legality = legality(deck);
    if legality.ok {
        "passes the structural Standard check (no banlist, card database, alias or card-type check)"
            .to_string()
    } else {
        legality
            .problems
            .iter()
            .map(|problem| problem.text.clone())
            .collect::<Vec<String>>()
            .join("; ")
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(bytes);
    let digest = hash.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}
