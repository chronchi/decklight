//! Finishing an app game as a match record v2 (`docs/design/analysis-v1.md` §1, §5): the record writer
//! (`decklight-record`) cannot build the decision table because the table needs the engine, and the analysis
//! crate depends on the record crate (never the other way round). The server therefore writes the base record,
//! calls [`complete_v2`] and only then puts it on disk.
//!
//! `truth` is corpus-only and never written into an app record.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use decklight_cards::CardData;
use decklight_cards::texts::Texts;
use decklight_edopro::record::RecordSink;
use serde_json::{Value, json};
use ygoenv_sys::Engine;

use crate::record::{FORMAT, Record};
use crate::table::{Ctx, table_from_full, table_from_seat};
use crate::validate::validate;

/// Add the stored decision table to a v2 `full` record and run the §5 gate. Every problem names its field and
/// reaches the caller (the server shows it with an action); nothing incomplete is returned as saved.
pub fn complete_v2(rec: &mut Value, ctx: &Ctx) -> Result<(), String> {
    let format = rec.get("format").and_then(Value::as_str).unwrap_or("");
    if format != FORMAT {
        return Err(format!("format: {format:?} is not {FORMAT:?}; this is not a v2 game record"));
    }
    // `truth` is corpus-only (§1): an app game must never carry the engine's hidden cards.
    if rec.get("truth").is_some_and(|t| !t.is_null()) {
        return Err("truth: corpus-only, never written into an app game record".to_string());
    }
    let typed = Record::from_value(rec.clone()).map_err(|e| format!("record: {e}"))?;
    // One completion path for both v2 kinds: a `kind:"seat"` record (a captured client stream, the journal's
    // derivation) rebuilds its table from `messages`/`responses` (`table_from_seat`); a full record from the
    // replay inputs. Plan §8.2 / B2-10.
    let rows = match typed.kind.as_str() {
        "seat" => table_from_seat(&typed, ctx),
        _ => table_from_full(&typed, ctx),
    }
    .map_err(|e| format!("table: {e}"))?;
    rec["table"] = serde_json::to_value(&rows).map_err(|e| format!("table: {e}"))?;
    // Alt-art and unknown option codes stay raw and listed, never a crash (§1 `codes`). With a card store
    // (the server's, the repo's) the list is exact; a context without cards leaves what the writer wrote.
    if !ctx.cards.is_empty() {
        rec["codes"]["unknown"] = json!(unknown_codes(rec, &ctx.cards));
    }
    validate(rec).map_err(|e| format!("{e}; this game cannot be saved as a v2 record"))?;
    Ok(())
}

/// Every code the record names (deck lists and option codes) that the card store lacks, sorted (as
/// `records2.unknown_codes`). Code 0 names no card and is skipped.
pub fn unknown_codes(rec: &Value, cards: &BTreeMap<u32, CardData>) -> Vec<u32> {
    let mut codes: BTreeSet<u32> = BTreeSet::new();
    let mut add = |v: &Value| {
        if let Some(c) = v.as_u64()
            && c != 0
        {
            codes.insert(c as u32);
        }
    };
    for d in rec.get("decks").and_then(Value::as_array).into_iter().flatten() {
        for part in ["main", "extra", "side"] {
            for c in d.get(part).and_then(Value::as_array).into_iter().flatten() {
                add(c);
            }
        }
    }
    for r in rec.get("table").and_then(Value::as_array).into_iter().flatten() {
        for o in r.get("opts").and_then(Value::as_array).into_iter().flatten() {
            if let Some(c) = o.get(1) {
                add(c);
            }
        }
    }
    codes.into_iter().filter(|c| !cards.contains_key(c)).collect()
}

/// A [`RecordSink`] that runs [`complete_v2`] and only then writes the record: the one completion step for the
/// standalone tools (`edopro-host`, `edopro-join`, `product_host`, `product_join`), which have no server to call
/// `App::save_base`. A record that fails the gate is not written; the error names the field and reaches the
/// tool's own error path.
pub fn completing_sink(ctx: &'static Ctx) -> RecordSink {
    RecordSink::new(move |mut rec, path| {
        complete_v2(&mut rec, ctx)?;
        decklight_record::save_gz(&rec, &path)?;
        Ok(path)
    })
}

/// The analysis context for a tool that already loaded its own cards and scripts: the engine it plays with, a
/// copy of its card store and the texts from the same card directory. Avoids `Ctx::load`'s second load of
/// `third_party/`, and keeps the table built with the same cards the duel used.
pub fn ctx_of_tool(
    engine: Engine,
    cards: BTreeMap<u32, CardData>,
    cdb_dir: &Path,
    extra_dirs: &[PathBuf],
    strings_conf: &Path,
) -> Ctx {
    let texts = Texts::load(cdb_dir, extra_dirs, strings_conf).unwrap_or_else(|e| {
        panic!("the card texts did not load from {} ({e}): check that third_party/ is checked out", cdb_dir.display())
    });
    ctx_of(engine, cards, texts)
}

/// The replay context of a running server: the cards and texts it already loaded, plus an engine it builds from
/// its own scripts. `Ctx::load` reads a repository checkout (`third_party/`), which the phone does not have, so
/// the app uses this instead. The caller builds the engine once and caches the context.
pub fn ctx_of(engine: Engine, cards: BTreeMap<u32, CardData>, texts: Texts) -> Ctx {
    let mut ctx = Ctx::empty();
    ctx.engine = engine;
    ctx.cards = cards;
    ctx.texts = texts;
    ctx
}
