//! The Ask tools over the live tournament provider (`config/ask/tools.v5.json`): `tournament_decks`
//! (search/show) and `deck_draft` (empty, saved or live base).
//!
//! The argument contract, normalization, result envelopes and every deterministic check live in
//! `decklight_catalog::ask`, which is network-free apart from the [`decklight_catalog::ask::LiveProvider`]
//! calls it receives. This module is the only server part: it supplies the app's card names, the
//! read-only saved deck bytes and the real provider. It never calls `UserDecks::save`, `delete` or
//! `import`, and a saved base is resolved by the store's id or unique name only, never by a path
//! from the model. Saving is `deckedit.rs` (`deck_save`, `deck_state`); `deck_draft` stays preview-only.

use std::sync::atomic::AtomicBool;

use serde_json::Value;

use decklight_catalog::ask::{self, SavedDeck};

use crate::server::App;
use crate::userdecks::StoredDeck;

/// `tournament_decks`: live provider search/show; `summary` is compact rows/named sections, `ref`
/// the list ids, `block` null.
pub fn tournament_decks(app: &App, args: &Value, cancel: &AtomicBool) -> Result<Value, String> {
    ask::tournament_decks(&ask::Host, args, app.ctx.texts.names(), cancel)
}

/// `deck_draft`: an inline preview from an empty, saved or live base. It writes nothing; only a
/// live base fetches a list.
pub fn deck_draft(app: &App, args: &Value, cancel: &AtomicBool) -> Result<Value, String> {
    ask::deck_draft(
        &ask::Host,
        args,
        app.ctx.texts.names(),
        &|key| saved(app, key),
        cancel,
    )
}

/// A saved deck through the store's one resolver: id first (indexed or unindexed), then a unique
/// case-insensitive name. A path is never accepted, and the error says what to do next.
pub(super) fn find(app: &App, key: &str) -> Result<StoredDeck, String> {
    let key = key.trim();
    if key.is_empty() {
        return Err("give the id or name of a saved deck; call `deck` without an id to list them".into());
    }
    app.user_decks.store.resolve(key).map_err(|error| match error {
        crate::userdecks::StoreError::NotFound { key } => format!(
            "no saved deck {key:?}; call `deck` without an id to list the saved decks and their ids"
        ),
        crate::userdecks::StoreError::Ambiguous { name, ids } => {
            format!("several saved decks are named {name:?} ({}); use the id from `deck`", ids.join(", "))
        }
        other => other.to_string(),
    })
}

/// The exact `.ydk` bytes of a saved deck from the shared store, read only. The store already
/// validated the id, so a model-supplied key can never become a path; the strict parser in the
/// shared crate turns a corrupt file into a loud base error. Nothing here writes or repairs.
fn saved(app: &App, key: &str) -> Result<SavedDeck, String> {
    let deck = find(app, key)?;
    Ok(SavedDeck {
        id: deck.id,
        name: deck.meta.name,
        text: deck.text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_store_shaped_ids_reach_the_file_path() {
        let dir = std::env::temp_dir().join(format!(
            "dl-ask-safe-id-{}-{}",
            std::process::id(),
            crate::record::random_hex(4)
        ));
        let store = decklight_deck::store::DeckStore::at(&dir);
        for key in ["../../etc/passwd", "/etc/passwd", "a/b", "ydk:x", "a b"] {
            assert!(store.get(key).is_err(), "{key} must never resolve to a file");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
