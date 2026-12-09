//! Saved user decks over the shared engine-free store, plus the legality rules shared with
//! `web/lib/deck.js`.
//!
//! The store itself lives in `decklight_deck::store` (one lock, one journal, one revision, Draft and
//! Ready state) so the server, Ask and, later, the offline CLI all use the same implementation.
//! This module re-exports it and keeps the server's card-aware helpers: structural legality with
//! the app's aliases, the lobby's summary and the simple wrappers the older call sites use.
//!
//! Files still live in `<root>/decks/user/` (`{id}.ydk` + `index.json`), outside every app asset
//! unit, so app updates never touch them. Deleting moves the file to `decks/user/.trash/`.

use std::collections::BTreeMap;

use serde_json::{Value, json};

pub use decklight_deck::store::{
    Cover, DeckSource, DeckStore, EntryMeta, OpRecord, Record as StoredDeck, State, StoreError,
    pretty_deck_name,
};

pub use decklight_deck::{
    Banlist, Deck, Format, Legality, ParsedYdk, Problem, parse_ydk, to_ydk, to_ydke, validate,
};

#[derive(Clone, Debug)]
pub struct UserDecks {
    pub dir: std::path::PathBuf,
    pub store: DeckStore,
}

impl UserDecks {
    pub fn new(root: &std::path::Path) -> UserDecks {
        UserDecks::at(&root.join("decks/user"))
    }

    pub fn at(dir: &std::path::Path) -> UserDecks {
        UserDecks {
            dir: dir.to_path_buf(),
            store: DeckStore::at(dir),
        }
    }

    /// Copies each `(name, .ydk path)` in as an editable deck, once per install: the `.starters`
    /// marker records that it ran, so starters the user deletes never come back. Missing or empty
    /// files are skipped (logged). Shipped starters are Ready, not Drafts: they are playable lists
    /// and a fresh install must show decks.
    pub fn seed_starters(&self, starters: &[(&str, std::path::PathBuf)]) {
        let marker = self.dir.join(".starters");
        if marker.exists() {
            return;
        }
        for (name, path) in starters {
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    let deck = parse_ydk(&text).deck;
                    if deck.total() == 0 {
                        eprintln!("decklight: starter deck {} is empty, skipped", path.display());
                    } else if let Err(e) = self.store.create_in(name, &deck, None, State::Ready, None) {
                        eprintln!("decklight: starter deck {name}: {e}");
                    }
                }
                Err(e) => eprintln!("decklight: starter deck {}: {e}", path.display()),
            }
        }
        if let Err(e) = std::fs::create_dir_all(&self.dir).and_then(|_| std::fs::write(&marker, b"1\n")) {
            eprintln!("decklight: {}: {e}", marker.display());
        }
    }

    /// A deck by id, indexed or unindexed. The store's error is the message the old wrapper gave.
    pub fn get(&self, id: &str) -> Result<StoredDeck, String> {
        self.store.get(id).map_err(|e| e.to_string())
    }

    /// The read-only list the Ask tools use: errors are logged, never a silent empty store (the
    /// explicit wire error is `try_list`, which the Decks handler uses).
    pub fn list(&self) -> Vec<StoredDeck> {
        match self.store.list() {
            Ok(decks) => decks,
            Err(e) => {
                eprintln!("decklight: saved decks: {e}");
                Vec::new()
            }
        }
    }

    /// The same list with the store's explicit error (malformed index, unreadable record).
    pub fn try_list(&self) -> Result<Vec<StoredDeck>, String> {
        self.store.list().map_err(|e| e.to_string())
    }

    /// The art shown for a deck: its cover while that card is still in the Main or Extra Deck, else
    /// the first Main (then Extra) card.
    pub fn cover_of(stored: &StoredDeck) -> Option<u32> {
        let d = &stored.deck;
        stored
            .meta
            .cover
            .filter(|c| d.main.contains(c) || d.extra.contains(c))
            .or_else(|| d.main.first().or(d.extra.first()).copied())
    }
}

/// The lobby's summary of a saved deck: the `deck_index.json` entry shape the Decks browser already
/// renders for the prebuilt decks, so saved rows get the same row and deck-list view. `side` is
/// included so the library and lobby search can match a card in any section.
pub fn deck_summary(
    deck: &Deck,
    cards: &BTreeMap<u32, decklight_cards::CardData>,
    cover: Option<u32>,
) -> Value {
    deck_summary_with_source(deck, cards, cover, None)
}

/// The same summary with the record's typed import source, when it has one.  A live import is not
/// "Built in Decks"; its origin names the provider and list id, so the lobby row keeps the citation.
pub fn deck_summary_with_source(
    deck: &Deck,
    cards: &BTreeMap<u32, decklight_cards::CardData>,
    cover: Option<u32>,
    source: Option<&DeckSource>,
) -> Value {
    use decklight_core::constants as C;

    let ty = |code: u32| cards.get(&code).map_or(0, |c| c.type_);

    let mut counts = [0usize; 3];
    for &code in &deck.main {
        let t = ty(code);
        if t & C::TYPE_MONSTER != 0 {
            counts[0] += 1;
        } else if t & C::TYPE_SPELL != 0 {
            counts[1] += 1;
        } else if t & C::TYPE_TRAP != 0 {
            counts[2] += 1;
        }
    }

    let mut mech = Vec::new();
    for (name, bit) in
        [("Fusion", C::TYPE_FUSION), ("Synchro", C::TYPE_SYNCHRO), ("Xyz", C::TYPE_XYZ), ("Link", C::TYPE_LINK)]
    {
        if deck.extra.iter().any(|&code| ty(code) & bit != 0) {
            mech.push(name);
        }
    }
    if deck.main.iter().any(|&code| {
        let t = ty(code);
        t & C::TYPE_MONSTER != 0 && t & C::TYPE_RITUAL != 0
    }) {
        mech.push("Ritual");
    }
    if deck.main.iter().chain(&deck.extra).any(|&code| ty(code) & C::TYPE_PENDULUM != 0) {
        mech.push("Pendulum");
    }

    // Copies per code, in first-appearance order.
    let grouped = |codes: &[u32]| -> Vec<(u32, usize)> {
        let mut out: Vec<(u32, usize)> = Vec::new();
        for &code in codes {
            match out.iter_mut().find(|(c, _)| *c == code) {
                Some((_, n)) => *n += 1,
                None => out.push((code, 1)),
            }
        }
        out
    };

    let mut sig: Vec<u32> = Vec::new();
    if let Some(c) = cover.filter(|c| deck.main.contains(c) || deck.extra.contains(c) || deck.side.contains(c)) {
        sig.push(c);
    }
    let mut main = grouped(&deck.main);
    main.sort_by(|a, b| b.1.cmp(&a.1)); // stable: ties stay in first-appearance order
    for (code, _) in main {
        if sig.len() == 3 {
            break;
        }
        if !sig.contains(&code) {
            sig.push(code);
        }
    }
    for (code, _) in grouped(&deck.extra) {
        if sig.len() == 3 {
            break;
        }
        if !sig.contains(&code) {
            sig.push(code);
        }
    }

    let pairs = |groups: &[(u32, usize)]| groups.iter().map(|&(c, n)| json!([c, n])).collect::<Vec<_>>();
    let origin = match source {
        Some(source) if source.kind == "live" => {
            format!("Live tournament list · {} · {}", source.provider, source.id)
        }
        _ => "Built in Decks".to_string(),
    };
    json!({
        "arch": "",
        "style": "",
        "about": "",
        "origin": origin,
        "year": 0,
        "mech": mech,
        "counts": counts,
        "sig": sig,
        "main": pairs(&grouped(&deck.main)),
        "extra": pairs(&grouped(&deck.extra)),
        "side": pairs(&grouped(&deck.side)),
    })
}

/// Codes in the deck that the card store does not know.
pub fn unknown_codes(deck: &Deck, cards: &BTreeMap<u32, decklight_cards::CardData>) -> Vec<u32> {
    deck.main
        .iter()
        .chain(&deck.extra)
        .chain(&deck.side)
        .copied()
        .filter(|c| !cards.contains_key(c))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Legality when card aliases are only known from the card store (the server path).
pub fn legality(
    deck: &Deck,
    cards: &BTreeMap<u32, decklight_cards::CardData>,
    names: &BTreeMap<u32, String>,
    format: &Format,
) -> Legality {
    validate(
        deck,
        format,
        |code| names.get(&code).cloned().unwrap_or_else(|| code.to_string()),
        |code| cards.get(&code).map(|c| if c.alias == 0 { code } else { c.alias }).unwrap_or(code),
    )
}

/// Chain `{main,extra,side}` JSON (or a deck object) into a Deck.
pub fn deck_from_value(v: &Value) -> Result<Deck, String> {
    let codes = |key: &str| -> Result<Vec<u32>, String> {
        let Some(arr) = v.get(key) else { return Ok(Vec::new()) };
        let Some(arr) = arr.as_array() else { return Err(format!("{key} must be an array of card codes")) };
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(n) = item.as_u64() else {
                return Err(format!("{key} must contain positive card codes"));
            };
            if n == 0 || n > u32::MAX as u64 {
                return Err(format!("{key} must contain positive card codes"));
            }
            out.push(n as u32);
        }
        Ok(out)
    };
    Ok(Deck { main: codes("main")?, extra: codes("extra")?, side: codes("side")? })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names_and_aliases(case: &Value) -> (BTreeMap<u32, String>, BTreeMap<u32, u32>) {
        let mut names = BTreeMap::new();
        if let Some(obj) = case.get("names").and_then(Value::as_object) {
            for (k, v) in obj {
                names.insert(k.parse().unwrap(), v.as_str().unwrap().to_string());
            }
        }
        let mut aliases = BTreeMap::new();
        if let Some(obj) = case.get("aliases").and_then(Value::as_object) {
            for (k, v) in obj {
                aliases.insert(k.parse().unwrap(), v.as_u64().unwrap() as u32);
            }
        }
        (names, aliases)
    }

    #[test]
    fn userdecks_vectors_match_js() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../../tests/data/deck_legality_cases.json")).unwrap();
        assert!(cases.len() >= 10);
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let deck = deck_from_value(&case["deck"]).unwrap();
            let format: Format = serde_json::from_value(case["format"].clone()).unwrap();
            let (names, aliases) = names_and_aliases(case);
            let got = validate(
                &deck,
                &format,
                |code| names.get(&code).cloned().unwrap_or_else(|| code.to_string()),
                |code| aliases.get(&code).copied().unwrap_or(code),
            );
            let expect = &case["expect"];
            assert_eq!(got.ok, expect["ok"].as_bool().unwrap(), "{name}");
            let kinds: Vec<&str> = got.problems.iter().map(|p| p.kind).collect();
            let want_kinds: Vec<&str> = expect["kinds"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            assert_eq!(kinds, want_kinds, "{name}");
            let texts: Vec<&str> = got.problems.iter().map(|p| p.text.as_str()).collect();
            let want_texts: Vec<&str> = expect["texts"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            assert_eq!(texts, want_texts, "{name}");
        }
    }

    #[test]
    fn userdecks_ydk_parser_keeps_unknown_lines() {
        let parsed = parse_ydk("#created by x\n#main\n000123\nabc\n0\n#extra\n789\n!side\n1\n");
        assert_eq!(parsed.deck, Deck { main: vec![123], extra: vec![789], side: vec![1] });
        assert_eq!(parsed.unknown_lines, vec!["abc".to_string(), "0".to_string()]);
    }

    #[test]
    fn userdecks_ydke_round_trip() {
        let deck = Deck { main: vec![1, 0x0102_0304], extra: vec![100], side: Vec::new() };
        let url = to_ydke(&deck);
        assert!(url.starts_with("ydke://"));
        assert_eq!(parse_ydk(&url).deck, deck);
    }

    fn test_card(cards: &mut BTreeMap<u32, decklight_cards::CardData>, code: u32, type_: u32) {
        cards.insert(code, decklight_cards::decode_row(code as i64, 0, 0, type_ as i64, 0, 0, 4, 1, 1));
    }

    #[test]
    fn deck_summary_counts_mechanics_and_cards() {
        use decklight_core::constants as C;
        let mut cards = BTreeMap::new();
        test_card(&mut cards, 101, C::TYPE_MONSTER);
        test_card(&mut cards, 102, C::TYPE_SPELL);
        test_card(&mut cards, 103, C::TYPE_TRAP);
        test_card(&mut cards, 104, C::TYPE_MONSTER | C::TYPE_RITUAL);
        test_card(&mut cards, 105, C::TYPE_MONSTER | C::TYPE_PENDULUM);
        test_card(&mut cards, 201, C::TYPE_MONSTER | C::TYPE_FUSION);
        test_card(&mut cards, 202, C::TYPE_MONSTER | C::TYPE_SYNCHRO);
        test_card(&mut cards, 203, C::TYPE_MONSTER | C::TYPE_XYZ);
        test_card(&mut cards, 204, C::TYPE_MONSTER | C::TYPE_LINK);
        let deck = Deck {
            main: vec![101, 101, 101, 102, 102, 103, 104, 105],
            extra: vec![201, 202, 203, 204],
            side: vec![102, 102],
        };
        let got = deck_summary(&deck, &cards, None);
        assert_eq!(got["counts"], serde_json::json!([5, 2, 1]));
        assert_eq!(
            got["mech"],
            serde_json::json!(["Fusion", "Synchro", "Xyz", "Link", "Ritual", "Pendulum"])
        );
        assert_eq!(got["main"], serde_json::json!([[101, 3], [102, 2], [103, 1], [104, 1], [105, 1]]));
        assert_eq!(got["extra"], serde_json::json!([[201, 1], [202, 1], [203, 1], [204, 1]]));
        assert_eq!(got["side"], serde_json::json!([[102, 2]]));
        assert_eq!(got["sig"], serde_json::json!([101, 102, 103]));
        assert_eq!(got["origin"], "Built in Decks");
        assert_eq!(got["arch"], "");
        assert_eq!(got["year"], 0);
    }

    #[test]
    fn deck_summary_sig_starts_with_the_cover() {
        use decklight_core::constants as C;
        let mut cards = BTreeMap::new();
        test_card(&mut cards, 101, C::TYPE_MONSTER);
        test_card(&mut cards, 102, C::TYPE_SPELL);
        test_card(&mut cards, 103, C::TYPE_TRAP);
        test_card(&mut cards, 201, C::TYPE_MONSTER | C::TYPE_FUSION);
        let deck = Deck { main: vec![101, 101, 102, 102, 103], extra: vec![201], side: Vec::new() };
        // Cover in the Main deck: first, never repeated.
        assert_eq!(deck_summary(&deck, &cards, Some(102))["sig"], serde_json::json!([102, 101, 103]));
        // Cover in the Extra deck.
        assert_eq!(deck_summary(&deck, &cards, Some(201))["sig"], serde_json::json!([201, 101, 102]));
        // A cover that is not in the deck is ignored.
        assert_eq!(deck_summary(&deck, &cards, Some(999))["sig"], serde_json::json!([101, 102, 103]));
    }

    #[test]
    fn deck_summary_of_an_empty_deck_is_empty() {
        let got = deck_summary(&Deck::default(), &BTreeMap::new(), None);
        assert_eq!(got["counts"], serde_json::json!([0, 0, 0]));
        assert_eq!(got["mech"], serde_json::json!([]));
        assert_eq!(got["sig"], serde_json::json!([]));
        assert_eq!(got["main"], serde_json::json!([]));
        assert_eq!(got["extra"], serde_json::json!([]));
        assert_eq!(got["side"], serde_json::json!([]));
    }

    #[test]
    fn userdecks_deck_value_rejects_bad_codes() {
        assert!(deck_from_value(&serde_json::json!({"main": [1, 2]})).is_ok());
        for bad in [
            serde_json::json!({"main": [0]}),
            serde_json::json!({"main": [-1]}),
            serde_json::json!({"main": [1.5]}),
            serde_json::json!({"main": ["1"]}),
            serde_json::json!({"main": "1"}),
        ] {
            assert!(deck_from_value(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn starters_seed_once_as_ready() {
        let root = std::env::temp_dir().join(format!(
            "dl-starters-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let ydk = root.join("s.ydk");
        std::fs::write(&ydk, "#main\n89631139\n89631139\n#extra\n!side\n").unwrap();
        let u = UserDecks::new(&root);
        u.seed_starters(&[("Starter", ydk.clone()), ("Missing", root.join("nope.ydk"))]);
        let l = u.list();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].deck.main.len(), 2);
        assert_eq!(l[0].meta.state, State::Ready, "shipped starters are Ready");
        u.store.delete(&l[0].id, l[0].meta.rev).unwrap();
        u.seed_starters(&[("Starter", ydk)]);
        assert!(u.list().is_empty(), "a deleted starter must not come back");
        let _ = std::fs::remove_dir_all(&root);
    }
}
