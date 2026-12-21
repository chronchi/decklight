//! The tools on the real server (config/ask/tools.v5.json): card search and card text from the search index,
//! the user's saved decks with legality and their Draft/Ready state, the writing deck tools (`deckedit.rs`:
//! `deck_save`, `deck_state`), `deck_odds` on a saved deck, `my_stats` on the record index, `replay` and
//! `bot_view` on saved games (`replay.rs`), the game-analysis reads over a saved game (`analysis.rs`: `board`,
//! `belief`, `timeline`, `decisions`, `game_metrics`, `key_turns`, all through `decklight_analysis`), and the live
//! tournament provider with the shared draft preview (`deck.rs`: `tournament_decks`, `deck_draft`). Results are
//! compact JSON for the model; specs and the system prompt are compiled in, so the APK needs no extra files.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use super::chat::{Tools, TurnContext};
use crate::server::App;
use crate::userdecks::{Format as DeckFormat, StoredDeck};

pub const TOOLS_JSON: &str = include_str!("../../../../../config/ask/tools.v5.json");
pub const TOOLS_VERSION: &str = "tools.v5";
/// system.v2 (the general Ask rules) + v4 (saved-game routing) + v9 (v8 plus the glossary's metric
/// names and units: saved decks, Draft/Ready and writes, one tournament list drawn as its deck card,
/// summary text only) + the bundled game-analysis skill. Older versioned files stay in the tree; this
/// constant names exactly what is sent.
pub const SYSTEM_PROMPT: &str = concat!(
    include_str!("../../../../../config/ask/prompts/system.v2.md"),
    "\n",
    include_str!("../../../../../config/ask/prompts/system.v4.md"),
    "\n",
    include_str!("../../../../../config/ask/prompts/system.v9.md"),
    "\n",
    include_str!(concat!(env!("OUT_DIR"), "/game-analysis-skill.md")),
);
pub const SYSTEM_PROMPT_VERSION: &str = "system.v9";

/// The tool specs in OpenAI function format, from tools.v5.json.
pub fn specs() -> Vec<Value> {
    let cfg: Value = serde_json::from_str(TOOLS_JSON).expect("config/ask/tools.v5.json is valid JSON");
    cfg["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|t| {
            json!({"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["parameters"],
            }})
        })
        .collect()
}

/// Effect text shown to the model is capped (one card can run to 1500 characters).
const TEXT_CAP: usize = 1200;

/// BabelCDB ends some card texts with a provenance note ("* The above text is unofficial and describes the card's
/// functionality in the OCG.", and variants); models repeat it in every answer (eval 2026-11-14), so it is dropped.
const UNOFFICIAL_NOTE: &str = "* The above text is unofficial";

/// A whole number, including tool arguments emitted as 6.0 or "6" (one implementation, shared with
/// the catalog tools: `decklight_catalog::ask::whole`).
pub(crate) fn whole(v: &Value) -> Option<u64> {
    decklight_catalog::ask::whole(v)
}

fn plain(text: &str) -> &str {
    let t = text.trim_end();
    match t.rfind(UNOFFICIAL_NOTE) {
        Some(i) if !t[i..].contains('\n') => t[..i].trim_end(),
        _ => t,
    }
}

pub struct AppTools {
    app: Arc<App>,
    specs: Vec<Value>,
    /// The stored question being answered; set by [`Tools::start_turn`] before the first request and
    /// used only as a mutation's operation identity.
    turn: Option<TurnContext>,
}

impl AppTools {
    pub fn new(app: Arc<App>) -> AppTools {
        AppTools { app, specs: specs(), turn: None }
    }

    fn names(&self) -> &BTreeMap<u32, String> {
        self.app.ctx.texts.names()
    }

    /// A saved deck by id, exact unindexed id, or unique case-insensitive name: the store's one
    /// resolver (`deck::find`), shared with `deck_draft` and `deck_save`.
    fn find_deck(&self, key: &str) -> Result<StoredDeck, String> {
        super::deck::find(&self.app, key)
    }

    fn search_cards(&self, args: &Value) -> Result<Value, String> {
        let text = match args.get("text") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.trim().to_string(),
            Some(v) => return Err(format!("`text` must be text, got {v}")),
        };
        let filters = args.get("filters").cloned().unwrap_or(Value::Null);
        if text.is_empty() && filters.as_object().is_none_or(|f| f.is_empty()) {
            return Err("give `text` (a card name or words from its text) or `filters`".into());
        }
        let limit = match args.get("limit") {
            None | Some(Value::Null) => 10,
            Some(v) => whole(v).filter(|n| (1..=20).contains(n)).ok_or(format!("`limit` must be 1 to 20, got {v}"))?,
        } as usize;
        let index = self.app.search_index()?;
        let want_describe = args.get("mode").and_then(Value::as_str) == Some("describe");
        let mut note = None;
        let result = if want_describe && self.app.describe.state.installed() {
            let _lease = self.app.assets.read_lease().map_err(|e| e.to_string())?;
            let emb = self.app.describe.embeddings().map_err(|e| format!("describe search unavailable: {e}"))?;
            let app = self.app.clone();
            index.search_describe(&text, &filters, 0, limit, &emb, |clause| {
                app.describe.encode(&format!("{}{clause}", crate::describe_enc::INSTRUCT))
            })?
        } else {
            if want_describe {
                note = Some("describe search is not installed on this device; this is a name and text search");
            }
            index.search(&text, &filters, 0, limit)?
        };
        let rows: Vec<Value> = result
            .rows
            .iter()
            .map(|r| {
                let mut row = json!({"code": r.code, "name": r.name, "line": r.line});
                let snippet = plain(&r.snippet);
                if !snippet.is_empty() {
                    row["snippet"] = json!(snippet);
                }
                row
            })
            .collect();
        let mut out = json!({"total": result.total, "rows": rows});
        if let Some(n) = note {
            out["note"] = json!(n);
        }
        Ok(out)
    }

    fn card(&self, args: &Value) -> Result<Value, String> {
        let code = args
            .get("code")
            .and_then(whole)
            .filter(|n| *n > 0 && *n <= u32::MAX as u64)
            .ok_or("code must be a card code from search_cards")?;
        let c = self.app.search_index()?.card_json(code as u32).ok_or(format!("unknown card {code}"))?;
        let mut text = plain(c["text"].as_str().unwrap_or("")).to_string();
        if text.chars().count() > TEXT_CAP {
            text = text.chars().take(TEXT_CAP).collect::<String>() + " …";
        }
        Ok(json!({
            "code": c["code"], "name": c["name"], "kind": c["kind"], "line": c["line"], "text": text,
            "archetypes": c["archetypes"],
        }))
    }

    fn deck(&self, args: &Value) -> Result<Value, String> {
        let format = DeckFormat::default();
        let legal = |d: &StoredDeck| crate::userdecks::legality(&d.deck, &self.app.cards, self.names(), &format);
        let key = match args.get("id") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.trim()).filter(|s| !s.is_empty()),
            Some(v) => return Err(format!("`id` must be a deck id from the deck list, got {v}")),
        };
        let Some(key) = key else {
            let decks: Vec<Value> = self
                .app
                .user_decks
                .list()
                .iter()
                .map(|d| {
                    json!({"id": d.id, "name": d.meta.name, "main": d.deck.main.len(), "extra": d.deck.extra.len(),
                           "side": d.deck.side.len(), "state": d.meta.state.as_str(), "rev": d.meta.rev,
                           "legal": legal(d).ok})
                })
                .collect();
            return Ok(json!({"decks": decks}));
        };
        let d = self.find_deck(key)?;
        let group = |codes: &[u32]| -> Vec<Value> {
            let mut order: Vec<u32> = Vec::new();
            let mut n: BTreeMap<u32, u32> = BTreeMap::new();
            for &c in codes {
                if !n.contains_key(&c) {
                    order.push(c);
                }
                *n.entry(c).or_default() += 1;
            }
            order
                .iter()
                .map(|c| json!({"code": c, "name": self.names().get(c).cloned().unwrap_or_else(|| c.to_string()), "n": n[c]}))
                .collect()
        };
        let l = legal(&d);
        let main = group(&d.deck.main);
        let extra = group(&d.deck.extra);
        let side = group(&d.deck.side);
        let section_groups = json!({"main": main.clone(), "extra": extra.clone(), "side": side.clone()});
        let sections = decklight_catalog::Sections {
            main: section_of(&d.deck.main),
            extra: section_of(&d.deck.extra),
            side: section_of(&d.deck.side),
        };
        Ok(json!({
            "id": d.id, "name": d.meta.name, "state": d.meta.state.as_str(), "rev": d.meta.rev,
            "updated": d.meta.updated, "cover": d.meta.cover,
            "main": main, "extra": extra, "side": side,
            // The same order-preserving groups under the section names the saved-deck block uses.
            "sections": section_groups,
            "counts": {"main": d.deck.main.len(), "extra": d.deck.extra.len(), "side": d.deck.side.len()},
            "list_sha256": decklight_catalog::list_sha256(&sections),
            "unknown": crate::userdecks::unknown_codes(&d.deck, &self.app.cards),
            "legal": {"ok": l.ok, "problems": l.problems.iter().map(|p| p.text.clone()).collect::<Vec<_>>()},
        }))
    }

    fn deck_odds(&self, args: &Value) -> Result<Value, String> {
        match args.get("deck").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
            Some(key) => {
                let d = self.find_deck(key)?;
                super::odds::deck_odds(args, Some(&d.deck.main))
            }
            None => super::odds::deck_odds(args, None),
        }
    }

    fn my_stats(&self, args: &Value) -> Result<Value, String> {
        let mut owner = self.app.storage.lock();
        owner.ready(&self.app)?;
        let out = super::stats::my_stats(args, &self.app.records.root.join("index.sqlite"))?;
        // The record ids are for the app's block, not for the model.
        Ok(out["summary"].clone())
    }
}

/// The cards an answer names as `[[Name]]` (system.v2): `{"cards": {name: code}, "unresolved": [name]}`, so the app
/// can open their details and ask the user to pick a card for the rest (option 1, user 2026-11-14). Only an
/// exact card name resolves (ignoring case, spaces and punctuation): a near match is a guess, and "[[Branded]]" (the
/// deck) once linked the card Branded in Red. Unresolved names stay plain text. (User 2026-11-14: the answer named
/// Ghost Belle, Veiler and Fuwalos but only Ash, found by a tool, could be opened.)
pub fn card_refs(app: &App, text: &str) -> Value {
    let mut out = serde_json::Map::new();
    let mut unresolved: Vec<String> = Vec::new();
    let mut rest = text;
    let mut seen = 0;
    while let Some(i) = rest.find("[[") {
        let Some(j) = rest[i + 2..].find("]]") else { break };
        let marked = &rest[i + 2..i + 2 + j];
        let name = marked.split_once('|').map_or(marked, |(name, _)| name).trim().to_string();
        rest = &rest[i + 2 + j + 2..];
        seen += 1;
        if seen > 40 || name.len() < 2 || name.len() > 80 || out.contains_key(&name) || unresolved.contains(&name) {
            continue;
        }
        let want = name_key(&name);
        match app.ctx.texts.names().iter().find(|(_, n)| name_key(n) == want) {
            Some((code, _)) => {
                out.insert(name, json!(code));
            }
            // Models bracket deck names despite the prompt ("[[Branded]]", 2026-11-14): one of the user's decks is
            // not a card to ask about, so it stays plain text.
            None if app.user_decks.list().iter().any(|d| name_key(&d.meta.name) == want) => {}
            None => unresolved.push(name),
        }
    }
    json!({"cards": out, "unresolved": unresolved})
}

/// A stored card list as the draft's `Section`: copies grouped and sorted by passcode (the order
/// `list_sha256` hashes), present unless empty.
fn section_of(codes: &[u32]) -> decklight_catalog::Section {
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for &code in codes {
        *counts.entry(code).or_default() += 1;
    }
    decklight_catalog::Section {
        state: if codes.is_empty() {
            decklight_catalog::SectionState::Empty
        } else {
            decklight_catalog::SectionState::Present
        },
        cards: counts.into_iter().collect(),
    }
}

/// A card name compared without case, spaces or punctuation ("Maxx \"C\"" = "maxx c").
fn name_key(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect()
}

impl Tools for AppTools {
    fn specs(&self) -> Vec<Value> {
        self.specs.clone()
    }

    fn start_turn(&mut self, turn: &TurnContext) {
        self.turn = Some(turn.clone());
    }

    // `replay` polls `cancel` per replayed choice, `bot_view` per lookahead candidate and the live tournament
    // tools before each provider call and page; the rest answer in milliseconds (the turn checks it between
    // calls). A Stop before dispatch must not start a call at all.
    fn call(&mut self, name: &str, args: &Value, cancel: &AtomicBool) -> Result<Value, String> {
        match name {
            "search_cards" => self.search_cards(args),
            "card" => self.card(args),
            "deck" => self.deck(args),
            "deck_save" | "deck_state" => {
                if cancel.load(Ordering::Relaxed) {
                    return Err("stopped".into());
                }
                let live: &dyn decklight_catalog::ask::LiveProvider = &decklight_catalog::ask::Host;
                let tools = super::deckedit::DeckTools {
                    store: &self.app.user_decks.store,
                    names: self.names(),
                    cards: &self.app.cards,
                    live,
                };
                if name == "deck_save" {
                    super::deckedit::deck_save(&tools, self.turn.as_ref(), args, cancel)
                } else {
                    super::deckedit::deck_state(&tools, self.turn.as_ref(), args)
                }
            }
            "deck_odds" => self.deck_odds(args),
            "my_stats" => self.my_stats(args),
            "replay" => super::replay::replay(&self.app, args, cancel),
            "bot_view" => super::replay::bot_view(&self.app, args, cancel),
            "board" => super::analysis::board(&self.app, args).map_err(|e| e.0.text),
            "belief" => super::analysis::belief(&self.app, args).map_err(|e| e.0.text),
            "timeline" => super::analysis::timeline(&self.app, args).map_err(|e| e.0.text),
            "decisions" => super::analysis::decisions(&self.app, args).map_err(|e| e.0.text),
            "game_metrics" => super::analysis::game_metrics(&self.app, args).map_err(|e| e.0.text),
            "key_turns" => super::analysis::key_turns(&self.app, args).map_err(|e| e.0.text),
            "tournament_decks" | "deck_draft" => {
                if cancel.load(Ordering::Relaxed) {
                    return Err("stopped".into());
                }
                if name == "tournament_decks" {
                    super::deck::tournament_decks(&self.app, args, cancel)
                } else {
                    super::deck::deck_draft(&self.app, args, cancel)
                }
            }
            _ => Err(format!(
                "unknown tool {name}; the tools are search_cards, card, deck, deck_save, deck_state, deck_odds, \
                 my_stats, replay, bot_view, board, belief, timeline, decisions, game_metrics, key_turns, \
                 tournament_decks, deck_draft"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_cover_the_v4_tools_in_function_format() {
        let names: Vec<String> = specs().iter().map(|s| s["function"]["name"].as_str().unwrap().to_string()).collect();
        assert_eq!(
            names,
            vec![
                "search_cards", "card", "deck", "deck_odds", "my_stats", "replay", "bot_view", "board", "belief",
                "timeline", "decisions", "game_metrics", "key_turns", "tournament_decks", "deck_draft",
                "deck_save", "deck_state"
            ]
        );
        assert!(specs().iter().all(|s| s["type"] == "function" && s["function"]["parameters"]["type"] == "object"));
    }

    #[test]
    fn the_live_tool_config_keeps_the_answer_limits() {
        let cfg: Value = serde_json::from_str(TOOLS_JSON).expect("tools.v5.json parses");
        assert_eq!(cfg["version"], "tools.v5");
        assert_eq!(
            cfg["limits"]["tool_calls_per_answer"],
            crate::ask::chat::Limits::default().max_tool_calls
        );
        // `limits.rows_per_result`, matched by MAX_ROWS in decklight_catalog::ask.
        assert_eq!(
            cfg["limits"]["rows_per_result"],
            decklight_catalog::ask::MAX_ROWS as u64
        );
        assert_eq!(decklight_catalog::ask::DEFAULT_LIMIT, 5);
        assert_eq!(decklight_catalog::ask::MAX_REFERENCES, 3);
        // Every tool the dispatcher accepts is declared, and the write tools say they write.
        for name in ["deck_save", "deck_state"] {
            let spec = cfg["tools"].as_array().unwrap().iter().find(|t| t["name"] == name).expect(name);
            assert_eq!(spec["writes"], true, "{name} must be marked as writing");
        }
        let draft = cfg["tools"].as_array().unwrap().iter().find(|t| t["name"] == "deck_draft").unwrap();
        assert!(draft["writes"].is_null(), "deck_draft stays read-only");
    }

    #[test]
    fn the_prompt_and_tool_versions_name_the_files_that_are_sent() {
        assert_eq!(SYSTEM_PROMPT_VERSION, "system.v9");
        assert_eq!(TOOLS_VERSION, "tools.v5");
        assert!(SYSTEM_PROMPT.contains("## Live tournament deck lists and deck drafts"));
        assert!(SYSTEM_PROMPT.contains("## Saved decks, Draft and Ready"));
        // v8: one tournament list is the deck card in the chat; the text is the summary, and the list is
        // written only when the user asks for it.
        assert!(SYSTEM_PROMPT.contains("the app draws that list as its deck card"));
        assert!(SYSTEM_PROMPT.contains("Write the full list only when the user asks for it"));
        // v9: the glossary's metric names and units are part of the prompt.
        assert!(SYSTEM_PROMPT.contains("## Metric names and units"));
        assert!(SYSTEM_PROMPT.contains("`t2_interruptions`"));
        assert!(SYSTEM_PROMPT.contains("`win_pts_lost`"));
        // The game-analysis skill still rides at the end of the composed prompt.
        assert!(SYSTEM_PROMPT.contains("name: game-analysis") || SYSTEM_PROMPT.contains("Yu-Gi-Oh"));
    }

    #[test]
    fn card_names_compare_without_case_or_punctuation() {
        assert_eq!(name_key("Maxx \"C\""), name_key("maxx c"));
        assert_eq!(name_key("Ash Blossom & Joyous Spring"), "ashblossomjoyousspring");
        assert_ne!(name_key("Branded"), name_key("Branded in Red"));
    }

    #[test]
    fn the_unofficial_note_is_dropped() {
        let ocg = "Negate it. * The above text is unofficial and describes the card's functionality in the OCG.\n";
        assert_eq!(plain(ocg), "Negate it.");
        let speed = "Negate it.\n\r\n* The above text is unofficial and describes the card's presumed intended \
                     functionality in the TCG Speed Duel format.";
        assert_eq!(plain(speed), "Negate it.");
        assert_eq!(plain("Negate it."), "Negate it.");
    }
}
