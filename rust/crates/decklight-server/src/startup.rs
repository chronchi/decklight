//! Staged startup (server half): the Android app unpacks the library, opens the websocket, then loads the card
//! search index (Cards) and finally the bot (Bot).
//!
//! `Startup` carries the one status every stage writes and `/__ready` reads. In legacy builds (`build_state`,
//! `build_app`, `run`, the Ask eval) an `App` has no `Startup`: every lazy path behaves exactly as before.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};

use decklight_view::English;

/// A startup stage. `Library` is the build itself (cards, scripts, engine, texts, embeddings, deck catalog);
/// `Cards` the card-search index; `Nets` the two warm ONNX sets in the pool; `Belief` the product's belief search
/// (S1 + MyCard prior + Rust-core worlds); `Raw` the fast opponent's policy. `Product` and `Fast` are the per-mode
/// error slots a failed `Nets`/`Belief` and a failed `Raw` write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Library,
    Cards,
    Nets,
    Belief,
    Raw,
    Product,
    Fast,
}

impl Stage {
    pub fn key(self) -> &'static str {
        match self {
            Stage::Library => "library",
            Stage::Cards => "cards",
            Stage::Nets => "nets",
            Stage::Belief => "belief",
            Stage::Raw => "raw",
            Stage::Product => "product",
            Stage::Fast => "fast",
        }
    }
}

#[derive(Default)]
struct Errors {
    cards: Option<String>,
    product: Option<String>,
    fast: Option<String>,
    raw: Option<String>,
    /// A failure of the whole start (never a stage's): the only thing that may set `/__ready.failed`.
    global: Option<String>,
}

pub struct Startup {
    staged: bool,
    library: AtomicBool,
    cards: AtomicBool,
    nets: AtomicBool,
    belief: AtomicBool,
    raw: AtomicBool,
    /// The Bot stage ran to its end (every flag it could set did; `blocked` says it ended with an error).
    bot_done: AtomicBool,
    errors: Mutex<Errors>,
    message: Mutex<English>,
}

impl Startup {
    pub fn new(staged: bool) -> Startup {
        Startup {
            staged,
            library: AtomicBool::new(!staged),
            cards: AtomicBool::new(!staged),
            nets: AtomicBool::new(!staged),
            belief: AtomicBool::new(!staged),
            raw: AtomicBool::new(!staged),
            bot_done: AtomicBool::new(!staged),
            errors: Mutex::new(Errors::default()),
            message: Mutex::new(English::plain("")),
        }
    }

    pub fn staged(&self) -> bool {
        self.staged
    }

    fn flag(&self, stage: Stage) -> Option<&AtomicBool> {
        match stage {
            Stage::Library => Some(&self.library),
            Stage::Cards => Some(&self.cards),
            Stage::Nets => Some(&self.nets),
            Stage::Belief => Some(&self.belief),
            Stage::Raw => Some(&self.raw),
            Stage::Product | Stage::Fast => None,
        }
    }

    /// Mark a stage's slot populated. Only ever called after the slot holds its value.
    pub fn mark(&self, stage: Stage) {
        if let Some(f) = self.flag(stage) {
            f.store(true, Ordering::SeqCst);
        }
    }

    pub fn done(&self, stage: Stage) -> bool {
        self.flag(stage).is_some_and(|f| f.load(Ordering::SeqCst))
    }

    /// The Bot stage reached its end (a failure still ends it: `blocked` carries the message).
    pub fn finish_bot(&self) {
        self.bot_done.store(true, Ordering::SeqCst);
    }

    pub fn bot_done(&self) -> bool {
        self.bot_done.load(Ordering::SeqCst)
    }

    /// Record a stage's failure. A bot failure never sets `failed` (that stays global): the lobby remains usable
    /// and `bot.blocked`/`bot.error` carry the message.
    pub fn set_error(&self, stage: Stage, msg: impl Into<String>) {
        let msg = msg.into();
        let mut e = self.errors.lock().unwrap();
        match stage {
            Stage::Library => e.global = Some(msg),
            Stage::Cards => e.cards = Some(msg),
            Stage::Nets | Stage::Belief | Stage::Product => e.product = Some(msg),
            Stage::Fast => e.fast = Some(msg),
            Stage::Raw => e.raw = Some(msg),
        }
    }

    pub fn error(&self, stage: Stage) -> Option<String> {
        let e = self.errors.lock().unwrap();
        match stage {
            Stage::Library => e.global.clone(),
            Stage::Cards => e.cards.clone(),
            Stage::Nets | Stage::Belief | Stage::Product => e.product.clone(),
            Stage::Fast => e.fast.clone(),
            Stage::Raw => e.raw.clone(),
        }
    }

    /// Anything wrong that keeps the bot from playing as a whole. The app uses it to stop showing a spinner it
    /// will never leave; it must never set `failed`.
    pub fn blocked(&self) -> bool {
        let e = self.errors.lock().unwrap();
        e.product.is_some() || e.fast.is_some() || e.raw.is_some()
    }

    /// The combined bot message for `/__ready` (`null` when no bot stage failed).
    fn bot_error(&self) -> Option<String> {
        let e = self.errors.lock().unwrap();
        let mut parts = Vec::new();
        for m in [&e.product, &e.fast, &e.raw].into_iter().flatten() {
            if !parts.iter().any(|p| p == m) {
                parts.push(m.clone());
            }
        }
        if parts.is_empty() { None } else { Some(parts.join("; ")) }
    }

    /// A progress sentence from a caller that has no catalog key (the app's unpack step).
    pub fn set_message(&self, msg: impl Into<String>) {
        *self.message.lock().unwrap() = English::plain(msg.into());
    }

    /// A progress sentence with its `{msg, args}` pair (S48: `/__ready` carries `msg`, `msg_args` and `text`).
    pub fn set_message_english(&self, msg: English) {
        *self.message.lock().unwrap() = msg;
    }

    pub fn message(&self) -> English {
        self.message.lock().unwrap().clone()
    }

    /// The boot finished: the card stage is done or reported its failure, the Library loaded, and the bot's own
    /// stages are done or blocked with the error shown.
    fn ready(&self) -> bool {
        let cards_failed = self.error(Stage::Cards).is_some();
        self.library.load(Ordering::SeqCst)
            && (self.cards.load(Ordering::SeqCst) || cards_failed)
            && ((self.nets.load(Ordering::SeqCst)
                && self.belief.load(Ordering::SeqCst)
                && self.raw.load(Ordering::SeqCst))
                || self.blocked())
    }

    /// `/__ready`: the pre-Ready keys (`ready`, `failed`, `client`, `msg`) plus the staged ones. A bot failure
    /// sets `bot.blocked`/`bot.error` only, never `failed`.
    pub fn json(&self) -> Value {
        let global = self.error(Stage::Library);
        let cards = self.error(Stage::Cards);
        let bot_error = self.bot_error();
        let blocked = bot_error.is_some();
        // S48: `msg` is the key ("" when the sentence has none), `msg_args` its arguments, `text` the English.
        let (msg, msg_args, text) = match global.clone().or(cards.clone()) {
            Some(e) => (json!(""), json!({}), json!(e)),
            None => {
                let m = self.message();
                let (key, args) = match &m.msg {
                    Some(text) => (json!(text.msg), Value::Object(text.args.clone())),
                    None => (json!(""), json!({})),
                };
                (key, args, json!(m.text))
            }
        };
        json!({
            "ready": self.ready(),
            "failed": global.is_some(),
            "client": true,
            "msg": msg,
            "msg_args": msg_args,
            "text": text,
            "staged": self.staged,
            "library": self.library.load(Ordering::SeqCst),
            "cards": self.cards.load(Ordering::SeqCst),
            "bot": {
                "nets": self.nets.load(Ordering::SeqCst),
                "belief": self.belief.load(Ordering::SeqCst),
                "raw": self.raw.load(Ordering::SeqCst),
                "done": self.bot_done.load(Ordering::SeqCst),
                "blocked": blocked,
                "error": bot_error,
            },
        })
    }

    /// The legacy answer (no staged startup): everything is loaded and no stage can fail.
    pub fn legacy_json() -> Value {
        json!({
            "ready": true,
            "failed": false,
            "client": true,
            "msg": "",
            "msg_args": {},
            "text": "",
            "staged": false,
            "library": true,
            "cards": true,
            "bot": {"nets": true, "belief": true, "raw": true, "done": true, "blocked": false, "error": Value::Null},
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_staged_status_is_not_ready_and_nothing_failed() {
        let s = Startup::new(true);
        let j = s.json();
        assert_eq!(j["ready"], false);
        assert_eq!(j["failed"], false);
        assert_eq!(j["client"], true);
        assert_eq!(j["staged"], true);
        assert_eq!(j["library"], false);
        assert_eq!(j["cards"], false);
        assert_eq!(j["bot"]["nets"], false);
        assert_eq!(j["bot"]["belief"], false);
        assert_eq!(j["bot"]["raw"], false);
        assert_eq!(j["bot"]["done"], false);
        assert_eq!(j["bot"]["blocked"], false);
        assert!(j["bot"]["error"].is_null());
    }

    #[test]
    fn a_bot_failure_blocks_without_failing_the_start() {
        let s = Startup::new(true);
        for st in [Stage::Library, Stage::Cards, Stage::Raw] {
            s.mark(st);
        }
        s.set_error(Stage::Product, "ALERT product: no belief search");
        let j = s.json();
        // nets/belief stay false, but the finished start with a blocked bot is "ready" (the lobby is usable).
        assert_eq!(j["ready"], true);
        assert_eq!(j["failed"], false);
        assert_eq!(j["bot"]["blocked"], true);
        assert_eq!(j["bot"]["error"], "ALERT product: no belief search");
    }

    #[test]
    fn every_stage_populated_is_ready_with_no_message() {
        let s = Startup::new(true);
        for st in [Stage::Library, Stage::Cards, Stage::Nets, Stage::Belief, Stage::Raw] {
            s.mark(st);
        }
        let j = s.json();
        assert_eq!(j["ready"], true);
        assert_eq!(j["msg"], "");
        assert_eq!(j["bot"]["nets"], true);
        assert_eq!(j["bot"]["blocked"], false);
    }

    #[test]
    fn a_global_failure_is_the_only_thing_that_sets_failed() {
        let s = Startup::new(true);
        s.set_error(Stage::Library, "no cards");
        let j = s.json();
        assert_eq!(j["failed"], true);
        assert_eq!(j["msg"], "");
        assert_eq!(j["text"], "no cards");
        assert_eq!(j["ready"], false);
    }

    #[test]
    fn a_cards_failure_is_shown_without_blocking_the_start() {
        let s = Startup::new(true);
        for st in [Stage::Library, Stage::Nets, Stage::Belief, Stage::Raw] {
            s.mark(st);
        }
        s.set_error(Stage::Cards, "the card search index panicked");
        let j = s.json();
        assert_eq!(j["ready"], true);
        assert_eq!(j["failed"], false);
        assert_eq!(j["cards"], false);
        assert_eq!(j["msg"], "");
        assert_eq!(j["text"], "the card search index panicked");
    }

    #[test]
    fn duplicate_bot_messages_are_shown_once() {
        let s = Startup::new(true);
        s.set_error(Stage::Raw, "policy.onnx missing");
        s.set_error(Stage::Fast, "policy.onnx missing");
        assert_eq!(s.json()["bot"]["error"], "policy.onnx missing");
    }

    #[test]
    fn the_legacy_answer_reports_a_finished_start() {
        let j = Startup::legacy_json();
        assert_eq!(j["ready"], true);
        assert_eq!(j["staged"], false);
        assert_eq!(j["bot"]["blocked"], false);
        assert!(j["bot"]["error"].is_null());
    }
}
