//! Ask tab (docs/plans/ask-tab.md): the chat loop, its provider and retry seams, and the tools.

pub mod attach;
pub mod chat;
pub mod deck;
pub mod deckedit;
pub mod analysis;
pub mod eval;
pub mod export;
pub mod games;
pub mod host;
pub mod keys;
pub mod odds;
pub mod ondevice;
pub mod presets;
pub mod provider;
pub mod replay;
pub mod retry;
pub mod seat;
pub mod store;
pub mod turn;
pub mod ws;
pub mod stats;

use decklight_view::English;
use serde_json::{Value, json};

use crate::i18n;

/// An Ask failure: the English a screen shows, plus its `{msg, args}` when a catalog sentence exists.
///
/// i18n Phase 0 (schema A12): the wire carries `error`/`message` as a Text object `{text, msg, args}`. A sentence
/// the catalog owns is built by `crate::i18n`; every other failure (an upstream/driver message, a tool's refusal that
/// only the model reads) converts from its `String` and travels as `text` with no key, which is `detail` (§1.2).
#[derive(Clone, Debug)]
pub struct Fail(pub English);

impl From<String> for Fail {
    fn from(text: String) -> Fail {
        Fail(i18n::upstream(text))
    }
}

impl From<&str> for Fail {
    fn from(text: &str) -> Fail {
        Fail(i18n::upstream(text.to_string()))
    }
}

impl From<English> for Fail {
    fn from(english: English) -> Fail {
        Fail(english)
    }
}

impl std::fmt::Display for Fail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0.text)
    }
}

/// Read a failure as its English: the tests and the log lines ask `contains`/`Display`, never the key.
impl std::ops::Deref for Fail {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0.text
    }
}

impl Fail {
    pub fn text(&self) -> &str {
        &self.0.text
    }

    /// The Text object an `ask_data`/`ask_error`/tool frame carries.
    pub fn json(&self) -> Value {
        let mut out = match &self.0.msg {
            Some(text) => text.to_json(),
            None => json!({}),
        };
        out["text"] = json!(self.0.text);
        out
    }
}
