//! EDOPro online room listing, offline half.
//!
//! This crate is the pure, engine-free core of the online rooms feature (`docs/plans/2026-12-11-online-rooms.md`
//! §5.1, §6.2-§6.4, §6.7): it parses the Multirole `/api/getrooms` JSON, turns a listed room's flags into the rule
//! words EDOPro's lobby shows, decides whether a room is joinable with the deck we hold, and computes EDOPro's
//! banlist hash. It deliberately depends on `serde`/`serde_json` only: no `ygoenv-sys`, no card database, no network.
//!
//! The wire contract with the web screen is `docs/briefs/or-contract.md`; [`Room`] serializes to its `Room` shape
//! and every [`Msg`] names a key from [`keys`], whose English and pt-BR text live in
//! `web/i18n/{en,pt-BR}/online_rules.json`.
//!
//! Ported from EDOPro (read-only sibling `../edopro`):
//! - `gframe/server_lobby.cpp:183-249` (list fields and JSON types),
//! - `gframe/server_lobby.cpp:110-147` (the words and the "normal room" predicate),
//! - `gframe/game.cpp:3189-3211` (`GetMasterRule`) and `gframe/ocgapi_constants.h:378-429` (flags),
//! - `gframe/deck_manager.cpp:35-108` (lflist parsing and hashing), `gframe/deck_manager.h:32-38` (card pools).

use serde::{Deserialize, Serialize};

pub mod create;
pub mod join;
pub mod lflist;
pub mod raw;
pub mod room;
pub mod words;

pub use create::{
    validate as validate_create, validate_credentials, CreateRules, Credentials, Field as CreateField,
    Invalid as CreateInvalid, InvalidKind as CreateInvalidKind, Pool, RulePreset, Sizes, NAME_MAX_UNITS,
    NOTES_MAX_BYTES,
};
pub use join::{joinability, joinability_with_metadata, BanlistInfo, Capabilities, CardPool, Join, JoinKind, KnownBanlists, SpecialMode};
pub use lflist::{lflist_hash, parse_lflist, Banlist, CardMeta, CardMetadata, Deck, DeckSizeViolation, DeckViolation, LflistError, ProblemCounts, SHIPPED_LISTS};
pub use raw::{parse_getrooms, ParseError, ParsedRooms, RawRoom, RawUser, SkippedRoom, MAX_BODY_BYTES};
pub use room::{to_summary, Room, RoomJoin, RoomState};
pub use words::{is_normal_room, rule_mode, rule_words, RuleMode};

/// A translatable message: a catalog key plus its ICU arguments (`{msg, args}` on the wire).
///
/// `args` is a JSON object; the catalog's ICU placeholders name its members. The same shape
/// `fieldText`/`msgText` already render (`web/lib/i18n.js:225-262`).
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Msg {
    pub msg: String,
    pub args: serde_json::Value,
}

impl Msg {
    /// A message with no arguments.
    pub fn key(key: &str) -> Self {
        Self {
            msg: key.to_string(),
            args: serde_json::json!({}),
        }
    }

    /// A message with string arguments (all our arguments are numbers, names or tokens).
    pub fn with_args<const N: usize>(key: &str, args: [(&str, &str); N]) -> Self {
        let mut map = serde_json::Map::new();
        for (name, value) in args {
            map.insert(name.to_string(), serde_json::Value::String(value.to_string()));
        }
        Self {
            msg: key.to_string(),
            args: serde_json::Value::Object(map),
        }
    }
}

/// Every catalog key this crate emits, so a test can prove both fragments carry them all.
pub mod keys {
    pub const MR1: &str = "online.rule.mr1";
    pub const MR2: &str = "online.rule.mr2";
    pub const MR3: &str = "online.rule.mr3";
    pub const MR4: &str = "online.rule.mr4";
    pub const MR5: &str = "online.rule.mr5";
    pub const GOAT: &str = "online.rule.goat";
    pub const RUSH: &str = "online.rule.rush";
    pub const SPEED: &str = "online.rule.speed";
    pub const CUSTOM: &str = "online.rule.custom";
    pub const RELAY: &str = "online.rule.relay";
    pub const TCG: &str = "online.rule.tcg";
    pub const POOL_OCG: &str = "online.rule.pool.ocg";
    pub const POOL_TCG: &str = "online.rule.pool.tcg";
    pub const POOL_OCG_TCG: &str = "online.rule.pool.ocg_tcg";
    pub const POOL_PRERELEASE: &str = "online.rule.pool.prerelease";
    pub const POOL_ANY: &str = "online.rule.pool.any";
    pub const POOL_UNKNOWN: &str = "online.rule.pool.unknown";
    pub const LP: &str = "online.rule.lp";
    pub const HAND: &str = "online.rule.hand";
    pub const DRAW: &str = "online.rule.draw";
    pub const BEST_OF: &str = "online.rule.best_of";
    pub const SIZE_CUSTOM: &str = "online.rule.size_custom";
    pub const NO_CHECK: &str = "online.rule.no_check";
    pub const NO_SHUFFLE: &str = "online.rule.no_shuffle";
    pub const NORMAL: &str = "online.rule.normal";

    pub const WHY_STARTED: &str = "online.why.started";
    pub const WHY_STATE_UNKNOWN: &str = "online.why.state_unknown";
    pub const WHY_TAG: &str = "online.why.tag";
    pub const WHY_RELAY: &str = "online.why.relay";
    pub const WHY_CUSTOM: &str = "online.why.custom";
    pub const WHY_POOL: &str = "online.why.pool";
    pub const WHY_MASTER_RULE: &str = "online.why.master_rule";
    pub const WHY_MODE: &str = "online.why.mode";
    pub const WHY_MATCH: &str = "online.why.match";
    pub const WHY_ROOM_CHANGED: &str = "online.why.room_changed";
    pub const WHY_DECK_SIZE: &str = "online.why.deck_size";
    pub const WHY_BANLIST_ILLEGAL: &str = "online.why.banlist_illegal";
    pub const WHY_BANLIST_AFTER_JOIN: &str = "online.why.banlist_after_join";
    pub const WHY_BANLIST_UNKNOWN: &str = "online.why.banlist_unknown";

    /// Every key emitted by [`crate::rule_words`] and [`crate::joinability`].
    pub const ALL: &[&str] = &[
        MR1,
        MR2,
        MR3,
        MR4,
        MR5,
        GOAT,
        RUSH,
        SPEED,
        CUSTOM,
        RELAY,
        TCG,
        POOL_OCG,
        POOL_TCG,
        POOL_OCG_TCG,
        POOL_PRERELEASE,
        POOL_ANY,
        POOL_UNKNOWN,
        LP,
        HAND,
        DRAW,
        BEST_OF,
        SIZE_CUSTOM,
        NO_CHECK,
        NO_SHUFFLE,
        NORMAL,
        WHY_STARTED,
        WHY_STATE_UNKNOWN,
        WHY_TAG,
        WHY_RELAY,
        WHY_CUSTOM,
        WHY_POOL,
        WHY_MASTER_RULE,
        WHY_MODE,
        WHY_MATCH,
        WHY_ROOM_CHANGED,
        WHY_DECK_SIZE,
        WHY_BANLIST_ILLEGAL,
        WHY_BANLIST_AFTER_JOIN,
        WHY_BANLIST_UNKNOWN,
    ];
}
