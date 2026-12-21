//! Joinability: a joinable row, a row whose deck is checked after joining, or a refusal (§6.4).
//!
//! Only facts the client can work around are refusals. `banlist_hash == 0` is EDOPro's real "N/A" list and
//! `banlist_hash` that names a list this app does not have are both joinable: the server checks the deck and is
//! the authority (`gframe/generic_duel.cpp:370-386`), so an unknown list sets `banlist.known = false` and a note
//! naming its hash.

use serde::{Deserialize, Serialize};

use crate::keys;
use crate::lflist::{Banlist, CardMetadata, Deck, DeckSizeViolation, DeckViolation, ProblemCounts};
use crate::raw::RawRoom;
use crate::words::{rule_mode, RuleMode};
use crate::Msg;

/// The card pools EDOPro's `rule` field names (`gframe/deck_manager.h:32-38`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardPool {
    Ocg,
    Tcg,
    OcgTcg,
    Prerelease,
    Any,
}

impl CardPool {
    /// `DuelAllowedCards` value to pool; `None` for anything outside EDOPro's 0..=4.
    pub fn from_rule(rule: u8) -> Option<Self> {
        match rule {
            0 => Some(Self::Ocg),
            1 => Some(Self::Tcg),
            2 => Some(Self::OcgTcg),
            3 => Some(Self::Prerelease),
            4 => Some(Self::Any),
            _ => None,
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Ocg => keys::POOL_OCG,
            Self::Tcg => keys::POOL_TCG,
            Self::OcgTcg => keys::POOL_OCG_TCG,
            Self::Prerelease => keys::POOL_PRERELEASE,
            Self::Any => keys::POOL_ANY,
        }
    }
}

/// The non-master-rule modes whose flags EDOPro names (GOAT, Rush, Speed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialMode {
    Goat,
    Rush,
    Speed,
}

impl SpecialMode {
    fn name(self) -> &'static str {
        match self {
            Self::Goat => "GOAT",
            Self::Rush => "Rush",
            Self::Speed => "Speed",
        }
    }
}

/// What the client can follow. The default is v0.4.0's EDOPro adapter: 1v1, Bo3 with siding, MR1-MR5, every
/// EDOPro card pool, and GOAT/Rush/Speed flags; tag and relay are later work (§5.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub tag: bool,
    pub relay: bool,
    pub match_siding: bool,
    pub master_rules: Vec<u8>,
    pub pools: Vec<CardPool>,
    pub special_modes: Vec<SpecialMode>,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            tag: false,
            relay: false,
            match_siding: true,
            master_rules: vec![1, 2, 3, 4, 5],
            pools: vec![
                CardPool::Ocg,
                CardPool::Tcg,
                CardPool::OcgTcg,
                CardPool::Prerelease,
                CardPool::Any,
            ],
            special_modes: vec![SpecialMode::Goat, SpecialMode::Rush, SpecialMode::Speed],
        }
    }
}

/// The banlists this app ships, looked up by EDOPro's hash.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownBanlists {
    lists: Vec<Banlist>,
}

impl KnownBanlists {
    pub fn new(lists: Vec<Banlist>) -> Self {
        Self { lists }
    }

    /// Parse an lflist file (one or more `!name` lists) into the table; an invalid file is an error.
    pub fn from_lflist_text(text: &str) -> Result<Self, crate::LflistError> {
        Ok(Self::new(crate::parse_lflist(text)?))
    }

    pub fn get(&self, hash: u32) -> Option<&Banlist> {
        self.lists.iter().find(|list| list.hash == hash)
    }

    pub fn by_id(&self, id: &str) -> Option<&Banlist> {
        self.lists.iter().find(|list| list.id == Some(id))
    }

    /// `None` means no local content verdict. A zero hash still enforces the three-copy cap.
    pub fn problems(&self, hash: u32, no_check: bool, deck: &Deck, meta: &CardMetadata) -> Option<Vec<DeckViolation>> {
        if no_check {
            return None;
        }
        if hash == 0 {
            return Some(Banlist::empty().problems(deck, meta));
        }
        self.get(hash).map(|list| list.problems(deck, meta))
    }

    pub fn deck_violation(&self, hash: u32, deck: &Deck) -> Option<(&Banlist, DeckViolation)> {
        let list = self.get(hash)?;
        list.violation(deck, &CardMetadata::new()).map(|violation| (list, violation))
    }

    pub fn lists(&self) -> &[Banlist] {
        &self.lists
    }
}

/// What the row knows about the room's list: `None` when the hash is 0 (no list).
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct BanlistInfo {
    pub known: bool,
    pub name: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinKind {
    Joinable,
    AfterJoin,
    Refused,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Seat {
    Open,
    Locked,
    None,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Failed,
    Over,
    NotChecked,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct Size {
    pub status: CheckStatus,
    pub reason: Option<DeckSizeViolation>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ListStatus {
    None,
    Known,
    Unknown,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct RoomList {
    pub status: ListStatus,
    pub id: Option<String>,
    pub name: Option<String>,
    pub hash: u32,
    pub whitelist: bool,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct Fit {
    pub status: CheckStatus,
    #[serde(flatten)]
    pub counts: ProblemCounts,
    pub problems: Vec<DeckViolation>,
    pub pending_server_checks: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Join {
    pub kind: JoinKind,
    pub why: Option<Msg>,
    pub banlist: Option<BanlistInfo>,
    pub seat: Seat,
    pub size: Size,
    pub list: RoomList,
    pub fit: Fit,
}

fn refused(why: Msg) -> (JoinKind, Option<Msg>) {
    (JoinKind::Refused, Some(why))
}

fn count(value: impl ToString) -> String {
    value.to_string()
}

pub fn joinability(
    room: &RawRoom,
    capabilities: &Capabilities,
    known: &KnownBanlists,
    deck: Option<&Deck>,
) -> Join {
    joinability_with_metadata(room, capabilities, known, deck, &CardMetadata::new())
}

pub fn joinability_with_metadata(
    room: &RawRoom,
    capabilities: &Capabilities,
    known: &KnownBanlists,
    deck: Option<&Deck>,
    meta: &CardMetadata,
) -> Join {
    let seat = if room.istart != "waiting"
        || (room.team1 == 1 && room.team2 == 1 && room.users.len() != 1)
        || room.users.len() >= (u64::from(room.team1) + u64::from(room.team2)) as usize
    {
        Seat::None
    } else if room.needpass {
        Seat::Locked
    } else {
        Seat::Open
    };
    let room_list = known.get(room.banlist_hash);
    let list = RoomList {
        status: match (room.banlist_hash, room_list) {
            (0, _) => ListStatus::None,
            (_, Some(_)) => ListStatus::Known,
            _ => ListStatus::Unknown,
        },
        id: if room.banlist_hash == 0 { Some("none".into()) } else { room_list.and_then(|l| l.id).map(str::to_string) },
        name: room_list.map(|l| l.name.clone()),
        hash: room.banlist_hash,
        whitelist: room_list.is_some_and(|l| l.whitelist),
    };
    let banlist = (list.status != ListStatus::None).then(|| BanlistInfo {
        known: list.status == ListStatus::Known,
        name: list.name.clone(),
    });
    let reason = deck.and_then(|d| d.size_violation([
        (room.main_min, room.main_max), (room.extra_min, room.extra_max), (room.side_min, room.side_max),
    ], meta));
    let size = Size {
        status: if reason.is_some() { CheckStatus::Failed } else if deck.is_some() { CheckStatus::Ok } else { CheckStatus::NotChecked },
        reason,
    };
    let problems = deck.and_then(|d| known.problems(list.hash, room.no_check, d, meta));
    let status = match &problems {
        // Multirole checks only the sizes in a no-check room (`Context.cpp:268-270`): within them, any contents fit.
        None if room.no_check && size.status == CheckStatus::Ok => CheckStatus::Ok,
        None => CheckStatus::NotChecked,
        Some(problems) if problems.is_empty() => CheckStatus::Ok,
        Some(_) => CheckStatus::Over,
    };
    let problems = problems.unwrap_or_default();
    let fit = Fit {
        status,
        counts: ProblemCounts::new(&problems, meta),
        problems,
        pending_server_checks: !room.no_check,
    };
    let (kind, why) = decision(room, capabilities, seat, &size, &list, &fit);
    Join { kind, why, banlist, seat, size, list, fit }
}

fn decision(
    room: &RawRoom,
    capabilities: &Capabilities,
    seat: Seat,
    size: &Size,
    list: &RoomList,
    fit: &Fit,
) -> (JoinKind, Option<Msg>) {
    // State first: a room that is not waiting is over whatever else its flags say (docs/briefs/ux6-contract.md,
    // "Started rooms"). The row still carries the other facts; the screen never draws them for a started room.
    match room.istart.as_str() {
        "waiting" => {}
        "start" => return refused(Msg::key(keys::WHY_STARTED)),
        _ => return refused(Msg::key(keys::WHY_STATE_UNKNOWN)),
    }
    if (room.team1 != 1 || room.team2 != 1) && !capabilities.tag {
        return refused(
            Msg::with_args(
                keys::WHY_TAG,
                [
                    ("team1", &count(room.team1)),
                    ("team2", &count(room.team2)),
                ],
            ));
    }
    if room.duel_flag & crate::words::DUEL_RELAY != 0 && !capabilities.relay {
        return refused(Msg::key(keys::WHY_RELAY));
    }
    match rule_mode(room.duel_flag, room.forbidden_types) {
        RuleMode::Custom => return refused(Msg::key(keys::WHY_CUSTOM)),
        RuleMode::Master(n) if !capabilities.master_rules.contains(&n) => {
            return refused(
                Msg::with_args(keys::WHY_MASTER_RULE, [("n", &count(n))]));
        }
        RuleMode::Goat | RuleMode::Rush | RuleMode::Speed => {
            let mode = match rule_mode(room.duel_flag, room.forbidden_types) {
                RuleMode::Goat => SpecialMode::Goat,
                RuleMode::Rush => SpecialMode::Rush,
                _ => SpecialMode::Speed,
            };
            if !capabilities.special_modes.contains(&mode) {
                return refused(
                    Msg::with_args(keys::WHY_MODE, [("mode", mode.name())]));
            }
        }
        RuleMode::Master(_) => {}
    }
    if seat == Seat::None {
        return refused(Msg::key(keys::WHY_ROOM_CHANGED));
    }
    match CardPool::from_rule(room.rule) {
        Some(pool) if capabilities.pools.contains(&pool) => {}
        _ => {
            return refused(
                Msg::with_args(keys::WHY_POOL, [("n", &count(room.rule))]));
        }
    }
    if room.best_of > 1 && !capabilities.match_siding {
        return refused(Msg::key(keys::WHY_MATCH));
    }
    if let Some(violation) = &size.reason {
        return refused(Msg::with_args(
            keys::WHY_DECK_SIZE,
            [
                ("section", &violation.section),
                ("current", &count(violation.count)),
                ("min", &count(violation.min)),
                ("max", &count(violation.max)),
            ],
        ));
    }
    if let Some(violation) = fit.problems.first() {
        return refused(Msg::with_args(
            keys::WHY_BANLIST_ILLEGAL,
            [("list", list.name.as_deref().unwrap_or("N/A")), ("code", &count(violation.code))],
        ));
    }
    match list.status {
        ListStatus::Known if !room.no_check && fit.status == CheckStatus::NotChecked => (
            JoinKind::AfterJoin,
            Some(Msg::with_args(keys::WHY_BANLIST_AFTER_JOIN, [("list", list.name.as_deref().unwrap_or_default())])),
        ),
        ListStatus::Unknown => (
            JoinKind::Joinable,
            Some(Msg::with_args(keys::WHY_BANLIST_UNKNOWN, [("list", &format!("{:08x}", list.hash))])),
        ),
        _ => (JoinKind::Joinable, None),
    }
}
