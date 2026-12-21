//! The words for a listed room's rules (§6.3).
//!
//! Port of EDOPro's lobby rendering: the master rule comes from the duel flags exactly as
//! `Game::GetMasterRule` (`gframe/game.cpp:3189-3211`) resolves it, masked with the bits the lobby strips
//! (`gframe/server_lobby.cpp:113-127`), and the exact `DUEL_MODE_*` comparisons name GOAT/Rush/Speed/Custom.
//! The card pool is the `rule` field (`DuelAllowedCards`, `gframe/deck_manager.h:32-38`). The "normal room"
//! predicate is EDOPro's own (`gframe/server_lobby.cpp:138-147`).

use crate::join::CardPool;
use crate::raw::RawRoom;
use crate::{keys, Msg};

// Duel flags, verbatim from `gframe/ocgapi_constants.h:378-429`.
pub const DUEL_PSEUDO_SHUFFLE: u64 = 0x10;
pub const DUEL_RELAY: u64 = 0x80;
pub const DUEL_OCG_OBSOLETE_IGNITION: u64 = 0x100;
pub const DUEL_1ST_TURN_DRAW: u64 = 0x200;
pub const DUEL_1_FACEUP_FIELD: u64 = 0x400;
pub const DUEL_PZONE: u64 = 0x800;
pub const DUEL_SEPARATE_PZONE: u64 = 0x1000;
pub const DUEL_EMZONE: u64 = 0x2000;
pub const DUEL_FSX_MMZONE: u64 = 0x4000;
pub const DUEL_TRAP_MONSTERS_NOT_USE_ZONE: u64 = 0x8000;
pub const DUEL_RETURN_TO_DECK_TRIGGERS: u64 = 0x10000;
pub const DUEL_TRIGGER_ONLY_IN_LOCATION: u64 = 0x20000;
pub const DUEL_SPSUMMON_ONCE_OLD_NEGATE: u64 = 0x40000;
pub const DUEL_CANNOT_SUMMON_OATH_OLD: u64 = 0x80000;
pub const DUEL_NO_STANDBY_PHASE: u64 = 0x100000;
pub const DUEL_NO_MAIN_PHASE_2: u64 = 0x200000;
pub const DUEL_3_COLUMNS_FIELD: u64 = 0x400000;
pub const DUEL_DRAW_UNTIL_5: u64 = 0x800000;
pub const DUEL_NO_HAND_LIMIT: u64 = 0x1000000;
pub const DUEL_UNLIMITED_SUMMONS: u64 = 0x2000000;
pub const DUEL_INVERTED_QUICK_PRIORITY: u64 = 0x4000000;
pub const DUEL_EQUIP_NOT_SENT_IF_MISSING_TARGET: u64 = 0x8000000;
pub const DUEL_0_ATK_DESTROYED: u64 = 0x10000000;
pub const DUEL_STORE_ATTACK_REPLAYS: u64 = 0x20000000;
pub const DUEL_SINGLE_CHAIN_IN_DAMAGE_SUBSTEP: u64 = 0x40000000;
pub const DUEL_CAN_REPOS_IF_NON_SUMPLAYER: u64 = 0x80000000;
pub const DUEL_TCG_SEGOC_NONPUBLIC: u64 = 0x1_0000_0000;
pub const DUEL_TCG_SEGOC_FIRSTTRIGGER: u64 = 0x2_0000_0000;
pub const DUEL_TCG_FAST_EFFECT_IGNITION: u64 = 0x4_0000_0000;
pub const DUEL_EXTRA_DECK_RITUAL: u64 = 0x8_0000_0000;

// `gframe/ocgapi_constants.h:416-428`.
pub const DUEL_MODE_MR1: u64 = DUEL_OCG_OBSOLETE_IGNITION
    | DUEL_1ST_TURN_DRAW
    | DUEL_1_FACEUP_FIELD
    | DUEL_SPSUMMON_ONCE_OLD_NEGATE
    | DUEL_RETURN_TO_DECK_TRIGGERS
    | DUEL_CANNOT_SUMMON_OATH_OLD;
pub const DUEL_MODE_GOAT: u64 = DUEL_MODE_MR1
    | DUEL_TCG_FAST_EFFECT_IGNITION
    | DUEL_USE_TRAPS_IN_NEW_CHAIN
    | DUEL_6_STEP_BATTLE_STEP
    | DUEL_TRIGGER_WHEN_PRIVATE_KNOWLEDGE
    | DUEL_EQUIP_NOT_SENT_IF_MISSING_TARGET
    | DUEL_0_ATK_DESTROYED
    | DUEL_STORE_ATTACK_REPLAYS
    | DUEL_SINGLE_CHAIN_IN_DAMAGE_SUBSTEP
    | DUEL_CAN_REPOS_IF_NON_SUMPLAYER
    | DUEL_TCG_SEGOC_NONPUBLIC
    | DUEL_TCG_SEGOC_FIRSTTRIGGER;
pub const DUEL_MODE_MR2: u64 = DUEL_1ST_TURN_DRAW
    | DUEL_1_FACEUP_FIELD
    | DUEL_SPSUMMON_ONCE_OLD_NEGATE
    | DUEL_RETURN_TO_DECK_TRIGGERS
    | DUEL_CANNOT_SUMMON_OATH_OLD;
pub const DUEL_MODE_MR3: u64 = DUEL_PZONE
    | DUEL_SEPARATE_PZONE
    | DUEL_SPSUMMON_ONCE_OLD_NEGATE
    | DUEL_RETURN_TO_DECK_TRIGGERS
    | DUEL_CANNOT_SUMMON_OATH_OLD;
pub const DUEL_MODE_MR4: u64 = DUEL_PZONE
    | DUEL_EMZONE
    | DUEL_SPSUMMON_ONCE_OLD_NEGATE
    | DUEL_RETURN_TO_DECK_TRIGGERS
    | DUEL_CANNOT_SUMMON_OATH_OLD;
pub const DUEL_MODE_MR5: u64 = DUEL_PZONE
    | DUEL_EMZONE
    | DUEL_FSX_MMZONE
    | DUEL_TRAP_MONSTERS_NOT_USE_ZONE
    | DUEL_TRIGGER_ONLY_IN_LOCATION;
pub const DUEL_MODE_SPEED: u64 = DUEL_3_COLUMNS_FIELD
    | DUEL_NO_MAIN_PHASE_2
    | DUEL_TRAP_MONSTERS_NOT_USE_ZONE
    | DUEL_TRIGGER_ONLY_IN_LOCATION;
pub const DUEL_MODE_RUSH: u64 = DUEL_3_COLUMNS_FIELD
    | DUEL_NO_MAIN_PHASE_2
    | DUEL_NO_STANDBY_PHASE
    | DUEL_1ST_TURN_DRAW
    | DUEL_INVERTED_QUICK_PRIORITY
    | DUEL_DRAW_UNTIL_5
    | DUEL_NO_HAND_LIMIT
    | DUEL_UNLIMITED_SUMMONS
    | DUEL_TRAP_MONSTERS_NOT_USE_ZONE
    | DUEL_TRIGGER_ONLY_IN_LOCATION
    | DUEL_EXTRA_DECK_RITUAL;

// `gframe/ocgapi_constants.h:33-58`; `_FORB` at :424-428.
pub const TYPE_XYZ: u32 = 0x0080_0000;
pub const TYPE_PENDULUM: u32 = 0x0100_0000;
pub const TYPE_LINK: u32 = 0x0400_0000;
pub const DUEL_MODE_MR1_FORB: u32 = TYPE_XYZ | TYPE_PENDULUM | TYPE_LINK;
pub const DUEL_MODE_MR2_FORB: u32 = TYPE_PENDULUM | TYPE_LINK;
pub const DUEL_MODE_MR3_FORB: u32 = TYPE_LINK;
pub const DUEL_MODE_MR4_FORB: u32 = 0;
pub const DUEL_MODE_MR5_FORB: u32 = 0;

// Missing from the block above only because it is shared with GOAT.
pub const DUEL_USE_TRAPS_IN_NEW_CHAIN: u64 = 0x04;
pub const DUEL_6_STEP_BATTLE_STEP: u64 = 0x08;
pub const DUEL_TRIGGER_WHEN_PRIVATE_KNOWLEDGE: u64 = 0x20;

/// The mode a listed room's flags name, as EDOPro's lobby would label it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuleMode {
    /// The flags matched a master rule exactly and `forbidden_types` matched its own `_FORB`.
    Master(u8),
    Goat,
    Rush,
    Speed,
    /// Anything else: EDOPro labels it "Custom" (`server_lobby.cpp:122-123`).
    Custom,
}

/// `GetMasterRule` + the lobby's `rule == 6` special cases (`game.cpp:3189-3211`, `server_lobby.cpp:113-127`).
///
/// `duel_flag` is the room's full 64-bit flag; the relay, TCG-segoc and pseudo-shuffle bits are stripped before
/// the master-rule comparison, exactly as the lobby does.
pub fn rule_mode(duel_flag: u64, forbidden_types: u32) -> RuleMode {
    let masked = duel_flag & !(DUEL_RELAY | DUEL_TCG_SEGOC_NONPUBLIC | DUEL_PSEUDO_SHUFFLE);
    let true_rule = match masked {
        DUEL_MODE_MR1 if forbidden_types == DUEL_MODE_MR1_FORB => Some(1),
        DUEL_MODE_MR2 if forbidden_types == DUEL_MODE_MR2_FORB => Some(2),
        DUEL_MODE_MR3 if forbidden_types == DUEL_MODE_MR3_FORB => Some(3),
        DUEL_MODE_MR4 if forbidden_types == DUEL_MODE_MR4_FORB => Some(4),
        DUEL_MODE_MR5 if forbidden_types == DUEL_MODE_MR5_FORB => Some(5),
        _ => None,
    };
    match true_rule {
        Some(n) => RuleMode::Master(n),
        None if duel_flag == DUEL_MODE_GOAT => RuleMode::Goat,
        None if duel_flag == DUEL_MODE_RUSH => RuleMode::Rush,
        None if duel_flag == DUEL_MODE_SPEED => RuleMode::Speed,
        None => RuleMode::Custom,
    }
}

/// `no_shuffle` as the lobby computes it: the field or the pseudo-shuffle flag (`server_lobby.cpp:238`).
pub fn no_shuffle(room: &RawRoom) -> bool {
    room.no_shuffle || (room.duel_flag & DUEL_PSEUDO_SHUFFLE) != 0
}

const NORMAL_SIZES: [(u16, u16); 3] = [(40, 60), (0, 15), (0, 15)];

/// EDOPro's "normal room" predicate, verbatim (`server_lobby.cpp:140-147`).
pub fn is_normal_room(room: &RawRoom) -> bool {
    matches!(rule_mode(room.duel_flag, room.forbidden_types), RuleMode::Master(5))
        && !room.no_check
        && room.main_min == NORMAL_SIZES[0].0
        && room.main_max == NORMAL_SIZES[0].1
        && room.extra_min == NORMAL_SIZES[1].0
        && room.extra_max == NORMAL_SIZES[1].1
        && room.side_min == NORMAL_SIZES[2].0
        && room.side_max == NORMAL_SIZES[2].1
        && !no_shuffle(room)
        && room.start_lp == 8000
        && room.start_hand == 5
        && room.draw_count == 1
}

fn master_rule_key(rule: u8) -> &'static str {
    match rule {
        1 => keys::MR1,
        2 => keys::MR2,
        3 => keys::MR3,
        4 => keys::MR4,
        _ => keys::MR5,
    }
}

fn sizes_are_normal(room: &RawRoom) -> bool {
    (room.main_min, room.main_max) == NORMAL_SIZES[0]
        && (room.extra_min, room.extra_max) == NORMAL_SIZES[1]
        && (room.side_min, room.side_max) == NORMAL_SIZES[2]
}

/// The rule words a row shows, in a stable order: mode (with its TCG prefix), relay, card pool, deck checks,
/// LP/hand/draw/best-of when non-default, custom sizes, then the "normal room" chip.
pub fn rule_words(room: &RawRoom) -> Vec<Msg> {
    let mut words = Vec::new();
    match rule_mode(room.duel_flag, room.forbidden_types) {
        RuleMode::Master(n) => {
            if room.duel_flag & DUEL_TCG_SEGOC_NONPUBLIC != 0 {
                words.push(Msg::key(keys::TCG));
            }
            words.push(Msg::key(master_rule_key(n)));
        }
        RuleMode::Goat => words.push(Msg::key(keys::GOAT)),
        RuleMode::Rush => words.push(Msg::key(keys::RUSH)),
        RuleMode::Speed => words.push(Msg::key(keys::SPEED)),
        RuleMode::Custom => words.push(Msg::key(keys::CUSTOM)),
    }
    if room.duel_flag & DUEL_RELAY != 0 {
        words.push(Msg::key(keys::RELAY));
    }
    match CardPool::from_rule(room.rule) {
        Some(pool) => words.push(Msg::key(pool.key())),
        None => words.push(Msg::with_args(
            keys::POOL_UNKNOWN,
            [("n", &room.rule.to_string())],
        )),
    }
    if room.no_check {
        words.push(Msg::key(keys::NO_CHECK));
    }
    if no_shuffle(room) {
        words.push(Msg::key(keys::NO_SHUFFLE));
    }
    if room.start_lp != 8000 {
        words.push(Msg::with_args(keys::LP, [("n", &room.start_lp.to_string())]));
    }
    if room.start_hand != 5 {
        words.push(Msg::with_args(
            keys::HAND,
            [("n", &room.start_hand.to_string())],
        ));
    }
    if room.draw_count != 1 {
        words.push(Msg::with_args(
            keys::DRAW,
            [("n", &room.draw_count.to_string())],
        ));
    }
    if room.best_of > 1 {
        words.push(Msg::with_args(
            keys::BEST_OF,
            [("n", &room.best_of.to_string())],
        ));
    }
    if !sizes_are_normal(room) {
        words.push(Msg::with_args(
            keys::SIZE_CUSTOM,
            [
                ("main_min", &room.main_min.to_string()),
                ("main_max", &room.main_max.to_string()),
                ("extra_min", &room.extra_min.to_string()),
                ("extra_max", &room.extra_max.to_string()),
                ("side_min", &room.side_min.to_string()),
                ("side_max", &room.side_max.to_string()),
            ],
        ));
    }
    if is_normal_room(room) {
        words.push(Msg::key(keys::NORMAL));
    }
    words
}
