//! Create-room rules for EDOPro servers, offline half (plan `docs/plans/2026-12-13-create-room.md` rev 2).
//!
//! This is the pure side of "Create room": the sheet's rules object arrives as JSON, [`validate`] turns it into
//! plain fields ([`CreateRules`]) inside the product's ranges (R11) and checks the credential fields EDOPro's
//! fixed-width wire fields can carry losslessly (R1). The presets are EDOPro's own (`gframe/menu_handler.cpp:975-1009`
//! and `gframe/ocgapi_constants.h:411-428`): flags, forbidden types, deck sizes and starting hand per mode (R5).
//!
//! The concrete `HostInfo` and the packed bytes live in `decklight-edopro`/`decklight-server` (R8); this module only
//! returns fields, so its tests need no engine.

use serde::{Deserialize, Serialize};

use crate::raw::{RawRoom, RawUser};
use crate::words::{
    DUEL_MODE_GOAT, DUEL_MODE_MR1, DUEL_MODE_MR1_FORB, DUEL_MODE_MR2, DUEL_MODE_MR2_FORB, DUEL_MODE_MR3,
    DUEL_MODE_MR3_FORB, DUEL_MODE_MR4, DUEL_MODE_MR4_FORB, DUEL_MODE_MR5, DUEL_MODE_MR5_FORB, DUEL_MODE_RUSH,
    DUEL_MODE_SPEED, DUEL_PSEUDO_SHUFFLE, DUEL_TCG_SEGOC_NONPUBLIC,
};

/// The product's numeric ranges (R11), before narrowing to the wire's own integer types.
pub const LP_MIN: i64 = 1;
pub const LP_MAX: i64 = 99_999;
pub const HAND_MIN: i64 = 1;
pub const HAND_MAX: i64 = 20;
pub const DRAW_MIN: i64 = 0;
pub const DRAW_MAX: i64 = 10;
pub const TIME_MIN: i64 = 0;
pub const TIME_MAX: i64 = 3600;
/// The two offered match lengths (R11: as the mock).
pub const BEST_OF: [i64; 2] = [1, 3];

/// The UTF-16 field capacity EDOPro uses for names and passwords (`u16 name[20]`).
pub const NAME_UNITS: usize = 20;
/// The playable UTF-16 units left in a name/password after the required NUL (R1: at most 19).
pub const NAME_MAX_UNITS: usize = NAME_UNITS - 1;
/// The notes field (`char notes[200]`) and its playable UTF-8 bytes after the NUL (R1: at most 199).
pub const NOTES_BYTES: usize = 200;
pub const NOTES_MAX_BYTES: usize = NOTES_BYTES - 1;

/// A deck-size preset, as EDOPro's rule combo box fills the six edit boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sizes {
    pub main_min: u16,
    pub main_max: u16,
    pub extra_min: u16,
    pub extra_max: u16,
    pub side_min: u16,
    pub side_max: u16,
}

impl Sizes {
    pub const OCG: Sizes = Sizes { main_min: 40, main_max: 60, extra_min: 0, extra_max: 15, side_min: 0, side_max: 15 };
    pub const SPEED: Sizes = Sizes { main_min: 20, main_max: 30, extra_min: 0, extra_max: 6, side_min: 0, side_max: 6 };
    pub const GOAT: Sizes = Sizes { main_min: 40, main_max: 60, extra_min: 0, extra_max: 999, side_min: 0, side_max: 15 };
    /// EDOPro's "Do not check deck sizes" boxes (`gframe/duelclient.cpp:251-253`: `{0,999}` three times).
    pub const NO_CHECK: Sizes = Sizes { main_min: 0, main_max: 999, extra_min: 0, extra_max: 999, side_min: 0, side_max: 999 };
}

/// The rule sets the sheet offers (R5). `Custom` is deliberately not offered: the app refuses to join it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RulePreset {
    Mr1,
    Mr2,
    Mr3,
    Mr4,
    Mr5,
    Speed,
    Rush,
    Goat,
}

impl RulePreset {
    /// The `rules.mode` token the sheet sends.
    pub fn parse(token: &str) -> Option<Self> {
        Some(match token.trim().to_ascii_lowercase().as_str() {
            "mr1" => Self::Mr1,
            "mr2" => Self::Mr2,
            "mr3" => Self::Mr3,
            "mr4" => Self::Mr4,
            "mr5" => Self::Mr5,
            "speed" => Self::Speed,
            "rush" => Self::Rush,
            "goat" => Self::Goat,
            _ => return None,
        })
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Mr1 => "mr1",
            Self::Mr2 => "mr2",
            Self::Mr3 => "mr3",
            Self::Mr4 => "mr4",
            Self::Mr5 => "mr5",
            Self::Speed => "speed",
            Self::Rush => "rush",
            Self::Goat => "goat",
        }
    }

    /// EDOPro's `DUEL_MODE_*` value (`gframe/ocgapi_constants.h:416-428`).
    pub fn flags(self) -> u64 {
        match self {
            Self::Mr1 => DUEL_MODE_MR1,
            Self::Mr2 => DUEL_MODE_MR2,
            Self::Mr3 => DUEL_MODE_MR3,
            Self::Mr4 => DUEL_MODE_MR4,
            Self::Mr5 => DUEL_MODE_MR5,
            Self::Speed => DUEL_MODE_SPEED,
            Self::Rush => DUEL_MODE_RUSH,
            Self::Goat => DUEL_MODE_GOAT,
        }
    }

    /// `DUEL_MODE_MR*_FORB` for the master rules; `0` for Speed/Rush and MR1's mask for GOAT, as EDOPro's combo
    /// box sets it.
    pub fn forbidden(self) -> u32 {
        match self {
            Self::Mr1 => DUEL_MODE_MR1_FORB,
            Self::Mr2 => DUEL_MODE_MR2_FORB,
            Self::Mr3 => DUEL_MODE_MR3_FORB,
            Self::Mr4 => DUEL_MODE_MR4_FORB,
            Self::Mr5 => DUEL_MODE_MR5_FORB,
            Self::Speed | Self::Rush => 0,
            Self::Goat => DUEL_MODE_MR1_FORB,
        }
    }

    /// The deck sizes the preset fills in.
    pub fn sizes(self) -> Sizes {
        match self {
            Self::Speed => Sizes::SPEED,
            Self::Goat => Sizes::GOAT,
            Self::Mr1 | Self::Mr2 | Self::Mr3 | Self::Mr4 | Self::Mr5 | Self::Rush => Sizes::OCG,
        }
    }

    /// The starting hand the preset fills in: four for the special formats, five otherwise.
    pub fn hand(self) -> u8 {
        match self {
            Self::Speed | Self::Rush => 4,
            _ => 5,
        }
    }

    /// TCG rulings and "do not shuffle" are offered for the master rules only (R5).
    pub fn master_rule(self) -> bool {
        matches!(self, Self::Mr1 | Self::Mr2 | Self::Mr3 | Self::Mr4 | Self::Mr5)
    }
}

/// The four pool buttons, mapped to EDOPro's `rule` field (R5: OCG/TCG/Both/Any = 0/1/2/4; 3 is prerelease and is
/// not offered).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Pool {
    Ocg,
    Tcg,
    Both,
    Any,
}

impl Pool {
    pub fn parse(token: &str) -> Option<Self> {
        Some(match token.trim().to_ascii_lowercase().as_str() {
            "ocg" => Self::Ocg,
            "tcg" => Self::Tcg,
            "both" => Self::Both,
            "any" => Self::Any,
            _ => return None,
        })
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Ocg => "ocg",
            Self::Tcg => "tcg",
            Self::Both => "both",
            Self::Any => "any",
        }
    }

    /// `DuelAllowedCards` (`gframe/deck_manager.h:32-38`).
    pub fn rule(self) -> u8 {
        match self {
            Self::Ocg => 0,
            Self::Tcg => 1,
            Self::Both => 2,
            Self::Any => 4,
        }
    }
}

/// A validated create-room request: plain fields only (R8). The server assembles `HostInfo` from these.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreateRules {
    pub preset: RulePreset,
    pub best_of: u8,
    pub lflist: u32,
    pub pool: Pool,
    pub tcg_rulings: bool,
    pub no_shuffle: bool,
    pub no_check_content: bool,
    pub no_check_size: bool,
    pub lp: u32,
    pub hand: u8,
    pub draw: u8,
    pub time_limit: u16,
}

impl CreateRules {
    /// The full 64-bit duel flag: the preset, plus TCG rulings/pseudo-shuffle on the master rules only (R5).
    pub fn flags(&self) -> u64 {
        let mut flags = self.preset.flags();
        if self.preset.master_rule() {
            if self.tcg_rulings {
                flags |= DUEL_TCG_SEGOC_NONPUBLIC;
            }
            if self.no_shuffle {
                flags |= DUEL_PSEUDO_SHUFFLE;
            }
        }
        flags
    }

    pub fn flags_low(&self) -> u32 {
        (self.flags() & 0xFFFF_FFFF) as u32
    }

    pub fn flags_high(&self) -> u32 {
        (self.flags() >> 32) as u32
    }

    pub fn forbidden(&self) -> u32 {
        self.preset.forbidden()
    }

    /// The six wire sizes: the preset's, or `{0,999}` three times for "do not check deck sizes".
    pub fn sizes(&self) -> Sizes {
        if self.no_check_size { Sizes::NO_CHECK } else { self.preset.sizes() }
    }

    pub fn allowed_cards(&self) -> u8 {
        self.pool.rule()
    }

    /// A suite-safe room description for the same fit check the online list runs (R7).
    pub fn preview(&self, roomid: u32, name: &str, needpass: bool) -> RawRoom {
        let sizes = self.sizes();
        RawRoom {
            roomid,
            roomname: String::new(),
            roomnotes: String::new(),
            needpass,
            istart: "waiting".into(),
            roommode: 0,
            team1: 1,
            team2: 1,
            best_of: self.best_of,
            duel_flag: self.flags(),
            forbidden_types: self.forbidden(),
            extra_rules: 0,
            start_lp: self.lp,
            start_hand: u32::from(self.hand),
            draw_count: u32::from(self.draw),
            time_limit: u32::from(self.time_limit),
            rule: self.allowed_cards(),
            no_check: self.no_check_content,
            no_shuffle: self.no_shuffle,
            banlist_hash: self.lflist,
            main_min: sizes.main_min,
            main_max: sizes.main_max,
            extra_min: sizes.extra_min,
            extra_max: sizes.extra_max,
            side_min: sizes.side_min,
            side_max: sizes.side_max,
            // One seated host: the row is the creator's own room before anyone joins.
            users: vec![RawUser { pos: 0, name: name.to_string() }],
        }
    }
}

/// Which field of the request a problem names (the sheet shows the error on that field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Name,
    Password,
    Notes,
    Lp,
    Hand,
    Draw,
    TimeLimit,
    BestOf,
    Mode,
    Pool,
    Lflist,
}

impl Field {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::Password => "password",
            Self::Notes => "notes",
            Self::Lp => "lp",
            Self::Hand => "hand",
            Self::Draw => "draw",
            Self::TimeLimit => "time_limit",
            Self::BestOf => "best_of",
            Self::Mode => "mode",
            Self::Pool => "pool",
            Self::Lflist => "lflist",
        }
    }
}

/// A rejected request: the field and what is wrong with it (never a truncation, R1/R11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Invalid {
    pub field: Field,
    pub kind: InvalidKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidKind {
    /// The value cannot be carried losslessly in the EDOPro field, or contains a delimiter.
    FieldChars,
    /// The value is outside the product's range.
    Range,
    /// The token is not one of the offered choices.
    Choice,
}

impl Invalid {
    fn new(field: Field, kind: InvalidKind) -> Self {
        Self { field, kind }
    }
}

/// Count UTF-16 code units without allocating.
pub fn utf16_units(s: &str) -> usize {
    s.encode_utf16().count()
}

/// The credential rule (R1): at most 19 UTF-16 units, no NUL/CR/LF. Empty is allowed only when `allow_empty`.
fn check_text(s: &str, field: Field, allow_empty: bool) -> Result<(), Invalid> {
    if (!allow_empty && s.is_empty()) || utf16_units(s) > NAME_MAX_UNITS
        || s.chars().any(|c| matches!(c, '\0' | '\r' | '\n'))
    {
        return Err(Invalid::new(field, InvalidKind::FieldChars));
    }
    Ok(())
}

pub fn validate_name(s: &str) -> Result<(), Invalid> {
    check_text(s, Field::Name, false)
}

pub fn validate_password(s: &str) -> Result<(), Invalid> {
    check_text(s, Field::Password, true)
}

pub fn validate_notes(s: &str) -> Result<(), Invalid> {
    if s.len() > NOTES_MAX_BYTES || s.contains('\0') {
        return Err(Invalid::new(Field::Notes, InvalidKind::FieldChars));
    }
    Ok(())
}

fn int_field(value: Option<&serde_json::Value>, field: Field) -> Result<Option<i64>, Invalid> {
    let Some(value) = value else { return Ok(None) };
    let n = match value {
        serde_json::Value::Number(n) => n.as_i64(),
        serde_json::Value::String(s) => s.trim().parse::<i64>().ok(),
        serde_json::Value::Null => None,
        _ => None,
    };
    n.map(Some).ok_or(Invalid::new(field, InvalidKind::Range))
}

fn bool_field(value: Option<&serde_json::Value>) -> bool {
    value.and_then(serde_json::Value::as_bool).unwrap_or(false)
}

/// Validate the sheet's `rules` object into [`CreateRules`] (R1 ranges and R5 presets; no I/O).
///
/// Missing numeric fields take the documented defaults (mode MR5, Bo1, no list, TCG pool, 8000/5/1, 180 s); a
/// present field outside its range is rejected, never clamped.
pub fn validate(rules: &serde_json::Value) -> Result<CreateRules, Invalid> {
    let mode = rules.get("mode").and_then(serde_json::Value::as_str).unwrap_or("mr5");
    let preset = RulePreset::parse(mode).ok_or(Invalid::new(Field::Mode, InvalidKind::Choice))?;
    let pool = match rules.get("pool").and_then(serde_json::Value::as_str) {
        None => Pool::Tcg,
        Some(token) => Pool::parse(token).ok_or(Invalid::new(Field::Pool, InvalidKind::Choice))?,
    };
    let best_of = int_field(rules.get("best_of"), Field::BestOf)?.unwrap_or(1);
    if !BEST_OF.contains(&best_of) {
        return Err(Invalid::new(Field::BestOf, InvalidKind::Choice));
    }
    let lp = int_field(rules.get("lp"), Field::Lp)?.unwrap_or(8000);
    if !(LP_MIN..=LP_MAX).contains(&lp) {
        return Err(Invalid::new(Field::Lp, InvalidKind::Range));
    }
    let hand = int_field(rules.get("hand"), Field::Hand)?.unwrap_or(i64::from(preset.hand()));
    if !(HAND_MIN..=HAND_MAX).contains(&hand) {
        return Err(Invalid::new(Field::Hand, InvalidKind::Range));
    }
    let draw = int_field(rules.get("draw"), Field::Draw)?.unwrap_or(1);
    if !(DRAW_MIN..=DRAW_MAX).contains(&draw) {
        return Err(Invalid::new(Field::Draw, InvalidKind::Range));
    }
    let time = int_field(rules.get("time_limit"), Field::TimeLimit)?.unwrap_or(180);
    if !(TIME_MIN..=TIME_MAX).contains(&time) {
        return Err(Invalid::new(Field::TimeLimit, InvalidKind::Range));
    }
    let lflist = int_field(rules.get("lflist"), Field::Lflist)?.unwrap_or(0);
    if !(0..=i64::from(u32::MAX)).contains(&lflist) {
        return Err(Invalid::new(Field::Lflist, InvalidKind::Range));
    }
    // Special modes apply EDOPro's preset; the two master-rule toggles do not reach the wire (R5).
    let master = preset.master_rule();
    Ok(CreateRules {
        preset,
        best_of: best_of as u8,
        lflist: lflist as u32,
        pool,
        tcg_rulings: master && bool_field(rules.get("tcg_rulings")),
        no_shuffle: master && bool_field(rules.get("no_shuffle")),
        no_check_content: bool_field(rules.get("no_check_content")),
        no_check_size: bool_field(rules.get("no_check_size")),
        lp: lp as u32,
        hand: hand as u8,
        draw: draw as u8,
        time_limit: time as u16,
    })
}

/// The parts of a create request the sheet sends that are not rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Credentials {
    pub name: String,
    pub password: String,
    pub notes: String,
}

/// Validate the credential fields in the sheet's order (R1). `Ok` only when all three can be carried losslessly.
pub fn validate_credentials(name: &str, password: &str, notes: &str) -> Result<Credentials, Invalid> {
    validate_name(name)?;
    validate_password(password)?;
    validate_notes(notes)?;
    Ok(Credentials { name: name.to_string(), password: password.into(), notes: notes.into() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::rule_mode;
    use crate::RuleMode;

    #[test]
    fn every_offered_preset_round_trips_to_its_own_mode() {
        for token in ["mr1", "mr2", "mr3", "mr4", "mr5", "speed", "rush", "goat"] {
            let preset = RulePreset::parse(token).unwrap();
            let mut rules = CreateRules {
                preset,
                best_of: 1,
                lflist: 0,
                pool: Pool::Tcg,
                tcg_rulings: false,
                no_shuffle: false,
                no_check_content: false,
                no_check_size: false,
                lp: 8000,
                hand: preset.hand(),
                draw: 1,
                time_limit: 180,
            };
            let mode = rule_mode(rules.flags(), rules.forbidden());
            match preset {
                RulePreset::Mr1 | RulePreset::Mr2 | RulePreset::Mr3 | RulePreset::Mr4 | RulePreset::Mr5 => {
                    let n = token[2..].parse::<u8>().unwrap();
                    assert_eq!(mode, RuleMode::Master(n), "{token}");
                    // The two master-rule toggles keep the mode.
                    rules.tcg_rulings = true;
                    rules.no_shuffle = true;
                    assert_eq!(rule_mode(rules.flags(), rules.forbidden()), RuleMode::Master(n), "{token} + toggles");
                }
                RulePreset::Speed => assert_eq!(mode, RuleMode::Speed),
                RulePreset::Rush => assert_eq!(mode, RuleMode::Rush),
                RulePreset::Goat => assert_eq!(mode, RuleMode::Goat),
            }
            assert_ne!(mode, RuleMode::Custom, "{token} must never read Custom");
        }
    }

    #[test]
    fn special_modes_ignore_the_master_rule_toggles() {
        let rules = |mode: &str| validate(&serde_json::json!({
            "mode": mode, "tcg_rulings": true, "no_shuffle": true, "hand": 4
        })).unwrap();
        for token in ["speed", "rush", "goat"] {
            let r = rules(token);
            assert!(!r.tcg_rulings && !r.no_shuffle, "{token}");
            assert_eq!(r.flags(), RulePreset::parse(token).unwrap().flags(), "{token}");
        }
        let mr5 = rules("mr5");
        assert!(mr5.tcg_rulings && mr5.no_shuffle);
        assert_ne!(mr5.flags(), RulePreset::Mr5.flags());
    }

    #[test]
    fn numeric_ranges_are_rejected_not_clamped() {
        let base = serde_json::json!({
            "mode": "mr5", "best_of": 1, "lflist": 0, "pool": "tcg", "lp": 8000,
            "hand": 5, "draw": 1, "time_limit": 180
        });
        let with = |key: &str, value: serde_json::Value| {
            let mut v = base.clone();
            v[key] = value;
            validate(&v)
        };
        for (key, bad, field) in [
            ("lp", 0, Field::Lp),
            ("lp", 100_000, Field::Lp),
            ("hand", 0, Field::Hand),
            ("hand", 21, Field::Hand),
            ("draw", -1, Field::Draw),
            ("draw", 11, Field::Draw),
            ("time_limit", 3601, Field::TimeLimit),
            ("time_limit", -1, Field::TimeLimit),
            ("best_of", 5, Field::BestOf),
            ("best_of", 2, Field::BestOf),
        ] {
            let err = with(key, serde_json::json!(bad)).unwrap_err();
            assert_eq!(err.field, field, "{key}={bad}");
        }
        assert_eq!(with("lp", serde_json::json!(1)).unwrap().lp, 1);
        assert_eq!(with("hand", serde_json::json!(20)).unwrap().hand, 20);
        assert_eq!(with("draw", serde_json::json!(10)).unwrap().draw, 10);
        assert_eq!(with("time_limit", serde_json::json!(3600)).unwrap().time_limit, 3600);
        assert_eq!(with("time_limit", serde_json::json!(0)).unwrap().time_limit, 0);
        assert!(with("mode", serde_json::json!("custom")).is_err());
        assert!(with("pool", serde_json::json!("prerelease")).is_err());
        assert!(with("lflist", serde_json::json!(-1)).is_err());
    }

    #[test]
    fn credentials_are_carried_losslessly() {
        assert!(validate_name("Kai").is_ok());
        assert!(validate_name(&"a".repeat(19)).is_ok());
        assert!(validate_name(&"a".repeat(20)).is_err());
        // A supplementary character is two UTF-16 units: nine of them (18) fit, ten (20) do not.
        assert!(validate_name(&"😀".repeat(9)).is_ok());
        assert!(validate_name(&"😀".repeat(10)).is_err());
        assert!(validate_name("a\nb").is_err());
        assert!(validate_name("a\0b").is_err());
        assert!(validate_name("").is_err());
        assert!(validate_password("").is_ok());
        assert!(validate_password(&"a".repeat(19)).is_ok());
        assert!(validate_password("a\rb").is_err());
        assert!(validate_notes(&"n".repeat(199)).is_ok());
        assert!(validate_notes(&"n".repeat(200)).is_err());
        // 199 bytes of four-byte characters need 49 of them (196 bytes); 50 do not fit.
        assert!(validate_notes(&"😀".repeat(49)).is_ok());
        assert!(validate_notes(&"😀".repeat(50)).is_err());
        assert!(validate_notes("a\0").is_err());
    }

    #[test]
    fn no_check_size_uses_edopros_box_values() {
        let rules = validate(&serde_json::json!({"mode": "mr5", "no_check_size": true})).unwrap();
        let sizes = rules.sizes();
        assert_eq!((sizes.main_min, sizes.main_max), (0, 999));
        assert_eq!((sizes.extra_min, sizes.extra_max), (0, 999));
        assert_eq!((sizes.side_min, sizes.side_max), (0, 999));
        assert_eq!(Sizes::SPEED, Sizes { main_min: 20, main_max: 30, extra_min: 0, extra_max: 6, side_min: 0, side_max: 6 });
        assert_eq!(Sizes::GOAT.extra_max, 999);
    }

    #[test]
    fn pool_buttons_map_to_edopros_rule_field() {
        assert_eq!([Pool::Ocg, Pool::Tcg, Pool::Both, Pool::Any].map(Pool::rule), [0, 1, 2, 4]);
    }
}
