//! R5/R11 fixtures: the create rules against EDOPro's own presets, read independently of the implementation.
//!
//! The numbers are copied from `../edopro/gframe/menu_handler.cpp:975-1009`,
//! `gframe/ocgapi_constants.h:411-428` and `gframe/duelclient.cpp:215-266`, so a drift in either side fails here.

use decklight_rooms::create::{
    validate, validate_credentials, CreateRules, Field, InvalidKind, Pool, RulePreset, Sizes,
};
use decklight_rooms::words::{
    DUEL_1ST_TURN_DRAW, DUEL_3_COLUMNS_FIELD, DUEL_DRAW_UNTIL_5, DUEL_EXTRA_DECK_RITUAL,
    DUEL_INVERTED_QUICK_PRIORITY, DUEL_NO_HAND_LIMIT, DUEL_NO_MAIN_PHASE_2, DUEL_NO_STANDBY_PHASE,
    DUEL_TCG_SEGOC_NONPUBLIC, DUEL_TRAP_MONSTERS_NOT_USE_ZONE, DUEL_TRIGGER_ONLY_IN_LOCATION,
    DUEL_UNLIMITED_SUMMONS,
};
use decklight_rooms::{rule_mode, RuleMode};

fn preset(token: &str) -> CreateRules {
    validate(&serde_json::json!({
        "mode": token, "best_of": 1, "lflist": 0, "pool": "tcg", "lp": 8000,
        "draw": 1, "time_limit": 180,
        "tcg_rulings": false, "no_shuffle": false,
        "no_check_content": false, "no_check_size": false,
    }))
    .unwrap()
}

#[test]
fn every_preset_matches_edopros_own_values() {
    // menu_handler.cpp CHECK(MR): DUEL_MODE_MRn, DUEL_MODE_MRn_FORB, OCG sizes, hand 5.
    for mr in 1..=5u8 {
        let rules = preset(&format!("mr{mr}"));
        let flags = rules.flags();
        assert_eq!(rules.forbidden(), mr_forbidden(mr));
        assert_eq!((rules.hand, rules.sizes()), (5, Sizes::OCG));
        assert_eq!(rule_mode(flags, rules.forbidden()), RuleMode::Master(mr));
    }
    // Speed: three columns, no main 2, trap monsters, trigger location; 20-30/0-6/0-6; hand 4.
    let speed = preset("speed");
    assert_eq!(
        speed.flags(),
        DUEL_3_COLUMNS_FIELD | DUEL_NO_MAIN_PHASE_2 | DUEL_TRAP_MONSTERS_NOT_USE_ZONE | DUEL_TRIGGER_ONLY_IN_LOCATION
    );
    assert_eq!((speed.hand, speed.sizes()), (4, Sizes::SPEED));
    assert_eq!(rule_mode(speed.flags(), speed.forbidden()), RuleMode::Speed);
    // Rush: the speed field plus draw/priority/hand/summon changes and extra-deck rituals; regular sizes; hand 4.
    let rush = preset("rush");
    assert_eq!(
        rush.flags(),
        DUEL_3_COLUMNS_FIELD
            | DUEL_NO_MAIN_PHASE_2
            | DUEL_NO_STANDBY_PHASE
            | DUEL_1ST_TURN_DRAW
            | DUEL_DRAW_UNTIL_5
            | DUEL_INVERTED_QUICK_PRIORITY
            | DUEL_NO_HAND_LIMIT            | DUEL_UNLIMITED_SUMMONS
            | DUEL_TRAP_MONSTERS_NOT_USE_ZONE
            | DUEL_TRIGGER_ONLY_IN_LOCATION
            | DUEL_EXTRA_DECK_RITUAL
    );
    assert_eq!((rush.hand, rush.sizes()), (4, Sizes::OCG));
    assert_eq!(rule_mode(rush.flags(), rush.forbidden()), RuleMode::Rush);
    // GOAT: MR1 plus its TCG flags, MR1 forbidden types, 40-60/0-999/0-15, hand 5.
    let goat = preset("goat");
    assert_eq!(goat.forbidden(), mr_forbidden(1));
    assert_eq!((goat.hand, goat.sizes()), (5, Sizes::GOAT));
    assert_eq!(rule_mode(goat.flags(), goat.forbidden()), RuleMode::Goat);
    assert_ne!(goat.flags() & DUEL_TCG_SEGOC_NONPUBLIC, 0);
}

/// `ocgapi_constants.h:424-428`, written again so the fixture does not import the implementation's value.
fn mr_forbidden(mr: u8) -> u32 {
    const TYPE_XYZ: u32 = 0x0080_0000;
    const TYPE_PENDULUM: u32 = 0x0100_0000;
    const TYPE_LINK: u32 = 0x0400_0000;
    match mr {
        1 => TYPE_XYZ | TYPE_PENDULUM | TYPE_LINK,
        2 => TYPE_PENDULUM | TYPE_LINK,
        3 => TYPE_LINK,
        _ => 0,
    }
}

#[test]
fn master_rule_overrides_stay_inside_their_mode_and_special_modes_ignore_them() {
    let with = |extra: serde_json::Value| {
        let mut v = serde_json::json!({"mode": "mr5", "lp": 8000, "hand": 5, "draw": 1, "time_limit": 0});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        validate(&v).unwrap()
    };
    let tcg = with(serde_json::json!({"tcg_rulings": true}));
    assert_ne!(tcg.flags() & DUEL_TCG_SEGOC_NONPUBLIC, 0);
    assert_eq!(rule_mode(tcg.flags(), tcg.forbidden()), RuleMode::Master(5));
    let shuffle = with(serde_json::json!({"no_shuffle": true}));
    assert_ne!(shuffle.flags() & 0x10, 0);
    let both = with(serde_json::json!({"tcg_rulings": true, "no_shuffle": true}));
    assert_eq!(rule_mode(both.flags(), both.forbidden()), RuleMode::Master(5));
    // On GOAT/Rush/Speed the preset wins; the room never becomes Custom.
    for token in ["goat", "rush", "speed"] {
        let rules = validate(&serde_json::json!({
            "mode": token, "tcg_rulings": true, "no_shuffle": true
        }))
        .unwrap();
        assert_eq!(rules.flags(), RulePreset::parse(token).unwrap().flags(), "{token}");
        assert_ne!(rule_mode(rules.flags(), rules.forbidden()), RuleMode::Custom, "{token}");
    }
}

#[test]
fn pools_are_the_four_offered_buttons_at_edopros_indexes() {
    assert_eq!([Pool::Ocg, Pool::Tcg, Pool::Both, Pool::Any].map(Pool::rule), [0, 1, 2, 4]);
    for (token, rule) in [("ocg", 0), ("tcg", 1), ("both", 2), ("any", 4)] {
        let rules = validate(&serde_json::json!({"pool": token})).unwrap();
        assert_eq!(rules.allowed_cards(), rule, "{token}");
    }
    assert_eq!(validate(&serde_json::json!({"pool": "prerelease"})).unwrap_err().field, Field::Pool);
}

#[test]
fn no_check_size_is_edopros_0_to_999_box() {
    let rules = validate(&serde_json::json!({"mode": "mr5", "no_check_size": true})).unwrap();
    assert_eq!(rules.sizes(), Sizes { main_min: 0, main_max: 999, extra_min: 0, extra_max: 999, side_min: 0, side_max: 999 });
    let normal = validate(&serde_json::json!({"mode": "mr5", "no_check_size": false})).unwrap();
    assert_eq!(normal.sizes(), Sizes::OCG);
}

#[test]
fn preview_rows_carry_the_chosen_rules_and_one_host_seat() {
    let rules = validate(&serde_json::json!({
        "mode": "mr5", "pool": "tcg", "best_of": 3, "lflist": 390338427, "lp": 4000,
        "hand": 6, "draw": 2, "time_limit": 300, "no_check_content": true
    }))
    .unwrap();
    let raw = rules.preview(0, "Kai", true);
    assert_eq!((raw.rule, raw.best_of, raw.banlist_hash), (1, 3, 390338427));
    assert_eq!((raw.start_lp, raw.start_hand, raw.draw_count, raw.time_limit), (4000, 6, 2, 300));
    assert!(raw.no_check && raw.needpass && raw.users.len() == 1 && raw.users[0].pos == 0);
    assert_eq!(raw.users[0].name, "Kai");
}

#[test]
fn credentials_are_rejected_with_the_field_named() {
    let long = "a".repeat(20);
    let err = validate_credentials(&long, "", "").unwrap_err();
    assert_eq!((err.field, err.kind), (Field::Name, InvalidKind::FieldChars));
    let err = validate_credentials("Kai", "p\nw", "").unwrap_err();
    assert_eq!(err.field, Field::Password);
    let err = validate_credentials("Kai", "", &"n".repeat(200)).unwrap_err();
    assert_eq!(err.field, Field::Notes);
    let ok = validate_credentials(&"😀".repeat(9), "", &"note").unwrap();
    assert_eq!(ok.name, "😀".repeat(9));
}

#[test]
fn numeric_limits_match_the_product_ranges() {
    for (key, bad) in [("lp", 0), ("lp", 100_000), ("hand", 0), ("hand", 21), ("draw", 11), ("time_limit", 3601)] {
        let err = validate(&serde_json::json!({ key: bad })).unwrap_err();
        assert_eq!(err.kind, InvalidKind::Range, "{key}={bad}");
    }
    for good in [
        serde_json::json!({"lp": 1, "hand": 1, "draw": 0, "time_limit": 0}),
        serde_json::json!({"lp": 99_999, "hand": 20, "draw": 10, "time_limit": 3600}),
    ] {
        assert!(validate(&good).is_ok());
    }
    assert!(validate(&serde_json::json!({"best_of": 3})).is_ok());
    assert!(validate(&serde_json::json!({"best_of": 5})).is_err());
}
