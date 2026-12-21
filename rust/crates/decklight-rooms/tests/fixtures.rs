//! G1/G2 fixtures: the recorded `/api/getrooms` snapshots and the banlist oracle.
//!
//! The snapshots are scrubbed copies of `data/cache/online-rooms/*-getrooms.json` (2026-12-11): every
//! `users[].name` is `p<N>` and every `roomnotes` is `""` or `note<N>`; every other value is verbatim. The TCG
//! lflist is a verbatim copy of `data/cache/lflists/0TCG.lflist.conf` (EDOPro's "2026.10 TCG" list). See
//! `tests/fixtures/README.md` for the exact derivation.

use std::collections::BTreeSet;
use std::path::PathBuf;

use decklight_rooms::{
    is_normal_room, joinability, lflist_hash, parse_getrooms, parse_lflist, rule_mode, to_summary, Banlist,
    BanlistInfo, Capabilities, Deck, JoinKind, KnownBanlists, Msg, RawRoom, RawUser, RuleMode,
};
use serde_json::Value;

const TCG_LFLIST: &str = include_str!("../../../../config/app/lflists/0TCG.lflist.conf");

fn fixture(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn base_room() -> RawRoom {
    RawRoom {
        roomid: 42,
        roomname: String::new(),
        roomnotes: "note".into(),
        needpass: false,
        istart: "waiting".into(),
        roommode: 0,
        team1: 1,
        team2: 1,
        best_of: 1,
        duel_flag: decklight_rooms::words::DUEL_MODE_MR5,
        forbidden_types: 0,
        extra_rules: 0,
        start_lp: 8000,
        start_hand: 5,
        draw_count: 1,
        time_limit: 0,
        rule: 0,
        no_check: false,
        no_shuffle: false,
        banlist_hash: 0,
        main_min: 40,
        main_max: 60,
        extra_min: 0,
        extra_max: 15,
        side_min: 0,
        side_max: 15,
        users: vec![RawUser {
            pos: 0,
            name: "p0".into(),
        }],
    }
}

fn msg_keys(msgs: &[Msg]) -> Vec<String> {
    msgs.iter().map(|m| m.msg.clone()).collect()
}

fn has(msg: &Msg, key: &str) -> bool {
    msg.msg == key
}

#[test]
fn parses_the_recorded_snapshots_and_keeps_the_json_types() {
    let parsed = parse_getrooms(&fixture("eu-comp-getrooms.json")).unwrap();
    assert!(parsed.skipped.is_empty(), "{:?}", parsed.skipped);
    let rooms = parsed.rooms;
    assert_eq!(rooms.len(), 76);
    // Types the parser insists on (the whole snapshot parses, so every room has them):
    // roomid a JSON number, istart a string, needpass/no_check/no_shuffle booleans, duel_flag a u64,
    // users[] {pos: number, name: string}.
    assert!(rooms.iter().all(|r| r.roomid > 0));
    assert!(rooms
        .iter()
        .all(|r| r.istart == "start" || r.istart == "waiting"));
    assert_eq!(rooms.iter().filter(|r| r.istart == "start").count(), 66);
    assert_eq!(rooms.iter().filter(|r| r.istart == "waiting").count(), 10);
    assert!(rooms.iter().all(|r| r.team1 == 1 && r.team2 == 1));
    assert!(rooms.iter().all(|r| r.start_lp == 8000));
    assert_eq!(
        rooms.iter().filter(|r| r.duel_flag == 190_464).count(),
        61
    );
    assert_eq!(
        rooms
            .iter()
            .filter(|r| r.duel_flag == 0x1_0002_e800)
            .count(),
        13
    );
    // Banlist hashes: the 2026.10 TCG list dominates, 0 is "no list".
    assert_eq!(
        rooms
            .iter()
            .filter(|r| r.banlist_hash == 390_338_427)
            .count(),
        60
    );
    assert_eq!(rooms.iter().filter(|r| r.banlist_hash == 0).count(), 4);
    // Every room has users, and a name is a string.
    assert!(rooms.iter().all(|r| !r.users.is_empty()));

    let casual = parse_getrooms(&fixture("eu-casual-getrooms.json")).unwrap();
    assert!(casual.skipped.is_empty(), "{:?}", casual.skipped);
    assert_eq!(casual.rooms.len(), 66);
    assert_eq!(
        parse_getrooms(&fixture("us-casual-getrooms.json"))
            .unwrap()
            .rooms
            .len(),
        5
    );
    assert_eq!(
        parse_getrooms(&fixture("us-comp-getrooms.json"))
            .unwrap()
            .rooms
            .len(),
        3
    );
    let asia = parse_getrooms(&fixture("asia-getrooms.json")).unwrap();
    assert_eq!(asia.listed, 0);
    assert!(asia.rooms.is_empty());
}

#[test]
fn the_fixtures_are_scrubbed() {
    for name in [
        "eu-comp-getrooms.json",
        "eu-casual-getrooms.json",
        "us-casual-getrooms.json",
        "us-comp-getrooms.json",
        "asia-getrooms.json",
    ] {
        let body: Value = serde_json::from_slice(&fixture(name)).unwrap();
        for (index, room) in body["rooms"].as_array().unwrap().iter().enumerate() {
            let notes = room["roomnotes"].as_str().unwrap();
            assert!(
                notes.is_empty() || notes == format!("note{index}"),
                "{name}: room {index} notes {notes:?}"
            );
            for (position, user) in room["users"].as_array().unwrap().iter().enumerate() {
                assert_eq!(user["name"].as_str().unwrap(), format!("p{position}"));
            }
        }
    }
}

#[test]
fn empty_malformed_and_oversized_bodies_are_errors_with_a_reason() {
    assert!(parse_getrooms(b"").unwrap_err().reason.contains("empty"));
    let empty = parse_getrooms(br#"{"rooms":[]}"#).unwrap();
    assert_eq!(empty.listed, 0);
    assert!(empty.rooms.is_empty());
    // Malformed structure is a list error; a well-formed room missing a required field is one skipped room.
    let malformed = parse_getrooms(br#"{"rooms":[{"roomid":1}"#).unwrap_err();
    assert!(malformed.reason.contains("malformed"), "{}", malformed.reason);
    let skipped = parse_getrooms(br#"{"rooms":[{"roomid":1}]}"#).unwrap();
    assert_eq!(skipped.listed, 1);
    assert!(skipped.rooms.is_empty());
    assert_eq!(skipped.unreadable(), 1);
    assert_eq!(skipped.skipped[0].category, "missing");
    let oversized = vec![b' '; decklight_rooms::MAX_BODY_BYTES + 1];
    let error = parse_getrooms(&oversized).unwrap_err();
    assert!(error.reason.contains("cap"), "{}", error.reason);
}

/// The acceptance check for the 16:33 body: every saved body reads with no skipped room (it also covers the raw
/// `g5/*.body` captures; data/ is present on the laptop and this test skips cleanly where it is not).
#[test]
fn every_saved_body_parses_with_no_unreadable_room() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../data/cache/online-rooms");
    if !root.is_dir() {
        return;
    }
    let mut checked = 0;
    let mut names: Vec<PathBuf> = Vec::new();
    for dir in ["live", "g5"] {
        if let Ok(entries) = std::fs::read_dir(root.join(dir)) {
            for entry in entries.flatten() {
                names.push(entry.path());
            }
        }
    }
    if let Ok(entries) = std::fs::read_dir(&root) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name.ends_with("-getrooms.json") {
                names.push(path);
            }
        }
    }
    for path in names {
        let body = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let parsed = parse_getrooms(&body).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(
            parsed.skipped.is_empty(),
            "{}: {} unreadable {:?}",
            path.display(),
            parsed.unreadable(),
            parsed.skipped
        );
        checked += 1;
    }
    assert!(checked > 0, "no saved bodies under {}", root.display());
}

#[test]
fn rule_words_table() {
    use decklight_rooms::words::{
        DUEL_MODE_GOAT, DUEL_MODE_MR1, DUEL_MODE_MR1_FORB, DUEL_MODE_MR2, DUEL_MODE_MR2_FORB,
        DUEL_MODE_MR3, DUEL_MODE_MR3_FORB, DUEL_MODE_MR4, DUEL_MODE_MR5, DUEL_MODE_RUSH,
        DUEL_MODE_SPEED, DUEL_PSEUDO_SHUFFLE, DUEL_RELAY, DUEL_TCG_SEGOC_NONPUBLIC,
    };
    // (flag, forbidden, expected mode, expected word keys in order excluding pool)
    let cases = [
        (DUEL_MODE_MR1, DUEL_MODE_MR1_FORB, RuleMode::Master(1), vec!["online.rule.mr1"]),
        (DUEL_MODE_MR2, DUEL_MODE_MR2_FORB, RuleMode::Master(2), vec!["online.rule.mr2"]),
        (DUEL_MODE_MR3, DUEL_MODE_MR3_FORB, RuleMode::Master(3), vec!["online.rule.mr3"]),
        (DUEL_MODE_MR4, 0, RuleMode::Master(4), vec!["online.rule.mr4"]),
        (DUEL_MODE_MR5, 0, RuleMode::Master(5), vec!["online.rule.mr5"]),
        // A MR5 flag with a non-empty forbidden mask is not an exact MR in EDOPro's lobby.
        (DUEL_MODE_MR5, 1, RuleMode::Custom, vec!["online.rule.custom"]),
        (DUEL_MODE_GOAT, 0, RuleMode::Goat, vec!["online.rule.goat"]),
        (DUEL_MODE_RUSH, 0, RuleMode::Rush, vec!["online.rule.rush"]),
        (DUEL_MODE_SPEED, 0, RuleMode::Speed, vec!["online.rule.speed"]),
        (
            DUEL_MODE_MR5 | DUEL_RELAY,
            0,
            RuleMode::Master(5),
            vec!["online.rule.mr5", "online.rule.relay"],
        ),
        (
            DUEL_MODE_MR5 | DUEL_TCG_SEGOC_NONPUBLIC,
            0,
            RuleMode::Master(5),
            vec!["online.rule.tcg", "online.rule.mr5"],
        ),
        (
            DUEL_MODE_MR5 | DUEL_PSEUDO_SHUFFLE,
            0,
            RuleMode::Master(5),
            vec!["online.rule.mr5", "online.rule.pool.ocg", "online.rule.no_shuffle"],
        ),
        // A flag set EDOPro's lobby does not recognise (measured in the snapshot: 131584).
        (131_584, 0, RuleMode::Custom, vec!["online.rule.custom"]),
    ];
    for (flag, forbidden, mode, expected) in cases {
        let mut room = base_room();
        room.duel_flag = flag;
        room.forbidden_types = forbidden;
        assert_eq!(rule_mode(flag, forbidden), mode, "flag {flag:#x}");
        let words = msg_keys(&decklight_rooms::rule_words(&room));
        let prefix: Vec<String> = words.iter().take(expected.len()).cloned().collect();
        let expected: Vec<String> = expected.into_iter().map(String::from).collect();
        assert_eq!(prefix, expected, "flag {flag:#x} words {words:?}");
        assert!(words.contains(&"online.rule.pool.ocg".to_string()));
    }

    // The card pool comes from `rule`, not from the flags.
    let mut room = base_room();
    room.rule = 2;
    assert!(msg_keys(&decklight_rooms::rule_words(&room)).contains(&"online.rule.pool.ocg_tcg".to_string()));
    room.rule = 9;
    let words = decklight_rooms::rule_words(&room);
    assert!(has(
        words.iter().find(|m| m.msg == "online.rule.pool.unknown").unwrap(),
        "online.rule.pool.unknown"
    ));
    assert_eq!(
        words
            .iter()
            .find(|m| m.msg == "online.rule.pool.unknown")
            .unwrap()
            .args["n"]
            .as_str(),
        Some("9")
    );

    // Non-default LP, hand, draw and best-of become words.
    let mut room = base_room();
    room.start_lp = 4000;
    room.start_hand = 4;
    room.draw_count = 2;
    room.best_of = 3;
    let keys = msg_keys(&decklight_rooms::rule_words(&room));
    for key in [
        "online.rule.lp",
        "online.rule.hand",
        "online.rule.draw",
        "online.rule.best_of",
    ] {
        assert!(keys.contains(&key.to_string()), "{keys:?}");
    }
}

#[test]
fn normal_room_predicate_and_chip() {
    let mut room = base_room();
    assert!(is_normal_room(&room));
    assert!(msg_keys(&decklight_rooms::rule_words(&room)).contains(&"online.rule.normal".to_string()));

    let deviations: [fn(&mut RawRoom); 8] = [
        |r| r.no_check = true,
        |r| r.no_shuffle = true,
        |r| r.start_lp = 4000,
        |r| r.start_hand = 4,
        |r| r.draw_count = 2,
        |r| r.main_max = 61,
        |r| r.extra_min = 1,
        // Not master rule 5.
        |r| r.duel_flag = decklight_rooms::words::DUEL_MODE_MR4,
    ];
    for deviate in deviations {
        let mut changed = room.clone();
        deviate(&mut changed);
        assert!(!is_normal_room(&changed), "{changed:?}");
        assert!(!msg_keys(&decklight_rooms::rule_words(&changed))
            .contains(&"online.rule.normal".to_string()));
    }
    // Pseudo-shuffle counts as no-shuffle (server_lobby.cpp:238).
    room.duel_flag |= decklight_rooms::words::DUEL_PSEUDO_SHUFFLE;
    assert!(!is_normal_room(&room));
}

#[test]
fn joinability_refusals_name_the_fact() {
    let caps = Capabilities::default();
    let known = KnownBanlists::default();

    let cases: [(&str, fn(&mut RawRoom), &str); 7] = [
        ("tag", |r| r.team2 = 2, "online.why.tag"),
        ("relay", |r| r.duel_flag |= decklight_rooms::words::DUEL_RELAY, "online.why.relay"),
        ("started", |r| r.istart = "start".into(), "online.why.started"),
        ("unknown state", |r| r.istart = "paused".into(), "online.why.state_unknown"),
        ("two users", |r| r.users.push(RawUser { pos: 1, name: "p1".into() }), "online.why.room_changed"),
        ("pool 9", |r| r.rule = 9, "online.why.pool"),
        (
            "custom flags",
            |r| r.duel_flag = 131_584,
            "online.why.custom",
        ),
    ];
    for (name, change, key) in cases {
        let mut room = base_room();
        change(&mut room);
        let join = joinability(&room, &caps, &known, None);
        assert_eq!(join.kind, JoinKind::Refused, "{name}");
        assert_eq!(join.why.as_ref().unwrap().msg, key, "{name}");
    }

    // Capabilities narrower than the room refuse by name.
    let mut room = base_room();
    let narrow = Capabilities {
        master_rules: vec![],
        ..Capabilities::default()
    };
    let join = joinability(&room, &narrow, &known, None);
    assert_eq!(join.why.as_ref().unwrap().msg, "online.why.master_rule");
    assert_eq!(join.why.as_ref().unwrap().args["n"].as_str(), Some("5"));

    room.duel_flag = decklight_rooms::words::DUEL_MODE_GOAT;
    let no_special = Capabilities {
        special_modes: vec![],
        ..Capabilities::default()
    };
    let join = joinability(&room, &no_special, &known, None);
    assert_eq!(join.why.as_ref().unwrap().msg, "online.why.mode");
    assert_eq!(
        join.why.as_ref().unwrap().args["mode"].as_str(),
        Some("GOAT")
    );

    let mut room = base_room();
    room.best_of = 3;
    let no_siding = Capabilities {
        match_siding: false,
        ..Capabilities::default()
    };
    let join = joinability(&room, &no_siding, &known, None);
    assert_eq!(join.why.as_ref().unwrap().msg, "online.why.match");
}

#[test]
fn joinability_accepts_with_the_right_banlist_chip() {
    let caps = Capabilities::default();
    let known = KnownBanlists::new(vec![Banlist {
        id: None,
        name: "2026.10 TCG".into(),
        hash: 390_338_427,
        whitelist: false,
        content: [(1, 1), (2, 0)].into_iter().collect(),
    }]);

    // Hash 0 is EDOPro's N/A list: no banlist chip.
    let room = base_room();
    let join = joinability(&room, &caps, &known, None);
    assert_eq!(join.kind, JoinKind::Joinable);
    assert_eq!(join.banlist, None);

    // An unknown non-zero hash is joinable with known=false and a note naming the EDOPro list, never a refusal.
    let mut room = base_room();
    room.banlist_hash = 123_456;
    let join = joinability(&room, &caps, &known, None);
    assert_eq!(join.kind, JoinKind::Joinable);
    assert_eq!(
        join.why.as_ref().unwrap().msg,
        "online.why.banlist_unknown"
    );
    assert_eq!(join.why.as_ref().unwrap().args["list"].as_str(), Some("0001e240"));
    assert_eq!(
        join.banlist,
        Some(BanlistInfo {
            known: false,
            name: None
        })
    );

    // A known list with no deck: the deck is checked after joining.
    let mut room = base_room();
    room.banlist_hash = 390_338_427;
    let join = joinability(&room, &caps, &known, None);
    assert_eq!(join.kind, JoinKind::AfterJoin);
    assert_eq!(join.why.as_ref().unwrap().msg, "online.why.banlist_after_join");
    assert_eq!(
        join.banlist,
        Some(BanlistInfo {
            known: true,
            name: Some("2026.10 TCG".into())
        })
    );

    // A legal deck is joinable.
    let legal = Deck {
        main: (0..40).map(|i| 1000 + i).collect(),
        ..Deck::default()
    };
    let join = joinability(&room, &caps, &known, Some(&legal));
    assert_eq!(join.kind, JoinKind::Joinable);

    // Two copies of a limited card is refused, naming the list.
    let mut illegal_main: Vec<u32> = (0..40).map(|i| 1000 + i).collect();
    illegal_main[0] = 1;
    illegal_main[1] = 1;
    let illegal = Deck {
        main: illegal_main,
        ..Deck::default()
    };
    let join = joinability(&room, &caps, &known, Some(&illegal));
    assert_eq!(join.kind, JoinKind::Refused);
    let why = join.why.unwrap();
    assert_eq!(why.msg, "online.why.banlist_illegal");
    assert_eq!(why.args["list"].as_str(), Some("2026.10 TCG"));
    assert_eq!(why.args["code"].as_str(), Some("1"));
}

#[test]
fn a_started_room_is_refused_for_starting_whatever_else_it_has() {
    // State wins over every other fact: the row is "In duel" and its why stays the started fact even when the
    // flags are custom and the deck is the wrong size (docs/briefs/ux6-contract.md, "Started rooms").
    let mut room = base_room();
    room.istart = "start".into();
    room.duel_flag = 131_584;
    room.rule = 9;
    room.users.push(RawUser {
        pos: 1,
        name: "p1".into(),
    });
    let deck = Deck {
        main: vec![1],
        ..Deck::default()
    };
    let join = joinability(
        &room,
        &Capabilities::default(),
        &KnownBanlists::default(),
        Some(&deck),
    );
    assert_eq!(join.kind, JoinKind::Refused);
    assert_eq!(join.why.as_ref().unwrap().msg, "online.why.started");
    let summary = to_summary(&room, join);
    assert_eq!(summary.state, decklight_rooms::RoomState::Started);
}

#[test]
fn deck_sizes_are_checked_against_the_room() {
    let mut room = base_room();
    room.main_min = 0;
    room.main_max = 39;
    let deck = Deck {
        main: (0..40).map(|i| 1000 + i).collect(),
        ..Deck::default()
    };
    let join = joinability(
        &room,
        &Capabilities::default(),
        &KnownBanlists::default(),
        Some(&deck),
    );
    assert_eq!(join.kind, JoinKind::Refused);
    let why = join.why.unwrap();
    assert_eq!(why.msg, "online.why.deck_size");
    assert_eq!(why.args["section"].as_str(), Some("main"));
    assert_eq!(why.args["current"].as_str(), Some("40"));
    assert_eq!(why.args["max"].as_str(), Some("39"));

    // The standard room accepts the same deck.
    let room = base_room();
    let join = joinability(
        &room,
        &Capabilities::default(),
        &KnownBanlists::default(),
        Some(&deck),
    );
    assert_eq!(join.kind, JoinKind::Joinable);
}

#[test]
fn to_summary_serializes_to_the_contract() {
    // A joinable row: one open seat, hash 0.
    let room = base_room();
    let join = joinability(
        &room,
        &Capabilities::default(),
        &KnownBanlists::default(),
        None,
    );
    let summary = to_summary(&room, join);
    let value = serde_json::to_value(&summary).unwrap();
    let object = value.as_object().unwrap();
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "banlist",
            "best_of",
            "fit",
            "host",
            "id",
            "join",
            "list",
            "master_rule",
            "needpass",
            "notes",
            "players",
            "rules",
            "seat",
            "size",
            "state"
        ]
    );
    assert_eq!(object["id"], 42);
    assert_eq!(object["host"], "p0");
    assert_eq!(object["notes"], "note");
    assert_eq!(object["state"], "waiting");
    assert_eq!(object["join"]["kind"], "joinable");
    assert!(object["join"]["why"].is_null());
    assert_eq!(object["best_of"], 1);
    assert_eq!(object["needpass"], false);
    assert!(object["rules"]
        .as_array()
        .unwrap()
        .iter()
        .all(|m| m["msg"].is_string() && m["args"].is_object()));

    // The host is the pos == 0 entry, not the array's first element (this room is refused for having two
    // seats; the summary still carries the host).
    let mut room = base_room();
    room.users = vec![
        RawUser {
            pos: 1,
            name: "p1".into(),
        },
        RawUser {
            pos: 0,
            name: "p0".into(),
        },
    ];
    let join = joinability(
        &room,
        &Capabilities::default(),
        &KnownBanlists::default(),
        None,
    );
    let summary = to_summary(&room, join);
    assert_eq!(summary.host.as_deref(), Some("p0"));
    assert_eq!(summary.join.kind, JoinKind::Refused);

    // Every recorded room builds a contract row; the host is always its pos == 0 user.
    let rooms = parse_getrooms(&fixture("eu-casual-getrooms.json"))
        .unwrap()
        .rooms;
    for raw in &rooms {
        let join = joinability(
            raw,
            &Capabilities::default(),
            &KnownBanlists::default(),
            None,
        );
        let summary = to_summary(raw, join);
        let expected = raw.users.iter().find(|u| u.pos == 0).map(|u| u.name.clone());
        assert_eq!(summary.host, expected);
        assert_eq!(summary.id, raw.roomid);
        assert_eq!(summary.players.len(), raw.users.len());
        serde_json::to_value(summary).unwrap();
    }
}

#[test]
fn lflist_hash_matches_the_measured_tcg_value() {
    let lists = parse_lflist(TCG_LFLIST).unwrap();
    assert_eq!(lists.len(), 1);
    assert_eq!(lists[0].name, "2026.10 TCG");
    // 390338427 is the live 2026.10 TCG hash (docs/plans/2026-12-11-online-rooms.md §3: used by 71 of 87 EU
    // rooms) and the value an independent Python port of deck_manager.cpp:80 computes over this same file.
    assert_eq!(lists[0].hash, 390_338_427);
    assert_eq!(lflist_hash(TCG_LFLIST), 390_338_427);
    assert_eq!(lists[0].content.get(&21_044_178), Some(&0));
}

#[test]
fn lflist_parses_every_shipped_entry_and_refuses_bad_counts() {
    // Every non-comment, non-header entry of the shipped file is in the map.
    let entries = TCG_LFLIST
        .lines()
        .filter(|line| {
            !line.is_empty() && !line.starts_with('#') && !line.starts_with('!')
        })
        .count();
    let lists = parse_lflist(TCG_LFLIST).unwrap();
    // Duplicate codes collapse, so the map is at most the entry count and not tiny.
    assert!(lists[0].content.len() <= entries);
    assert!(lists[0].content.len() > entries / 2);
    assert!(parse_lflist("!x\n10000000 5\n").is_err());
    assert!(parse_lflist("!x\n10000000 -27\n").is_err());
    assert!(parse_lflist("!x\n10000000 -26\n").is_ok());
}

// The eight lists EDOPro publishes (`config/app/lflists/*`, LFLists 038204fb), each hash measured against the live
// `/api/getrooms` values on 2026-12-12 (`docs/briefs/ol-lists.md`).
const SHIPPED_LISTS: [(&str, &str, u32); 8] = [
    ("0TCG.lflist.conf", "2026.10 TCG", 0x1744_177b),
    ("OCG.lflist.conf", "2026.10 OCG", 0x8b6a_ecda),
    ("GOAT.lflist.conf", "2005.4 GOAT", 0x6d9e_d1c5),
    ("Traditional.lflist.conf", "2026.10 Traditional", 0x4f29_59aa),
    ("World.lflist.conf", "2026.10 Worlds", 0xa7d8_71ba),
    ("Speed.lflist.conf", "2025.07 Speed Duel", 0x62a7_a1ad),
    ("Rush.lflist.conf", "2026.10.01 Rush Duel", 0xfbce_1174),
    ("Rush-Prerelease.lflist.conf", "2026.10.01 Rush Prereleases", 0xab58_423c),
];

fn shipped_list(name: &str) -> &'static str {
    match name {
        "0TCG.lflist.conf" => include_str!("../../../../config/app/lflists/0TCG.lflist.conf"),
        "OCG.lflist.conf" => include_str!("../../../../config/app/lflists/OCG.lflist.conf"),
        "GOAT.lflist.conf" => include_str!("../../../../config/app/lflists/GOAT.lflist.conf"),
        "Traditional.lflist.conf" => {
            include_str!("../../../../config/app/lflists/Traditional.lflist.conf")
        }
        "World.lflist.conf" => include_str!("../../../../config/app/lflists/World.lflist.conf"),
        "Speed.lflist.conf" => include_str!("../../../../config/app/lflists/Speed.lflist.conf"),
        "Rush.lflist.conf" => include_str!("../../../../config/app/lflists/Rush.lflist.conf"),
        "Rush-Prerelease.lflist.conf" => {
            include_str!("../../../../config/app/lflists/Rush-Prerelease.lflist.conf")
        }
        other => panic!("unknown shipped list {other}"),
    }
}

#[test]
fn every_shipped_list_parses_with_its_measured_hash() {
    let mut hashes = BTreeSet::new();
    let mut all = Vec::new();
    for (file, name, hash) in SHIPPED_LISTS {
        let lists = parse_lflist(shipped_list(file)).unwrap();
        assert_eq!(lists.len(), 1, "{file}");
        assert_eq!(lists[0].name, name, "{file}");
        assert_eq!(lists[0].hash, hash, "{file}");
        assert!(!lists[0].content.is_empty(), "{file}");
        assert!(hashes.insert(lists[0].hash), "{file}: duplicate hash {hash:#x}");
        all.push(lists.into_iter().next().unwrap());
    }
    assert_eq!(hashes.len(), 8);
    // Hash 0 is EDOPro's "N/A", never a shipped file.
    assert!(!hashes.contains(&0));

    // A room on the OCG list is checked against the OCG list, not only the TCG one: Amazoness Archer is forbidden
    // there, and the same deck is legal on the TCG list.
    let known = KnownBanlists::new(all);
    // Every shipped list is in the table and checks a deck: one copy over the first entry's limit breaks a
    // blacklist, and a code a whitelist does not name is illegal there.
    for list in known.lists() {
        let deck = if list.whitelist {
            Deck {
                main: vec![1000],
                ..Deck::default()
            }
        } else {
            let (code, limit) = list
                .content
                .iter()
                .next()
                .map(|(code, limit)| (*code, *limit))
                .unwrap_or_else(|| panic!("{}: empty list", list.name));
            Deck {
                main: vec![code; (limit + 1).max(1) as usize],
                ..Deck::default()
            }
        };
        assert!(
            known.deck_violation(list.hash, &deck).is_some(),
            "{}",
            list.name
        );
    }

    let mut main: Vec<u32> = (0..39).map(|i| 1000 + i).collect();
    main.push(91_869_203);
    let deck = Deck {
        main,
        ..Deck::default()
    };
    let mut room = base_room();
    room.banlist_hash = 0x8b6a_ecda;
    let join = joinability(&room, &Capabilities::default(), &known, Some(&deck));
    assert_eq!(join.kind, JoinKind::Refused);
    let why = join.why.unwrap();
    assert_eq!(why.msg, "online.why.banlist_illegal");
    assert_eq!(why.args["list"].as_str(), Some("2026.10 OCG"));
    assert_eq!(why.args["code"].as_str(), Some("91869203"));
    assert_eq!(join.banlist.unwrap().name.as_deref(), Some("2026.10 OCG"));

    room.banlist_hash = 0x1744_177b;
    let join = joinability(&room, &Capabilities::default(), &known, Some(&deck));
    assert_eq!(join.kind, JoinKind::Joinable, "absent from the TCG list is legal");
    assert_eq!(join.banlist.unwrap().name.as_deref(), Some("2026.10 TCG"));
}

fn icu_args(message: &str) -> BTreeSet<String> {
    let mut args = BTreeSet::new();
    let mut rest = message;
    while let Some(open) = rest.find('{') {
        let Some(close) = rest[open..].find('}') else {
            break;
        };
        let body = &rest[open + 1..open + close];
        let name = body.split(',').next().unwrap_or("").trim();
        if !name.is_empty() {
            args.insert(name.to_string());
        }
        rest = &rest[open + close + 1..];
    }
    args
}

#[test]
fn i18n_fragments_cover_every_emitted_key_and_match_icu_args() {
    let en: std::collections::BTreeMap<String, String> =
        serde_json::from_str(include_str!("../../../../web/i18n/en/online.json")).unwrap();
    let pt: std::collections::BTreeMap<String, String> =
        serde_json::from_str(include_str!("../../../../web/i18n/pt-BR/online.json")).unwrap();
    assert_eq!(
        en.keys().collect::<BTreeSet<_>>(),
        pt.keys().collect::<BTreeSet<_>>()
    );
    for key in decklight_rooms::keys::ALL {
        let english = en
            .get(*key)
            .unwrap_or_else(|| panic!("en fragment is missing {key}"));
        let portuguese = pt
            .get(*key)
            .unwrap_or_else(|| panic!("pt-BR fragment is missing {key}"));
        assert!(!english.trim().is_empty(), "{key}");
        assert!(!portuguese.trim().is_empty(), "{key}");
        assert_eq!(icu_args(english), icu_args(portuguese), "{key}");
    }
    assert_ne!(en["online.rule.mr5"], pt["online.rule.mr5"]);
}

#[test]
fn room_fit_keeps_seat_size_and_content_verdicts_separate() {
    use decklight_rooms::{CardMeta, CardMetadata, joinability_with_metadata};
    use decklight_rooms::join::{CheckStatus, ListStatus, Seat};

    let caps = Capabilities::default();
    let known = KnownBanlists::from_lflist_text("!Example\n1 0\n").unwrap();
    let meta = CardMetadata::from([(9, CardMeta { skill: true, ..CardMeta::default() })]);
    let deck = Deck { main: vec![1, 9], ..Deck::default() };
    let mut room = base_room();
    room.main_min = 1;
    room.main_max = 1;
    room.needpass = true;
    room.banlist_hash = known.lists()[0].hash;
    let verdict = |room: &RawRoom| joinability_with_metadata(room, &caps, &known, Some(&deck), &meta);

    let row = verdict(&room);
    assert_eq!(row.seat, Seat::Locked);
    assert_eq!(row.size.status, CheckStatus::Ok);
    assert_eq!(row.fit.status, CheckStatus::Over);
    assert_eq!(row.kind, JoinKind::Refused);

    // A no-check room checks only the sizes (Multirole `Context.cpp:268-270`): the over-limit deck fits.
    room.no_check = true;
    let row = verdict(&room);
    assert_eq!(row.fit.status, CheckStatus::Ok);
    assert!(!row.fit.pending_server_checks);
    assert_eq!(row.kind, JoinKind::Joinable);

    room.main_min = 2;
    room.main_max = 2;
    let row = verdict(&room);
    assert_eq!(row.size.reason.unwrap().count, 1);
    assert_eq!(row.fit.status, CheckStatus::NotChecked);
    assert_eq!(row.kind, JoinKind::Refused);

    room.no_check = false;
    room.main_min = 1;
    room.banlist_hash = 99;
    let row = verdict(&room);
    assert_eq!(row.list.status, ListStatus::Unknown);
    assert_eq!(row.fit.status, CheckStatus::NotChecked);
    assert_eq!(row.kind, JoinKind::Joinable);

    room.banlist_hash = 0;
    let row = verdict(&room);
    assert_eq!(row.list.status, ListStatus::None);
    assert_eq!(row.fit.status, CheckStatus::Ok);
    assert!(row.fit.pending_server_checks);

    room.rule = u8::MAX;
    assert_eq!(verdict(&room).why.unwrap().msg, decklight_rooms::keys::WHY_POOL);
}
