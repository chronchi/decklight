//! Step 3c: card instances, `board`, `belief` and the instance-based hidden-information check
//! (`docs/design/analysis-v1.md` §2).

use std::path::{Path, PathBuf};

use decklight_analysis::record::Record;
use decklight_analysis::table::Ctx;
use decklight_analysis::view::{self, Step};
use serde_json::Value;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/records2")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn ctx() -> Ctx {
    Ctx::load(&repo_root()).expect("load cards/engine")
}

fn records() -> Vec<(String, Record)> {
    let dir = fixtures_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".json.gz"))
        .collect();
    files.sort();
    files
        .iter()
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            (name.clone(), Record::load(p).unwrap_or_else(|e| panic!("{name}: {e}")))
        })
        .collect()
}

fn record(name: &str) -> (String, Record) {
    let path = fixtures_dir().join(name);
    (name.to_string(), Record::load(&path).unwrap_or_else(|e| panic!("{name}: {e}")))
}

fn cards(v: &Value, player: &str) -> Vec<Value> {
    v["players"]
        .as_array()
        .and_then(|p| p.iter().find(|x| x["seat"].as_u64() == Some(player.parse().unwrap())))
        .and_then(|p| p["hand"]["cards"].as_array())
        .cloned()
        .unwrap_or_default()
}

fn instance_code(v: &Value) -> Option<u32> {
    v.get("code").and_then(Value::as_u64).map(|c| c as u32)
}

/// The instance-based hidden-information check (replaces the code exemption of `reading.rs`): at every
/// turn end, an opponent hand/face-down instance that a seat's `board` shows with a code must be
/// `revealed` and exactly the true card in that slot; every other opponent private instance is hidden.
#[test]
fn hidden_instances_are_revealed_only_when_true() {
    let ctx = ctx();
    let only = std::env::var("GA_BOARD_ONE").ok();
    let mut checked = 0usize;
    let mut revealed = 0usize;
    let mut hidden = 0usize;
    let mut wrong = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (name, rec) in records() {
        if rec.kind != "full" || rec.truth.is_none() {
            continue;
        }
        if let Some(ref o) = only
            && !name.contains(o)
        {
            continue;
        }
        let truth = rec.truth.clone().unwrap();
        let turn_ends = truth.get("turn_ends").and_then(Value::as_array).cloned().unwrap_or_default();
        let turns: Vec<i64> = turn_ends.iter().map(|te| te["turn"].as_u64().unwrap_or(0) as i64).collect();
        for seat in 0..2u32 {
            let opp = 1 - seat;
            // One pass over the stream for all of this seat's turn ends.
            let boards = match view::boards_at_turn_ends(&rec, seat as i64, &turns, &ctx) {
                Ok(b) => b,
                Err(e) => {
                    failures.push(format!("{name} seat {seat}: boards failed: {e}"));
                    continue;
                }
            };
            for (turn, board) in boards {
                let te = turn_ends.iter().find(|te| te["turn"].as_u64() == Some(turn as u64)).unwrap();
                // `truth.hands` is in the engine's slot (sequence) order (`_duel_truth`), so the code a
                // board shows for hand slot `seq` must be the true card in that very slot.
                let truth_hand: Vec<u32> = te["hands"][opp as usize]
                    .as_array()
                    .map(|a| a.iter().filter_map(Value::as_u64).map(|c| c as u32).collect())
                    .unwrap_or_default();
                let insts = cards(&board, &opp.to_string());
                // The board's opponent hand lists one instance per hand slot. Codes only for known slots.
                for inst in &insts {
                    checked += 1;
                    let seq = inst["sequence"].as_u64().unwrap_or(0) as usize;
                    match instance_code(inst) {
                        Some(code) => {
                            revealed += 1;
                            if inst["seen"] != "revealed" {
                                wrong += 1;
                                if failures.len() < 20 {
                                    failures.push(format!(
                                        "{name} seat {seat} turn {turn}: opponent hand slot {seq} shows {code} as {}",
                                        inst["seen"]
                                    ));
                                }
                            }
                            // The revealed code must be the true card in that slot (hand slots are
                            // compact, so `seq` indexes the truth list).
                            match truth_hand.get(seq) {
                                Some(true_code) if *true_code == code => {}
                                other => {
                                    wrong += 1;
                                    if failures.len() < 20 {
                                        failures.push(format!(
                                            "{name} seat {seat} turn {turn}: slot {seq} shows {code}, \
                                             truth has {other:?} (hand {:?})",
                                            te["hands"][opp as usize]
                                        ));
                                    }
                                }
                            }
                        }
                        None => {
                            hidden += 1;
                            if inst["seen"] != "hidden" || inst.get("name").is_some() {
                                wrong += 1;
                                if failures.len() < 20 {
                                    failures.push(format!(
                                        "{name} seat {seat} turn {turn}: unknown slot {seq} is {} {inst}",
                                        inst["seen"]
                                    ));
                                }
                            }
                        }
                    }
                }
                // Opponent face-down monsters / set spells are private too; a code there is a leak.
                let players = board["players"].as_array().cloned().unwrap_or_default();
                for p in &players {
                    if p["seat"].as_u64() != Some(opp as u64) {
                        continue;
                    }
                    for zone in ["monsters", "spells"] {
                        for inst in p[zone].as_array().cloned().unwrap_or_default() {
                            let pos = inst["position"].as_u64().unwrap_or(0) as u32;
                            if pos & 0x5 != 0 {
                                continue; // face-up: public
                            }
                            checked += 1;
                            if instance_code(&inst).is_some() {
                                revealed += 1;
                                if inst["seen"] != "revealed" {
                                    wrong += 1;
                                    if failures.len() < 20 {
                                        failures.push(format!(
                                            "{name} seat {seat} turn {turn}: face-down {zone} {} shows a code as {}",
                                            inst["sequence"], inst["seen"]
                                        ));
                                    }
                                }
                            } else {
                                hidden += 1;
                                if inst["seen"] != "hidden" {
                                    wrong += 1;
                                    if failures.len() < 20 {
                                        failures.push(format!(
                                            "{name} seat {seat} turn {turn}: face-down {zone} {} is {}",
                                            inst["sequence"], inst["seen"]
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "instances: {checked} checked, {revealed} revealed, {hidden} hidden, {wrong} wrong"
    );
    for f in failures.iter().take(40) {
        println!("FAIL {f}");
    }
    assert!(checked >= 1_000, "only {checked} opponent private instances checked");
    // The public set is engine self-play and seeded-random bot games: its bots never reveal an opponent
    // hand card, so there is no `revealed` instance to check. The reveal path (a revealed instance must
    // be the true card) is covered by the private fixture set,
    // the internal fixture set's `hidden_instances_are_revealed_only_when_true`; keep
    // asserting the hidden side here, which the public set exercises 10k+ times.
    println!(
        "revealed instances: {revealed} (the public bot set never reveals a hand card; the reveal path is \
         covered by the internal fixture set)"
    );
    assert!(hidden >= 500, "only {hidden} hidden instances");
    assert_eq!(wrong, 0, "{wrong} hidden-information failures (first 40 above)");
}

/// Every known-slot code of `belief` is the true card in that hand slot.
#[test]
fn belief_known_slots_match_truth() {
    let ctx = ctx();
    let only = std::env::var("GA_BOARD_ONE").ok();
    let mut known = 0usize;
    let mut wrong = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (name, rec) in records() {
        if rec.kind != "full" || rec.truth.is_none() {
            continue;
        }
        if let Some(ref o) = only
            && !name.contains(o)
        {
            continue;
        }
        let truth = rec.truth.clone().unwrap();
        let turn_ends = truth.get("turn_ends").and_then(Value::as_array).cloned().unwrap_or_default();
        // The last turn end of each record: reports every full record without re-folding its stream once
        // per turn (the belief pass also walks the stream for `seen_so_far`).
        let Some(te) = turn_ends.last() else { continue };
        let turn = te["turn"].as_u64().unwrap_or(0) as i64;
        for seat in 0..2u32 {
            let opp = 1 - seat;
            let belief = match view::belief(&rec, seat as i64, Step::TurnEnd(turn), &ctx) {
                Ok(b) => b,
                Err(e) => {
                    failures.push(format!("{name} seat {seat} turn {turn}: belief failed: {e}"));
                    continue;
                }
            };
            // `truth.hands` is in the engine's slot order, so a known slot `seq` must hold exactly the
            // true card in that slot.
            let truth_hand: Vec<u32> = te["hands"][opp as usize]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_u64).map(|c| c as u32).collect())
                .unwrap_or_default();
            let slots = belief["opponent_hand"]["slots"].as_array().cloned().unwrap_or_default();
            for s in &slots {
                if s["knowledge"] != "known" {
                    continue;
                }
                known += 1;
                let seq = s["sequence"].as_u64().unwrap_or(0) as usize;
                let code = s["code"].as_u64().unwrap_or(0) as u32;
                match truth_hand.get(seq) {
                    Some(true_code) if *true_code == code => {}
                    other => {
                        wrong += 1;
                        if failures.len() < 20 {
                            failures.push(format!(
                                "{name} seat {seat} turn {turn}: known slot {seq} is {code}, truth has \
                                 {other:?} (hand {:?})",
                                te["hands"][opp as usize]
                            ));
                        }
                    }
                }
            }
        }
    }
    println!("belief known slots: {known} checked, {wrong} wrong");
    for f in failures.iter().take(40) {
        println!("FAIL {f}");
    }
    // The public bot games never reveal a hand card, so no slot is `known` here. The known-slot path is
    // covered by the internal fixture set
    // `belief_known_slots_match_truth`; the correctness check below still runs for every known slot the
    // public set ever produces.
    println!(
        "belief known slots: {known} (the public bot set reveals no hand card; the known-slot path is \
         covered by the internal fixture set)"
    );
    assert_eq!(wrong, 0, "{wrong} belief failures (first 40 above)");
}

/// At every turn start of every seat record, the board's continuous effects are public cards with their text, and an
/// opponent monster the seat cannot see has neither a code nor a name. (The named floodgate case is a people game:
/// the internal fixture set.)
#[test]
fn turn_start_boards_show_public_continuous_text_and_hide_face_down_monsters() {
    let ctx = ctx();
    let (mut boards, mut continuous_n, mut hidden_n) = (0usize, 0usize, 0usize);
    for (name, rec) in records() {
        let Some(viewer) = rec.viewer else { continue };
        let opp = (1 - viewer) as u64;
        // `Step::TurnStart(t)` is "before the seat's first decision of turn t": a seat record only carries
        // the turns in which its viewer actually decided (random bots stop deciding once the duel ends).
        let mut turns: Vec<i64> =
            rec.table.iter().filter(|r| r.seat == viewer && r.turn >= 2).map(|r| r.turn).collect();
        turns.sort_unstable();
        turns.dedup();
        for turn in turns {
            let board = view::board(&rec, viewer, Step::TurnStart(turn), &ctx)
                .unwrap_or_else(|e| panic!("{name} turn {turn} start: {e}"));
            boards += 1;
            assert_eq!(board["turn"], turn, "{name}");
            for c in board["continuous"].as_array().cloned().unwrap_or_default() {
                continuous_n += 1;
                assert_eq!(c["card"]["seen"], "public", "{name} turn {turn}: a continuous effect of an unseen card: {c}");
                assert!(c["text"].as_str().is_some_and(|t| !t.is_empty()), "{name} turn {turn}: no text: {c}");
            }
            let monsters = board["players"]
                .as_array()
                .and_then(|p| p.iter().find(|x| x["seat"].as_u64() == Some(opp)))
                .and_then(|p| p["monsters"].as_array())
                .cloned()
                .unwrap_or_default();
            for m in monsters.iter().filter(|m| m["seen"] == "hidden") {
                hidden_n += 1;
                assert!(m.get("code").is_none() && m.get("name").is_none(), "{name} turn {turn}: hidden monster named: {m}");
            }
        }
    }
    println!("turn-start boards: {boards}, continuous effects {continuous_n}, hidden opponent monsters {hidden_n}");
    assert!(boards >= 200 && continuous_n > 0 && hidden_n > 0, "coverage: {boards} boards, {continuous_n}, {hidden_n}");
}

/// `board` at the last decision of turn 1 reproduces the truth's hand and deck counts on an engine and a
/// bot `.yrpX` record (step addressing and the seat stream agree with the engine).
///
/// `truth.turn_ends` is sampled by `src/decklight/analysis/table.py` `_walk_full` / `turn_ends_from_rows`
/// at the **last decision row of each turn**, not after the turn's last message. The two moments differ:
/// in `engine-BlueEyes-Branded-9002.json.gz`, after the turn-1 last decision (k 38, seat 1 passes in the
/// end phase with 4 cards in hand) messages 277-281 (`MSG_UPDATE_DATA`) add one card to seat 1's hand while
/// no further decision is taken, so `Step::TurnEnd(1)` sees 5. Compare like with like: the board at the
/// response the truth was taken at, and separately check that `Step::TurnEnd(1)` is still addressable.
#[test]
fn board_turn_1_end_counts_equal_truth() {
    let ctx = ctx();
    let mut checked = 0usize;
    for file in ["engine-BlueEyes-Branded-9002.json.gz", "bot-yrpx-001.json.gz"] {
        let (name, rec) = record(file);
        let truth = rec.truth.clone().unwrap();
        let te = &truth["turn_ends"][0];
        assert_eq!(te["turn"], 1);
        let last = rec
            .table
            .iter()
            .filter(|r| r.turn == 1)
            .max_by_key(|r| r.k)
            .unwrap_or_else(|| panic!("{name}: no turn-1 decision row"));
        // The turn-end step must still fold the turn's whole stream (its moment is one message later).
        let end = view::board(&rec, 0, Step::TurnEnd(1), &ctx)
            .unwrap_or_else(|e| panic!("{name} seat 0: turn end: {e}"));
        assert_eq!(end["turn"], 1, "{name}: turn end is not turn 1");
        for seat in 0..2u32 {
            let board = view::board(&rec, seat as i64, Step::K(last.k), &ctx)
                .unwrap_or_else(|e| panic!("{name} seat {seat}: {e}"));
            for p in 0..2usize {
                let hand = board["players"][p]["hand"]["count"].as_u64().unwrap() as usize;
                let deck = board["players"][p]["deck_count"].as_u64().unwrap() as usize;
                assert_eq!(
                    hand,
                    te["hands"][p].as_array().map_or(0, Vec::len),
                    "{name} seat {seat}: seat {p} hand count"
                );
                assert_eq!(deck, te["deck"][p].as_u64().unwrap() as usize, "{name} seat {seat}: seat {p} deck count");
                checked += 1;
            }
        }
    }
    println!("board counts: {checked} (record, seat, player) counts equal truth");
    assert_eq!(checked, 8);
}
