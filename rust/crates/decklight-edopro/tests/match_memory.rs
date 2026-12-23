//! The match memory against the fixture `tests/unit/test_match_memory.py` checks (same messages, same record).

use std::path::Path;

use decklight_cards::{default_cdbs, load_cards};
use decklight_core::constants as C;
use decklight_edopro::match_memory::MatchMemory;
use decklight_view::stream::StreamState;
use serde_json::Value;

fn hex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

#[test]
fn two_duels_give_the_expected_record() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let cards = load_cards(&default_cdbs(&root.join("third_party/BabelCDB"), &[])).unwrap();
    let fixture: Value =
        serde_json::from_slice(&std::fs::read(root.join("tests/fixtures/match_memory.json")).unwrap()).unwrap();
    let mut memory = MatchMemory::default();
    let mut state = StreamState::new(&[], &[], &cards, 0);
    for m in fixture["messages"].as_array().unwrap() {
        let payload = hex(m[1].as_str().unwrap());
        if payload[0] as u32 == C::MSG_START {
            state = StreamState::new(&[], &[], &cards, payload[1] as u32);
        }
        let _ = state.feed(&payload);
        memory.note(&payload, Some(&state));
    }
    assert_eq!(memory.to_json(), fixture["want"]);
}
