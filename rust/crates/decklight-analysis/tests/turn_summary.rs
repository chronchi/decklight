//! `view::turn_summary`: the Turns lane's one line per turn names only what the viewer saw.
use decklight_analysis::view::{turn_summary, CardMention, Line, Turn};

fn card(controller: u32, code: Option<u32>, name: Option<&str>) -> CardMention {
    CardMention {
        seen: if code.is_some() { "public" } else { "hidden" }.into(),
        controller: Some(controller),
        location: None,
        sequence: None,
        position: None,
        code,
        name: name.map(String::from),
    }
}

fn line(kind: &str, cards: Vec<CardMention>) -> Line {
    Line { kind: kind.into(), text: String::new(), cards, ..Default::default() }
}

fn turn(turn_player: i64, lines: Vec<Line>) -> Turn {
    Turn { turn: 2, turn_player, lp_start: [8000, 8000], lp_end: [8000, 5200], lines }
}

#[test]
fn names_public_plays_and_counts_hidden_ones() {
    let t = turn(
        0,
        vec![
            line("summon", vec![card(0, Some(1001), Some("Alpha"))]),
            line("activation", vec![card(0, Some(1001), Some("Alpha"))]),
            line("activation", vec![card(0, Some(1002), Some("Beta"))]),
            line("set", vec![card(0, None, None)]),
            line("activation", vec![card(1, None, None)]),
            line("activation", vec![card(1, Some(2001), Some("Gamma"))]),
            line("attack", vec![card(0, Some(1001), Some("Alpha"))]),
            Line { kind: "damage".into(), player: Some(1), amount: Some(2800), ..Default::default() },
        ],
    );
    assert_eq!(
        turn_summary(&t, 0),
        "Summoned Alpha; activated Beta; set 1 card; attacked 1 time; dealt 2800 damage; \
         opponent answered with Gamma, 1 unseen card."
    );
    // From the other seat the same turn reads as the opponent's, and the answer is "you".
    assert!(turn_summary(&t, 1).ends_with("you answered with Gamma, 1 unseen card."));
}

#[test]
fn a_hidden_card_is_never_named() {
    // The viewer's lines carry no code for a hidden card; a stray name without a code is still not used.
    let t = turn(1, vec![line("summon", vec![card(1, None, Some("Secret"))]), line("activation", vec![card(0, None, Some("Secret"))])]);
    let s = turn_summary(&t, 0);
    assert!(!s.contains("Secret"), "{s}");
    assert_eq!(s, "You answered with 1 unseen card.");
}

#[test]
fn a_turn_without_public_plays_says_so() {
    assert_eq!(turn_summary(&turn(0, vec![line("phase", vec![])]), 0), "No public plays.");
}
