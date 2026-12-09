//! The reading tools on the fixture set (`docs/plans/2026-11-24-game-analysis-toolkit.md` step 3b):
//! hidden information stays hidden, damage that no message attributes is never pinned on a card, `find` counts the
//! sources, and `identify` shows a seat only what it saw. The public set is engine self-play and bot games; the
//! MyCard and people-game cases (a named burn, MyCard view rebuilds) are in the internal fixture set.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use decklight_analysis::record::Record;
use decklight_analysis::table::Ctx;
use decklight_analysis::tools;
use decklight_analysis::view;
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

/// Codes a seat's filtered stream actually carried, found independently of the view code: every 4-byte
/// little-endian word of every message (a conservative over-approximation of what the seat could see).
fn stream_codes(rec: &Record, seat: u32, ctx: &Ctx) -> BTreeSet<u32> {
    let feed = view::seat_feed(rec, seat, ctx).unwrap();
    let mut out = BTreeSet::new();
    for msg in &feed.messages {
        // every 4-byte window, not only the aligned ones: a code sits at an arbitrary offset in most
        // messages (MSG_CHAINING's is at 1), so an aligned scan would call a card the seat saw "hidden".
        for w in msg.windows(4) {
            out.insert(u32::from_le_bytes(w.try_into().unwrap()));
        }
    }
    out
}

fn output_codes(v: &Value, out: &mut BTreeSet<u32>) {
    match v {
        Value::Object(m) => {
            for (k, x) in m {
                if (k == "code" || k == "codes") && x.is_number() {
                    out.insert(x.as_u64().unwrap() as u32);
                }
                output_codes(x, out);
            }
        }
        Value::Array(a) => {
            // table opts are [kind, code, loc, seq]
            if a.len() == 4 && a[0].is_string() && a[1].is_number() {
                out.insert(a[1].as_u64().unwrap() as u32);
            }
            for x in a {
                output_codes(x, out);
            }
        }
        _ => {}
    }
}

#[test]
fn hidden_information_never_appears_in_a_seat_view() {
    let ctx = ctx();
    let mut checks = 0usize;
    let mut seats_checked = 0usize;
    let mut full_with_truth = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for (name, rec) in records() {
        if rec.kind != "full" || rec.truth.is_none() {
            continue;
        }
        let truth = rec.truth.clone().unwrap();
        let turn_ends = truth.get("turn_ends").and_then(Value::as_array).cloned().unwrap_or_default();
        if turn_ends.is_empty() {
            continue;
        }
        full_with_truth += 1;
        for seat in 0..2u32 {
            let seen = stream_codes(&rec, seat, &ctx);
            // A code is not a card: the seat's own copy of the same code (both decks may play it) explains an
            // occurrence, so only codes outside the seat's own list can be called hidden by this test.
            let own: BTreeSet<u32> = rec
                .decks
                .get(seat as usize)
                .map(|d| d.main.iter().chain(d.extra.iter()).copied().collect())
                .unwrap_or_default();
            let mut hidden: BTreeSet<u32> = BTreeSet::new();
            for te in &turn_ends {
                if let Some(hands) = te.get("hands").and_then(Value::as_array)
                    && let Some(hand) = hands.get(1 - seat as usize).and_then(Value::as_array)
                {
                    for c in hand {
                        if let Some(code) = c.as_u64() {
                            let code = code as u32;
                            if code != 0 && !seen.contains(&code) && !own.contains(&code) {
                                hidden.insert(code);
                            }
                        }
                    }
                }
            }
            seats_checked += 1;
            if hidden.is_empty() {
                continue;
            }
            let mut out: BTreeSet<u32> = BTreeSet::new();
            let decisions = serde_json::to_value(
                view::decisions(&rec, seat as i64, None, &ctx)
                    .unwrap_or_else(|e| panic!("{name} seat {seat}: decisions: {e}")),
            )
            .unwrap();
            let tl = serde_json::to_value(view::timeline(&rec, seat as i64, &ctx).unwrap()).unwrap();
            for v in [&decisions, &tl] {
                output_codes(v, &mut out);
            }
            checks += 1;
            for code in hidden.intersection(&out) {
                if failures.len() < 20 {
                    failures.push(format!("{name} seat {seat}: hidden opponent code {code} appears in the output"));
                }
            }
            // no hidden mention may carry a name either
            let mut mentions: Vec<&Value> = Vec::new();
            fn walk<'a>(v: &'a Value, out: &mut Vec<&'a Value>) {
                match v {
                    Value::Object(m) => {
                        if m.contains_key("seen") {
                            out.push(v);
                        }
                        for x in m.values() {
                            walk(x, out);
                        }
                    }
                    Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
                    _ => {}
                }
            }
            walk(&tl, &mut mentions);
            for m in mentions {
                if m["seen"] == "hidden"
                    && (m.get("code").is_some() || m.get("name").is_some())
                    && failures.len() < 20
                {
                    failures.push(format!("{name} seat {seat}: a hidden mention carries {m}"));
                }
            }
        }
    }
    println!("hidden-information: {seats_checked} (record, seat) views, {checks} with a hidden code");
    // Coverage is structural: every full record with truth is read from both seats (the public set is 5 engine
    // self-play + 56 bot games = 122 views), and at least a third of them carry a hidden opponent-hand code.
    // The old `>= 400` / `>= 100` were the private set's counts.
    assert_eq!(
        seats_checked,
        full_with_truth * 2,
        "only {seats_checked} seats over {full_with_truth} full records with truth"
    );
    assert!(checks * 3 >= seats_checked, "only {checks} of {seats_checked} seat views had a hidden opponent-hand code");
    assert!(failures.is_empty(), "{} hidden-information failures:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn seat_timelines_chain_lp_and_never_pin_unattributed_damage_on_a_card() {
    // EDOPro's MSG_DAMAGE names no source: a damage line without a card must say so, never borrow the resolving card.
    let ctx = ctx();
    let (mut seats, mut damage, mut unattributed, mut rows) = (0usize, 0usize, 0usize, 0usize);
    for (name, rec) in records() {
        let Some(viewer) = rec.viewer else { continue };
        seats += 1;
        let turns = view::timeline(&rec, viewer, &ctx).unwrap_or_else(|e| panic!("{name}: {e}"));
        for w in turns.windows(2) {
            assert_eq!(w[1].lp_start, w[0].lp_end, "{name}: turn {} starts at another LP than turn {} ended", w[1].turn, w[0].turn);
        }
        for t in &turns {
            for d in t.lines.iter().filter(|l| l.kind == "damage") {
                damage += 1;
                assert!(d.amount.is_some_and(|a| a > 0), "{name} turn {}: damage without an amount: {}", t.turn, d.text);
                if d.cards.is_empty() {
                    unattributed += 1;
                    assert!(d.text.contains("the message names no source"), "{name}: {}", d.text);
                }
            }
            let want = rec.table.iter().filter(|r| r.seat == viewer && r.turn == t.turn).count();
            let got = view::decisions(&rec, viewer, Some(t.turn), &ctx).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got.len(), want, "{name} turn {}: decisions are not the seat's table rows", t.turn);
            rows += got.len();
        }
    }
    println!("seat timelines: {seats} records, {damage} damage lines ({unattributed} unattributed), {rows} decision rows");
    assert!(seats >= 100 && damage > 0 && unattributed > 0, "coverage: {seats} seats, {damage} damage, {unattributed} unattributed");
}

#[test]
fn find_counts_the_fixture_sources() {
    let rows = tools::build_index(&fixtures_dir()).expect("build the fixture index");
    let by: BTreeMap<String, usize> = rows.iter().fold(BTreeMap::new(), |mut m, r| {
        *m.entry(r.source.clone()).or_insert(0) += 1;
        m
    });
    assert_eq!(by.get("mycard"), None, "{by:?}");
    assert_eq!(by.get("yrpx"), Some(&56), "{by:?}");
    assert_eq!(by.get("stream"), Some(&112), "{by:?}");
    assert_eq!(by.get("engine"), Some(&5), "{by:?}");
    let surrenders = tools::find(&rows, &tools::Filters { source: Some("yrpx".into()), end_kind: Some("surrender".into()), ..Default::default() });
    assert_eq!(surrenders.len(), 18, "the 18 bot-game surrenders are found: {}", surrenders.len());
}

#[test]
fn identify_with_a_seat_lists_fewer_opponent_cards() {
    let ctx = ctx();
    let (name, rec) = records()
        .into_iter()
        .find(|(_, r)| r.source == "yrpx")
        .expect("a full .yrpX fixture");
    let value = tools::identify(&rec, Some(0), &ctx).unwrap_or_else(|e| panic!("{name}: {e}"));
    let decks = value["decks"].as_array().unwrap();
    let visible = decks[1]["visible"].as_array().unwrap();
    assert!(!visible.is_empty(), "the seat saw no opponent card at all");
    assert!(decks[1]["seen_only"] == true);
    let full = rec.decks[1].main.len() + rec.decks[1].extra.len();
    assert!(
        visible.len() < full,
        "the seen-only list ({} cards) is not smaller than the full list ({full})",
        visible.len()
    );
    assert_eq!(decks[1]["unseen"].as_u64().unwrap() as usize, full - visible.len());
    // without --seat both lists are shown in full, labelled reveal
    let both = tools::identify(&rec, None, &ctx).unwrap();
    assert_eq!(both["decks"][1]["reveal"], true);
    assert_eq!(both["decks"][1]["main"].as_array().unwrap().len(), rec.decks[1].main.len());
}

#[test]
fn card_without_text_is_missing_and_the_cli_exits_3() {
    let ctx = ctx();
    let code = 999_999_999u32;
    let v = tools::card(None, code, &ctx);
    assert_eq!(v["text_source"], "missing");
    let out = Command::new(env!("CARGO_BIN_EXE_decklight-analyze"))
        .args(["card", &code.to_string()])
        .output()
        .expect("run decklight-analyze card");
    assert_eq!(out.status.code(), Some(3), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("card text not in the database"),
        "the error must say the text is missing: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
