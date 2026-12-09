//! Step 3c-2: `decisions` labels every option from the select message its seat received
//! (`docs/design/analysis-v1.md` §2), with the same instance `seen` rule as `board`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use decklight_analysis::record::Record;
use decklight_analysis::table::Ctx;
use decklight_analysis::view::{self, DecisionRow};

const FACEUP: u32 = 0x5;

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

#[derive(Default)]
struct Stats {
    records: usize,
    checked: usize,
    shown: usize,
    hidden: usize,
    changed: usize,
    capped: usize,
    opponent_field: usize,
    face_down_opponent: usize,
    opponent_field_hidden: usize,
    face_down_public: usize,
    wrong: usize,
    examples: Vec<String>,
}

/// The old code-guess this step replaces: a code is shown when it is in the viewer's own deck list or
/// anywhere in the codes its stream ever showed, and any MZONE/SZONE/GRAVE/REMOVED option is `public`.
fn old_guess(
    opt: &decklight_analysis::record::Opt, own: &BTreeSet<u32>, seen: &BTreeSet<u32>,
) -> (&'static str, bool) {
    let code = (opt.1 != 0 && (own.contains(&(opt.1 as u32)) || seen.contains(&(opt.1 as u32))))
        .then_some(opt.1 as u32);
    let shown = code.is_some();
    let seen_label = match code {
        None => "hidden",
        Some(_) if matches!(opt.2 as u32, 0x10 | 0x20 | 0x04 | 0x08) => "public",
        Some(c) if own.contains(&c) => "own",
        Some(c) if seen.contains(&c) => "revealed",
        Some(_) => "hidden",
    };
    (seen_label, shown)
}

fn scan() -> Stats {
    let ctx = ctx();
    let only = std::env::var("GA_DECISIONS_ONE").ok();
    let mut st = Stats::default();
    for (name, rec) in records() {
        if rec.kind != "full" || rec.truth.is_none() {
            continue;
        }
        if let Some(ref o) = only
            && !name.contains(o)
        {
            continue;
        }
        st.records += 1;
        for seat in 0..2u32 {
            let rows: Vec<DecisionRow> = match view::decisions(&rec, seat as i64, None, &ctx) {
                Ok(r) => r,
                Err(e) => panic!("{name} seat {seat}: decisions: {e}"),
            };
            let stored = view::seat_rows(&rec, seat as i64);
            let own: BTreeSet<u32> = rec
                .decks
                .get(seat as usize)
                .map(|d| d.main.iter().chain(d.extra.iter()).copied().collect())
                .unwrap_or_default();
            let seen = view::seen_codes(&rec, seat as i64, &ctx).unwrap_or_default();
            for row in &rows {
                let srow = stored
                    .iter()
                    .find(|r| r.k == row.k)
                    .unwrap_or_else(|| panic!("{name} seat {seat}: no stored row for k={}", row.k));
                // A select with more than `MAX_OPTIONS` stored options (a large Graveyard select) is
                // exposed by our action space only up to the cap (`bot-yrpx-036.json.gz` row 1350: 84
                // stored, 64 in the seat's select). Label the exposed prefix and count the row.
                if srow.opts.len() != row.opts.len() {
                    assert!(
                        srow.opts.len() > ygoenv_sys::MAX_OPTIONS
                            && row.opts.len() == ygoenv_sys::MAX_OPTIONS,
                        "{name} seat {seat} k={}: {} stored options, {} labelled",
                        row.k,
                        srow.opts.len(),
                        row.opts.len()
                    );
                    st.capped += 1;
                }
                for (i, opt) in row.opts.iter().enumerate() {
                    st.checked += 1;
                    let old_opt = srow
                        .opts
                        .get(i)
                        .unwrap_or_else(|| panic!("{name} seat {seat} k={}: no stored option {i}", row.k));
                    let (old_seen, old_shown) = old_guess(old_opt, &own, &seen);
                    if (old_seen, old_shown) != (opt.seen.as_str(), opt.code.is_some()) {
                        st.changed += 1;
                        if st.examples.len() < 3 {
                            st.examples.push(format!(
                                "{name} seat {seat} k={}: option {i} {} was {old_seen} #{} -> {} #{}",
                                row.k,
                                old_opt.0,
                                old_opt.1,
                                opt.seen,
                                opt.code.unwrap_or(0)
                            ));
                        }
                    }
                    if opt.seen == "hidden" {
                        st.hidden += 1;
                        if opt.code.is_some() || opt.name.is_some() {
                            st.wrong += 1;
                            if st.examples.len() < 6 {
                                st.examples.push(format!(
                                    "{name} seat {seat} k={}: hidden option {i} carries a code or name: {opt:?}",
                                    row.k
                                ));
                            }
                        }
                    } else {
                        st.shown += 1;
                        if opt.code.is_none() {
                            st.wrong += 1;
                            if st.examples.len() < 6 {
                                st.examples.push(format!(
                                    "{name} seat {seat} k={}: {} option {i} has no code",
                                    row.k, opt.seen
                                ));
                            }
                        }
                    }
                    // A shown option of the opponent in its hand/deck, or on one of its face-down field
                    // cards, is private: the only honest label is `revealed`.
                    let opp = opt.controller != seat as i64;
                    let loc = opt.loc as u32;
                    let face_down =
                        matches!(loc, 0x04 | 0x08) && opt.position.is_some_and(|p| p & FACEUP == 0);
                    let private = opp
                        && (matches!(loc, 0x01 | 0x02) || face_down)
                        && opt.code.is_some();
                    if opp && matches!(loc, 0x04 | 0x08) {
                        st.opponent_field += 1;
                        if opt.code.is_none() {
                            st.opponent_field_hidden += 1;
                        }
                    }
                    if opp && face_down {
                        st.face_down_opponent += 1;
                        if opt.seen == "public" {
                            st.face_down_public += 1;
                            if st.examples.len() < 9 {
                                st.examples.push(format!(
                                    "{name} seat {seat} k={}: face-down opponent option {i} at loc {} seq {} is public (#{})",
                                    row.k, opt.loc, opt.seq, opt.code.unwrap_or(0)
                                ));
                            }
                        }
                    }
                    if private && opt.seen != "revealed" {
                        st.wrong += 1;
                        if st.examples.len() < 9 {
                            st.examples.push(format!(
                                "{name} seat {seat} k={}: option {i} at controller {} loc {} seq {} is {} (#{}), not revealed",
                                row.k,
                                opt.controller,
                                opt.loc,
                                opt.seq,
                                opt.seen,
                                opt.code.unwrap_or(0)
                            ));
                        }
                    }
                }
            }
        }
    }
    st
}

fn stats() -> &'static Stats {
    static STATS: OnceLock<Stats> = OnceLock::new();
    STATS.get_or_init(scan)
}

fn report(st: &Stats) {
    println!(
        "decision options ({} records): {} checked, {} shown, {} hidden, {} differ from the old code-guess; \
         {} opponent field options ({} hidden, {} face-down), {} of them public; {} rows capped at \
         MAX_OPTIONS",
        st.records,
        st.checked,
        st.shown,
        st.hidden,
        st.changed,
        st.opponent_field,
        st.opponent_field_hidden,
        st.face_down_opponent,
        st.face_down_public,
        st.capped
    );
    println!("  rows capped at MAX_OPTIONS: {}", st.capped);
    for e in &st.examples {
        println!("  {e}");
    }
}

/// Every option of every full record's rows comes from the seat's own select: an opponent private card
/// is only shown as `revealed`, a hidden option has no code or name, and the labels demonstrably differ
/// from the old code-guess this step replaced.
#[test]
fn decision_options_are_labelled_from_the_seats_select() {
    let st = stats();
    report(st);
    assert!(st.checked >= 10_000, "only {} decision options checked", st.checked);
    assert!(st.shown > 0, "no option was shown at all");
    assert!(st.hidden > 0, "no option was hidden at all");
    assert!(st.changed > 0, "the labels never differ from the old code-guess");
    assert_eq!(st.wrong, 0, "{} decision-option label failures (first ones above)", st.wrong);
}

/// A face-down card of the opponent in a select is never labelled `public` (the leak this step closes).
#[test]
fn face_down_opponent_option_is_never_public() {
    let st = stats();
    report(st);
    assert!(
        st.face_down_opponent > 0,
        "no option of a face-down opponent card across the corpus; the check proves nothing"
    );
    assert_eq!(
        st.face_down_public, 0,
        "{} options of a face-down opponent card are labelled public",
        st.face_down_public
    );
}
