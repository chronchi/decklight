//! T1 game metrics (`docs/design/analysis-v1.md` §3) on the fixture set: parity with the independent Python
//! reference (`scripts/eval/metrics_ref.py`), the §3/§5 invariants, the outcome-blind key-turn proof, and one
//! seat record's and one `.yrpX` record's full metrics.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use decklight_analysis::metrics::{
    Metrics, Seat, all_metrics, corpus, corpus_windows, key_turns, key_turns_all, t1_length, t1_plays,
};
use decklight_analysis::record::Record;
use decklight_analysis::table::Ctx;
use decklight_analysis::view;
use serde_json::{Value, json};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn fixtures_dir() -> PathBuf {
    repo_root().join("tests/fixtures/records2")
}

fn fixture_paths() -> Vec<PathBuf> {
    let dir = fixtures_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".json.gz"))
        .collect();
    files.sort();
    files
}

fn load(name: &str) -> Record {
    let path = fixtures_dir().join(name);
    Record::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn ctx() -> Ctx {
    Ctx::load(&repo_root()).expect("load cards/engine")
}

fn row_of(rec: &Record, step: decklight_analysis::StepId) -> &decklight_analysis::Row {
    rec.table
        .iter()
        .find(|r| r.step_id() == step)
        .unwrap_or_else(|| panic!("no row for step ({},{},{})", step.turn, step.seat, step.k))
}

fn picked_kind(row: &decklight_analysis::Row) -> Option<&str> {
    let i = usize::try_from(row.pick.first()?).ok()?;
    row.opts.get(i).map(|o| o.0.as_str())
}

/// The fixtures × metric names every fixture must report.
const METRICS: [&str; 13] = [
    "termination",
    "t1_length",
    "t1_plays",
    "t2_interaction",
    "interaction",
    "held_unused",
    "ended_with_plays",
    "attack_when_able",
    "resources",
    "kill_turn",
    "cards_used",
    "key_turns",
    "invalid_steps",
];

/// `scripts/eval/metrics_ref.py` run once per test process into `/tmp/ga3d-ref.json`; every test reads it.
fn reference() -> &'static Value {
    static REF: OnceLock<Value> = OnceLock::new();
    REF.get_or_init(|| {
        let out = Path::new("/tmp/ga3d-ref.json");
        let status = Command::new("uv")
            .args(["run", "python"])
            .arg(repo_root().join("scripts/eval/metrics_ref.py"))
            .arg("--fixtures")
            .arg(fixtures_dir())
            .arg("--out")
            .arg(out)
            .current_dir(repo_root())
            .status()
            .expect("run scripts/eval/metrics_ref.py with uv (is uv in PATH?)");
        assert!(status.success(), "scripts/eval/metrics_ref.py exited {status}; see its output above");
        let text = std::fs::read_to_string(out).expect("read /tmp/ga3d-ref.json");
        serde_json::from_str(&text).expect("/tmp/ga3d-ref.json is not valid JSON")
    })
}

fn as_value(m: &Metrics) -> Value {
    serde_json::to_value(m).expect("the metrics are serializable")
}

/// Every fixture, every metric, equal to the independent Python reference; prints the count and any mismatch.
#[test]
fn metrics_match_the_python_reference() {
    let reference = reference();
    let files = fixture_paths();
    assert_eq!(files.len(), 173, "the fixture set changed; update the reference comparison counts");

    let mut compared = 0usize;
    let mut mismatches: Vec<String> = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec = Record::load(path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let rust = as_value(&all_metrics(&rec));
        let python = reference
            .get(&name)
            .unwrap_or_else(|| panic!("{name}: missing from the Python reference"));
        for metric in METRICS {
            compared += 1;
            let a = rust.get(metric);
            let b = python.get(metric);
            if a != b
                && mismatches.len() < 20
            {
                mismatches.push(format!(
                    "{name} {metric}:\n  rust   {}\n  python {}",
                    a.map_or_else(|| "<missing>".into(), |v| v.to_string()),
                    b.map_or_else(|| "<missing>".into(), |v| v.to_string())
                ));
            }
        }
    }
    println!(
        "parity: {} fixtures x {} metrics = {compared} compared, {} mismatches",
        files.len(),
        METRICS.len(),
        mismatches.len()
    );
    for m in &mismatches {
        println!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} metric mismatches against metrics_ref.py", mismatches.len());
}

/// §3 invariants: a brick count cannot exceed the turn-1 length, a used window is an offered window, and a seat
/// record refuses the opponent's decision metrics while its public counts still hold both seats.
#[test]
fn t1_metrics_obey_the_invariants() {
    let files = fixture_paths();
    let mut checked_pairs = 0usize;
    let mut checked_windows = 0usize;
    let mut refused_checks = 0usize;
    let mut seat_records = 0usize;
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec = Record::load(path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let m = all_metrics(&rec);

        if let (Seat::Value(length), Seat::Value(plays)) =
            (&m.t1_length.decisions, &m.t1_plays.plays)
        {
            checked_pairs += 1;
            assert!(
                plays.plays <= length.count,
                "{name}: t1_plays {} > t1_length {}",
                plays.plays,
                length.count
            );
        }
        if let Seat::Value(t2) = &m.t2_interaction.t2 {
            checked_windows += 1;
            assert!(t2.used <= t2.windows, "{name}: t2 used {} > windows {}", t2.used, t2.windows);
        }
        for (seat, turns) in m.interaction.by_seat.iter().enumerate() {
            if let Seat::Value(turns) = turns {
                for turn in turns {
                    for w in &turn.windows {
                        checked_windows += 1;
                        assert!(
                            w.used <= w.offered,
                            "{name}: seat {seat} turn {} window {} used {} > offered {}",
                            turn.turn,
                            w.window,
                            w.used,
                            w.offered
                        );
                    }
                }
            }
        }
        assert_eq!(m.resources.by_seat[0].len(), m.resources.by_seat[1].len(), "{name}: resources seats");

        if rec.kind != "seat" {
            continue;
        }
        seat_records += 1;
        let viewer = rec.viewer.expect("a seat record has a viewer") as usize;
        let other = 1 - viewer;
        // The opponent's decision metrics are refused, never zeros.
        assert!(matches!(m.t1_length.by_seat[other], Seat::Refused(_)), "{name}: t1_length seat {other}");
        assert!(matches!(m.interaction.by_seat[other], Seat::Refused(_)), "{name}: interaction seat {other}");
        assert!(matches!(m.held_unused.by_seat[other], Seat::Refused(_)), "{name}: held_unused seat {other}");
        assert!(
            matches!(m.ended_with_plays.by_seat[other], Seat::Refused(_)),
            "{name}: ended_with_plays seat {other}"
        );
        assert!(
            matches!(m.attack_when_able.by_seat[other], Seat::Refused(_)),
            "{name}: attack_when_able seat {other}"
        );
        assert!(matches!(m.cards_used.by_seat[other], Seat::Refused(_)), "{name}: cards_used seat {other}");
        assert!(matches!(m.key_turns.seats[other], Seat::Refused(_)), "{name}: key_turns seat {other}");
        refused_checks += 7;
        // Public counts work for both seats.
        assert_eq!(m.resources.by_seat[other].len(), m.resources.by_seat[viewer].len(), "{name}: counts");
        // The viewer's own decision metric is never refused.
        assert!(matches!(m.interaction.by_seat[viewer], Seat::Value(_)), "{name}: viewer interaction");
    }
    println!(
        "invariants: {checked_pairs} t1_plays<=t1_length pairs, {checked_windows} used<=offered windows, \
         {seat_records} seat records, {refused_checks} refused opponent metric checks"
    );
    assert!(checked_pairs > 0 && seat_records > 0);
}

/// Key turns cannot read the outcome: two records differing only in winner/LP/truth give identical key turns.
#[test]
fn key_turns_are_outcome_blind() {
    for name in ["bot-seat-001-0.json.gz", "bot-yrpx-001.json.gz", "engine-BlueEyes-Branded-9002.json.gz"] {
        let a = load(name);
        let mut b = a.clone();
        let flipped = 1 - a.result.winner.unwrap_or(0);
        b.result.winner = Some(flipped);
        b.result.reason = Some(99);
        if let Some(end) = b.end.as_mut() {
            end.winner = Some(flipped);
            end.lp = [end.lp[1], end.lp[0]];
            end.kind = "win_msg".into();
            end.turn = end.turn.saturating_add(1);
        }
        b.truth = Some(json!({"turn_ends": [{"hands": [[1, 2], [3, 4]]}], "note": "flipped for the test"}));

        assert_ne!(a.result.winner, b.result.winner, "{name}: the test must change the outcome");
        let ka = serde_json::to_value(key_turns_all(&a)).unwrap();
        let kb = serde_json::to_value(key_turns_all(&b)).unwrap();
        assert_eq!(ka, kb, "{name}: key_turns changed when only the outcome changed");
        // The single-seat entry point is the same value as the pair member.
        let seat0 = serde_json::to_value(key_turns(&a, 0)).unwrap();
        assert_eq!(Some(&seat0), ka.get("seats").and_then(|s| s.get(0)), "{name}: key_turns(seat 0)");
    }
    println!("key_turns: outcome-blind on 3 records (winner, LP, end kind and truth flipped)");
}

/// Corpus aggregation (§3 scope c): n and a Wilson CI for rates, `n < 30` → "no estimate", a repeated `game`
/// key and a requested window with 0 rows are errors.
#[test]
fn corpus_aggregates_and_fails_loud() {
    let records: Vec<Record> = fixture_paths()
        .iter()
        .map(|p| Record::load(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        .collect();
    let c = corpus(&records).expect("the fixtures have distinct game keys");
    assert_eq!(c.games, 173);
    assert!(c.termination.len() >= 3, "end kinds: {:?}", c.termination.keys().collect::<Vec<_>>());
    for (window, rate) in &c.interaction {
        assert!(rate.hits <= rate.n, "{window}: hits {} > n {}", rate.hits, rate.n);
        if rate.n >= 30 {
            assert!(rate.wilson95.is_some(), "{window}: n {} without a CI", rate.n);
        } else {
            assert_eq!(rate.estimate, "no estimate", "{window}");
            assert!(rate.rate.is_none() && rate.wilson95.is_none(), "{window}");
        }
    }

    let small = corpus(&records[..5]).expect("5 distinct games");
    assert_eq!(small.quit.estimate, "no estimate");
    assert!(small.quit.rate.is_none() && small.quit.wilson95.is_none());

    let mut duplicate = records[..2].to_vec();
    duplicate[1].game = duplicate[0].game.clone();
    let err = corpus(&duplicate).expect_err("a repeated game key must fail");
    assert!(err.contains("appears more than once"), "{err}");

    let windows = corpus_windows(&records, &["battle"]).expect("the fixtures have battle windows");
    assert!(windows["battle"].n > 0);
    let err = corpus_windows(&records, &["no_such_window"]).expect_err("0 rows must fail");
    assert!(err.contains("no rows of window"), "{err}");

    println!(
        "corpus: {} games, {} refused seats, end kinds {:?}, t1_length n={}, brick n={}, t2 used n={}",
        c.games,
        c.refused_seats,
        c.termination.keys().collect::<Vec<_>>(),
        c.t1_length.n,
        c.brick.n,
        c.t2_used.n
    );
}

/// Print the full metrics of one bot seat record and one `.yrpX` record (`--nocapture` shows them).
#[test]
fn print_two_games_metrics() {
    for name in ["bot-seat-001-0.json.gz", "bot-yrpx-001.json.gz"] {
        let rec = load(name);
        let body = serde_json::to_string_pretty(&all_metrics(&rec)).unwrap();
        println!(
            "\n=== {name} (kind {}, source {}, viewer {:?}) ===\n{body}",
            rec.kind, rec.source, rec.viewer
        );
    }
    // A seat record keeps both seats' public counts even though only the viewer's rows exist.
    let rec = load("bot-seat-001-0.json.gz");
    let viewer = rec.viewer.expect("a seat record has a viewer") as usize;
    let m = all_metrics(&rec);
    assert_eq!(rec.kind, "seat");
    assert!(!m.resources.by_seat[1 - viewer].is_empty());
    assert!(matches!(m.t1_length.by_seat[1 - viewer], Seat::Refused(_)));
    let t1 = t1_length(&rec);
    println!("seat record: t1 turn_player {:?}, viewer t1_length {:?}, t1_plays {:?}", t1.turn_player, t1.by_seat[viewer], t1_plays(&rec).plays);
}

/// Criteria (2) and (4) as `analysis-v1.md` §3 redefined them on 2026-11-25: (2) is a hit only when the
/// seat's last activation of an opponent's turn is followed by a chain window that offered no activation;
/// (4) only when a summon/spsummon or a hand activation was legal at the main-phase end.
#[test]
fn key_turn_criteria_2_and_4_follow_the_tightened_wording() {
    let mut counts = [0usize; 6];
    for path in fixture_paths() {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec = Record::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        for seat in 0..2i64 {
            let Seat::Value(kt) = key_turns(&rec, seat) else {
                continue;
            };
            for hit in &kt.hits {
                counts[hit.criterion as usize] += 1;
                match hit.criterion {
                    2 => {
                        assert!(hit.steps.len() >= 2, "{name} seat {seat} c2: {:?}", hit.steps);
                        let act = row_of(&rec, hit.steps[0]);
                        assert_eq!(act.seat, seat, "{name}: c2 activation seat");
                        assert_ne!(act.tp, seat, "{name}: c2 must be on an opponent's turn");
                        assert_eq!(picked_kind(act), Some("activate"), "{name}: c2 step 0");
                        for step in &hit.steps[1..] {
                            let window = row_of(&rec, *step);
                            assert_eq!(window.turn, act.turn, "{name}: c2 window turn");
                            assert_eq!(window.seat, seat, "{name}: c2 window seat");
                            assert_eq!(window.msg, 0x10, "{name}: c2 window is a chain window");
                            assert!(
                                window.opts.iter().all(|o| o.0 != "activate"),
                                "{name}: c2 window {step:?} offered an activation"
                            );
                            assert!(window.k > act.k, "{name}: c2 window {step:?} is not later");
                        }
                    }
                    4 => {
                        let row = row_of(&rec, hit.steps[0]);
                        assert_eq!(row.seat, seat, "{name}: c4 seat");
                        assert_eq!(row.tp, seat, "{name}: c4 is the seat's own turn");
                        assert_eq!(row.msg, 0xB, "{name}: c4 is a main-phase decision");
                        assert!(
                            matches!(picked_kind(row), Some("to_end" | "to_battle")),
                            "{name}: c4 pick {:?}",
                            picked_kind(row)
                        );
                        let summon = row.opts.iter().any(|o| o.0 == "summon" || o.0 == "spsummon");
                        let hand_activate =
                            row.opts.iter().any(|o| o.0 == "activate" && o.2 == 0x2);
                        assert!(
                            summon || hand_activate,
                            "{name}: c4 row has no summon/spsummon or hand activation: {:?}",
                            row.opts
                        );
                    }
                    _ => {}
                }
            }
        }
    }
    println!(
        "key-turn definitions: c1 {} c2 {} c3 {} c4 {} c5 {}",
        counts[1], counts[2], counts[3], counts[4], counts[5]
    );
    assert!(counts[2] > 0 && counts[4] > 0, "the tightened criteria must still hit something");
}

/// `t1_end_board` is the turn-1 player's field as the viewer sees it: every instance the board marks
/// non-public loses its code and name. Checked against `board`'s `seen` on one record per source and on every
/// seat record (cheap: no replay).
#[test]
fn t1_end_board_never_shows_a_hidden_code() {
    let ctx = ctx();
    let mut checked_records = 0usize;
    let mut instances = 0usize;
    let mut hidden_instances = 0usize;

    let sample = ["engine-BlueEyes-Labrynth-9006.json.gz", "bot-yrpx-001.json.gz"];
    let mut names: Vec<String> = sample.iter().map(|s| s.to_string()).collect();
    for path in fixture_paths() {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec = Record::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        if rec.kind == "seat" && !names.contains(&name) {
            names.push(name);
        }
    }

    for name in &names {
        let rec = load(name);
        let Some(tp) = rec.table.iter().find(|r| r.turn == 1).map(|r| r.tp) else {
            continue;
        };
        let viewers: Vec<i64> = if rec.kind == "seat" {
            vec![rec.viewer.expect("a seat record has a viewer")]
        } else {
            vec![tp, 1 - tp]
        };
        for viewer in viewers {
            let metric = match view::t1_end_board(&rec, viewer, &ctx) {
                Ok(v) => v,
                Err(e) => panic!("{name} viewer {viewer}: t1_end_board failed: {e}"),
            };
            let board = view::board(&rec, viewer, view::Step::TurnEnd(1), &ctx)
                .unwrap_or_else(|e| panic!("{name} viewer {viewer}: board failed: {e}"));
            let player = &board["players"][tp as usize];
            assert_eq!(metric["hand_count"], player["hand"]["count"], "{name}: hand count");
            assert_eq!(
                metric["grave_count"].as_u64().unwrap() as usize,
                player["grave"].as_array().unwrap().len(),
                "{name}: grave count"
            );
            assert_eq!(
                metric["banished_count"].as_u64().unwrap() as usize,
                player["banished"].as_array().unwrap().len(),
                "{name}: banished count"
            );
            for key in ["monsters", "spells"] {
                let shown = metric[key].as_array().unwrap();
                let raw = player[key].as_array().unwrap();
                assert_eq!(shown.len(), raw.len(), "{name}: {key} count");
                for (i, card) in raw.iter().enumerate() {
                    instances += 1;
                    if card["seen"].as_str() != Some("public") {
                        hidden_instances += 1;
                        assert!(
                            shown[i].get("code").is_none() && shown[i].get("name").is_none(),
                            "{name} viewer {viewer} {key}[{i}]: non-public card {:?} kept its identity",
                            card
                        );
                        assert_eq!(shown[i]["seen"], "hidden", "{name}: non-public card is hidden");
                    }
                }
            }
            checked_records += 1;
        }
    }
    println!(
        "t1_end_board: {checked_records} views over {} records, {instances} field instances, \
         {hidden_instances} non-public with no code",
        names.len()
    );
    assert!(checked_records > 50 && hidden_instances > 0);
}

/// Every seat's own-turn LP losses (`analysis-v1.md` §3, B#8): each loss is before - after, a loss whose message names
/// no source says so, and key-turn criterion 3 starts at the seat's first own-turn loss. (The pinned turn-2 drain is
/// a people game: the internal fixture set.)
#[test]
fn lp_lost_own_turn_matches_key_turn_criterion_3() {
    let ctx = ctx();
    let (mut seats, mut losses, mut unnamed) = (0usize, 0usize, 0usize);
    for path in fixture_paths() {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec = Record::load(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let Some(viewer) = rec.viewer else { continue };
        let lp = view::lp_lost_own_turn(&rec, viewer, &ctx).unwrap_or_else(|e| panic!("{name}: {e}"));
        for t in lp["by_seat"][viewer as usize].as_array().unwrap() {
            let turn = t["turn"].as_i64().unwrap();
            for l in t["losses"].as_array().unwrap() {
                losses += 1;
                let (b, a, n) = (l["before"].as_i64().unwrap(), l["after"].as_i64().unwrap(), l["amount"].as_i64().unwrap());
                assert_eq!(b - a, n, "{name}: turn {turn}: {l}");
                if l["source"].is_null() {
                    unnamed += 1;
                    assert!(l["text"].as_str().unwrap_or("").contains("the message names no source"), "{name}: {l}");
                }
            }
        }
        // `lp_lost_own_turn` groups a turn's losses under its turn player, so a loss of the viewer's LP on
        // the opponent's turn is not in `by_seat[viewer]` (bot-seat-009-1 turn 3: 300 damage to seat 1;
        // criterion 3 first sees it on seat 1's next own row, turn 4). Scan the timeline itself for every
        // loss of the viewer's LP, on any turn, to find the drop criterion 3 must name.
        let turns = view::timeline(&rec, viewer, &ctx).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut all: Vec<(Value, i64)> = Vec::new();
        let mut prev = 8000i64;
        for turn in &turns {
            for line in &turn.lines {
                let Some(lp) = line.lp else { continue };
                let now = lp[viewer as usize];
                if line.player == Some(viewer) && now < prev {
                    all.push((
                        serde_json::json!({
                            "step": line.step,
                            "before": prev,
                            "after": now,
                            "amount": prev - now,
                        }),
                        turn.turn,
                    ));
                }
                prev = now;
            }
        }
        seats += 1;
        let kt = match &key_turns_all(&rec).seats[viewer as usize] {
            Seat::Value(v) => v.clone(),
            Seat::Refused(r) => panic!("{name}: the viewer's seat refused: {r:?}"),
        };
        let hit = kt.hits.iter().find(|h| h.criterion == 3);
        // Criterion 3 reads only the table (`KeyInput`): compare every valid viewer row and hit on the
        // first row of the viewer's own turn whose LP is below the previous viewer row. Derive the same
        // expectation here, then check both named steps and that the timeline reports the drop.
        let is_valid = |r: &decklight_analysis::Row| r.valid.opts && r.valid.board && r.valid.codes;
        let mut expected: Option<(usize, Option<usize>)> = None;
        let mut prev = 8000i64;
        for (i, r) in rec.table.iter().enumerate() {
            if r.seat != viewer || !is_valid(r) {
                continue;
            }
            let now = r.lp[viewer as usize];
            if r.tp == viewer && now < prev {
                expected = Some((i, rec.table[..i].iter().rposition(is_valid)));
                break;
            }
            prev = now;
        }
        match (expected, hit) {
            (Some((drop_i, before_i)), Some(h)) => {
                let drop = &rec.table[drop_i];
                assert_eq!(
                    *h.steps.last().expect("criterion 3 has a drop step"),
                    drop.step_id(),
                    "{name}: criterion 3 does not stop at the row that shows the first own-turn loss"
                );
                match before_i {
                    Some(i) => assert_eq!(
                        *h.steps.first().expect("criterion 3 has a first step"),
                        rec.table[i].step_id(),
                        "{name}: criterion 3 does not start at the last decision row before the drop"
                    ),
                    None => assert_eq!(h.steps.len(), 1, "{name}: criterion 3 names a before-row that is not in the table"),
                }
                // The timeline must report the drop's LP as some loss of the viewer (the criterion's
                // step must not invent an LP change the seat never saw).
                let after = drop.lp[viewer as usize];
                assert!(
                    all.iter().any(|(f, _)| f["after"].as_i64() == Some(after)),
                    "{name}: criterion 3's drop to {after} is not a loss in the seat's timeline"
                );
            }
            (None, None) => {}
            (e, h) => panic!("{name}: expected criterion 3 {e:?} but the record has {h:?}"),
        }
    }
    println!("lp_lost_own_turn: {seats} seat records, {losses} losses ({unnamed} with no named source)");
    assert!(seats >= 100 && losses > 0 && unnamed > 0, "coverage: {seats} seats, {losses} losses, {unnamed} unnamed");
}

/// The three new CLI commands exit 0 on a good read and 3 on a refused seat, a repeated game key and an empty
/// requested window (`analysis-v1.md` §5).
#[test]
fn cli_metrics_key_turns_and_corpus_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_decklight-analyze");
    let seat_path = fixtures_dir().join("bot-seat-001-0.json.gz");
    let viewer = Record::load(&seat_path).unwrap().viewer.expect("a seat record has a viewer");
    let (own, other) = (viewer.to_string(), (1 - viewer).to_string());
    let g = seat_path.to_str().unwrap();

    let out = Command::new(bin).args(["metrics", g, "--seat", &own]).output().unwrap();
    assert_eq!(out.status.code(), Some(0), "metrics stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("t1_end_board"),
        "metrics text must include t1_end_board"
    );

    let out = Command::new(bin).args(["key-turns", g, "--seat", &own]).output().unwrap();
    assert_eq!(out.status.code(), Some(0), "key-turns stderr: {}", String::from_utf8_lossy(&out.stderr));

    // The other seat's decisions are not in this seat record: refuse with an action, exit 3.
    let out = Command::new(bin).args(["key-turns", g, "--seat", &other]).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("import the server .yrpX"));

    // A temp corpus with two distinct games: a good window exits 0, an absent one and a repeated key exit 3.
    let dir = std::env::temp_dir().join(format!("ga3d2-corpus-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(&seat_path, dir.join("a.json.gz")).unwrap();
    std::fs::copy(fixtures_dir().join("bot-yrpx-001.json.gz"), dir.join("b.json.gz")).unwrap();
    let dir_s = dir.to_str().unwrap();
    let out = Command::new(bin).args(["corpus", dir_s, "--window", "own_main"]).output().unwrap();
    assert_eq!(out.status.code(), Some(0), "corpus stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("requested windows"));
    let out = Command::new(bin).args(["corpus", dir_s, "--window", "no_such_window"]).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("no rows of window"));
    std::fs::copy(&seat_path, dir.join("c.json.gz")).unwrap();
    let out = Command::new(bin).args(["corpus", dir_s]).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("appears more than once"));
    std::fs::remove_dir_all(&dir).unwrap();
    println!("cli: metrics/key-turns 0, refused seat 3, empty window 3, repeated game 3");
}
