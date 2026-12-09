//! Parity with the Python reference (`src/decklight/analysis/table.py`): every fixture's rebuilt
//! table must equal the `table` Python stored, row by row, for every §2 column. MyCard records
//! cannot be replayed by our core: validation must pass and a rebuild must refuse.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use decklight_analysis::record::{Record, Row};
use decklight_analysis::table::{Ctx, table_of};
use ygoenv_sys::MAX_OPTIONS;

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/records2")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn diff_rows(a: &Row, b: &Row) -> Vec<&'static str> {
    let mut out = Vec::new();
    if a.k != b.k {
        out.push("k");
    }
    if a.turn != b.turn {
        out.push("turn");
    }
    if a.seat != b.seat {
        out.push("seat");
    }
    if a.tp != b.tp {
        out.push("tp");
    }
    if a.phase != b.phase {
        out.push("phase");
    }
    if a.msg != b.msg {
        out.push("msg");
    }
    if a.window != b.window {
        out.push("window");
    }
    if a.chain != b.chain {
        out.push("chain");
    }
    if a.lp != b.lp {
        out.push("lp");
    }
    if a.count != b.count {
        out.push("count");
    }
    if a.opts != b.opts {
        out.push("opts");
    }
    if a.pick != b.pick {
        out.push("pick");
    }
    if a.valid != b.valid {
        out.push("valid");
    }
    if a.forced != b.forced {
        out.push("forced");
    }
    out
}

#[test]
fn rebuilt_tables_match_the_python_fixtures() {
    let dir = fixtures_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".json.gz"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no fixtures in {}", dir.display());

    let ctx = Ctx::load(&repo_root()).expect("load cards/engine");
    let mut per_source: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut failures: Vec<String> = Vec::new();
    let mut rows_checked = 0usize;
    let mut capped = 0usize;
    let mut mycard = 0usize;

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let rec: Record = Record::load(path).unwrap_or_else(|e| panic!("{name}: {e}"));
        if let Err(e) = decklight_analysis::validate(&rec.raw) {
            failures.push(format!("{name}: validation failed: {e}"));
            continue;
        }
        let stored = rec.table.clone();
        let src = rec.source.clone();
        let entry = per_source.entry(src.clone()).or_insert((0, 0));
        entry.0 += 1;

        if src == "mycard" {
            mycard += 1;
            if table_of(&rec, &ctx, true).is_ok() {
                failures.push(format!("{name}: a MyCard record must refuse a rebuild"));
            }
            if table_of(&rec, &ctx, false).unwrap() != stored {
                failures.push(format!("{name}: the stored table is not returned unchanged"));
            }
            continue;
        }

        let rebuilt = match table_of(&rec, &ctx, true) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{name}: rebuild failed: {e}"));
                continue;
            }
        };
        if rebuilt.len() != stored.len() {
            failures.push(format!("{name}: {} rows rebuilt, {} stored", rebuilt.len(), stored.len()));
        }
        for (i, (got, want)) in rebuilt.iter().zip(stored.iter()).enumerate() {
            // Our env's action space is the first `MAX_OPTIONS` options (`cpp/ygoenv/env.cpp`
            // `Env::settle_fast` truncates `opts_`); the Python table keeps the core's full list. A select
            // over a large Graveyard can offer more (`bot-yrpx-036.json.gz` row 1350: 84), so a rebuild can
            // only reproduce that prefix. Assert the rebuilt list is exactly the exposed prefix and count
            // the rows; everything else must match exactly, including the option count.
            let want_n = want.opts.len();
            let got_n = got.opts.len();
            let capped_row = want_n > MAX_OPTIONS || got_n > MAX_OPTIONS;
            let mut got = got.clone();
            let mut want = want.clone();
            if capped_row {
                let n = want_n.min(MAX_OPTIONS);
                if got_n != n {
                    failures.push(format!(
                        "{name}: row {i} rebuilt {got_n} options where the env exposes {n} (stored {want_n}, cap {MAX_OPTIONS})"
                    ));
                    continue;
                }
                want.opts.truncate(n);
                got.opts.truncate(n);
                capped += 1;
            }
            rows_checked += 1;
            if got == want {
                continue;
            }
            let cols = diff_rows(&got, &want);
            if failures.len() < 40 {
                failures.push(format!(
                    "{name}: row {i} differs in {cols:?}: rebuilt {got:?} stored {want:?}"
                ));
            }
        }
        if rebuilt.len() == stored.len() {
            entry.1 += rebuilt.len();
        }
    }

    let report = per_source
        .iter()
        .map(|(s, (n, r))| format!("{s}: {n} records, {r} rows"))
        .collect::<Vec<_>>()
        .join("; ");
    println!("parity: {rows_checked} rows checked across {} records ({report}); mycard {mycard}", files.len());
    println!(
        "parity: {capped} rows have more than {MAX_OPTIONS} stored options; the rebuilt table matches the \
         env-exposed prefix exactly (the rest is outside our action space)"
    );
    assert!(failures.is_empty(), "parity mismatches ({}):\n{}", failures.len(), failures.join("\n"));
    // coverage: the public fixture set (engine self-play + 56 bot games; FAILED.tsv lists the 4 known client failures);
    // a parity pass over fewer records proves nothing. MyCard records are private (the internal fixture set).
    let n = |s: &str| per_source.get(s).map(|e| e.0).unwrap_or(0);
    assert_eq!((n("engine"), n("yrpx"), n("stream"), mycard), (5, 56, 112, 0), "fixture coverage changed: {report}");
    assert!(rows_checked >= 40_000, "only {rows_checked} rows checked");
}

#[test]
fn a_mycard_record_refuses_a_rebuild_and_keeps_its_stored_table() {
    // No MyCard record is public: relabel an engine record. Its stored table is never rebuilt (no engine replays a
    // MyCard game), only returned.
    let ctx = Ctx::load(&repo_root()).expect("load cards/engine");
    let path = fixtures_dir().join("engine-BlueEyes-Branded-9002.json.gz");
    let mut rec = Record::load(&path).expect("engine fixture");
    rec.source = "mycard".into();
    assert!(table_of(&rec, &ctx, true).is_err(), "a MyCard record must refuse a rebuild");
    assert_eq!(table_of(&rec, &ctx, false).unwrap(), rec.table, "the stored table is returned unchanged");
}
