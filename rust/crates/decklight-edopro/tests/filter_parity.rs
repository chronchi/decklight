//! Differential gate for the per-seat filter: `filter.rs` must equal `edopro/filter.py` byte for byte.
//!
//! `scripts/dev/edopro/filter_parity_dump.py` replays recorded games on the Rust core and writes every raw
//! core message with the Python oracle's output for both viewers to
//! `data/cache/filter_parity/cases.jsonl`. This test asserts the Rust `filtered_message` returns the
//! same bytes (None = None) for every case: the two branches the port used to lack (a DECK/EXTRA
//! confirmation of the viewer's own cards, a hand -> Deck/Extra move as cost/material) and the rest.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use decklight_edopro::filter::filtered_message;
use serde_json::Value;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex length {}", s.len());
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap_or_else(|e| panic!("bad hex {s}: {e}")))
        .collect()
}

fn unhex_opt(v: &Value) -> Option<Vec<u8>> {
    v.as_str().map(unhex)
}

#[test]
fn filter_parity() {
    let root = repo_root();
    let path = std::env::var_os("FILTER_PARITY_CASES")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("data/cache/filter_parity/cases.jsonl"));
    if !path.exists() {
        eprintln!(
            "filter_parity: skipped, {} is not present (run `PYTHONPATH=src .venv/bin/python \
             scripts/dev/edopro/filter_parity_dump.py`)",
            path.display()
        );
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("filter_parity: {}: {e}", path.display()));
    let mut cases = 0usize;
    let mut by_type: BTreeMap<u8, usize> = BTreeMap::new();
    let mut mismatches = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let case: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("filter_parity: {}:{}: {e}", path.display(), line_no + 1));
        let raw = unhex(case["msg"].as_str().expect("msg hex"));
        let want = case["out"].as_array().expect("out array");
        assert_eq!(want.len(), 2, "{}:{}: out must have two viewers", path.display(), line_no + 1);
        cases += 1;
        *by_type.entry(raw[0]).or_default() += 1;
        for viewer in 0..2u8 {
            let expected = unhex_opt(&want[viewer as usize]);
            let got = filtered_message(&raw, viewer).unwrap_or_else(|e| {
                panic!(
                    "{}:{}: viewer {viewer}: filter error {e} on {}",
                    path.display(),
                    line_no + 1,
                    case["msg"].as_str().unwrap_or("?")
                )
            });
            if got != expected {
                mismatches.push(format!(
                    "game {} seed {} viewer {viewer}: filter.rs {} vs filter.py {}",
                    case["game"],
                    case["seed"],
                    got.as_deref().map(hex).unwrap_or_else(|| "None".into()),
                    expected.as_deref().map(hex).unwrap_or_else(|| "None".into()),
                ));
                if mismatches.len() >= 20 {
                    break;
                }
            }
        }
        if mismatches.len() >= 20 {
            break;
        }
    }
    assert!(cases > 0, "filter_parity: {} has no cases", path.display());
    println!("filter_parity: {cases} cases from {} (both viewers)", path.display());
    for (t, n) in &by_type {
        println!("  msg type {t:3}: {n} cases");
    }
    assert!(
        mismatches.is_empty(),
        "filter_parity: {} mismatches (first {}):\n{}",
        mismatches.len(),
        mismatches.len().min(20),
        mismatches.join("\n")
    );
    println!("filter_parity: 0 mismatches on {cases} cases");
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(2 * b.len());
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}
