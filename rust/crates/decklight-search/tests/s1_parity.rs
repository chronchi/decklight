//! The S1 parity gate: `rust/crates/decklight-search/src/s1.rs` against the Python oracle on real product decisions.
//!
//! `scripts/eval/wsp/s1_parity_dump.py` replays the 883 E1 games of the S1 lookup fit (the four `data/cache/wsp_qdata`
//! arms, 19,839 searched decisions) and writes `data/cache/s1_parity/cases.json`: per case the observation columns the
//! features read (`global`, the candidate rows of `actions`), the logged candidate set, the seed and the decision
//! index, plus the oracle's features, cell keys, score bits and take/skip, and the served table itself.
//!
//! Missing file: the test says how to write it and passes (the gate is the dump + this test). Existing but empty: it
//! fails. With the file: every score must match bit for bit (`f64::to_bits`) and every take/skip must be equal.

use std::path::{Path, PathBuf};

use decklight_search::s1::{self, S1Rule};
use serde_json::Value;
use ygoenv_sys::{Obs, ACTION_COLS};

fn cases_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("S1_PARITY_CASES") {
        return Some(PathBuf::from(p));
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/cache/s1_parity/cases.json");
    p.is_file().then_some(p)
}

fn ints(v: &Value, what: &str) -> Vec<i32> {
    v.as_array()
        .unwrap_or_else(|| panic!("s1_parity: {what} is not an array"))
        .iter()
        .map(|x| x.as_i64().unwrap_or_else(|| panic!("s1_parity: {what} holds a non-integer {x}")) as i32)
        .collect()
}

#[test]
fn s1_parity_on_real_decisions() {
    let Some(path) = cases_path() else {
        eprintln!(
            "s1_parity: no cases file; write it with `PYTHONPATH=src .venv/bin/python \
             scripts/eval/wsp/s1_parity_dump.py` (or set S1_PARITY_CASES)"
        );
        return;
    };
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("s1_parity: {}: {e}", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("s1_parity: {}: {e}", path.display()));
    assert_eq!(doc["format"].as_str(), Some("s1-parity-1"), "s1_parity: {}", path.display());
    let table_path = doc["table_path"].as_str().unwrap_or("config/wsp/s1_lookup.json");
    let rule = S1Rule::from_json(&doc["table"], Some(Path::new(table_path)))
        .unwrap_or_else(|e| panic!("s1_parity: embedded table {table_path}: {e}"));
    let cases = doc["cases"].as_array().unwrap_or_else(|| panic!("s1_parity: {} has no cases", path.display()));

    let (mut n, mut ties, mut base, mut searched) = (0usize, 0usize, 0usize, 0usize);
    let (mut bad_score, mut bad_take) = (0usize, 0usize);
    for c in cases {
        let gid = c["gid"].as_str().unwrap_or("?");
        let i = c["i"].as_u64().unwrap_or(0);
        let global = ints(&c["global"], "global");
        let cands = ints(&c["cands"], "cands");
        let rows = c["rows"].as_array().unwrap_or_else(|| panic!("s1_parity: {gid}#{i}: rows is not an array"));

        let mut obs = Obs::zeroed();
        for (j, &x) in global.iter().enumerate() {
            if j < obs.global.len() {
                obs.global[j] = x;
            }
        }
        for (j, &cand) in cands.iter().enumerate() {
            let row = ints(&rows[j], "rows[j]");
            let a = usize::try_from(cand).unwrap_or_else(|_| panic!("s1_parity: {gid}#{i}: candidate {cand}"));
            obs.actions[a * ACTION_COLS..a * ACTION_COLS + ACTION_COLS].copy_from_slice(&row);
            obs.action_mask[a] = 1;
        }

        let feats = s1::decision_features(&obs, &cands).unwrap_or_else(|e| panic!("s1_parity: {gid}#{i}: {e}"));
        assert_eq!(feats.msg, c["msg"].as_i64().unwrap() as i32, "s1_parity: {gid}#{i}: msg");
        assert_eq!(feats.kinds, c["kinds"].as_i64().unwrap(), "s1_parity: {gid}#{i}: kinds");
        assert_eq!(feats.cards, c["cards"].as_i64().unwrap(), "s1_parity: {gid}#{i}: cards");

        let keys = c["keys"].as_array().unwrap_or_else(|| panic!("s1_parity: {gid}#{i}: keys"));
        let (k1, k2) = rule.cell_keys(&feats);
        assert_eq!(k1, keys[0].as_str().unwrap(), "s1_parity: {gid}#{i}: kinds cell");
        assert_eq!(k2, keys[1].as_str().unwrap(), "s1_parity: {gid}#{i}: cards cell");

        let score = rule.score_features(&feats);
        let want = f64::from_bits(c["score_bits"].as_u64().unwrap_or_else(|| panic!("s1_parity: {gid}#{i}: score")));
        if score.to_bits() != want.to_bits() {
            bad_score += 1;
            if bad_score <= 5 {
                eprintln!(
                    "s1_parity: {gid}#{i} score mismatch: rust {score:?} ({:#x}) != python {want:?} ({:#x}) \
                     (cells {k1} {k2})",
                    score.to_bits(),
                    want.to_bits()
                );
            }
        }

        let tie_key = c["tie_key"].as_str().unwrap_or_else(|| panic!("s1_parity: {gid}#{i}: tie_key"));
        let take = rule.takes(score, Some(tie_key)).unwrap_or_else(|e| panic!("s1_parity: {gid}#{i}: {e}"));
        let via_search = rule.search(&obs, &cands, Some(tie_key)).unwrap_or_else(|e| panic!("s1_parity: {gid}#{i}: {e}"));
        assert_eq!(via_search, take, "s1_parity: {gid}#{i}: search() != takes(score())");
        let want_take = c["take"].as_bool().unwrap_or_else(|| panic!("s1_parity: {gid}#{i}: take"));
        if take != want_take {
            bad_take += 1;
            if bad_take <= 5 {
                eprintln!(
                    "s1_parity: {gid}#{i} take mismatch: rust {take} != python {want_take} (score {score:?}, \
                     theta {:?}, tie_key {tie_key})",
                    rule.theta
                );
            }
        }

        n += 1;
        ties += usize::from(c["at_theta"] == Value::Bool(true));
        base += usize::from(c["base_keys"].as_array().is_some_and(|v| !v.is_empty()));
        searched += usize::from(want_take);
    }

    println!(
        "s1 parity: compared {n} cases ({ties} at theta, {base} base-rate, {searched} searched) from {} games: \
         {bad_score} score mismatches, {bad_take} take mismatches",
        doc["counts"]["games_written"]
    );
    assert!(n > 0, "s1_parity: 0 cases in {}", path.display());
    assert!(n >= 2000, "s1_parity: only {n} cases, the gate needs >= 2000");
    assert!(ties >= 200, "s1_parity: only {ties} cases at theta, the tie block needs >= 200");
    assert!(base > 0, "s1_parity: no case exercises the base rate");
    assert_eq!(bad_score, 0, "s1_parity: {bad_score}/{n} scores differ");
    assert_eq!(bad_take, 0, "s1_parity: {bad_take}/{n} take/skip decisions differ");
}
