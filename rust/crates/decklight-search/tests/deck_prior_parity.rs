//! Parity gate for the opponent-deck prior: the Rust `DeckPrior` against the Python oracle's dump.
//!
//! `scripts/eval/wsp/prior_parity_dump.py` writes `data/cache/prior_parity/cases.json` (>= 1000 cases from real games).
//! When the file is present this test asserts, for every case, that the pool (names, codes, exact weights), every
//! unnormalised log posterior (`f64::to_bits`) and the picked deck are identical to Python. It fails on 0 cases; with
//! no dump file it prints that it skipped (the dump is built data, not in git).

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;

use decklight_search::deck_prior::DeckPrior;
use decklight_search::pyrandom::Random;
use serde_json::Value;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust/")
        .parent()
        .expect("rust/crates/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn codes(v: &Value) -> Vec<u32> {
    v.as_array()
        .expect("codes array")
        .iter()
        .map(|x| x.as_u64().expect("code") as u32)
        .collect()
}

#[test]
fn deck_prior_parity() {
    let root = repo_root();
    let path = root.join("data/cache/prior_parity/cases.json");
    if !path.exists() {
        eprintln!("deck_prior_parity: skipped, {} is not present (run scripts/eval/wsp/prior_parity_dump.py)", path.display());
        return;
    }
    let text = std::fs::read_to_string(&path).expect("read cases.json");
    let doc: Value = serde_json::from_str(&text).expect("parse cases.json");

    let dirs: Vec<PathBuf> =
        doc["dirs"].as_array().expect("dirs").iter().map(|v| root.join(v.as_str().expect("dir"))).collect();
    let eps = doc["eps"].as_f64().expect("eps");
    let mut cond = DeckPrior::from_dirs(&dirs, None, true, eps).expect("load conditioned prior");
    let mut blind = DeckPrior::from_dirs(&dirs, None, false, eps).expect("load blind prior");

    let jdecks = doc["decks"].as_array().expect("decks");
    assert_eq!(cond.decks.len(), jdecks.len(), "pool size differs from the Python dump");
    assert!(!cond.decks.is_empty(), "the pool is empty");
    for (i, jd) in jdecks.iter().enumerate() {
        let d = &cond.decks[i];
        assert_eq!(d.name, jd["name"].as_str().expect("name"), "deck {i}: name/order differs");
        assert_eq!(d.main, codes(&jd["main"]), "deck {}: main differs", d.name);
        assert_eq!(d.extra, codes(&jd["extra"]), "deck {}: extra differs", d.name);
        let w = f64::from_bits(jd["weight_bits"].as_u64().expect("weight_bits"));
        assert_eq!(
            d.weight.to_bits(),
            w.to_bits(),
            "deck {}: weight differs (rust {:?} python {:?})",
            d.name,
            d.weight,
            w
        );
    }

    let cases = doc["cases"].as_array().expect("cases");
    assert!(!cases.is_empty(), "cases.json holds 0 cases");
    let mut mismatches = 0usize;
    for (ci, c) in cases.iter().enumerate() {
        let seed = c["seed"].as_i64().expect("seed") as i128;
        let cond_case = c["cond"].as_bool().expect("cond");
        let seen = codes(&c["seen"]);
        let exclude: HashSet<String> =
            c["exclude"].as_array().expect("exclude").iter().map(|v| v.as_str().expect("name").to_string()).collect();
        let exclude_lists: Vec<Vec<u32>> =
            c["exclude_lists"].as_array().expect("exclude_lists").iter().map(codes).collect();
        let sizes = c["sizes"].as_array().map(|a| {
            (a[0].as_u64().expect("main size") as usize, a[1].as_u64().expect("extra size") as usize)
        });
        let want: Vec<u64> =
            c["log_bits"].as_array().expect("log_bits").iter().map(|v| v.as_u64().expect("bits")).collect();
        let p = if cond_case { &mut cond } else { &mut blind };

        let mut case_bad = false;
        let lw = p.log_weights(&seen, &exclude, &exclude_lists);
        if lw.len() != want.len() {
            eprintln!("case {ci}: log_weights has {} decks, the dump {}", lw.len(), want.len());
            case_bad = true;
        } else {
            for (k, (got, &b)) in lw.iter().zip(want.iter()).enumerate() {
                if got.to_bits() != b {
                    eprintln!(
                        "case {ci} (seed {seed}, deck {}): log weight {:?} (bits {:x}) != python {:?} (bits {b:x})",
                        p.decks[k].name,
                        got,
                        got.to_bits(),
                        f64::from_bits(b),
                    );
                    case_bad = true;
                    break;
                }
            }
        }
        let mut rng = Random::from_i128(seed);
        match p.pick_index(&mut rng, &seen, &exclude, &exclude_lists, sizes) {
            Ok(i) => {
                let got = &p.decks[i].name;
                let wanted = c["pick"].as_str().expect("pick");
                if got != wanted {
                    eprintln!("case {ci} (seed {seed}): picked {got:?}, python {wanted:?}");
                    case_bad = true;
                }
            }
            Err(e) => {
                eprintln!("case {ci} (seed {seed}): pick failed: {e}");
                case_bad = true;
            }
        }
        if case_bad {
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} of {} cases mismatch the Python oracle", cases.len());
    println!("compared {} cases ({} decks)", cases.len(), cond.decks.len());
}

/// The prior build's `weights.json` is the loader's input: `DeckPrior::from_dirs` on the built unit
/// must produce one deck per stem, in weight proportion, with no list dropped by the loader. Both
/// units are built data; the test skips when the directory is absent.
#[test]
fn built_prior_units_match_their_weights_file() {
    let root = repo_root();
    for (unit, expected) in [("public", 500usize), ("v1", 191usize)] {
        let dir = root.join("data/cache/wsp_prior").join(unit);
        if !dir.is_dir() {
            eprintln!("built prior {}: skipped, {} is not present", unit, dir.display());
            continue;
        }
        let weights: BTreeMap<String, f64> = serde_json::from_str(
            &std::fs::read_to_string(dir.join("weights.json")).expect("weights.json"),
        )
        .expect("weights.json is an object");
        assert_eq!(weights.len(), expected, "{unit}: stem count");
        let prior = DeckPrior::from_dirs(&[dir.clone()], None, true, 1e-3)
            .unwrap_or_else(|e| panic!("{unit}: load the prior: {e}"));
        assert_eq!(prior.decks.len(), weights.len(), "{unit}: deck count");
        assert!(prior.dropped.is_empty(), "{unit}: the loader dropped {:?}", prior.dropped);
        let total: f64 = weights.values().sum();
        for deck in &prior.decks {
            let raw = weights.get(&deck.name).unwrap_or_else(|| panic!("{unit}: unknown stem {}", deck.name));
            let want = raw / total;
            assert!(
                (deck.weight - want).abs() < 1e-12,
                "{unit}: {} weight {} != {}",
                deck.name,
                deck.weight,
                want
            );
        }
    }
}
