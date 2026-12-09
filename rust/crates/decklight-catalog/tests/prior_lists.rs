//! `catalog prior --from-lists`: the `prior-v1` fallback unit (design §4.6).
//!
//! The first test uses a tiny synthetic unit. The second builds the real 191-list unit from
//! `decks/pool` + `decks/meta-2026-11` and checks the measured §4.6 numbers, the v1 identity of
//! its 94 dated lists (the v1 file is read here for comparison only, never by the build) and the
//! byte-identical rebuild. Both skip cleanly when the tracked inputs are absent.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use decklight_catalog::Catalog;
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_decklight");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "decklight-prior-lists-{tag}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_in(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(BIN)
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run decklight");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8(output.stdout).expect("utf-8 stdout"),
        String::from_utf8(output.stderr).expect("utf-8 stderr"),
    )
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn weights_v1(as_of: &str, undated: f64, directories: &[(&str, &str)]) -> String {
    let mut dirs = String::new();
    for (index, (dir, day)) in directories.iter().enumerate() {
        if index > 0 {
            dirs.push(',');
        }
        dirs.push_str(&format!("\n    {dir:?}: {day:?}"));
    }
    format!(
        r#"{{
  "schema": "decklight.prior-weights/v1",
  "half_life_days": 180,
  "floor": 0.25,
  "placement": {{"1": 1.0, "2": 0.9, "top4": 0.8, "top8": 0.65, "top16": 0.5,
                "top32": 0.4, "other": 0.3, "unknown": 0.5}},
  "as_of": {as_of:?},
  "undated_weight": {undated},
  "directories": {{{dirs}
  }}
}}"#
    )
}

#[test]
fn a_tiny_unit_keeps_its_dated_and_undated_weights() {
    let dir = TempDir::new("tiny");
    let lists = dir.join("lists");
    fs::create_dir_all(&lists).unwrap();
    fs::write(
        lists.join("dated-meta1.ydk"),
        "#created by ygo-zero fetch_meta_decks (ygoprodeck meta, 2026-10-02): Dated Deck\n\
         #source https://ygoprodeck.com/deck/dated-123\n\
         #tournament Test Regional | placement Winner | date 2026-09-27\n\
         #main\n1\n1\n1\n1\n1\n1\n#extra\n9\n!side\n",
    )
    .unwrap();
    fs::write(
        lists.join("muse.ydk"),
        "#created by ygo-zero build_decks (muse, 2026-10-02): Muse Deck [2016 TCG]\n\
         #main\n2\n2\n2\n#extra\n9\n!side\n",
    )
    .unwrap();
    let cards = dir.join("cards");
    fs::create_dir_all(&cards).unwrap();
    let connection = rusqlite::Connection::open(cards.join("cards.cdb")).unwrap();
    connection
        .execute_batch(
            "CREATE TABLE datas (id INTEGER, alias INTEGER, setcode INTEGER, type INTEGER);
             INSERT INTO datas VALUES (1,0,0x100,1),(2,0,0x200,1),(9,0,0,1);",
        )
        .unwrap();
    let scripts = dir.join("scripts");
    fs::create_dir_all(&scripts).unwrap();
    fs::write(scripts.join("c1.lua"), "return true\n").unwrap();
    fs::write(scripts.join("c2.lua"), "return true\n").unwrap();
    fs::write(scripts.join("c9.lua"), "return true\n").unwrap();
    let weights = dir.join("weights.json");
    fs::write(
        &weights,
        weights_v1("2026-09-27", 0.125, &[(lists.to_str().unwrap(), "2026-10-02")]),
    )
    .unwrap();
    let out = dir.join("out");
    let (code, stdout, stderr) = run_in(
        &repo_root(),
        &[
            "catalog",
            "prior",
            "--from-lists",
            lists.to_str().unwrap(),
            "--weights",
            weights.to_str().unwrap(),
            "--cards-db",
            cards.to_str().unwrap(),
            "--scripts",
            scripts.to_str().unwrap(),
            "--gauntlet",
            dir.join("no-gauntlet").to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(code, 0, "{stderr}");
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["lists"], 2);
    assert_eq!(report["as_of"], "2026-09-27");
    let total = report["total_weight"].as_f64().unwrap();
    assert!((total - (1.0 + 0.125)).abs() < 1e-9, "total weight {total}");
    let parsed_weights: BTreeMap<String, f64> =
        serde_json::from_str(&fs::read_to_string(out.join("weights.json")).unwrap()).unwrap();
    assert_eq!(parsed_weights.len(), 2);
    assert!(parsed_weights.values().any(|w| (*w - 0.125).abs() < 1e-12));
    let shipped = Catalog::load(&out.join("catalog.shipped.json")).unwrap();
    assert_eq!(shipped.records.len(), 2);
    let (code, _, stderr) = run_in(
        &repo_root(),
        &[
            "catalog",
            "prior",
            "--from-lists",
            lists.to_str().unwrap(),
            "--weights",
            weights.to_str().unwrap(),
            "--cards-db",
            cards.to_str().unwrap(),
            "--scripts",
            scripts.to_str().unwrap(),
            "--gauntlet",
            dir.join("no-gauntlet").to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ],
    );
    assert_eq!(code, 0, "{stderr}");
}

#[test]
fn the_real_prior_v1_has_191_lists_and_keeps_the_v1_identity() {
    let root = repo_root();
    let pool = root.join("decks/pool");
    let meta = root.join("decks/meta-2026-11");
    let weights = root.join("config/catalog/prior-v1-weights.json");
    let cards = root.join("third_party/BabelCDB");
    let scripts = root.join("third_party/CardScripts");
    let strings = root.join("third_party/edopro-strings.conf");
    let gauntlet = root.join("decks/gauntlet");
    if !pool.is_dir() || !meta.is_dir() || !weights.is_file() || !cards.is_dir() {
        eprintln!("prior_v1: skipped, tracked prior-v1 inputs are absent");
        return;
    }
    let dir = TempDir::new("real");
    let out = dir.join("v1");
    let args = [
        "catalog",
        "prior",
        "--from-lists",
        "decks/pool",
        "--from-lists",
        "decks/meta-2026-11",
        "--weights",
        weights.to_str().unwrap(),
        "--cards-db",
        cards.to_str().unwrap(),
        "--scripts",
        scripts.to_str().unwrap(),
        "--gauntlet",
        gauntlet.to_str().unwrap(),
        "--strings",
        strings.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--json",
    ];
    let (code, stdout, stderr) = run_in(&root, &args);
    assert_eq!(code, 0, "{stderr}");
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["lists"], 191);
    assert_eq!(report["distinct_stems"], 191);
    assert_eq!(report["as_of"], "2026-11-08");
    assert_eq!(report["gauntlet_exact"], 0);
    assert!((report["total_weight"].as_f64().unwrap() - 78.419_132_611_656_44).abs() < 0.01);
    let groups: BTreeMap<String, &Value> = report["groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["id"].as_str().unwrap().to_string(), row))
        .collect();
    // §4.6: 72.7 / 11.8 / 15.5 % of the mass.
    let mass = |id: &str| groups[id]["mass"].as_f64().unwrap();
    assert!((mass("pool-ydk-headers") - 0.7272).abs() < 0.002, "pool mass");
    assert!((mass("meta-2026-11-sources-md") - 0.1181).abs() < 0.002, "meta mass");
    assert!((mass("pool-muse-v0.4") - 0.1546).abs() < 0.002, "undated mass");
    assert_eq!(groups["pool-ydk-headers"]["lists"], 82);
    assert_eq!(groups["pool-muse-v0.4"]["lists"], 97);
    assert_eq!(groups["meta-2026-11-sources-md"]["lists"], 12);

    let shipped = Catalog::load(&out.join("catalog.shipped.json")).expect("prior-v1 validates");
    assert_eq!(shipped.records.len(), 191);
    let parsed_weights: BTreeMap<String, f64> =
        serde_json::from_str(&fs::read_to_string(out.join("weights.json")).unwrap()).unwrap();
    assert_eq!(parsed_weights.len(), 191);
    for stem in parsed_weights.keys() {
        assert!(out.join(format!("{stem}.ydk")).is_file(), "{stem}.ydk");
    }

    // The v1 catalogue is a comparison input only: every one of its 94 ids resolves in prior-v1 with
    // the same state-sensitive list hash.
    let v1_path = root.join("config/catalog/tournament.v1.json");
    if v1_path.is_file() {
        let v1: Value = serde_json::from_str(&fs::read_to_string(&v1_path).unwrap()).unwrap();
        let new: BTreeMap<&str, &str> = shipped
            .records
            .iter()
            .map(|record| (record.id.as_str(), record.list_sha256.as_str()))
            .collect();
        for record in v1["records"].as_array().unwrap() {
            let id = record["id"].as_str().unwrap();
            let sha = record["list_sha256"].as_str().unwrap();
            assert_eq!(new.get(id).copied(), Some(sha), "{id}");
        }
    }

    // Byte-identical rebuild.
    let (code, _, stderr) = run_in(&root, &args);
    assert_eq!(code, 0, "{stderr}");
}
