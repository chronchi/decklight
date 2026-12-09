//! `catalog prior --catalog-full` on the built public unit: the shipped catalogue, the addends and
//! the rebuild identity. Skips when the build inputs/outputs are absent (they are not in git).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use decklight_catalog::Catalog;
use serde_json::Value;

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

fn read_json(path: &Path) -> Option<Value> {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
}

#[test]
fn the_shipped_catalog_is_the_built_prior_unit_and_every_v1_id_resolves() {
    let root = repo_root();
    let public = root.join("data/cache/wsp_prior/public");
    let shipped_path = root.join("config/catalog/tournament.v2.json");
    if !public.is_dir() || !shipped_path.is_file() {
        eprintln!("prior_public: skipped, the built public unit is absent");
        return;
    }
    let shipped = Catalog::load(&shipped_path).expect("the shipped catalogue validates as v2");
    let built = fs::read(public.join("catalog.shipped.json")).expect("built catalog");
    let committed = fs::read(&shipped_path).expect("shipped catalog");
    assert_eq!(built, committed, "config/catalog/tournament.v2.json is the built bytes");

    let weights: BTreeMap<String, f64> = read_json(&public.join("weights.json"))
        .expect("weights.json")
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect();
    assert_eq!(weights.len(), 500, "the unit is 500 lists");
    let selected_shas: BTreeSet<&str> = weights
        .keys()
        .filter_map(|stem| stem.split_once('-').map(|(sha, _)| sha))
        .collect();
    let selected: Vec<_> = shipped
        .records
        .iter()
        .filter(|record| selected_shas.contains(&record.list_sha256[..16]))
        .collect();
    assert_eq!(selected.len(), 500, "500 shipped records are the selected lists");
    let extras = shipped.records.len() - selected.len();

    // Every v1 id resolves; the non-selected records are exactly the v1 ids outside the selection
    // (500 + 48 + 12 - tracked-in-selection).
    let v1_path = root.join("config/catalog/tournament.v1.json");
    if let Some(v1) = read_json(&v1_path) {
        let v1_ids: BTreeSet<&str> = v1["records"]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| record["id"].as_str().unwrap())
            .collect();
        let shipped_ids: BTreeSet<&str> =
            shipped.records.iter().map(|record| record.id.as_str()).collect();
        for id in &v1_ids {
            assert!(shipped_ids.contains(id), "v1 id {id} does not resolve");
        }
        let v1_in_selection = selected
            .iter()
            .filter(|record| v1_ids.contains(record.id.as_str()))
            .count();
        assert_eq!(
            shipped.records.len(),
            500 + (v1_ids.len() - v1_in_selection),
            "the three addends: 500 + (94 - tracked-in-selection)"
        );
        assert_eq!(extras, v1_ids.len() - v1_in_selection);
    }
}
