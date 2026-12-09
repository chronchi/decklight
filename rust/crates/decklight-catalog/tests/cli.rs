//! Exercise the real `decklight` executable and compare every machine-readable answer with the
//! shared library operations (ids, sections, counts, provenance and hashes).

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use decklight_catalog::{
    Catalog, CatalogCounts, DateSource, Format, FormatSource, ImportBasis, PlayerSource, Record,
    SCHEMA, Section, SectionCounts, SectionState, Sections, SourceGroup, content_sha256,
    list_sha256, record_sha256,
};
use serde_json::Value;

const BIN: &str = env!("CARGO_BIN_EXE_decklight");

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "decklight-catalog-{tag}-{}",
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

fn section(state: SectionState, cards: &[(u32, u32)]) -> Section {
    Section {
        state,
        cards: cards.iter().copied().collect(),
    }
}

fn count(section: &Section) -> Option<u32> {
    match section.state {
        SectionState::Absent => None,
        SectionState::Empty => Some(0),
        SectionState::Present => Some(section.count()),
    }
}

#[allow(clippy::too_many_arguments)]
fn record(
    id: &str,
    event: &str,
    date: Option<&str>,
    format: Option<Format>,
    label: &str,
    placement: Option<&str>,
    rank: Option<u32>,
    main: Section,
    extra: Section,
    side: Section,
) -> Record {
    let sections = Sections {
        main: main.clone(),
        extra: extra.clone(),
        side: side.clone(),
    };
    let counts = SectionCounts {
        main: count(&main),
        extra: count(&extra),
        side: count(&side),
    };
    let mut record = Record {
        id: id.into(),
        provider: "ygoprodeck".into(),
        url: Some(format!("https://ygoprodeck.com/deck/test-{}", id.trim_start_matches("ygoprodeck:"))),
        event: event.into(),
        event_date: date.map(str::to_string),
        date_source: date.map(|_| DateSource::YdkHeader).unwrap_or(DateSource::Unknown),
        format,
        format_source: if format.is_some() {
            FormatSource::SourcesMd
        } else {
            FormatSource::Unknown
        },
        archetype: decklight_catalog::slugify(label),
        archetype_label: label.into(),
        player: None,
        player_source: PlayerSource::Unknown,
        placement: placement.map(str::to_string),
        placement_rank: rank,
        import: if date.is_some() {
            ImportBasis::YdkHeader
        } else {
            ImportBasis::SourcesMd
        },
        source_path: format!("decks/pool/{id}.ydk"),
        fetched: "2026-10-03".into(),
        sections,
        counts,
        list_sha256: String::new(),
        record_sha256: String::new(),
        source_id: None,
        category_marker: None,
        player_count: None,
        archetype_source: None,
    };
    record.list_sha256 = list_sha256(&record.sections);
    record.record_sha256 = record_sha256(&record).unwrap();
    record
}

fn fixture_catalog() -> Catalog {
    let records = vec![
        record(
            "ygoprodeck:100",
            "Caracas WCQ Regional",
            Some("2026-09-26"),
            None,
            "Sky Striker",
            Some("Top 4"),
            Some(4),
            section(SectionState::Present, &[(111, 3), (999_999_999, 1)]),
            section(SectionState::Present, &[(222, 2)]),
            section(SectionState::Present, &[(333, 1)]),
        ),
        record(
            "ygoprodeck:200",
            "Thessaloniki WCQ Regional",
            Some("2026-09-27"),
            Some(Format::Tcg),
            "Sky Striker",
            Some("Winner"),
            Some(1),
            section(SectionState::Present, &[(111, 2)]),
            section(SectionState::Present, &[(222, 1)]),
            section(SectionState::Absent, &[]),
        ),
        record(
            "ygoprodeck:300",
            "Buenos Aires WCQ Regional",
            None,
            None,
            "Sky Striker R.B.",
            None,
            None,
            section(SectionState::Present, &[(444, 3)]),
            section(SectionState::Empty, &[]),
            section(SectionState::Empty, &[]),
        ),
        record(
            "ygoprodeck:400",
            "YCS Orlando",
            Some("2026-10-01"),
            Some(Format::Tcg),
            "Radiant Typhoon",
            Some("Top 8"),
            Some(8),
            section(SectionState::Present, &[(555, 3)]),
            section(SectionState::Empty, &[]),
            section(SectionState::Present, &[(666, 2)]),
        ),
    ];
    let mut by_import = std::collections::BTreeMap::new();
    let mut by_format = std::collections::BTreeMap::new();
    for record in &records {
        *by_import.entry(record.import.to_string()).or_insert(0) += 1;
        *by_format
            .entry(
                record
                    .format
                    .map(|f| f.as_str().to_string())
                    .unwrap_or_else(|| "unknown".into()),
            )
            .or_insert(0) += 1;
    }
    let content = content_sha256(&records);
    Catalog {
        schema: SCHEMA.into(),
        catalog_version: "fixture-v1".into(),
        notes: vec!["fixture".into()],
        sources: vec![
            SourceGroup {
                id: "headers".into(),
                kind: ImportBasis::YdkHeader,
                path: Some("decks/pool/*-meta*.ydk".into()),
                fetched: Some("2026-10-03".into()),
                records: 3,
                provider: None,
                feed: None,
                endpoint: None,
                terms: None,
            },
            SourceGroup {
                id: "table".into(),
                kind: ImportBasis::SourcesMd,
                path: Some("decks/meta-2026-11/SOURCES.md".into()),
                fetched: Some("2026-11-10".into()),
                records: 1,
                provider: None,
                feed: None,
                endpoint: None,
                terms: None,
            },
        ],
        counts: CatalogCounts {
            records: records.len(),
            by_import,
            by_format,
        },
        records,
        content_sha256: content,
    }
}

fn write_catalog(dir: &TempDir) -> PathBuf {
    let path = dir.join("fixture.v1.json");
    let catalog = fixture_catalog();
    fs::write(&path, serde_json::to_string_pretty(&catalog).unwrap()).unwrap();
    path
}

fn run(args: &[&str]) -> (i32, String, String) {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .expect("run decklight binary");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8(output.stdout).expect("utf-8 stdout"),
        String::from_utf8(output.stderr).expect("utf-8 stderr"),
    )
}

fn run_in(dir: &std::path::Path, args: &[&str]) -> (i32, String, String) {
    let output = Command::new(BIN)
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run decklight binary");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8(output.stdout).expect("utf-8 stdout"),
        String::from_utf8(output.stderr).expect("utf-8 stderr"),
    )
}

fn json(text: &str) -> Value {
    serde_json::from_str(text).expect("valid JSON from the CLI")
}

#[test]
fn search_json_matches_the_library() {
    let dir = TempDir::new("search");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let path = catalog_path.to_str().unwrap();

    let query = decklight_catalog::Query {
        archetype: Some("Sky Striker".into()),
        ..Default::default()
    };
    let expected = catalog.search(&query).unwrap();
    let (code, out, err) = run(&[
        "catalog", "search", "--catalog", path, "--archetype", "Sky Striker", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["catalog_version"], "fixture-v1");
    assert_eq!(got["catalog_content_sha256"], catalog.content_sha256);
    assert_eq!(got["matched"], expected.matched);
    assert_eq!(got["returned"], expected.returned);
    assert_eq!(got["query"]["archetype"], "sky-striker");
    assert_eq!(got["query"]["archetype_match"], "exact");
    let ids: Vec<&str> = got["records"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| record["id"].as_str().unwrap())
        .collect();
    let expected_ids: Vec<&str> = expected.records.iter().map(|record| record.id.as_str()).collect();
    assert_eq!(ids, expected_ids);
    assert_eq!(ids, ["ygoprodeck:200", "ygoprodeck:100"]);

    // The limit never changes `matched`; the echoed query names the rule.
    let (code, out, err) = run(&[
        "catalog", "search", "--catalog", path, "--archetype", "sky-striker", "--limit", "1",
        "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["matched"], 2);
    assert_eq!(got["returned"], 1);
    assert_eq!(got["query"]["limit"], 1);
    assert_eq!(got["records"][0]["id"], "ygoprodeck:200");

    let (_, out, _) = run(&[
        "catalog", "search", "--catalog", path, "--archetype", "sky-striker",
        "--archetype-match", "prefix", "--json",
    ]);
    assert_eq!(json(&out)["matched"], 3);

    // Format and date filters count records whose field is unknown, they do not default them.
    let (_, out, _) = run(&["catalog", "search", "--catalog", path, "--format", "tcg", "--json"]);
    let got = json(&out);
    assert_eq!(got["matched"], 2);
    assert_eq!(got["excluded"]["format_unknown"], 2);

    let (_, out, _) = run(&[
        "catalog", "search", "--catalog", path, "--from", "2026-09-27", "--json",
    ]);
    let got = json(&out);
    assert_eq!(got["matched"], 2);
    assert_eq!(got["excluded"]["date_unknown"], 1);

    let (_, out, _) = run(&["catalog", "search", "--catalog", path, "--rank-max", "4", "--json"]);
    let got = json(&out);
    assert_eq!(got["matched"], 2);
    assert_eq!(got["excluded"]["placement_unknown"], 1);

    // Human output says the same counts and never presents a missing format as a verdict.
    let (code, out, err) = run(&[
        "catalog", "search", "--catalog", path, "--archetype", "sky-striker", "--limit", "1",
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("matched 2, returned 1 (limit 1)"), "{out}");
    assert!(out.contains("not a legality claim"), "{out}");
    assert!(out.contains("unknown"), "{out}");
}

#[test]
fn show_json_matches_the_library() {
    let dir = TempDir::new("show");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let path = catalog_path.to_str().unwrap();

    let (code, out, err) = run(&[
        "catalog", "show", "ygoprodeck:200", "--catalog", path, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    let expected = serde_json::to_value(catalog.require("ygoprodeck:200").unwrap()).unwrap();
    assert_eq!(got["record"], expected);
    assert_eq!(got["record"]["sections"]["side"]["state"], "absent");
    assert!(got["record"]["counts"]["side"].is_null());
    assert_eq!(got["record"]["format"], "tcg");
    assert_eq!(got["record"]["format_source"], "sources_md");
    assert_eq!(got["record"]["event_date"], "2026-09-27");
    assert_eq!(got["record"]["import"], "ydk_header");
    assert_eq!(got["record"]["player"], Value::Null);

    let (code, out, err) = run(&[
        "catalog", "show", "ygoprodeck:300", "--catalog", path, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert!(got["record"]["event_date"].is_null());
    assert_eq!(got["record"]["date_source"], "unknown");
    assert!(got["record"]["format"].is_null());
    assert_eq!(got["record"]["format_source"], "unknown");
    assert_eq!(got["record"]["sections"]["extra"]["state"], "empty");

    let (code, out, err) = run(&["catalog", "show", "ygoprodeck:200", "--catalog", path]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("side: absent (unknown cards)"), "{out}");
    assert!(out.contains("format: tcg (source: SourcesMd"), "{out}");
    assert!(out.contains("not a legality claim"), "{out}");
}

#[test]
fn export_round_trip_and_integrity() {
    let dir = TempDir::new("export");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let path = catalog_path.to_str().unwrap();
    let ydk_path = dir.join("ss.ydk");
    let manifest_path = dir.join("ss.manifest.json");
    let ydk = ydk_path.to_str().unwrap();
    let manifest = manifest_path.to_str().unwrap();

    let record = catalog.require("ygoprodeck:100").unwrap();
    let (code, out, err) = run(&[
        "catalog", "export", "ygoprodeck:100", "--catalog", path, "--ydk", ydk,
        "--manifest", manifest,
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("exported ygoprodeck:100"), "{out}");

    let written = fs::read_to_string(&ydk_path).unwrap();
    assert_eq!(written, catalog.ydk(record));
    assert_eq!(written.matches("999999999\n").count(), 1, "unknown passcode preserved");
    let parsed = decklight_catalog::parse_ydk(&written).unwrap();
    assert_eq!(parsed.main, vec![111, 111, 111, 999_999_999]);
    assert_eq!(parsed.extra, vec![222, 222]);
    assert_eq!(parsed.side, vec![333]);

    let written_manifest: Value = serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let expected = catalog.export_manifest(record, &catalog.ydk(record), true);
    assert_eq!(written_manifest, serde_json::to_value(&expected).unwrap());
    assert_eq!(written_manifest["schema"], "decklight.catalog-export/v1");
    assert_eq!(written_manifest["verified"], true);
    assert_eq!(written_manifest["record"]["list_sha256"], record.list_sha256);
    assert_eq!(written_manifest["record"]["record_sha256"], record.record_sha256);

    // Rewriting without --force is refused, with --force it is byte-identical again.
    let (code, _, err) = run(&[
        "catalog", "export", "ygoprodeck:100", "--catalog", path, "--ydk", ydk,
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("already exists"), "{err}");
    let (code, _, err) = run(&[
        "catalog", "export", "ygoprodeck:100", "--catalog", path, "--ydk", ydk, "--force",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(fs::read_to_string(&ydk_path).unwrap(), written);

    // A record whose source had no side keeps that in the manifest while the YDK is complete.
    let side_ydk = dir.join("side.ydk");
    let side_manifest = dir.join("side.manifest.json");
    let (code, out, err) = run(&[
        "catalog", "export", "ygoprodeck:200", "--catalog", path, "--ydk",
        side_ydk.to_str().unwrap(), "--manifest", side_manifest.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("side is absent"), "{err}");
    let got = json(&out);
    assert_eq!(got["lossy_sections"], serde_json::json!(["side"]));
    assert_eq!(got["record"]["sections"]["side"]["state"], "absent");
    assert!(got["record"]["counts"]["side"].is_null());
    let side_text = fs::read_to_string(&side_ydk).unwrap();
    assert!(side_text.ends_with("!side\n"), "{side_text:?}");

    // Default output (no --ydk/--manifest) is still the JSON provenance manifest.
    let (code, out, err) = run(&["catalog", "export", "ygoprodeck:300", "--catalog", path]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["record"]["id"], "ygoprodeck:300");
    assert_eq!(got["verified"], true);
    assert_eq!(got["record"]["sections"]["extra"]["state"], "empty");
}

#[test]
fn export_rejects_aliasing_paths_before_writing() {
    let dir = TempDir::new("export-alias");
    let catalog = write_catalog(&dir);
    let catalog_path = catalog.to_str().unwrap();
    let original = fs::read(&catalog).unwrap();
    let output = dir.join("list.ydk");
    let alias = dir.join("./list.ydk");
    let output = output.to_str().unwrap();
    let alias = alias.to_str().unwrap();
    for manifest in [alias, catalog_path] {
        let (code, _, err) = run(&[
            "catalog", "export", "ygoprodeck:100", "--catalog", catalog_path,
            "--ydk", output, "--manifest", manifest, "--force",
        ]);
        assert_eq!(code, 2, "{err}");
        assert!(err.contains("must be separate"), "{err}");
    }
    assert!(!PathBuf::from(output).exists());
    assert_eq!(fs::read(catalog).unwrap(), original);
}

#[test]
fn failures_are_loud_and_typed() {
    let dir = TempDir::new("fail");
    let catalog_path = write_catalog(&dir);
    let path = catalog_path.to_str().unwrap();

    let (code, _, err) = run(&["catalog", "show", "ygoprodeck:999", "--catalog", path]);
    assert_eq!(code, 3);
    assert!(err.contains("ygoprodeck:999"), "{err}");

    let missing = dir.join("missing.json");
    let (code, _, err) = run(&["catalog", "search", "--catalog", missing.to_str().unwrap()]);
    assert_eq!(code, 2);
    assert!(err.contains(missing.to_str().unwrap()), "{err}");

    let (code, _, err) = run(&["catalog", "search", "--catalog", path, "--format", "modern"]);
    assert_eq!(code, 2);
    assert!(err.contains("tcg, ocg"), "{err}");

    let (code, _, err) = run(&["catalog", "search", "--catalog", path, "--from", "26-09-26"]);
    assert_eq!(code, 2);
    assert!(err.contains("YYYY-MM-DD"), "{err}");

    let (code, _, err) = run(&["catalog", "search", "--catalog", path, "--nope"]);
    assert_eq!(code, 2);
    assert!(err.contains("unknown search option"), "{err}");

    let (code, _, err) = run(&["catalog", "show", "--catalog", path]);
    assert_eq!(code, 2);
    assert!(err.contains("needs a record ID"), "{err}");

    // A tampered card count is rejected before any command runs.
    let mut tampered: Value = serde_json::from_str(&fs::read_to_string(&catalog_path).unwrap()).unwrap();
    tampered["records"][0]["sections"]["main"]["cards"][0][1] = serde_json::json!(1);
    let bad = dir.join("tampered.json");
    fs::write(&bad, serde_json::to_string(&tampered).unwrap()).unwrap();
    let (code, _, err) = run(&["catalog", "search", "--catalog", bad.to_str().unwrap()]);
    assert_eq!(code, 1, "{err}");
    assert!(err.contains("integrity") || err.contains("cards/count"), "{err}");
}

#[test]
fn help_is_available_without_a_catalog() {
    let (code, out, err) = run(&["--help"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("decklight catalog search"), "{out}");
    assert!(out.contains("not a legality statement"), "{out}");
}

// ---------------------------------------------------------------------------------------------
// deck draft

fn write_changes(dir: &TempDir, name: &str, changes: &serde_json::Value) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, serde_json::to_string_pretty(changes).unwrap()).unwrap();
    path
}

#[test]
fn deck_draft_empty_matches_the_library_and_exports() {
    let dir = TempDir::new("draft-empty");
    let changes_json = serde_json::json!([
        {"op": "add", "section": "main", "code": 111, "count": 3},
        {"op": "add", "section": "extra", "code": 222, "count": 2},
        {"op": "add", "section": "side", "code": 333, "count": 1}
    ]);
    let changes_path = write_changes(&dir, "changes.json", &changes_json);
    let changes = decklight_catalog::Change::parse_all(&changes_json).unwrap();
    let base = decklight_catalog::empty_base();
    let expected = decklight_catalog::draft(&base, &changes, None).unwrap();

    let path = changes_path.to_str().unwrap();
    let (code, out, err) = run(&["deck", "draft", "--base", "empty", "--changes", path, "--json"]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got, serde_json::to_value(&expected).unwrap());
    assert_eq!(got["schema"], "decklight.draft-result/v1");
    assert_eq!(got["base"]["kind"], "empty");
    assert_eq!(got["sections"]["main"]["state"], "present");
    assert_eq!(got["sections"]["main"]["cards"], serde_json::json!([[111, 3]]));
    assert_eq!(got["sections"]["extra"]["cards"], serde_json::json!([[222, 2]]));
    assert_eq!(got["sections"]["side"]["cards"], serde_json::json!([[333, 1]]));
    assert_eq!(got["counts"], serde_json::json!({"main": 3, "extra": 2, "side": 1}));
    assert_eq!(got["diff"]["cards"].as_array().unwrap().len(), 3);
    assert_eq!(got["diff"]["sections"].as_array().unwrap().len(), 3);
    assert_eq!(got["source"], serde_json::Value::Null);
    assert_eq!(got["validation"]["ruleset"], "standard-structural");
    assert!(got["validation"]["coverage"]["banlist"].as_str().unwrap().starts_with("unavailable"));
    assert_eq!(got["export"], serde_json::Value::Null);

    let ydk_path = dir.join("draft.ydk");
    let ydk = ydk_path.to_str().unwrap();
    let (code, out, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", path, "--ydk", ydk, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(
        fs::read_to_string(&ydk_path).unwrap(),
        "#created by decklight\n#main\n111\n111\n111\n#extra\n222\n222\n!side\n333\n"
    );
    let got = json(&out);
    assert_eq!(got["export"]["verified"], true);
    assert_eq!(got["export"]["lossy_sections"], serde_json::json!([]));
    assert_eq!(got["export"]["path"], ydk);
    assert_eq!(got["export"]["ydk_sha256"].as_str().unwrap().len(), 64);

    // Human output names the structural limits and never claims tournament legality.
    let (code, out, err) = run(&["deck", "draft", "--base", "empty", "--changes", path]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("structural validation, not current tournament legality"), "{out}");
    assert!(out.contains("no banlist"), "{out}");
    assert!(out.contains("diff:"), "{out}");
}

#[test]
fn deck_draft_catalog_zero_op_preserves_identity_and_parity() {
    let dir = TempDir::new("draft-catalog");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let path = catalog_path.to_str().unwrap();
    let record = catalog.require("ygoprodeck:100").unwrap();
    let base = catalog.base_content("ygoprodeck:100").unwrap();
    let expected = decklight_catalog::draft(&base, &[], None).unwrap();
    assert_eq!(expected.list_sha256, record.list_sha256);
    assert_eq!(expected.sections, record.sections);
    assert_eq!(expected.ydk(), catalog.ydk(record));
    assert!(expected.diff.cards.is_empty());
    assert!(expected.diff.sections.is_empty());

    let changes_path = write_changes(&dir, "none.json", &serde_json::json!([]));
    let (code, out, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:100",
        "--changes", changes_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got, serde_json::to_value(&expected).unwrap());
    assert_eq!(got["base"]["kind"], "catalog");
    assert_eq!(got["base"]["id"], "ygoprodeck:100");
    assert_eq!(got["base"]["record_sha256"], record.record_sha256);
    assert_eq!(got["base"]["catalog_version"], "fixture-v1");
    assert_eq!(got["base"]["catalog_content_sha256"], catalog.content_sha256);
    assert_eq!(got["source"]["record_id"], "ygoprodeck:100");
    assert_eq!(got["source"]["event"], "Caracas WCQ Regional");
    assert_eq!(got["source"]["format"], serde_json::Value::Null);

    let ydk_path = dir.join("record.ydk");
    let (code, out, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:100",
        "--changes", changes_path.to_str().unwrap(), "--ydk", ydk_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(fs::read_to_string(&ydk_path).unwrap(), catalog.ydk(record));
    assert_eq!(json(&out)["export"]["lossy_sections"], serde_json::json!([]));
}

#[test]
fn deck_draft_ydk_base_matches_the_catalog_record() {
    let dir = TempDir::new("draft-ydk");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let record = catalog.require("ygoprodeck:100").unwrap();
    let source = dir.join("base.ydk");
    fs::write(&source, catalog.ydk(record)).unwrap();

    let base = decklight_catalog::ydk_base(&source).unwrap();
    assert_eq!(base.identity.list_sha256(), record.list_sha256);
    let expected = decklight_catalog::draft(&base, &[], None).unwrap();
    assert_eq!(expected.sections, record.sections);
    assert_eq!(expected.ydk(), catalog.ydk(record));

    let changes_path = write_changes(&dir, "none.json", &serde_json::json!([]));
    let spec = format!("ydk:{}", source.display());
    let (code, out, err) = run(&[
        "deck", "draft", "--base", &spec, "--changes", changes_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got, serde_json::to_value(&expected).unwrap());
    assert_eq!(got["base"]["kind"], "ydk");
    assert_eq!(got["base"]["path"], source.display().to_string());
    assert_eq!(got["base"]["source_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(got["counts"]["main"], 4);
    assert_eq!(got["counts"]["side"], 1);
}

#[test]
fn deck_draft_stale_base_exits_4_without_writing() {
    let dir = TempDir::new("draft-stale");
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let record = catalog.require("ygoprodeck:100").unwrap();
    let path = catalog_path.to_str().unwrap();
    let changes_path = write_changes(&dir, "none.json", &serde_json::json!([]));
    let out_path = dir.join("stale.ydk");

    let wrong = "0".repeat(64);
    let (code, _, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:100",
        "--changes", changes_path.to_str().unwrap(), "--expect-list-sha256", &wrong,
        "--ydk", out_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 4, "{err}");
    assert!(err.contains("does not match"), "{err}");
    assert!(!out_path.exists());

    let (code, _, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:100",
        "--changes", changes_path.to_str().unwrap(), "--expect-list-sha256", &record.list_sha256,
        "--ydk", out_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(out_path.exists());

    let (code, _, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(),
        "--expect-list-sha256", "not-hex",
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("64 hexadecimal"), "{err}");
}

#[test]
fn deck_draft_edit_errors_are_typed_and_leave_no_output() {
    let dir = TempDir::new("draft-errors");
    let changes_path = dir.join("changes.json");
    let out_path = dir.join("out.ydk");
    let cases: Vec<(serde_json::Value, &str)> = vec![
        (serde_json::json!([{"op": "add", "section": "main", "code": 1, "count": 0}]), "between 1 and 200"),
        (serde_json::json!([{"op": "add", "section": "main", "code": 1, "count": -1}]), "must be an integer"),
        (serde_json::json!([{"op": "add", "section": "main", "code": 1, "count": 1.5}]), "must be an integer"),
        (serde_json::json!([{"op": "add", "section": "main", "code": 1, "count": 1, "nope": 1}]), "unknown field"),
        (serde_json::json!([{"op": "copy", "section": "main", "code": 1, "count": 1}]), "unknown op"),
        (serde_json::json!([{"op": "add", "section": "deck", "code": 1, "count": 1}]), "main, extra or side"),
        (serde_json::json!([{"op": "move", "from": "main", "to": "main", "code": 1, "count": 1}]), "same-section"),
        (serde_json::json!([{"op": "remove", "section": "main", "code": 1, "count": 1}]), "only 0 present"),
        (serde_json::json!([{"op": "add", "section": "main", "code": 1, "count": 201}]), "between 1 and 200"),
    ];
    for (changes, needle) in cases {
        fs::write(&changes_path, serde_json::to_string(&changes).unwrap()).unwrap();
        let (code, _, err) = run(&[
            "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(),
            "--ydk", out_path.to_str().unwrap(),
        ]);
        assert_eq!(code, 2, "{err}");
        assert!(err.contains("change 0"), "{err}");
        assert!(err.contains(needle), "{err}");
        assert!(!out_path.exists(), "{}", err);
    }

    // A base plus an add that would cross the 200-card editor bound fails before materialising.
    let base = dir.join("big.ydk");
    let mut text = String::from("#created by decklight\n#main\n");
    for code in 1..=199 {
        text.push_str(&format!("{code}\n"));
    }
    text.push_str("#extra\n!side\n");
    fs::write(&base, text).unwrap();
    fs::write(
        &changes_path,
        serde_json::to_string(&serde_json::json!([
            {"op": "add", "section": "main", "code": 999, "count": 2}
        ]))
        .unwrap(),
    )
    .unwrap();
    let spec = format!("ydk:{}", base.display());
    let (code, _, err) = run(&[
        "deck", "draft", "--base", &spec, "--changes", changes_path.to_str().unwrap(),
        "--ydk", out_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("200-card"), "{err}");
    assert!(!out_path.exists());
}

#[test]
fn deck_draft_absent_sections_refuse_edits_and_empty_sections_accept_them() {
    let dir = TempDir::new("draft-absent");
    let catalog_path = write_catalog(&dir);
    let path = catalog_path.to_str().unwrap();
    let changes_path = dir.join("changes.json");

    // Fixture record 200 has an absent side.
    for changes in [
        serde_json::json!([{"op": "add", "section": "side", "code": 333, "count": 1}]),
        serde_json::json!([{"op": "remove", "section": "side", "code": 333, "count": 1}]),
        serde_json::json!([{"op": "move", "from": "main", "to": "side", "code": 111, "count": 1}]),
    ] {
        fs::write(&changes_path, serde_json::to_string(&changes).unwrap()).unwrap();
        let (code, _, err) = run(&[
            "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:200",
            "--changes", changes_path.to_str().unwrap(),
        ]);
        assert_eq!(code, 2, "{err}");
        assert!(err.contains("absent sections refuse edits"), "{err}");
    }

    // Fixture record 300 has an empty extra: an add is allowed and makes it present.
    let changes = serde_json::json!([{"op": "add", "section": "extra", "code": 222, "count": 1}]);
    fs::write(&changes_path, serde_json::to_string(&changes).unwrap()).unwrap();
    let (code, out, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:300",
        "--changes", changes_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["sections"]["extra"]["state"], "present");
    assert_eq!(got["sections"]["extra"]["cards"], serde_json::json!([[222, 1]]));
    assert_eq!(got["diff"]["sections"], serde_json::json!([
        {"section": "extra", "from": "empty", "to": "present"}
    ]));

    // A no-op draft on the absent record keeps absence and reports the lossy export.
    let none = write_changes(&dir, "none.json", &serde_json::json!([]));
    let ydk_path = dir.join("absent.ydk");
    let (code, out, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:200",
        "--changes", none.to_str().unwrap(), "--ydk", ydk_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["sections"]["side"]["state"], "absent");
    assert!(got["counts"]["side"].is_null());
    assert_eq!(got["export"]["lossy_sections"], serde_json::json!(["side"]));
    assert!(fs::read_to_string(&ydk_path).unwrap().ends_with("!side\n"));
}

#[test]
fn deck_draft_illegal_result_is_reported_not_rejected() {
    let dir = TempDir::new("draft-illegal");
    let changes = serde_json::json!([
        {"op": "add", "section": "main", "code": 123, "count": 4}
    ]);
    let changes_path = write_changes(&dir, "changes.json", &changes);
    let (code, out, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let got = json(&out);
    assert_eq!(got["validation"]["ok"], false);
    let kinds: Vec<&str> = got["validation"]["problems"]
        .as_array()
        .unwrap()
        .iter()
        .map(|problem| problem["kind"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, vec!["main_count", "copies"]);
    assert_eq!(got["sections"]["main"]["cards"], serde_json::json!([[123, 4]]));
}

#[test]
fn deck_draft_export_refuses_inputs_store_and_existing_paths() {
    let dir = TempDir::new("draft-paths");
    let catalog_path = write_catalog(&dir);
    let path = catalog_path.to_str().unwrap();
    let base_path = dir.join("base.ydk");
    let catalog = Catalog::load(&catalog_path).unwrap();
    fs::write(&base_path, catalog.ydk(catalog.require("ygoprodeck:100").unwrap())).unwrap();
    let changes_path = write_changes(&dir, "changes.json", &serde_json::json!([]));
    let original_base = fs::read(&base_path).unwrap();
    let original_catalog = fs::read(&catalog_path).unwrap();

    let spec = format!("ydk:{}", base_path.display());
    let (code, _, err) = run(&[
        "deck", "draft", "--base", &spec, "--changes", changes_path.to_str().unwrap(),
        "--ydk", base_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("separate from the base YDK"), "{err}");
    assert_eq!(fs::read(&base_path).unwrap(), original_base);

    let (code, _, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(),
        "--ydk", changes_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("separate from the changes file"), "{err}");

    let (code, _, err) = run(&[
        "deck", "draft", "--catalog", path, "--base", "catalog:ygoprodeck:100",
        "--changes", changes_path.to_str().unwrap(), "--ydk", path,
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("separate from the input catalog"), "{err}");
    assert_eq!(fs::read(&catalog_path).unwrap(), original_catalog);

    let store = dir.join("decks/user");
    fs::create_dir_all(&store).unwrap();
    let store_path = store.join("draft.ydk");
    let (code, _, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(),
        "--ydk", store_path.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("decks/user"), "{err}");
    assert!(!store_path.exists());

    let existing = dir.join("existing.ydk");
    fs::write(&existing, "keep me\n").unwrap();
    let (code, _, err) = run(&[
        "deck", "draft", "--base", "empty", "--changes", changes_path.to_str().unwrap(),
        "--ydk", existing.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("already exists"), "{err}");
    assert_eq!(fs::read_to_string(&existing).unwrap(), "keep me\n");
}

#[test]
fn deck_draft_help_names_the_contract() {
    let (code, out, err) = run(&["--help"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("decklight deck draft"), "{out}");
    assert!(out.contains("--expect-list-sha256"), "{out}");
    assert!(out.contains("not a claim of current tournament legality"), "{out}");
}

// ---------------------------------------------------------------------------------------------
// saved decks

fn saved_store(dir: &TempDir, name: &str) -> PathBuf {
    let path = dir.join(name);
    fs::create_dir_all(&path).expect("create saved store");
    path
}

fn store_arg(store: &PathBuf) -> String {
    store.to_str().expect("utf-8 store path").to_string()
}

fn listed(out: &str) -> Value {
    json(out)
}

#[test]
fn deck_saved_create_show_save_state_round_trip_and_stale() {
    let dir = TempDir::new("saved-roundtrip");
    let store = saved_store(&dir, "decks/user");
    let store = store_arg(&store);
    let first = write_changes(
        &dir,
        "first.json",
        &serde_json::json!([
            {"op": "add", "section": "main", "code": 111, "count": 3},
            {"op": "add", "section": "main", "code": 112, "count": 1},
            {"op": "add", "section": "extra", "code": 222, "count": 1}
        ]),
    );
    let second = write_changes(
        &dir,
        "second.json",
        &serde_json::json!([{"op": "add", "section": "main", "code": 113, "count": 1}]),
    );

    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "empty", "--name", "My Deck",
        "--changes", first.to_str().unwrap(), "--op", "create-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let created = json(&out);
    assert_eq!(created["schema"], "decklight.saved-deck-saved/v1");
    assert_eq!(created["state"], "draft");
    assert_eq!(created["rev"], 1);
    assert_eq!(created["name"], "My Deck");
    assert_eq!(created["base"]["kind"], "empty");
    assert_eq!(created["diff"]["cards"].as_array().unwrap().len(), 3);
    let id = created["id"].as_str().unwrap().to_string();
    assert!(id.starts_with("my-deck-"), "{id}");
    let list_sha = created["list_sha256"].as_str().unwrap().to_string();
    assert_eq!(list_sha.len(), 64);

    // A repeated create with the same operation key and request returns the same record.
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "empty", "--name", "My Deck",
        "--changes", first.to_str().unwrap(), "--op", "create-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["id"], id);
    let (_, out, _) = run(&["deck", "list", "--store", &store, "--json"]);
    assert_eq!(listed(&out)["count"], 1);
    assert_eq!(listed(&out)["decks"][0]["id"], id);
    assert_eq!(listed(&out)["decks"][0]["state"], "draft");
    assert_eq!(listed(&out)["decks"][0]["rev"], 1);

    // The same operation key with a different request is a conflict, not a second deck.
    let other = write_changes(
        &dir,
        "other.json",
        &serde_json::json!([{"op": "add", "section": "main", "code": 999, "count": 1}]),
    );
    let (code, _, err) = run(&[
        "deck", "create", "--store", &store, "--from", "empty", "--name", "Other",
        "--changes", other.to_str().unwrap(), "--op", "create-1", "--json",
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("different request"), "{err}");

    // The same id appears by id and by unique name in a later process.
    for key in [id.as_str(), "My Deck"] {
        let (code, out, err) = run(&["deck", "show", key, "--store", &store, "--json"]);
        assert_eq!(code, 0, "{err}");
        let shown = json(&out);
        assert_eq!(shown["schema"], "decklight.saved-deck/v1");
        assert_eq!(shown["id"], id);
        assert_eq!(shown["state"], "draft");
        assert_eq!(shown["rev"], 1);
        assert_eq!(shown["list_sha256"], list_sha);
        assert_eq!(shown["counts"]["main"], 4);
        assert_eq!(shown["counts"]["extra"], 1);
        assert_eq!(shown["counts"]["side"], 0);
        assert!(shown["ydk"].as_str().unwrap().contains("#main"));
    }

    // Update with the revision it was based on.
    let (code, out, err) = run(&[
        "deck", "save", "My Deck", "--store", &store, "--rev", "1",
        "--changes", second.to_str().unwrap(), "--op", "edit-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let saved = json(&out);
    assert_eq!(saved["id"], id);
    assert_eq!(saved["state"], "draft");
    assert_eq!(saved["rev"], 2);
    assert_eq!(saved["counts"]["main"], 5);

    // A stale revision changes nothing and names the winner.
    let before = fs::read_to_string(PathBuf::from(&store).join(format!("{id}.ydk"))).unwrap();
    let (code, _, err) = run(&[
        "deck", "save", "My Deck", "--store", &store, "--rev", "1",
        "--changes", second.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 4, "{err}");
    assert!(err.contains("now revision 2"), "{err}");
    let after = fs::read_to_string(PathBuf::from(&store).join(format!("{id}.ydk"))).unwrap();
    assert_eq!(before, after);
    let (_, out, _) = run(&["deck", "show", &id, "--store", &store, "--json"]);
    assert_eq!(json(&out)["rev"], 2);

    // A repeated metadata update with the same operation key and request replays the current
    // record instead of bumping the revision again.
    let (code, out, err) = run(&[
        "deck", "update", &id, "--store", &store, "--rev", "2",
        "--name", "My Deck Renamed", "--op", "rename-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["name"], "My Deck Renamed");
    assert_eq!(json(&out)["rev"], 3);
    let (code, out, err) = run(&[
        "deck", "update", &id, "--store", &store, "--rev", "2",
        "--name", "My Deck Renamed", "--op", "rename-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["rev"], 3);

    // An unknown id is a stable not-found failure.
    let (code, _, err) = run(&["deck", "show", "missing-deck", "--store", &store, "--json"]);
    assert_eq!(code, 3, "{err}");
    assert!(err.contains("unknown saved deck"), "{err}");
}

#[test]
fn deck_saved_empty_legacy_and_saved_preview() {
    let dir = TempDir::new("saved-empty-legacy");
    let store = saved_store(&dir, "decks/user");
    let store = store_arg(&store);

    // Empty create: a Draft with three empty sections and a stable list hash.
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "empty", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let created = json(&out);
    assert_eq!(created["name"], "Untitled deck");
    assert_eq!(created["state"], "draft");
    assert_eq!(created["rev"], 1);
    assert_eq!(created["counts"], serde_json::json!({"main": 0, "extra": 0, "side": 0}));
    let empty_id = created["id"].as_str().unwrap().to_string();
    let empty_hash = created["list_sha256"].as_str().unwrap().to_string();

    // A saved base preview names the id and keeps the same list hash.
    let none = write_changes(&dir, "none.json", &serde_json::json!([]));
    let (code, out, err) = run(&[
        "deck", "draft", "--store", &store, "--base", &format!("saved:{empty_id}"),
        "--changes", none.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let draft = json(&out);
    assert_eq!(draft["base"]["kind"], "saved");
    assert_eq!(draft["base"]["id"], empty_id);
    assert_eq!(draft["base_list_sha256"], empty_hash);
    assert_eq!(draft["list_sha256"], empty_hash);
    assert_eq!(draft["sections"]["main"]["state"], "empty");
    assert_eq!(draft["counts"]["main"], 0);

    // The unique name is a saved base too, and a stale pin exits 4 before writing.
    let out_path = dir.join("from-saved.ydk");
    let (code, _, err) = run(&[
        "deck", "draft", "--store", &store, "--base", "saved:Untitled deck",
        "--changes", none.to_str().unwrap(), "--expect-list-sha256", &"0".repeat(64),
        "--ydk", out_path.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 4, "{err}");
    assert!(err.contains("does not match"), "{err}");
    assert!(!out_path.exists());

    // Draft export refuses the store even when --store is outside decks/user.
    let store_file = PathBuf::from(&store).join(format!("{empty_id}.ydk"));
    let original = fs::read(&store_file).unwrap();
    let (code, _, err) = run(&[
        "deck", "draft", "--store", &store, "--base", &format!("saved:{empty_id}"),
        "--changes", none.to_str().unwrap(), "--ydk", store_file.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("draft export never writes"), "{err}");
    assert_eq!(fs::read(&store_file).unwrap(), original);

    // A legacy index entry and loose .ydk list as Ready at rev 0 and are not rewritten by reads.
    let legacy = saved_store(&dir, "legacy");
    fs::write(
        legacy.join("index.json"),
        r#"{"old-deck":{"name":"Old Deck","updated":"2026-01-02T03:04:05","cover":2}}"#,
    )
    .unwrap();
    fs::write(
        legacy.join("old-deck.ydk"),
        "#name Old Deck\n#main\n002\njunk\n1\n2\n#extra\n#extra\n10\n!side\n0\n20\n",
    )
    .unwrap();
    let before = fs::read(legacy.join("index.json")).unwrap();
    let legacy_arg = store_arg(&legacy);
    let (code, out, err) = run(&["deck", "list", "--store", &legacy_arg, "--json"]);
    assert_eq!(code, 0, "{err}");
    let listed = listed(&out);
    assert_eq!(listed["decks"][0]["id"], "old-deck");
    assert_eq!(listed["decks"][0]["name"], "Old Deck");
    assert_eq!(listed["decks"][0]["state"], "ready");
    assert_eq!(listed["decks"][0]["rev"], 0);
    let (code, out, err) = run(&["deck", "show", "old-deck", "--store", &legacy_arg, "--json"]);
    assert_eq!(code, 0, "{err}");
    let shown = json(&out);
    assert_eq!(shown["state"], "ready");
    assert_eq!(shown["rev"], 0);
    assert_eq!(shown["counts"]["main"], 3);
    assert_eq!(shown["counts"]["extra"], 1);
    assert_eq!(shown["counts"]["side"], 1);
    assert_eq!(fs::read(legacy.join("index.json")).unwrap(), before);

    // The same legacy file is editable through the tolerant store view.
    let add = write_changes(
        &dir,
        "legacy-add.json",
        &serde_json::json!([{"op": "add", "section": "side", "code": 30, "count": 1}]),
    );
    let (code, out, err) = run(&[
        "deck", "save", "old-deck", "--store", &legacy_arg, "--rev", "0",
        "--changes", add.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let saved = json(&out);
    assert_eq!(saved["id"], "old-deck");
    assert_eq!(saved["rev"], 1);
    assert_eq!(saved["counts"]["side"], 2);
}

#[test]
fn deck_saved_ready_validation_repeat_and_demotion() {
    let dir = TempDir::new("saved-ready");
    let store = saved_store(&dir, "decks/user");
    let store = store_arg(&store);
    let mut changes = Vec::new();
    for code in 1000..1040 {
        changes.push(serde_json::json!({
            "op": "add", "section": "main", "code": code, "count": 1
        }));
    }
    for code in 2000..2005 {
        changes.push(serde_json::json!({
            "op": "add", "section": "extra", "code": code, "count": 1
        }));
    }
    let valid = write_changes(&dir, "valid.json", &serde_json::Value::Array(changes));
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "empty", "--name", "Valid",
        "--changes", valid.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let id = json(&out)["id"].as_str().unwrap().to_string();
    assert_eq!(json(&out)["state"], "draft");

    // Mark Ready runs the structural check on the committed list.
    let (code, out, err) = run(&[
        "deck", "state", &id, "--store", &store, "--rev", "1", "--state", "ready",
        "--op", "ready-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let ready = json(&out);
    assert_eq!(ready["state"], "ready");
    assert_eq!(ready["rev"], 2);

    // A repeated transition with the same operation key and request replays the current record.
    let (code, out, err) = run(&[
        "deck", "state", &id, "--store", &store, "--rev", "1", "--state", "ready",
        "--op", "ready-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["state"], "ready");
    assert_eq!(json(&out)["rev"], 2);

    // Repeating the transition at the same revision is a no-op success.
    let (code, out, err) = run(&[
        "deck", "state", &id, "--store", &store, "--rev", "2", "--state", "ready", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["state"], "ready");
    assert_eq!(json(&out)["rev"], 2);

    // An edit that no longer passes the check demotes Ready to Draft.
    let remove = write_changes(
        &dir,
        "remove.json",
        &serde_json::json!([{"op": "remove", "section": "main", "code": 1000, "count": 1}]),
    );
    let (code, out, err) = run(&[
        "deck", "save", &id, "--store", &store, "--rev", "2",
        "--changes", remove.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["state"], "draft");
    assert_eq!(json(&out)["rev"], 3);

    // A draft that fails the check refuses Ready and does not change the record.
    let (code, _, err) = run(&[
        "deck", "state", &id, "--store", &store, "--rev", "3", "--state", "ready", "--json",
    ]);
    assert_eq!(code, 6, "{err}");
    assert!(err.contains("cannot be marked ready"), "{err}");
    assert!(err.contains("Main 39/40"), "{err}");
    assert!(err.contains("no banlist"), "{err}");
    let (_, out, _) = run(&["deck", "show", &id, "--store", &store, "--json"]);
    assert_eq!(json(&out)["state"], "draft");
    assert_eq!(json(&out)["rev"], 3);
}

#[test]
fn deck_saved_known_list_hashes_and_live_pin_requirement() {
    let dir = TempDir::new("saved-hashes");
    let store = saved_store(&dir, "decks/user");
    let store = store_arg(&store);
    let catalog_path = write_catalog(&dir);
    let catalog = Catalog::load(&catalog_path).unwrap();
    let catalog_arg = catalog_path.to_str().unwrap();

    let all_present = catalog.require("ygoprodeck:100").unwrap();
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "catalog:ygoprodeck:100",
        "--catalog", catalog_arg, "--name", "Catalog Deck", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let created = json(&out);
    assert_eq!(created["base"]["kind"], "catalog");
    assert_eq!(created["base"]["id"], "ygoprodeck:100");
    assert_eq!(created["base_list_sha256"], all_present.list_sha256);
    assert_eq!(created["list_sha256"], all_present.list_sha256);
    let id = created["id"].as_str().unwrap().to_string();

    // The saved preview keeps that same list hash and a zero-op diff.
    let none = write_changes(&dir, "none.json", &serde_json::json!([]));
    let (code, out, err) = run(&[
        "deck", "draft", "--store", &store, "--base", &format!("saved:{id}"),
        "--changes", none.to_str().unwrap(), "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let draft = json(&out);
    assert_eq!(draft["base_list_sha256"], all_present.list_sha256);
    assert_eq!(draft["list_sha256"], all_present.list_sha256);
    assert_eq!(draft["diff"]["cards"], serde_json::json!([]));
    assert_eq!(draft["diff"]["sections"], serde_json::json!([]));

    let empty_extra = catalog.require("ygoprodeck:300").unwrap();
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "catalog:ygoprodeck:300",
        "--catalog", catalog_arg, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["list_sha256"], empty_extra.list_sha256);

    // An absent source section cannot survive the .ydk store: the source hash is reported, and
    // the stored list hash is the same cards with an empty Side.
    let absent = catalog.require("ygoprodeck:200").unwrap();
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", "catalog:ygoprodeck:200",
        "--catalog", catalog_arg, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let created = json(&out);
    assert_eq!(created["base_list_sha256"], absent.list_sha256);
    assert_ne!(created["list_sha256"], absent.list_sha256);
    assert_eq!(created["counts"]["side"], 0);

    // A live create requires the list hash it was read at, before any network call.
    let (code, _, err) = run(&[
        "deck", "create", "--store", &store, "--from", "live:ygoprodeck:123",
        "--name", "Live", "--json",
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("--expect-list-sha256"), "{err}");
    let (code, _, err) = run(&[
        "deck", "create", "--store", &store, "--from", "live:ygoprodeck:123",
        "--expect-list-sha256", "not-hex", "--json",
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("64 hexadecimal"), "{err}");
    let (code, _, err) = run(&[
        "deck", "create", "--store", &store, "--from", "live:", "--json",
    ]);
    assert_eq!(code, 2, "{err}");
    assert!(err.contains("needs a tournament list id"), "{err}");
    let (_, out, _) = run(&["deck", "list", "--store", &store, "--json"]);
    assert_eq!(listed(&out)["count"], 3);
}

#[test]
fn deck_saved_import_is_a_draft_and_ydk_update_replays() {
    let dir = TempDir::new("saved-import");
    let store = saved_store(&dir, "decks/user");
    let store = store_arg(&store);
    let mut imported = String::from("#name Imported Deck\n#main\n");
    for code in 3000..3040 {
        imported.push_str(&format!("{code}\n"));
    }
    imported.push_str("#extra\n4000\n!side\n");
    let import_path = dir.join("import.ydk");
    fs::write(&import_path, &imported).unwrap();

    let spec = format!("ydk:{}", import_path.display());
    let (code, out, err) = run(&[
        "deck", "create", "--store", &store, "--from", &spec, "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    let created = json(&out);
    assert_eq!(created["state"], "draft");
    assert_eq!(created["rev"], 1);
    assert_eq!(created["name"], "Imported Deck");
    assert_eq!(created["counts"], serde_json::json!({"main": 40, "extra": 1, "side": 0}));
    let id = created["id"].as_str().unwrap().to_string();

    // A whole-list update from the same file is idempotent with an operation key.
    let (code, out, err) = run(&[
        "deck", "save", &id, "--store", &store, "--rev", "1",
        "--ydk", import_path.to_str().unwrap(), "--op", "import-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["rev"], 2);
    let (code, out, err) = run(&[
        "deck", "save", &id, "--store", &store, "--rev", "1",
        "--ydk", import_path.to_str().unwrap(), "--op", "import-1", "--json",
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(json(&out)["rev"], 2);
    assert_eq!(json(&out)["counts"]["main"], 40);
}

#[test]
fn deck_saved_help_names_the_operations() {
    let (code, out, err) = run(&["--help"]);
    assert_eq!(code, 0, "{err}");
    for needle in [
        "decklight deck list",
        "decklight deck show",
        "decklight deck create",
        "decklight deck save",
        "decklight deck state",
        "decklight deck draft",
        "--store DIR",
        "exit 6",
    ] {
        assert!(out.contains(needle), "{needle} missing from help:\n{out}");
    }
    let (code, out, err) = run(&["deck", "--help"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("decklight deck create"), "{out}");
}

#[test]
fn public_scoring_cli_distinguishes_invalid_missing_and_refused() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/records2/engine-Branded-BlueEyes-9003.json.gz");
    let out = Command::new(BIN).arg("score").arg(&fixture).arg("--json").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["format"], "decklight.score/1");
    assert_eq!(value["population"]["row_basis"], "response_table");
    assert_eq!(value["metrics"].as_array().unwrap().len(), 13);

    let temp = TempDir::new("score");
    let malformed = temp.join("bad.json");
    fs::write(&malformed, "{").unwrap();
    for (path, code) in [(malformed, 1), (temp.join("missing.json"), 3)] {
        let out = Command::new(BIN).arg("score").arg(path).output().unwrap();
        assert_eq!(out.status.code(), Some(code));
    }
    let out = Command::new(BIN).arg("score").arg(&fixture)
        .args(["--metric", "win_pts"]).output().unwrap();
    assert_eq!(out.status.code(), Some(6));
    let value: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["metrics"][0]["reason"], "missing_replay_evidence");
    for args in [&["import", "game.yrpX"][..], &["score", "aggregate"]] {
        let out = Command::new(BIN).args(args).output().unwrap();
        assert_eq!(out.status.code(), Some(2));
    }
}

// ---------------------------------------------------------------------------------------------
// catalog v2: check, update

struct StubServer {
    addr: std::net::SocketAddr,
    pages: Arc<Mutex<BTreeMap<usize, String>>>,
    requests: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
}

impl StubServer {
    fn new() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub server");
        listener.set_nonblocking(true).expect("nonblocking listener");
        let addr = listener.local_addr().expect("stub address");
        let pages: Arc<Mutex<BTreeMap<usize, String>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let requests = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let pages_thread = Arc::clone(&pages);
        let requests_thread = Arc::clone(&requests);
        let stop_thread = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop_thread.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buffer = [0u8; 4096];
                        let read = stream.read(&mut buffer).unwrap_or(0);
                        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
                        let target = request
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1))
                            .unwrap_or("/");
                        let offset = target
                            .split_once('?')
                            .map(|(_, query)| query)
                            .into_iter()
                            .flat_map(|query| query.split('&'))
                            .find_map(|pair| pair.strip_prefix("offset="))
                            .and_then(|value| value.parse::<usize>().ok())
                            .unwrap_or(0);
                        requests_thread.fetch_add(1, Ordering::SeqCst);
                        let body = pages_thread
                            .lock()
                            .unwrap()
                            .get(&offset)
                            .cloned()
                            .unwrap_or_else(|| "[]".to_string());
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self { addr, pages, requests, stop }
    }

    fn endpoint(&self) -> String {
        format!("http://{}/decks", self.addr)
    }

    fn set_page(&self, offset: usize, rows: &[Value]) {
        self.pages
            .lock()
            .unwrap()
            .insert(offset, serde_json::to_string(rows).unwrap());
    }

    fn request_count(&self) -> usize {
        self.requests.load(Ordering::SeqCst)
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(self.addr);
    }
}

/// A synthetic 30-key feed row: every key the provider sends is present.
fn feed_row(deck_num: u64, day: &str) -> Value {
    serde_json::json!({
        "deckNum": deck_num,
        "deck_name": format!("Deck {deck_num}"),
        "format": "Tournament Meta Decks",
        "main_deck": "[100,100,100]",
        "extra_deck": "[]",
        "side_deck": null,
        "deck_description": format!(
            "<p>Category: Tournament Meta Decks (TCG)</p>\
             <p>Tournament: Test Regional - {day}</p>\
             <p>Placement: Top 8</p>"
        ),
        "tournamentName": format!("Test Regional {deck_num}"),
        "tournamentPlacement": "Top 8",
        "tournamentPlayerCount": 42,
        "tournamentPlayerCountIsApproximate": false,
        "tournamentPlayerName": "Private Person",
        "submit_date": "4 years ago",
        "edit_date": null,
        "pretty_url": format!("deck-{deck_num}"),
        "comments": 0,
        "common": 0,
        "cover_card": null,
        "deck_excerpt": null,
        "deck_price": null,
        "deck_views": 0,
        "img_url": null,
        "rare": 0,
        "rating": 0,
        "ratingq": 0,
        "super": 0,
        "ultra": 0,
        "userid": 0,
        "username": null,
        "youtube_link": null
    })
}

fn write_source(dir: &TempDir, endpoint: &str, allow: &str) -> PathBuf {
    let path = dir.join("source.json");
    let spec = serde_json::json!({
        "id": "test-feed",
        "provider": "ygoprodeck",
        "feed": "tcg",
        "endpoint": endpoint,
        "category": "Tournament Meta Decks",
        "terms": {
            "url": "https://example.invalid/terms",
            "read": "2026-12-08",
            "allow": allow,
            "why": "test",
            "rate": "none",
            "store": "none"
        },
        "rate_ms": 0,
        "page_bytes": 1048576
    });
    fs::write(&path, serde_json::to_string_pretty(&spec).unwrap()).unwrap();
    path
}

#[test]
fn update_prepends_a_page_zero_row_and_the_next_update_is_byte_identical() {
    let dir = TempDir::new("update");
    let server = StubServer::new();
    let source = write_source(&dir, &server.endpoint(), "yes");
    let out = dir.join("full.json");
    let cache = dir.join("cache");
    let out_arg = out.to_str().unwrap();
    let cache_arg = cache.to_str().unwrap();
    let source_arg = source.to_str().unwrap();

    let old: Vec<Value> = (1000..1020)
        .map(|id| feed_row(id, "January 2nd 2022"))
        .collect();
    server.set_page(0, &old[..19]);
    server.set_page(19, &old[19..]);

    let (code, stdout, stderr) = run(&[
        "catalog", "update", "--source", source_arg, "--out", out_arg, "--cache", cache_arg,
        "--json",
    ]);
    assert_eq!(code, 0, "{stderr}");
    let first: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(first["added"], 20);
    assert_eq!(first["records"], 20);
    assert_eq!(first["requests"], 2);
    let catalog = Catalog::load(&out).expect("first update writes a valid catalog");
    assert_eq!(catalog.records.len(), 20);
    assert_eq!(catalog.schema, decklight_catalog::SCHEMA_V2);
    assert!(
        !fs::read_to_string(&out).unwrap().contains("Private Person"),
        "the provider player name must be dropped"
    );
    for record in &catalog.records {
        assert_eq!(record.format, Some(Format::Tcg));
        assert_eq!(record.category_marker, Some(decklight_catalog::CategoryMarker::Tcg));
        assert_eq!(record.source_id.as_deref(), Some("test-feed"));
    }

    // A new newest row is prepended to page 0; the old last row moves to the next page.
    let newest = feed_row(999_999, "January 3rd 2022");
    let mut shifted = Vec::with_capacity(20);
    shifted.push(newest);
    shifted.extend(old[..19].iter().cloned());
    server.set_page(0, &shifted);
    server.set_page(20, &old[19..]);

    let before_second = server.request_count();
    let (code, stdout, stderr) = run(&[
        "catalog", "update", "--source", source_arg, "--out", out_arg, "--cache", cache_arg,
        "--json",
    ]);
    assert_eq!(code, 0, "{stderr}");
    let second: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(second["added"], 1);
    assert_eq!(second["records"], 21);
    assert_eq!(server.request_count() - before_second, 2);
    let catalog = Catalog::load(&out).expect("second update writes a valid catalog");
    assert!(catalog.get("ygoprodeck:999999").is_some());
    let ids: Vec<&str> = catalog.records.iter().map(|record| record.id.as_str()).collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted, "records are sorted by id");

    // Nothing new: the first page is all known, so one request and zero byte changes.
    let before_third = server.request_count();
    let before_bytes = fs::read(&out).unwrap();
    let (code, stdout, stderr) = run(&[
        "catalog", "update", "--source", source_arg, "--out", out_arg, "--cache", cache_arg,
        "--json",
    ]);
    assert_eq!(code, 0, "{stderr}");
    let third: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(third["requests"], 1);
    assert_eq!(third["added"], 0);
    assert_eq!(third["changed"], 0);
    assert_eq!(server.request_count() - before_third, 1);
    assert_eq!(fs::read(&out).unwrap(), before_bytes, "second update is byte-identical");
    eprintln!(
        "update: 2 requests for the prepend run (20 -> 21 records), 1 request and identical bytes on the unchanged run"
    );
}

#[test]
fn update_refuses_a_source_without_permission_with_exit_6() {
    let dir = TempDir::new("update-refused");
    let server = StubServer::new();
    let source = write_source(&dir, &server.endpoint(), "no");
    let out = dir.join("full.json");
    let cache = dir.join("cache");
    let (code, _, stderr) = run(&[
        "catalog", "update", "--source", source.to_str().unwrap(), "--out",
        out.to_str().unwrap(), "--cache", cache.to_str().unwrap(),
    ]);
    assert_eq!(code, 6, "{stderr}");
    assert!(stderr.contains("https://example.invalid/terms"), "{stderr}");
    assert_eq!(server.request_count(), 0, "a refused source makes no request");
    assert!(!out.exists());
    eprintln!("update refused: exit 6, 0 requests, terms URL named, no output written");
}

#[test]
fn check_validates_v1_and_v2_without_data_or_network() {
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let dir = TempDir::new("check-cwd");
    for (name, records) in [("v1.json", 4), ("v2.json", 3)] {
        let path = fixtures.join(name);
        let (code, stdout, stderr) = run_in(
            &dir.path,
            &["catalog", "check", "--catalog", path.to_str().unwrap(), "--json"],
        );
        assert_eq!(code, 0, "{name}: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["records"], records, "{name}");
        assert_eq!(value["content_sha256"].as_str().unwrap().len(), 64);
    }

    // A tampered v2 file is an integrity failure, not a silent pass.
    let mut value: Value =
        serde_json::from_str(&fs::read_to_string(fixtures.join("v2.json")).unwrap()).unwrap();
    value["records"][0]["sections"]["main"]["cards"][0][1] = serde_json::json!(39);
    let bad = dir.join("tampered.json");
    fs::write(&bad, serde_json::to_string(&value).unwrap()).unwrap();
    let (code, _, stderr) = run_in(
        &dir.path,
        &["catalog", "check", "--catalog", bad.to_str().unwrap()],
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(stderr.contains("integrity") || stderr.contains("cards/count"), "{stderr}");
}
