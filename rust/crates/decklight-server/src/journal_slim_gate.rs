use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use decklight_storage::fixture::{Context, Fixture};
use decklight_storage::{ClosedGzip, require_digest, sha256};
use flate2::{Compression, write::GzEncoder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::*;

fn source_digest(base: &Path, extensions: &[&str]) -> String {
    fn collect(dir: &Path, extensions: &[&str], files: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).unwrap_or_else(|err| panic!("missing fixture context at {}: {err}", dir.display())) {
            let p = entry.unwrap().path();
            if p.is_dir() && !p.is_symlink() {
                collect(&p, extensions, files);
            } else if p.is_file() && p.extension().and_then(|s| s.to_str()).is_some_and(|ext| extensions.contains(&ext)) {
                files.push(p);
            }
        }
    }
    let mut files = Vec::new();
    collect(base, extensions, &mut files);
    assert!(!files.is_empty(), "no fixture context at {}", base.display());
    // Sort by slash-delimited relative string, matching the staging script.
    let mut paths: Vec<_> = files.iter().map(|p| p.strip_prefix(base).unwrap().to_str().unwrap()).collect();
    paths.sort_unstable();
    let mut digest = Sha256::new();
    for path in paths {
        digest.update(format!("{path}\0{}\n", sha256(&base.join(path)).unwrap()));
    }
    format!("{:x}", digest.finalize())
}

fn context(root: &Path, pin: &Context) -> Ctx {
    let third_party = root.join("third_party");
    let cards = third_party.join("BabelCDB");
    let scripts = third_party.join("CardScripts");
    let core = third_party.join("ygopro-core");
    let strings = third_party.join("edopro-strings.conf");
    assert_eq!(source_digest(&cards, &["cdb"]), pin.cdb_sha256, "card databases at {}", pin.cdb_commit);
    assert_eq!(source_digest(&scripts, &["lua"]), pin.scripts_sha256, "card scripts at {}", pin.scripts_commit);
    assert_eq!(source_digest(&core, &["c", "cpp", "h", "hpp"]), pin.core_sha256, "OCGCore source at {}", pin.core_commit);
    require_digest(&strings, &pin.strings_sha256).expect("capture core strings");
    let version_header = fs::read_to_string(core.join("ocgapi_types.h")).unwrap();
    let version: Vec<_> = ["OCG_VERSION_MAJOR", "OCG_VERSION_MINOR"].iter().map(|key| {
        version_header.lines().find_map(|line| {
            line.strip_prefix(&format!("#define {key} ")).map(str::trim)
        }).expect("missing OCGCore version macro")
    }).collect();
    assert_eq!(version.join("."), pin.ocgcore_version, "capture OCGCore version");
    assert_eq!(pin.app, format!("decklight-server/{}", env!("CARGO_PKG_VERSION")), "capture app version");

    // The same stock card, script and text loaders as the capture server. No pack or environment overrides.
    let cards_loaded = decklight_cards::load_cards(&decklight_cards::default_cdbs(&cards, &[])).unwrap();
    let script_index = decklight_cards::index_scripts_layered(&scripts, &[], &[]).unwrap();
    assert!(!cards_loaded.is_empty() && !script_index.is_empty(), "empty capture replay context");
    let engine = decklight_cards::build_engine(&cards_loaded, &script_index);
    let texts = decklight_cards::texts::Texts::load_full(&cards, &[], &[], &strings, &[]).unwrap();
    decklight_analysis::ctx_of(engine, cards_loaded, texts)
}

fn index_snapshot(dir: &Path) -> Vec<Option<String>> {
    ["index.sqlite", "index.sqlite-wal", "index.sqlite-shm", "index.sqlite-journal"].iter().map(|name| {
        match sha256(&dir.join(name)) {
            Ok(digest) => Some(digest),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => panic!("cannot check the user index: {err}"),
        }
    }).collect()
}

fn read_text(path: &Path) -> String {
    let mut text = String::new();
    ClosedGzip::open(path).unwrap().read_to_string(&mut text).unwrap();
    text
}

fn write_text(path: &Path, text: &str) {
    let mut gzip = GzEncoder::new(File::create(path).unwrap(), Compression::default());
    gzip.write_all(text.as_bytes()).unwrap();
    gzip.finish().unwrap();
}

fn mutation_checks(candidate: &Path, full: &Path, records: &format::Records, scratch: &Path) {
    let original = read_text(candidate);
    let reference_row = original.lines().find(|line| line.contains("\"ordinal\":0")).expect("first reference row");
    let start = reference_row.find("\"t\":").expect("reference row timestamp") + "\"t\":".len();
    let end = start + reference_row[start..].find([',', '}']).unwrap();
    let stamp: f64 = reference_row[start..end].parse().unwrap();
    let mut changed = reference_row.to_owned();
    changed.replace_range(start..end, &(stamp + 1.0).to_string());

    let literal = original.lines().find(|line| line.contains("\"dir\":\"out\"")).expect("literal outgoing row");
    let cases = [
        ("timestamp", original.replacen(reference_row, &changed, 1), "byte mismatch"),
        ("ordinal", original.replacen("\"ordinal\":0", "\"ordinal\":1", 1), "unexpected record reference"),
        ("literal", original.replacen(literal, &format!(" {literal}"), 1), "byte mismatch"),
    ];
    for (label, damaged, reason) in cases {
        assert_ne!(original, damaged, "{label} mutation must change the candidate");
        let path = scratch.join(format!("{label}.journal.jsonl.gz"));
        write_text(&path, &damaged);
        let err = format::verify_trace(&path, full, records).expect_err("mutated trace was accepted");
        assert!(err.to_string().contains(reason), "{label} failed for the wrong reason: {err}");
        println!("PROGRESS G0 rejected {label} mutation: {err}");
    }
}

pub(in crate::journal) fn run(root: &Path) {
    let venue = std::env::var_os("STORAGE_GATE_FIXTURE").expect("set STORAGE_GATE_FIXTURE to the staged live4 directory");
    let dir = PathBuf::from(venue);
    let fixture = Fixture::load(&dir).unwrap_or_else(|err| panic!("cannot load STORAGE_GATE_FIXTURE: {err}"));
    let full = dir.join(&fixture.journal.file);
    let before_index = index_snapshot(&dir);
    assert_eq!(before_index[0].as_deref(), Some(fixture.index.sha256.as_str()));
    println!("PROGRESS G0 full {} B gzip, {} duels, {} expected references",
        bytes(&full).unwrap(), fixture.records.len(), fixture.records.iter().map(|pin| pin.messages).sum::<usize>());

    let data = read_journal(&full).expect("read closed live4 journal");
    assert_eq!(data.duels(), 3, "capture duel count");
    assert_eq!(require_live_eligibility(&data, &fixture.journal.file, None).unwrap_err(),
        "clean settlement is required for live slimming");
    assert_eq!(require_live_eligibility(&data, &fixture.journal.file, Some(CleanSettlement {
        journal: &fixture.journal.file,
        records: &fixture.records,
    })).unwrap_err(), "match did not finish cleanly"); // live4 predates the scoring-site match_over and save receipts
    assert!(!data.lines.iter().any(|row| row["ev"] == "saved"), "live4 has no save receipts");
    drop(data);

    let originals = format::Records::load(&dir, &fixture.journal.file, &fixture.records).unwrap();
    for pin in &fixture.records {
        let rec = decklight_record::load_gz(&pin.path(&dir)).expect("load saved original metadata");
        assert_eq!(rec["app"], fixture.context.app);
        assert_eq!(rec["cards"], fixture.context.cards);
        assert_eq!(rec["engine"], fixture.context.engine);
    }
    let ctx = context(root, &fixture.context);
    let derive = DeriveCtx {
        cards: &ctx.cards,
        engine: &ctx.engine,
        app: fixture.context.app.clone(),
        cards_info: fixture.context.cards.clone(),
        journal_file: fixture.journal.file.clone(),
        incomplete_reason: None,
    };

    let scratch = tempfile::tempdir_in(root.join("rust/target")).expect("create G0 scratch");
    let baseline_scratch = scratch.path().join("baseline");
    let verified = verify(&full, &dir, &fixture.records, &ctx, &derive, &baseline_scratch)
        .unwrap_or_else(|err| panic!("G0 kept the full journal: {err}"));
    let savings = 100.0 * (1.0 - verified.slim_bytes as f64 / verified.full_bytes as f64);
    println!("PROGRESS G0 full {} B, slim {} B, saved {savings:.2}%, {} B exact trace",
        verified.full_bytes, verified.slim_bytes, verified.trace_bytes);
    assert!(verified.slim_bytes <= verified.full_bytes / 2, "G0 saved {savings:.2}%; at least 50% required");

    mutation_checks(&baseline_scratch.join("slim.journal.jsonl.gz"), &full, &originals, scratch.path());

    // Re-pin a changed full journal. Its message references are still exact, but its derived deck name differs.
    let changed_dir = scratch.path().join("changed");
    fs::create_dir(&changed_dir).unwrap();
    let changed_full = changed_dir.join(&fixture.journal.file);
    let text = read_text(&full);
    let (head, rest) = text.split_once('\n').unwrap();
    let mut head: Value = serde_json::from_str(head).unwrap();
    let old_name = head["decks"][0]["name"].as_str().unwrap_or("");
    head["decks"][0]["name"] = json!(format!("{old_name} (G0 changed)"));
    write_text(&changed_full, &format!("{head}\n{rest}"));

    let mut manifest: Value = serde_json::from_reader(File::open(dir.join("manifest.json")).unwrap()).unwrap();
    manifest["journal"]["sha256"] = json!(sha256(&changed_full).unwrap());
    serde_json::to_writer(File::create(changed_dir.join("manifest.json")).unwrap(), &manifest).unwrap();
    fs::copy(dir.join(&fixture.index.file), changed_dir.join(&fixture.index.file)).unwrap();
    for pin in &fixture.records {
        fs::copy(pin.path(&dir), pin.path(&changed_dir)).unwrap();
    }
    let changed = Fixture::load(&changed_dir).unwrap();
    let changed_records = format::Records::load(&changed_dir, &changed.journal.file, &changed.records).unwrap();
    let candidate = scratch.path().join("changed-trace.journal.jsonl.gz");
    format::build(&changed_full, &candidate, &changed_records).unwrap();
    assert!(format::verify_trace(&candidate, &changed_full, &changed_records).unwrap() > 0);

    let rejected_scratch = scratch.path().join("rejected");
    let before_changed_index = index_snapshot(&changed_dir);
    let err = verify(&changed_full, &changed_dir, &changed.records, &ctx, &derive, &rejected_scratch)
        .expect_err("a changed re-derived record must keep the full journal");
    assert!(err.contains("record re-derivation failed for duel 0: byte mismatch"), "{err}");
    println!("PROGRESS G0 self-consistent changed trace kept full: {err}");
    assert!(!rejected_scratch.join("slim.journal.jsonl.gz").exists());
    require_digest(&changed_full, &changed.journal.sha256).expect("changed full journal retained byte-for-byte");
    require_digest(&full, &fixture.journal.sha256).expect("original full journal untouched");
    for pin in &fixture.records {
        require_digest(&pin.path(&dir), &pin.sha256).expect("saved original untouched");
    }
    assert_eq!(index_snapshot(&dir), before_index, "the user index and its side files changed");
    assert_eq!(index_snapshot(&changed_dir), before_changed_index, "the changed fixture's index changed");
    for scratch in [&baseline_scratch, &rejected_scratch] {
        assert_eq!(index_snapshot(scratch), vec![None; 4], "scratch serialization created an index");
    }
}
