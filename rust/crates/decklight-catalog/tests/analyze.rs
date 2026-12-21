//! Process-level checks of the merged `decklight` binary's `analyze` dispatcher (ux6-pack F10): the analysis
//! package keeps its library tests, while the command line's help, JSON, stderr and exit codes are exercised here,
//! through the binary that ships in the CLI tarball.

use std::path::{Path, PathBuf};
use std::process::Command;

use decklight_analysis::record::Record;
use decklight_analysis::table::Ctx;
use decklight_analysis::tools;

const BIN: &str = env!("CARGO_BIN_EXE_decklight");

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn fixtures_dir() -> PathBuf {
    repo_root().join("tests/fixtures/records2")
}

fn ctx() -> Ctx {
    Ctx::load(&repo_root()).expect("load cards/engine")
}

/// `decklight analyze <args…>` with `--json`.
fn run_json(args: &[&str]) -> std::process::Output {
    Command::new(BIN)
        .arg("analyze")
        .args(args)
        .arg("--json")
        .output()
        .expect("run decklight analyze")
}

#[test]
fn analyze_help_and_a_card_without_text() {
    let help = Command::new(BIN).args(["analyze", "--help"]).output().unwrap();
    assert_eq!(help.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&help.stderr));
    assert!(String::from_utf8_lossy(&help.stdout).contains("decklight analyze"));

    // The library still reports the missing text; the CLI must exit 3 and say what to do.
    let code = 999_999_999u32;
    let v = tools::card(None, code, &ctx());
    assert_eq!(v["text_source"], "missing");
    let out = Command::new(BIN)
        .args(["analyze", "card", &code.to_string()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("card text not in the database"),
        "the error must say the text is missing: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The three reading commands exit 0 on a good read and 3 on a refused seat, a repeated game key and an empty
/// requested window (`analysis-v1.md` §5).
#[test]
fn cli_metrics_key_turns_and_corpus_exit_codes() {
    let seat_path = fixtures_dir().join("bot-seat-001-0.json.gz");
    let viewer = Record::load(&seat_path).unwrap().viewer.expect("a seat record has a viewer");
    let (own, other) = (viewer.to_string(), (1 - viewer).to_string());
    let g = seat_path.to_str().unwrap();

    let out = run_json(&["metrics", g, "--seat", &own]);
    assert_eq!(out.status.code(), Some(0), "metrics stderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("t1_end_board"),
        "metrics JSON must include t1_end_board"
    );

    let out = run_json(&["key-turns", g, "--seat", &own]);
    assert_eq!(out.status.code(), Some(0), "key-turns stderr: {}", String::from_utf8_lossy(&out.stderr));
    let parsed: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("key-turns prints JSON in analyze mode");
    assert!(parsed.get("hits").is_some(), "key-turns prints its hits as JSON");

    // The other seat's decisions are not in this seat record: refuse with an action, exit 3.
    let out = run_json(&["key-turns", g, "--seat", &other]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("import the server .yrpX"));

    // A temp corpus with two distinct games: a good window exits 0, an absent one and a repeated key exit 3.
    let dir = std::env::temp_dir().join(format!("ux6-analyze-corpus-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(&seat_path, dir.join("a.json.gz")).unwrap();
    std::fs::copy(fixtures_dir().join("bot-yrpx-001.json.gz"), dir.join("b.json.gz")).unwrap();
    let dir_s = dir.to_str().unwrap();
    let out = run_json(&["corpus", dir_s, "--window", "own_main"]);
    assert_eq!(out.status.code(), Some(0), "corpus stderr: {}", String::from_utf8_lossy(&out.stderr));
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).expect("corpus --json prints JSON");
    assert!(parsed["windows"].get("own_main").is_some(), "corpus --json carries the requested window");
    let out = run_json(&["corpus", dir_s, "--window", "no_such_window"]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("no rows of window"));
    std::fs::copy(&seat_path, dir.join("c.json.gz")).unwrap();
    let out = run_json(&["corpus", dir_s]);
    assert_eq!(out.status.code(), Some(3));
    assert!(String::from_utf8_lossy(&out.stderr).contains("appears more than once"));
    std::fs::remove_dir_all(&dir).unwrap();
    println!("cli: metrics/key-turns 0, refused seat 3, empty window 3, repeated game 3");
}

/// The old binary name is gone: the catalog binary has no sibling `decklight-analyze`, and an unknown top-level
/// word is a usage error naming `analyze`.
#[test]
fn the_removed_binary_is_not_needed() {
    let out = Command::new(BIN).output().unwrap();
    assert_eq!(out.status.code(), Some(0), "no arguments prints the usage");
    assert!(String::from_utf8_lossy(&out.stdout).contains("decklight analyze"));
    let out = Command::new(BIN).args(["frobnicate"]).output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("expected analyze, catalog, deck, score or import"));
}
