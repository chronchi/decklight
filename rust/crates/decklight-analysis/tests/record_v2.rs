//! Parity with the Python v2 writer (`src/decklight/analysis/records2.py`) for our engine's own games: rebuild
//! each `tests/fixtures/records2/engine-*.json.gz` from its replay inputs (decks, seed, responses) through the
//! record writer plus [`complete_v2`], and compare the stored fields the app promises.

use std::path::{Path, PathBuf};

use decklight_analysis::record::hex_decode;
use decklight_analysis::table::Ctx;
use decklight_analysis::complete_v2;
use decklight_record::{RecordEnv, RecordGame, ResponseRec, load_gz};
use serde_json::Value;
use ygoenv_sys::{Env, Obs};

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/records2")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
}

fn codes(v: &Value) -> Vec<u32> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect()).unwrap_or_default()
}

fn signed(v: u32) -> i64 {
    if v >= 1 << 31 { v as i64 - (1i64 << 32) } else { v as i64 }
}

/// The fixture's final state from its own replay: (life points, the duel reached its end).
fn final_state(ctx: &Ctx, rec: &Value) -> Result<([i64; 2], bool), String> {
    let cfg = decklight_edopro::record::config_of(rec).map_err(|e| format!("config: {e}"))?;
    let mut env = Env::new(&ctx.engine, &cfg, false).map_err(|e| format!("env: {e}"))?;
    let mut obs = Obs::zeroed();
    let mut pending = env.reset(&mut obs).map_err(|e| format!("reset: {e}"))?;
    for (k, r) in rec["responses"].as_array().ok_or("no responses")?.iter().enumerate() {
        for i in r["opt"].as_array().ok_or_else(|| format!("response {k}: no opt"))? {
            if !pending {
                return Err(format!("response {k}: the duel ended early"));
            }
            let i = i.as_i64().ok_or_else(|| format!("response {k}: bad opt"))? as i32;
            pending = env.step(i, &mut obs).map_err(|e| format!("response {k}: {e}"))?;
        }
    }
    let field = env.query_field().map_err(|e| format!("field: {e}"))?;
    let (a, b) = decklight_core::query::lps(&field).map_err(|e| format!("lp: {e}"))?;
    Ok(([signed(a), signed(b)], env.done()))
}

fn game_of(rec: &Value, final_lp: [i64; 2], done: bool) -> Result<RecordGame, String> {
    let decks = rec["decks"].as_array().ok_or("no decks")?;
    if decks.len() != 2 {
        return Err(format!("{} decks", decks.len()));
    }
    let seats: Vec<Value> = rec["seats"].as_array().cloned().ok_or("no seats")?;
    let responses = rec["responses"]
        .as_array()
        .ok_or("no responses")?
        .iter()
        .map(|r| {
            Ok(ResponseRec {
                seat: r["seat"].as_i64().unwrap_or(-1) as i32,
                r: hex_decode(r["r"].as_str().unwrap_or(""))?,
                opt: r["opt"].as_array().map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect()).unwrap_or_default(),
                ms: r["ms"].as_u64().unwrap_or(0),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let seed = rec["seed"]
        .as_str()
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| rec["seed"].as_u64())
        .ok_or("no seed")?;
    let result = &rec["result"];
    Ok(RecordGame {
        seed,
        first: rec["first"].as_i64().map(|n| n as i32),
        main0: codes(&decks[0]["main"]),
        extra0: codes(&decks[0]["extra"]),
        main1: codes(&decks[1]["main"]),
        extra1: codes(&decks[1]["extra"]),
        side0: codes(&decks[0]["side"]),
        side1: codes(&decks[1]["side"]),
        seats: [seats[0].clone(), seats[1].clone()],
        mode: rec["mode"].as_str().unwrap_or("match").to_string(),
        responses,
        winner: result["winner"].as_i64().map(|n| n as i32),
        win_reason: result["reason"].as_i64().unwrap_or(0) as i32,
        turns: result["turns"].as_i64().unwrap_or(0) as i32,
        surrendered: result["surrendered"].as_bool().unwrap_or(false),
        disconnected: result["disconnected"].as_bool().unwrap_or(false),
        first_player: rec["first"].as_i64().map(|n| n as i32),
        final_lp: Some(final_lp),
        done: Some(done),
        deck_names: None,
        ..Default::default()
    })
}

#[test]
fn rebuilt_v2_records_match_the_engine_fixtures() {
    let dir = fixtures_dir();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.to_string_lossy().ends_with(".json.gz"))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("engine-")))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no engine fixtures in {}", dir.display());

    let root = repo_root();
    let ctx = Ctx::load(&root).expect("load cards/engine");
    let work = std::env::temp_dir().join(format!("ga3e1-records-{}", std::process::id()));
    let env = RecordEnv::new(&root, &work);
    let fields = ["format", "kind", "source", "game", "end", "codes", "result", "table"];
    let mut comparisons = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let want = load_gz(path).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(want["source"], "engine", "{name}");
        assert_eq!(want["kind"], "full", "{name}");
        let (lp, done) = final_state(&ctx, &want).unwrap_or_else(|e| panic!("{name}: {e}"));
        let g = game_of(&want, lp, done).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut got = env.build(&g, "rebuilt", "2026-01-01T00:00:00Z");
        if let Err(e) = complete_v2(&mut got, &ctx) {
            failures.push(format!("{name}: complete_v2 failed: {e}"));
            continue;
        }
        for field in fields {
            comparisons += 1;
            if got[field] != want[field] {
                failures.push(format!(
                    "{name}: {field} differs\n  rebuilt {}\n  fixture {}",
                    got[field], want[field]
                ));
            }
        }
        let rows = got["table"].as_array().map_or(0, Vec::len);
        println!("{name}: {} responses, {rows} table rows, game {}", g.responses.len(), got["game"]);
    }

    println!(
        "record v2 parity: {} fixtures x {} fields = {comparisons} comparisons, {} mismatches",
        files.len(),
        fields.len(),
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "record v2 mismatches ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
