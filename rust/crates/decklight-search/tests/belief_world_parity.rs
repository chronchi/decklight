//! Parity gate for the belief world source: the Rust `BeliefWorldSource` against the Python oracle's dump.
//!
//! `scripts/eval/wsp/belief_parity_dump.py` replays the G3 belief records on the Rust core and runs the
//! production source (`stream="seat"`, MyCard prior, stop-first-fail, rehydrate on, timeout 2 s) at a
//! few decisions, writing `data/cache/belief_parity/cases.json`. This test replays the same games and
//! decisions through `decklight_search::belief_world` and asserts, for every adopt call, the request
//! (whole/items/init hashes), the completion, the outcome and, for a world, the viewer book and
//! public root-obs hashes are identical.
//!
//! Each proposal's hidden fill uses the global `WORLD_SEQ` in `belief.rs`, so this test must call the
//! reconstruction in exactly the dump's order (same decisions, same tries, same stop-first-fail) from
//! a fresh process; it does. With no dump file, the test says how to write one and passes (built data).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use decklight_search::belief_world::{obs_public_sha, BeliefWorldSource, SeatStream};
use decklight_search::deck_prior::DeckPrior;
use decklight_search::pyrandom::Random;
use serde_json::Value;
use ygoenv_sys::rs::RustCore;
use ygoenv_sys::{DuelConfig, Engine, Env, Obs};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().parent().unwrap().to_path_buf()
}

fn hex32(b: &[u8; 32]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &c in b {
        s.push(H[(c >> 4) as usize] as char);
        s.push(H[(c & 15) as usize] as char);
    }
    s
}

fn codes(v: &Value) -> Vec<u32> {
    v.as_array().expect("code array").iter().map(|x| x.as_u64().expect("code") as u32).collect()
}

fn num(v: &Value, what: &str) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("belief_parity: {what} is not an integer: {v}"))
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array().expect("string array").iter().map(|x| x.as_str().expect("string").to_string()).collect()
}

fn rust_engine(rc: &RustCore, root: &Path) -> Engine {
    let cdb = root.join("third_party/BabelCDB");
    let scripts = root.join("third_party/CardScripts");
    let cards = decklight_cards::load_cards(&decklight_cards::default_cdbs(&cdb, &[]))
        .unwrap_or_else(|e| panic!("belief_parity: load cards: {e}"));
    let index = decklight_cards::index_scripts(&scripts, &[])
        .unwrap_or_else(|e| panic!("belief_parity: index scripts: {e}"));
    assert!(!cards.is_empty() && !index.is_empty(), "belief_parity: no cards or no scripts");
    let mut engine = Engine::with_abi(rc.abi());
    for cd in cards.values() {
        engine.add_card(cd);
    }
    for (name, source) in &index {
        match source {
            decklight_cards::ScriptRef::File(p) => engine.set_script(name, &p.to_string_lossy()),
            decklight_cards::ScriptRef::Packed { pack, offset, len } => {
                engine.set_script_range(name, &pack.to_string_lossy(), *offset, *len)
            }
        }
    }
    engine.finalize();
    engine
}

fn config_of(g: &Value) -> DuelConfig {
    let c = &g["config"];
    DuelConfig {
        main0: codes(&c["main0"]),
        extra0: codes(&c["extra0"]),
        main1: codes(&c["main1"]),
        extra1: codes(&c["extra1"]),
        seed: num(&c["seed"], "seed"),
        flags: num(&c["flags"], "flags"),
        lp: num(&c["lp"], "lp") as u32,
        hand: num(&c["hand"], "hand") as u32,
        draw: num(&c["draw"], "draw") as u32,
        seed_state: None,
        team_order: [0, 1],
        edopro_add: false,
    }
}

fn reason_of(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

#[test]
fn belief_world_parity() {
    let root = repo_root();
    let path = std::env::var_os("BELIEF_PARITY_CASES")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("data/cache/belief_parity/cases.json"));
    if !path.exists() {
        eprintln!(
            "belief_world_parity: skipped, {} is not present (run `YGO_CORE=rust PYTHONPATH=src \
             .venv/bin/python scripts/eval/wsp/belief_parity_dump.py`)",
            path.display()
        );
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("belief_parity: {}: {e}", path.display()));
    let doc: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("belief_parity: {}: {e}", path.display()));
    assert_eq!(doc["format"].as_str(), Some("belief-parity-1"), "belief_parity: {}", path.display());
    let tries = num(&doc["tries"], "tries") as usize;
    let timeout = doc["timeout_s"].as_f64().expect("timeout_s");

    let rc = RustCore::open_default().unwrap_or_else(|e| panic!("belief_parity: {e}"));
    let engine = rust_engine(&rc, &root);
    let dirs: Vec<PathBuf> = doc["dirs"].as_array().expect("dirs").iter().map(|v| PathBuf::from(v.as_str().unwrap())).collect();
    let known = |c: u32| engine.card_type(c).is_some();
    let mut prior = DeckPrior::from_dirs(&dirs, Some(&known), true, 0.02)
        .unwrap_or_else(|e| panic!("belief_parity: prior: {e}"));
    assert!(!prior.decks.is_empty(), "belief_parity: empty prior pool");

    let games = doc["games"].as_array().unwrap_or_else(|| panic!("belief_parity: no games"));
    let (mut n_decisions, mut n_calls, mut n_worlds, mut n_failures, mut mismatches) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for g in games {
        let me = num(&g["me"], "me") as u8;
        let names = strings(&g["decks"]);
        let opp_name = names[1 - me as usize].clone();
        let cfg = config_of(g);
        let choices: Vec<i32> = g["choices"].as_array().expect("choices").iter().map(|x| x.as_i64().unwrap() as i32).collect();
        let rows = g["rows"].as_array().expect("rows");
        let own_main = codes(&g[if me == 0 { "deck0_main" } else { "deck1_main" }]);
        let own_extra = codes(&g[if me == 0 { "deck0_extra" } else { "deck1_extra" }]);

        let mut live = Env::new(&engine, &cfg, true).unwrap_or_else(|e| panic!("belief_parity: env: {e}"));
        let mut obs = Obs::zeroed();
        let pending = live.reset(&mut obs).unwrap_or_else(|e| panic!("belief_parity: reset: {e}"));
        assert!(pending, "belief_parity: game {} ended at reset", g["game_idx"]);
        let mut seat: Option<SeatStream> = None;
        let mut row_iter = rows.iter();
        let mut next_row = row_iter.next();
        let mut game_decisions = 0usize;
        for (k, choice) in choices.iter().enumerate() {
            if let Some(row) = next_row {
                let rk = num(&row["k"], "k") as usize;
                if rk == k {
                    let expected_root = row["root_obs_sha"].as_str().expect("root_obs_sha");
                    let got_root = hex32(&obs_public_sha(&obs));
                    let mut row_bad = got_root != expected_root;
                    if row_bad {
                        eprintln!(
                            "belief_parity: game {} k {k}: root obs {} != python {}",
                            g["game_idx"], got_root, expected_root
                        );
                    }
                    let seat_ref = seat.get_or_insert_with(|| {
                        SeatStream::new(&engine, &cfg, me, &own_main, &own_extra, true)
                            .unwrap_or_else(|e| panic!("belief_parity: seat stream: {e}"))
                    });
                    let seen: HashSet<u32> = row["seen"].as_array().expect("seen").iter().map(|x| x.as_u64().unwrap() as u32).collect();
                    let floating: Vec<u32> =
                        row["floating"].as_array().expect("floating").iter().map(|x| x.as_u64().unwrap() as u32).collect();
                    let rng_seed = num(&row["rng_seed"], "rng_seed") as i128;
                    let exclude: HashSet<String> = [opp_name.clone()].into_iter().collect();
                    let (got, stats) = {
                        let mut src = BeliefWorldSource::new(
                            &engine, rc.abi(), me, &live, &mut *seat_ref, &obs, &seen, &floating, &mut prior,
                            exclude, Random::from_i128(rng_seed), timeout, true, true, true, true,
                        )
                        .unwrap_or_else(|e| panic!("belief_parity: source: {e}"));
                        let got = src.sample_many(tries).unwrap_or_else(|e| panic!("belief_parity: sample: {e}"));
                        (got, (src.proposals, src.accepted, src.early_stops, src.reasons.clone(), src.calls.clone(),
                               src.rehydrated, src.stand_ins_seen, src.rehydrate_left))
                    };
                    let worlds = got.iter().filter(|w| w.is_some()).count();
                    n_decisions += 1;
                    game_decisions += 1;
                    n_worlds += worlds;
                    n_calls += stats.4.len();
                    n_failures += stats.4.len() - worlds;
                    if worlds != num(&row["worlds"], "worlds") as usize {
                        row_bad = true;
                        eprintln!(
                            "belief_parity: game {} k {k}: worlds {} != python {}",
                            g["game_idx"], worlds, row["worlds"]
                        );
                    }
                    if stats.0 != num(&row["proposals"], "proposals") as usize
                        || stats.1 != num(&row["accepted"], "accepted") as usize
                        || stats.2 != num(&row["early_stops"], "early_stops") as usize
                    {
                        row_bad = true;
                        eprintln!(
                            "belief_parity: game {} k {k}: counters proposals/accepted/early {}/{}/{} != python {}/{}/{}",
                            g["game_idx"], stats.0, stats.1, stats.2,
                            row["proposals"], row["accepted"], row["early_stops"]
                        );
                    }
                    if stats.5 != num(&row["rehydrated"], "rehydrated") as usize
                        || stats.6 != num(&row["stand_ins"], "stand_ins") as usize
                        || stats.7 != num(&row["rehydrate_left"], "rehydrate_left") as usize
                    {
                        row_bad = true;
                        eprintln!("belief_parity: game {} k {k}: rehydrate counters differ", g["game_idx"]);
                    }
                    for (key, want) in row["reasons"].as_object().expect("reasons") {
                        let have = stats.3.get(key).copied().unwrap_or(0);
                        if have != want.as_u64().unwrap() as usize {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k}: reason {key} {have} != python {want}",
                                g["game_idx"]
                            );
                        }
                    }
                    let want_calls = row["calls"].as_array().expect("calls");
                    if want_calls.len() != stats.4.len() {
                        row_bad = true;
                        eprintln!(
                            "belief_parity: game {} k {k}: {} calls != python {}",
                            g["game_idx"], stats.4.len(), want_calls.len()
                        );
                    }
                    for (i, (have, want)) in stats.4.iter().zip(want_calls.iter()).enumerate() {
                        let bad = |what: &str, h: String, w: String| {
                            if h == w {
                                return false;
                            }
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: {what} rust {h} != python {w}",
                                g["game_idx"]
                            );
                            true
                        };
                        row_bad |= bad("request_sha", hex32(&have.request_sha), want["request_sha"].as_str().unwrap().to_string());
                        row_bad |= bad("items_sha", hex32(&have.items_sha), want["items_sha"].as_str().unwrap().to_string());
                        row_bad |= bad("init_sha", hex32(&have.init_sha), want["init_sha"].as_str().unwrap().to_string());
                        if have.completion.0 != codes(&want["completion"]["main"])
                            || have.completion.1 != codes(&want["completion"]["extra"])
                        {
                            row_bad = true;
                            eprintln!("belief_parity: game {} k {k} call {i}: completion differs", g["game_idx"]);
                        }
                        if have.ok != want["ok"].as_bool().unwrap() {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: ok {} != python {} (stage {} vs {})",
                                g["game_idx"], have.ok, want["ok"], have.stage, want["stage"]
                            );
                        }
                        if have.stage != want["stage"].as_str().unwrap() {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: stage {:?} != python {:?}",
                                g["game_idx"], have.stage, want["stage"]
                            );
                        }
                        if have.world != want["world"].as_bool().unwrap() {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: world {} != python {}",
                                g["game_idx"], have.world, want["world"]
                            );
                        }
                        if have.reason != reason_of(&want["reason"]) {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: reason {:?} != python {:?}",
                                g["game_idx"], have.reason, want["reason"]
                            );
                        }
                        let book = have.book_sha.as_ref().map(hex32);
                        let obs = have.obs_sha.as_ref().map(hex32);
                        if book != want["book_sha"].as_str().map(str::to_string)
                            || obs != want["obs_sha"].as_str().map(str::to_string)
                        {
                            row_bad = true;
                            eprintln!(
                                "belief_parity: game {} k {k} call {i}: book/obs {:?}/{:?} != python {:?}/{:?}",
                                g["game_idx"], book, obs, want["book_sha"], want["obs_sha"]
                            );
                        }
                        if want["error"].as_str().is_some_and(|e| !e.is_empty()) && have.error.is_empty() {
                            row_bad = true;
                            eprintln!("belief_parity: game {} k {k} call {i}: python error, rust none", g["game_idx"]);
                        }
                    }
                    if row_bad {
                        mismatches += 1;
                    }
                    println!(
                        "game {} k {k}: {} calls, {worlds} worlds, {}",
                        g["game_idx"],
                        stats.4.len(),
                        if row_bad { "MISMATCH" } else { "ok" }
                    );
                    next_row = row_iter.next();
                } else if rk < k {
                    panic!("belief_parity: game {}: row k {rk} < choice {k}", g["game_idx"]);
                }
            }
            if !live.step(*choice, &mut obs).unwrap_or_else(|e| panic!("belief_parity: step: {e}")) {
                break;
            }
        }
        assert_eq!(game_decisions, rows.len(), "belief_parity: game {}: rows not all reached", g["game_idx"]);
    }

    println!(
        "belief world parity: {n_decisions} decisions, {n_calls} adopt calls, {n_worlds} worlds, \
         {n_failures} failures, {mismatches} mismatches"
    );
    assert!(n_decisions > 0, "belief_parity: 0 decisions");
    assert!(n_calls > 0, "belief_parity: 0 adopt calls");
    assert!(n_worlds > 0, "belief_parity: no adopted world in the dump (the book/obs parity was not checked)");
    assert_eq!(mismatches, 0, "belief_parity: {mismatches}/{n_decisions} decisions differ from the Python oracle");
}
