//! Product games in Rust: S = the product (honest k4 s4 h1, det-skip, ho) at parity seats, R = a splitmix64
//! scripted human fed as one-hot logits (unguarded), exactly as `ProductDriver` plays. The Python oracle is
//! `scripts/app/product_games_py.py`; compare with `scripts/app/product_games_compare.py`.
//!
//! The product's search flags are accepted here and either applied (honest, det-tries, det-fallback, horizon, k,
//! samples, conf-skip, ho, S1 table, `--opp-deck-prior`, `--value-observable`) or refused loud with what to do
//! (`--det-public 1`, `--root-reshuffle 1`: not ported, and only meaningful for Determinizer worlds).
//!
//! `--world det` (default) plays Determinizer worlds. `--world belief-adopt` plays the belief replay's adopted
//! worlds (`decklight_search::belief_world`). The seat stream replays the true game on the *reality's* core (the
//! same `engine` the env runs on) and every adopted world is a Rust-core duel, exactly as Python's
//! `CppEnv.adopted` (its `module("rust")`) does: with `--reality cpp` (the default) the played duel is the
//! statically linked C++ env — an EDOPro room's core — and only the worlds are Rust. `--reality rust` drives
//! the played duel on the dlopened Rust-core env (`ygoenv_sys::rs::RustCore`; build the bin with `--features
//! dyn-rust-core`), and then the worlds live on that same engine. `--det-public` / `--root-reshuffle` are
//! Determinizer settings only: the belief path builds no Determinizer (the Python oracle ignores them there too,
//! and this bin says so).
//!
//! `--io-hash-out` records a hash of every ORT policy/value input batch and output (gate 1). `--s1-table PATH`
//! loads the served S1 trigger (fail loud on a bad table; the Python oracle has the same flag), and each log line
//! carries `s1_score_bits`/`searched` plus the game's `n_s1_skipped`.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

use decklight_cards::{
    build_engine, default_cdbs, index_scripts, load_cards, parse_ydk, shuffle_main, CardData, ScriptRef,
};
use decklight_onnx::OnnxNets;
use decklight_search::deck_prior::DeckPrior;
use decklight_search::honest::HonestRule;
use decklight_search::play::{search_game_hooked, BeliefParams, PlayParams, PlayerNets};
use decklight_search::s1::S1Rule;
use decklight_search::window::{Nets, Prof, WindowSearch};
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::json;
use ygoenv_sys::{Abi, DuelConfig, Engine, Obs, TCG_FLAGS};

struct SplitMix(u64);

impl SplitMix {
    fn new(s: u64) -> SplitMix {
        SplitMix(s)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

struct ProductNets {
    onnx: OnnxNets,
    human: SplitMix,
    io: Option<(std::io::BufWriter<std::fs::File>, usize, u64)>,
}

impl ProductNets {
    fn drain_io(&mut self) {
        let recs = self.onnx.take_io_log();
        let Some((w, idx, g)) = self.io.as_mut() else { return };
        for rec in recs {
            let line = json!({
                "kind": "io", "g": *g, "idx": *idx, "call": rec.kind, "batch": rec.batch,
                "input": rec.input_hex(), "output": rec.output_hex(), "shape": rec.output_shape,
            });
            writeln!(w, "{line}").unwrap();
            *idx += 1;
        }
        w.flush().ok();
    }
}

impl Nets for ProductNets {
    fn forward(&mut self, obs: &[&Obs]) -> Result<Vec<Vec<f32>>, String> {
        let out = self.onnx.policy_logits(obs);
        self.drain_io();
        out
    }
    fn forward_threads(&mut self, obs: &[&Obs], threads: usize) -> Result<Vec<Vec<f32>>, String> {
        let out = self.onnx.policy_logits_threads(obs, threads);
        self.drain_io();
        out
    }
    fn value(&mut self, obs: &[&Obs]) -> Result<Vec<f32>, String> {
        let out = self.onnx.values(obs);
        self.drain_io();
        out
    }
}

impl PlayerNets for ProductNets {
    fn human(&mut self, obs: &Obs) -> Result<i32, String> {
        let n = obs.action_mask.iter().filter(|&&x| x != 0).count();
        if n == 0 {
            return Err("human: no legal option".into());
        }
        Ok((self.human.next() % n as u64) as i32)
    }
}

fn die(msg: &str) -> ! {
    eprintln!("product_games: {msg}");
    std::process::exit(1);
}

/// `--bench`'s per-turn search budget, the app's `product_join` rule (decklight-server product.rs
/// `search_loop`): below this much of the turn's search time left, a decision is not searched at all.
const MIN_SEARCH_S: f64 = 3.0;

/// Peak resident set size of this process, from `/proc/self/status` (VmHWM): the phone latency gate's memory
/// figure. `None` where /proc is not readable.
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn resolve_deck(s: &str) -> PathBuf {
    let p = PathBuf::from(s);
    if p.exists() {
        return p;
    }
    let pool = root().join("decks/pool").join(format!("{s}.ydk"));
    if pool.exists() { pool } else { p }
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

/// `decklight_cards::build_engine` on another C ABI (the dlopened Rust-core env, next to the static C++ one).
#[cfg_attr(not(feature = "dyn-rust-core"), allow(dead_code))]
fn engine_on(
    abi: &'static Abi,
    cards: &BTreeMap<u32, CardData>,
    scripts: &BTreeMap<String, ScriptRef>,
) -> Engine {
    let mut e = Engine::with_abi(abi);
    for cd in cards.values() {
        e.add_card(cd);
    }
    for (name, source) in scripts {
        match source {
            ScriptRef::File(p) => e.set_script(name, &p.to_string_lossy()),
            ScriptRef::Packed { pack, offset, len } => {
                e.set_script_range(name, &pack.to_string_lossy(), *offset, *len)
            }
        }
    }
    e.finalize();
    e
}

/// An engine on the dlopened Rust core (`libygoenv_capi_rs.so`), built from the same cards and scripts as the
/// statically linked C++ one; `what` names the caller in a failure.
#[cfg(feature = "dyn-rust-core")]
fn rust_core_engine(
    cards: &BTreeMap<u32, CardData>,
    scripts: &BTreeMap<String, ScriptRef>,
    what: &str,
) -> Engine {
    let rc = ygoenv_sys::rs::RustCore::open_default()
        .unwrap_or_else(|e| die(&format!("ALERT product_games: {what}: {e}")));
    let abi = rc.abi();
    // The library must stay loaded for the process (its ABI table is `'static` and leaked on purpose).
    std::mem::forget(rc);
    engine_on(abi, cards, scripts)
}

/// `--reality rust`: the played duel runs on the dlopened Rust-core env (the same library the belief worlds use).
#[cfg(feature = "dyn-rust-core")]
fn rust_reality_engine(
    cards: &BTreeMap<u32, CardData>,
    scripts: &BTreeMap<String, ScriptRef>,
) -> Engine {
    let e = rust_core_engine(cards, scripts, "--reality rust");
    eprintln!("product_games: reality = the dlopened Rust-core env (ygoenv_sys::rs::RustCore)");
    e
}

#[cfg(not(feature = "dyn-rust-core"))]
fn rust_reality_engine(
    _cards: &BTreeMap<u32, CardData>,
    _scripts: &BTreeMap<String, ScriptRef>,
) -> Engine {
    die(
        "ALERT product_games: --reality rust needs a binary built with --features dyn-rust-core (the Rust-core env \
         is dlopened at run time): cargo build --release -p decklight-search --features dyn-rust-core --bin \
         product_games",
    )
}

/// `--world belief-adopt` on a C++ reality: the played duel is the statically linked C++ env and every adopted
/// world is a Rust-core duel (Python `CppEnv.adopted`'s `module("rust")`), so the worlds get their own engine on
/// the dlopened Rust core. Built from the same cards and scripts as the reality's.
#[cfg(feature = "dyn-rust-core")]
fn rust_world_engine(
    cards: &BTreeMap<u32, CardData>,
    scripts: &BTreeMap<String, ScriptRef>,
) -> Engine {
    // The reconstruction's own card data root (`$YGO_ROOT/external/{BabelCDB,CardScripts}`) first: it must
    // exist before the first belief call, and a missing belief library is reported here, before any game.
    if let Err(e) = decklight_search::belief_world::belief_lib() {
        die(&format!("ALERT product_games: --world belief-adopt: {e}"));
    }
    let e = rust_core_engine(cards, scripts, "--world belief-adopt (the worlds' Rust core)");
    eprintln!(
        "product_games: worlds = adopted Rust-core duels (the dlopened Rust-core env); the played duel stays on \
         the C++ core"
    );
    e
}

#[cfg(not(feature = "dyn-rust-core"))]
fn rust_world_engine(
    _cards: &BTreeMap<u32, CardData>,
    _scripts: &BTreeMap<String, ScriptRef>,
) -> Engine {
    die(
        "ALERT product_games: --world belief-adopt needs a binary built with --features dyn-rust-core: the adopted \
         worlds are Rust-core duels (dlopened at run time) even when the played duel runs on the C++ core. Build \
         it with cargo build --release -p decklight-search --features dyn-rust-core --bin product_games",
    )
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let (mut games, mut seed, mut cseed, mut offset) = (1u64, 0u64, 0u64, 0u64);
    let mut pairs: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    let mut cdb = root().join("third_party/BabelCDB");
    let mut scripts = root().join("third_party/CardScripts");
    let mut extra: Vec<PathBuf> = Vec::new();
    let mut onnx = root().join("data/cache/onnx/r1");
    let mut out_path = root().join("data/cache/app/product_rs.jsonl.gz");
    let mut io_path: Option<PathBuf> = None;
    let mut replay_threads = 1usize;
    let mut search_threads = 1usize;
    let mut prof_on = false;
    let mut ort_threads = 1usize;
    let mut s1_path: Option<PathBuf> = None;
    // The product's search (scripts/app/product.sh): every value below is the product's default.
    let mut k = 4usize;
    let mut horizon = 1usize;
    let mut samples = 4usize;
    let mut rollout_temp = 1.0f64;
    let mut batch = 300usize;
    let mut conf_skip = 0.9f64;
    let mut own_frac = 1.0f64;
    let mut own_turn1 = false;
    let mut honest = true;
    let mut det_tries = 32usize;
    let mut det_fallback = "skip".to_string();
    let mut ho = true;
    let mut margin = 0.0f64;
    let mut max_search_turn = 0i32;
    let mut max_searches = 0usize;
    // --bench (the phone latency gate): a per-turn search budget (0 = unbounded, the parity default), one line
    // per decision and a final latency/RSS summary.
    let mut search_budget = 0.0f64;
    let mut bench = false;
    let mut det_public = 0i64;
    let mut root_reshuffle = 0i64;
    let mut value_observable: Option<i64> = None;
    let mut world = "det".to_string();
    let mut reality = "cpp".to_string();
    let mut belief_stream = "record".to_string();
    let mut belief_timeout = 120.0f64;
    let mut belief_stop_first_fail = false;
    let mut opp_stream: Option<u64> = None;
    let mut opp_prior_dirs: Option<String> = None;
    let mut prior_cond = true;
    let mut prior_eps = 0.02f64;
    let mut i = 0usize;
    while i < argv.len() {
        let a = argv[i].clone();
        i += 1;
        let mut val = || {
            let v = argv.get(i).cloned().unwrap_or_else(|| die(&format!("{a} needs a value")));
            i += 1;
            v
        };
        let num = |v: String, name: &str| -> i64 {
            v.parse().unwrap_or_else(|_| die(&format!("{name} needs a number, got {v:?}")))
        };
        match a.as_str() {
            "--pairs" => {
                while i < argv.len() && !argv[i].starts_with("--") {
                    let p = argv[i].clone();
                    i += 1;
                    let (x, y) = p.split_once(':').unwrap_or_else(|| die("--pairs entry needs a:b"));
                    pairs.push((p.clone(), resolve_deck(x), resolve_deck(y)));
                }
            }
            "--games" => games = val().parse().unwrap_or_else(|_| die("--games")),
            "--seed" => seed = val().parse().unwrap_or_else(|_| die("--seed")),
            "--choice-seed" => cseed = val().parse().unwrap_or_else(|_| die("--choice-seed")),
            "--game-offset" => offset = val().parse().unwrap_or_else(|_| die("--game-offset")),
            "--cdb-dir" => cdb = PathBuf::from(val()),
            "--scripts-dir" => scripts = PathBuf::from(val()),
            "--extra-dir" => extra.push(PathBuf::from(val())),
            "--onnx" => onnx = PathBuf::from(val()),
            "--out" => out_path = PathBuf::from(val()),
            "--io-hash-out" => io_path = Some(PathBuf::from(val())),
            "--prof" => prof_on = true,
            "--ort-threads" => ort_threads = val().parse().unwrap_or_else(|_| die("--ort-threads")),
            "--replay-threads" => replay_threads = val().parse().unwrap_or_else(|_| die("--replay-threads")),
            "--search-threads" => search_threads = val().parse().unwrap_or_else(|_| die("--search-threads")),
            "--s1-table" => s1_path = Some(PathBuf::from(val())),
            "--k" => k = num(val(), "--k").max(1) as usize,
            "--horizon" => horizon = num(val(), "--horizon").max(1) as usize,
            "--samples" => samples = num(val(), "--samples").max(1) as usize,
            "--rollout-temp" => rollout_temp = val().parse().unwrap_or_else(|_| die("--rollout-temp")),
            "--batch" => batch = num(val(), "--batch").max(1) as usize,
            "--conf-skip" => conf_skip = val().parse().unwrap_or_else(|_| die("--conf-skip")),
            "--own-frac" => own_frac = val().parse().unwrap_or_else(|_| die("--own-frac")),
            "--own-turn1" => own_turn1 = num(val(), "--own-turn1") != 0,
            "--honest" => honest = num(val(), "--honest") != 0,
            "--det-tries" => det_tries = num(val(), "--det-tries").max(1) as usize,
            "--det-fallback" => det_fallback = val(),
            "--ho" => ho = num(val(), "--ho") != 0,
            "--margin" => margin = val().parse().unwrap_or_else(|_| die("--margin")),
            "--max-search-turn" => max_search_turn = num(val(), "--max-search-turn") as i32,
            "--max-searches" => max_searches = num(val(), "--max-searches").max(0) as usize,
            "--search-budget" => search_budget = val().parse().unwrap_or_else(|_| die("--search-budget")),
            "--bench" => bench = true,
            "--det-public" => det_public = num(val(), "--det-public"),
            "--root-reshuffle" => root_reshuffle = num(val(), "--root-reshuffle"),
            "--value-observable" => value_observable = Some(num(val(), "--value-observable")),
            "--world" => world = val(),
            "--reality" => reality = val(),
            "--belief-stream" => belief_stream = val(),
            "--belief-timeout" => belief_timeout = val().parse().unwrap_or_else(|_| die("--belief-timeout")),
            "--belief-stop-first-fail" => belief_stop_first_fail = num(val(), "--belief-stop-first-fail") != 0,
            // The opponent's scripted stream seed, as a room client's `StreamBot` (edopro_join --agent stream
            // --agent-seed S) draws it: the host-vs-product_games parity gate needs the same human on both
            // sides. Without `^ g`, so game `g` replays the same client stream.
            "--opp" => {
                let v = val();
                match v.strip_prefix("stream:") {
                    Some(seed) => {
                        opp_stream = Some(seed.parse().unwrap_or_else(|_| die(&format!("{} needs stream:<seed>", "--opp"))))
                    }
                    None => die(&format!(
                        "--opp must be 'stream:<seed>' (the StreamBot an edopro_join client plays), got {v:?}"
                    )),
                }
            }
            "--opp-deck-prior" => opp_prior_dirs = Some(val()),
            "--prior-cond" => prior_cond = num(val(), "--prior-cond") != 0,
            "--prior-eps" => prior_eps = val().parse().unwrap_or_else(|_| die("--prior-eps")),
            _ => die(&format!("unknown argument {a}")),
        }
    }
    if pairs.is_empty() {
        die("--pairs is required");
    }
    if reality != "cpp" && reality != "rust" {
        die(&format!(
            "--reality must be 'cpp' (the statically linked C++ env, the default) or 'rust' (the dlopened \
             Rust-core env), got {reality:?}"
        ));
    }
    if world != "det" && world != "belief-adopt" {
        die(&format!(
            "--world must be 'det' (the Determinizer, the default) or 'belief-adopt' (the belief replay's adopted \
             duels), got {world:?}"
        ));
    }
    // `--world belief-adopt`: the search's worlds are the belief replay's adopted duels. The seat stream replays
    // the true game on the played env's core, so its messages are the format `seat_items` reads for that core
    // (`core` in the requests), and the worlds are always Rust-core duels (`--reality cpp` runs only the played
    // duel on the C++ core, as Python's `CppEnv.adopted` does). Their branches clone the adopted world's root env,
    // which only the Rust core can do, so either reality needs the dlopened Rust-core env library. Refuse before
    // any game rather than replaying the world's decklists (which is not the reconstruction's duel: its pile
    // orders, stand-ins and past responses are not in the config).
    if world == "belief-adopt" {
        if !honest {
            die("--world belief-adopt needs --honest 1 (the belief world is a world source for honest search)");
        }
        if belief_stream != "seat" {
            die(&format!(
                "ALERT product_games: --belief-stream {belief_stream} is not ported: the Rust belief source is the \
                 seat stream (belief_world.rs, `--belief-stream seat`); the record stream replays the whole game \
                 from a dump the loop does not carry."
            ));
        }
        if opp_prior_dirs.is_none() {
            die(
                "ALERT product_games: --world belief-adopt needs --opp-deck-prior: each world's opponent list is \
                 drawn from the prior (the true list is never read). Pass the product's \
                 --opp-deck-prior data/cache/wsp_prior/public.",
            );
        }
        if det_public != 0 || root_reshuffle != 0 {
            eprintln!(
                "product_games: --det-public {det_public} / --root-reshuffle {root_reshuffle} are Determinizer \
                 settings: the belief path builds no Determinizer and ignores them (the Python oracle does too)"
            );
        }
    }
    // Product flags this loop cannot honour are refused here, before any game: never silently ignored.
    if world != "belief-adopt" && det_public != 0 {
        die(
            "ALERT product_games: --det-public 1 is not in the Rust loop yet: determinize.rs has no public_replay \
             (only the Determinizer's full-observation check). Drop --det-public, or port public_replay into \
             rust/crates/decklight-search/src/determinize.rs first.",
        );
    }
    if world != "belief-adopt" && root_reshuffle != 0 {
        die(
            "ALERT product_games: --root-reshuffle 1 is not in the Rust loop yet (determinize.rs draws no per-world \
             root seed; search/window.py's apply_root_seed has no Rust twin). Drop --root-reshuffle, or port it first.",
        );
    }
    if det_fallback != "true" && det_fallback != "skip" {
        die("--det-fallback must be 'true' or 'skip'");
    }
    if search_budget < 0.0 {
        die("--search-budget must be >= 0 seconds (0 = unbounded)");
    }
    if opp_prior_dirs.is_some() && !honest {
        die("--opp-deck-prior needs --honest 1 (it samples the hidden opponent list)");
    }
    // Same failure rules as `search_match.py --s1-table`: a bad table stops the job before any game (fail loud).
    let s1_rule = match &s1_path {
        Some(p) => {
            let r = S1Rule::load(p).unwrap_or_else(|e| die(&format!("ALERT product_games: {e}")));
            eprintln!(
                "product_games: S1 trigger: {} rule {:?}, base {}, theta {} (share {}, realised {:?}, \
                 population {}, git {:?})",
                p.display(),
                r.rule,
                r.base,
                r.theta,
                r.share,
                r.realised_share,
                r.population,
                r.git_sha
            );
            Some(r)
        }
        None => None,
    };
    let decks: Vec<_> = pairs
        .iter()
        .map(|(_, a, b)| {
            let read = |p: &Path| {
                parse_ydk(&std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display()))))
            };
            (read(a), read(b))
        })
        .collect();
    let cards = load_cards(&default_cdbs(&cdb, &extra)).unwrap_or_else(|e| die(&e.to_string()));
    let index = index_scripts(&scripts, &extra).unwrap_or_else(|e| die(&e));
    if cards.is_empty() || index.is_empty() {
        die("ALERT product_games: no cards or no scripts loaded");
    }
    // The reality env: the statically linked C++ env (`cpp`, default) or the dlopened Rust-core one
    // (`--reality rust`, where the belief worlds live on that same engine too).
    let cpp_engine = build_engine(&cards, &index);
    let rs_engine: Option<Engine> =
        if reality == "rust" { Some(rust_reality_engine(&cards, &index)) } else { None };
    let engine: &Engine = match &rs_engine {
        Some(e) => e,
        None => &cpp_engine,
    };
    // `--world belief-adopt` with a C++ reality: the worlds are Rust-core duels on a second engine (as Python's
    // `CppEnv.adopted` builds them on `module("rust")`); with `--reality rust` they live on `engine` itself.
    let belief_engine: Option<Engine> = if world == "belief-adopt" && reality != "rust" {
        Some(rust_world_engine(&cards, &index))
    } else {
        None
    };
    let mut onnx_nets = OnnxNets::load_with_threads(&onnx, &root(), ort_threads).unwrap_or_else(|e| die(&e.to_string()));
    if io_path.is_some() {
        onnx_nets.enable_io_log();
    }
    // `--value-observable` (`search_match.py`): the value net must read the seat's observable history window, which
    // the ONNX export records per graph. A flag the export cannot honour is an error, never an ignored setting.
    let (_policy_hist, value_hist) = onnx_nets.history_sources();
    if let Some(v) = value_observable {
        let want = match v {
            1 => "obs_history",
            0 => "history",
            other => die(&format!("--value-observable must be 0 or 1, got {other}")),
        };
        if value_hist != want {
            die(&format!(
                "ALERT product_games: --value-observable {v} needs a value net exported with history_source={want}, \
                 but {} reads {value_hist}. Re-export it (scripts/release/export_onnx.py --value-observable {v}) or pass \
                 the flag that matches the export.",
                onnx.display()
            ));
        }
    }
    // `--opp-deck-prior` (`search_match.py --opp-deck-prior`): the same `DeckPrior.from_dirs(dirs, known=engine
    // cards, cond, eps)`, built once; each honest world then draws its opponent list from it.
    let prior: Option<DeckPrior> = match &opp_prior_dirs {
        None => None,
        Some(spec) => {
            let dirs: Vec<PathBuf> = spec
                .split(',')
                .filter(|x| !x.is_empty())
                .map(|x| {
                    let p = PathBuf::from(x);
                    if p.exists() { p } else { root().join(x) }
                })
                .collect();
            if dirs.is_empty() {
                die("--opp-deck-prior needs at least one .ydk directory");
            }
            let known = |c: u32| engine.card_type(c).is_some();
            let p = DeckPrior::from_dirs(&dirs, Some(&known), prior_cond, prior_eps)
                .unwrap_or_else(|e| die(&format!("ALERT product_games: {e}")));
            eprintln!(
                "product_games: opp deck prior: {} lists ({} dropped: unknown cards), cond {}",
                p.decks.len(),
                p.dropped.len(),
                prior_cond as i32
            );
            Some(p)
        }
    };
    eprintln!(
        "product_games: world = {world}, reality = {reality}; value history source {value_hist}; honest {honest}, \
         det-tries {det_tries}, det-fallback {det_fallback}, ho {ho}"
    );

    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p).ok();
    }
    let file = std::fs::File::create(&out_path).unwrap_or_else(|e| die(&format!("{}: {e}", out_path.display())));
    let mut w = GzEncoder::new(std::io::BufWriter::new(file), Compression::default());
    let mut io_writer: Option<std::io::BufWriter<std::fs::File>> = match &io_path {
        Some(path) => {
            if let Some(p) = path.parent() { std::fs::create_dir_all(p).ok(); }
            let f = std::fs::File::create(path).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())));
            Some(std::io::BufWriter::new(f))
        }
        None => None,
    };

    let mut n_searched = 0usize;
    let mut n_overrides = 0usize;
    let mut n_branches = 0usize;
    let mut n_capped = 0usize;
    let mut n_det_skip = 0usize;
    let mut n_s1_skipped = 0usize;
    let mut walls_py: Vec<f64> = Vec::new();
    let mut prof = Prof::default();
    let (mut det_s, mut lat_search_s, mut lat_raw_s) = (0.0f64, 0.0f64, 0.0f64);
    // --bench: every searched decision's wall time and the budget's fallbacks, summed over the run.
    let mut bench_walls: Vec<f64> = Vec::new();
    let mut bench_budget_fallbacks = 0usize;
    for gi in 0..games {
        if bench {
            eprintln!("product_games: game {}/{games}", gi + 1);
            let _ = std::io::stderr().flush();
        }
        let g = offset + gi;
        let pair_idx = (g as usize) % pairs.len();
        let (name, deck_a, deck_b) = &pairs[pair_idx];
        let (deck0, deck1) = &decks[pair_idx];
        let s = seed + g;
        let mut m0 = deck0.main.clone();
        let mut m1 = deck1.main.clone();
        shuffle_main(&mut m0, s, 0);
        shuffle_main(&mut m1, s, 1);
        let cfg = DuelConfig {
            main0: m0,
            extra0: deck0.extra.clone(),
            main1: m1,
            extra1: deck1.extra.clone(),
            seed: s,
            flags: TCG_FLAGS,
            lp: 8000,
            hand: 5,
            draw: 1,
            seed_state: None,
            team_order: [0, 1],
            edopro_add: false,
        };
        let s_seat = (g % 2) as i32;
        // The opponent's own deck name (search_match's `prior_exclude`): the prior never picks it.
        let opp_path = if s_seat == 0 { deck_b } else { deck_a };
        let opp_name = opp_path
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("")
            .to_string();
        let mut prior_exclude: HashSet<String> = HashSet::new();
        prior_exclude.insert(opp_name);
        // The same exclusion by list (A-M6): the true opponent list is known here, so no pick may rebuild it
        // (exact or >= 90 % near-duplicate) even under a `sha16-label` stem.
        let opp_deck = if s_seat == 0 { deck1 } else { deck0 };
        let prior_exclude_lists = vec![opp_deck.main.clone(), opp_deck.extra.clone()];
        let mut search = WindowSearch::new(engine, k, horizon, samples, rollout_temp, batch, s, None, true);
        search.belief_engine = belief_engine.as_ref();
        if replay_threads < 1 {
            die("--replay-threads must be >= 1");
        }
        if search_threads < 1 {
            die("--search-threads must be >= 1");
        }
        search.replay_threads = replay_threads;
        search.search_threads = search_threads;
        if prof_on {
            search.prof = Some(Prof::default());
        }
        let mut nets = ProductNets {
            onnx: onnx_nets,
            human: SplitMix::new(opp_stream.unwrap_or(cseed ^ g)),
            io: io_writer.map(|w| (w, 0usize, g)),
        };
        let mut params = PlayParams::product(s_seat, s);
        params.search_threads = search_threads;
        params.s1 = s1_rule.clone();
        params.own_turn1 = own_turn1;
        params.conf_skip = conf_skip;
        params.own_frac = own_frac;
        params.honest = honest;
        params.det_tries = det_tries;
        params.det_fallback = det_fallback.clone();
        params.margin = margin;
        params.max_search_turn = max_search_turn;
        params.max_searches = max_searches;
        params.ho = if ho { Some(HonestRule::default()) } else { None };
        params.opp_prior = prior.clone();
        params.prior_exclude = prior_exclude;
        params.prior_exclude_lists = prior_exclude_lists;
        if world == "belief-adopt" {
            params.belief = Some(BeliefParams {
                stream: belief_stream.clone(),
                timeout: belief_timeout,
                stop_first_fail: belief_stop_first_fail,
            });
            // The seat stream's own `init` reads the searcher's decklist in `.ydk` order (never the shuffled
            // core-order config: that would hand the world the true pile order).
            params.own_decks = Some([
                (deck0.main.clone(), deck0.extra.clone()),
                (deck1.main.clone(), deck1.extra.clone()),
            ]);
        }
        let t0 = std::time::Instant::now();
        // The app's per-turn search budget (product.rs `search_loop`): past the turn's search time the policy's
        // pick is played and counted. Only the searching seat's decisions are charged; 0 = unbounded.
        let budget = if search_budget > 0.0 { Some(search_budget) } else { None };
        let tries = search.samples.max(1) as f64;
        let mut budget_turn = -1i32;
        let mut budget_used0 = 0.0f64;
        let mut budget_fallbacks_game = 0usize;
        // The belief counters before each decision, for `--bench`'s worlds-per-decision.
        let mut pre_worlds: Vec<(usize, usize)> = Vec::new();
        let res = match search_game_hooked(&mut search, &cfg, &mut nets, &params, |res, me, turn_at| {
            pre_worlds.push((res.det_proposals, res.det_accepted));
            let b = budget?;
            if me != params.s_seat {
                return None;
            }
            let used = res.det_s + res.search_s;
            if turn_at != budget_turn {
                budget_turn = turn_at;
                budget_used0 = used;
            }
            let left = b - (used - budget_used0);
            let mut p = params.clone();
            if left < MIN_SEARCH_S {
                p.conf_skip = 0.0; // never searches: the policy's argmax is played
                budget_fallbacks_game += 1;
                eprintln!(
                    "product_games: g={g} budget fallback at decision {} turn {turn_at} ({:.1}s left of the \
                     turn's {b:.0}s search budget)",
                    res.choices.len(),
                    left.max(0.0),
                );
            } else if let Some(bp) = p.belief.as_mut() {
                bp.timeout = bp.timeout.min((left / tries).max(0.05));
            }
            Some(p)
        }) {
            Ok(r) => r,
            Err(e) => die(&e.to_string()),
        };
        bench_budget_fallbacks += budget_fallbacks_game;
        bench_walls.extend(res.lat_search.iter().copied());
        let game_wall = t0.elapsed().as_secs_f64();
        if let Some((w, _, _)) = nets.io.as_mut() {
            w.flush().ok();
        }
        io_writer = nets.io.take().map(|(w, _, _)| w);
        onnx_nets = nets.onnx;
        n_searched += res.n_searched;
        n_overrides += res.n_override;
        n_branches += res.n_branches;
        n_capped += res.n_capped;
        n_det_skip += res.det_skipped;
        n_s1_skipped += res.n_s1_skipped;
        walls_py.extend(res.lat_search.iter().copied());
        det_s += res.det_s - res.det_skip_s; // searched moves only, like lat_search
        lat_search_s += res.lat_search.iter().sum::<f64>();
        lat_raw_s += res.lat_raw.iter().sum::<f64>();
        if let Some(p) = &search.prof {
            prof.replay_s += p.replay_s;
            prof.step_s += p.step_s;
            prof.steps += p.steps;
            prof.fwd_s += p.fwd_s;
            prof.fwd_calls += p.fwd_calls;
            prof.fwd_obs += p.fwd_obs;
            prof.value_s += p.value_s;
            prof.value_calls += p.value_calls;
            prof.value_obs += p.value_obs;
            prof.rollout_s += p.rollout_s;
        }

        let n_prefix = params.prefix.len();
        let (mut si, mut ri) = (0usize, 0usize);
        // --bench: worlds the belief source accepted for decision i = the counters' delta at the next decision.
        let mut worlds: Vec<usize> = Vec::with_capacity(res.decisions.len());
        for i in 0..res.decisions.len() {
            let a0 = pre_worlds.get(i).map_or(res.det_accepted, |x| x.1);
            let a1 = pre_worlds.get(i + 1).map_or(res.det_accepted, |x| x.1);
            worlds.push(a1.saturating_sub(a0));
        }
        for (i, d) in res.decisions.iter().enumerate() {
            let wall = if d.k < n_prefix {
                None
            } else if d.searched {
                let v = res.lat_search.get(si).copied();
                si += 1;
                v
            } else {
                let v = res.lat_raw.get(ri).copied();
                ri += 1;
                v
            };
            if bench {
                eprintln!(
                    "product_games: g={g} k={} turn={} actor={} n={} searched={} wall={:.4}s worlds={}",
                    d.k,
                    d.turn,
                    d.actor,
                    d.n_options,
                    d.searched,
                    wall.unwrap_or(0.0),
                    worlds.get(i).copied().unwrap_or(0),
                );
            }
            w.write_all(
                format!(
                    "{}\n",
                    json!({
                        "kind": "decision", "g": g, "k": d.k, "actor": d.actor, "turn": d.turn,
                        "n": d.n_options, "chosen": d.chosen, "searched": d.searched,
                        "wall_bits": wall.map(bits),
                    })
                )
                .as_bytes(),
            )
            .unwrap();
        }
        for e in &res.log {
            let samples: Vec<Vec<u64>> = e
                .samples
                .iter()
                .map(|col| col.iter().map(|&x| bits(decklight_search::play::round4(x))).collect())
                .collect();
            let scores_all: serde_json::Map<String, serde_json::Value> = e
                .scores_all
                .iter()
                .map(|(k, col)| {
                    (
                        k.clone(),
                        json!(col.iter().map(|&x| bits(x)).collect::<Vec<u64>>()),
                    )
                })
                .collect();
            let ho = e.ho.as_ref().map(|h| {
                json!({
                    "status": h.status, "gap_bits": bits(h.gap),
                    "se_bits": h.se.map(bits), "n": h.n, "challenger": h.challenger, "rounds": h.rounds,
                })
            });
            w.write_all(
                format!(
                    "{}\n",
                    json!({
                        "kind": "log", "g": g, "k": e.k, "seat": e.seat, "kind2": e.kind, "turn": e.turn,
                        "cands": e.cands,
                        "scores_bits": e.scores.iter().map(|&x| bits(x)).collect::<Vec<u64>>(),
                        "scores_all_bits": scores_all,
                        "chosen": e.chosen, "played": e.played, "best": e.best,
                        "samples_bits": samples,
                        "ho": ho,
                        "s1_score_bits": e.s1_score.map(bits),
                        "searched": e.searched,
                    })
                )
                .as_bytes(),
            )
            .unwrap();
        }
        w.write_all(
            format!(
                "{}\n",
                json!({
                    "kind": "game", "g": g, "pair": name, "s_seat": s_seat,
                    "seed": s, "choice_seed": cseed, "ws_seed": s, "game_seed": s,
                    "winner": res.winner, "truncated": res.truncated, "turns": res.turns,
                    "choices": res.choices, "actors": res.actors, "decision_turns": res.decision_turns,
                    "n_searched": res.n_searched, "n_override": res.n_override,
                    "n_branches": res.n_branches, "n_capped": res.n_capped,
                    "det_proposals": res.det_proposals, "det_accepted": res.det_accepted,
                    "det_fallbacks": res.det_fallbacks, "det_skipped": res.det_skipped,
                    "n_s1_skipped": res.n_s1_skipped,
                    "search_cut": res.search_cut,
                    "lat_raw_bits": res.lat_raw.iter().map(|&x| bits(x)).collect::<Vec<u64>>(),
                    "lat_search_bits": res.lat_search.iter().map(|&x| bits(x)).collect::<Vec<u64>>(),
                    "lat_turn_bits": res.lat_turn.iter().map(|&x| bits(x)).collect::<Vec<u64>>(),
                    "game_wall_bits": bits(game_wall),
                })
            )
            .as_bytes(),
        )
        .unwrap();
        eprintln!(
            "product_games: g={g} pair={name} S=seat{s_seat} winner={:?} decisions={} searched={} overrides={} det_skip={} s1_skip={} wall={game_wall:.1}s world_s={:.1}s",
            res.winner, res.choices.len(), res.n_searched, res.n_override, res.det_skipped, res.n_s1_skipped, res.det_s
        );
        if params.belief.is_some() {
            // The source's own counters (the Python oracle prints the same fields): proposals, worlds, early
            // stops and skips by reason; det_proposals/det_accepted in the game line must equal them.
            eprintln!(
                "product_games: g={g} world: proposals={} worlds={} early_stops={} skips_by_reason={:?}",
                res.det_proposals, res.det_accepted, res.belief_early_stops, res.belief_reasons
            );
        }
    }
    w.flush().unwrap();
    let mut inner = w.finish().unwrap();
    inner.flush().ok();
    if let Some(mut fw) = io_writer {
        fw.flush().ok();
        eprintln!("product_games: ORT I/O hashes -> {}", io_path.as_ref().map_or_else(|| "<none>".into(), |p| p.display().to_string()));
    }
    let mut sorted = walls_py.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = if sorted.is_empty() { 0.0 } else { sorted.iter().sum::<f64>() / sorted.len() as f64 };
    let pct = |q: f64| -> f64 {
        if sorted.is_empty() {
            0.0
        } else {
            sorted[((sorted.len() as f64 - 1.0) * q).round() as usize]
        }
    };
    eprintln!(
        "product_games: games={games} searched={n_searched} overrides={n_overrides} branches={n_branches} \
         capped={n_capped} det_skipped={n_det_skip} s1_skipped={n_s1_skipped} \
         s/search mean={mean:.3} p50={:.3} p90={:.3} max={:.3} -> {}",
        pct(0.5),
        pct(0.9),
        sorted.last().copied().unwrap_or(0.0),
        out_path.display()
    );
    if prof_on {
        // Buckets over the searched decisions: lat_search = det + rollouts (replay, step, fwd, value, rest) + outer.
        let rest = prof.rollout_s - prof.replay_s - prof.step_s - prof.fwd_s - prof.value_s;
        let outer = lat_search_s - det_s - prof.rollout_s;
        let pc = |x: f64| if lat_search_s > 0.0 { 100.0 * x / lat_search_s } else { 0.0 };
        eprintln!(
            "{}",
            json!({
                "prof": {
                    "searched": n_searched, "lat_search_s": lat_search_s, "lat_raw_s": lat_raw_s,
                    "det": [det_s, pc(det_s)], "replay": [prof.replay_s, pc(prof.replay_s)],
                    "step": [prof.step_s, pc(prof.step_s)], "fwd": [prof.fwd_s, pc(prof.fwd_s)],
                    "value": [prof.value_s, pc(prof.value_s)], "rollout_rest": [rest, pc(rest)],
                    "outer": [outer, pc(outer)], "steps": prof.steps, "fwd_calls": prof.fwd_calls,
                    "fwd_obs": prof.fwd_obs, "value_calls": prof.value_calls, "value_obs": prof.value_obs,
                    "replay_threads": replay_threads, "ort_threads": ort_threads,
                    "search_threads": search_threads,
                }
            })
        );
    }
    if bench {
        // The phone latency gate's numbers: wall per searched decision, budget fallbacks and peak RSS.
        let mut s = bench_walls.clone();
        s.sort_by(f64::total_cmp);
        let q = |p: f64| -> f64 {
            if s.is_empty() { 0.0 } else { s[((s.len() - 1) as f64 * p).round() as usize] }
        };
        let mean = if s.is_empty() { 0.0 } else { s.iter().sum::<f64>() / s.len() as f64 };
        eprintln!(
            "product_games: bench games={games} seed={seed} searched={} budget={} budget_fallbacks={} \
             s/search mean={mean:.4} p50={:.4} p90={:.4} max={:.4} peak_rss_mb={}",
            s.len(),
            if search_budget > 0.0 { format!("{search_budget:.0}s/turn") } else { "unbounded".to_string() },
            bench_budget_fallbacks,
            q(0.5),
            q(0.9),
            s.last().copied().unwrap_or(0.0),
            peak_rss_mb().map_or("n/a".to_string(), |v| format!("{v:.0}")),
        );
        let _ = std::io::stderr().flush();
    }
}
