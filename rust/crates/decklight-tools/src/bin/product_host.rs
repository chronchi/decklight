//! The product seat inside our EDOPro LAN host (shared-engine plan, step 4, part A).
//!
//! `edopro-host` already runs the duel on the core an EDOPro room runs (the C++ env) and a human joins with an
//! EDOPro client. This binary gives one seat the *product*: **tw40 ONNX + S1 trigger + MyCard prior +
//! belief-adopt worlds from the seat stream + 2 s per world + stop after a failed first try**, exactly the
//! configuration `product_games --reality cpp --world belief-adopt --belief-stream seat ...` plays
//! (`scripts/app/product.sh`, NOTEBOOK "S2").
//!
//! What the seat sees is what a room sends it (`decklight_edopro::agent::Agent`): the live env's decision
//! observation, its legal options, its decklist, and the core messages the host filters for its seat
//! (`Agent::seat_msg`). The search worlds come from that stream alone: `SeatStream` replays the true game on the
//! reality's core, the reconstruction rebuilds the hidden order and the opponent's list from the prior, and the
//! adopted worlds are Rust-core duels (`WindowSearch::belief_engine`). The stream the seat feeds `seat_items` is
//! checked, on every decision, against the bytes the host actually sent it: they must be the same list.
//!
//!   product_host --deck decks/pool/blue-eyes.ydk --port 7911 [--seed S] [--bot-second] [--rps 1..3]
//!                [--max-duels N | --once] [--opp-name NAME] [--onnx DIR] [--s1-table PATH]
//!                [--opp-deck-prior DIRS] [--belief-timeout 2] [--belief-stop-first-fail 1]
//!                [--out data/cache/app/product_host.jsonl] [--game-index N]
//!
//! The head-to-head vehicle (docs/plans/2026-12-06-fourlastor-h2h.md) adds:
//!   --raw (the same ONNX policy, argmax, no search)  --flags 0xD0700  --lp 8000 --hand 5 --draw 1
//!   --seat first|second (the host reads the client's hand, then throws to win or lose)
//!   --response-timeout-s 30  --duel-timeout-s 900  --stats-out PATH  --record-out PATH
//!   --opp-deck NAME (the prior's excluded deck stem; --opp-name is kept as an alias)
//!
//! The two arms differ only in search: `--raw` is the product's policy's argmax at every decision.
//!
//! Build it with the Rust-core world engine enabled (`--features dyn-rust-core`: the worlds are Rust-core duels).
//! A human joins from EDOPro (LAN, host IP, port, password empty) or with `edopro_join`:
//!   edopro_join --deck decks/pool/dark-magician.ydk --host 127.0.0.1 --port 7911 --hand 3 --timeout 3600
//!
//! Fail loud: a missing model, S1 table, prior or belief library stops the process before it listens, with what
//! to do (the paths and the flag to pass).

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

use decklight_cards::{
    build_engine, default_cdbs, index_scripts, load_cards, parse_ydk, CardData, ScriptRef,
};
use decklight_edopro::agent::{Agent, RandomAgent};
use decklight_edopro::host::{check_deck, DuelHost, HostConfig};
use decklight_onnx::OnnxNets;
use decklight_search::deck_prior::DeckPrior;
use decklight_search::honest::HonestRule;
use decklight_search::play::{BeliefParams, PlayParams, PlayerNets, SeatState};
use decklight_search::s1::S1Rule;
use decklight_search::window::{Nets, WindowSearch};
use serde_json::json;
use ygoenv_sys::{DuelConfig, Engine, Env, Obs};

fn die(msg: &str) -> ! {
    eprintln!("ALERT product_host: {msg}");
    std::process::exit(2)
}

/// An inner error's text without its own `ALERT` tag (this bin's `die` adds one).
fn inner(e: &str) -> &str {
    e.strip_prefix("ALERT ").unwrap_or(e)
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

fn parse_u64(s: &str) -> Option<u64> {
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

fn hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &c in b {
        s.push(H[(c >> 4) as usize] as char);
        s.push(H[(c & 15) as usize] as char);
    }
    s
}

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

/// The same nets `product_games` plays with. `human` is never called (this seat is the searching one), but
/// `PlayerNets` asks for it.
struct ProductNets {
    onnx: OnnxNets,
    human: SplitMix,
}

impl Nets for ProductNets {
    fn forward(&mut self, obs: &[&Obs]) -> Result<Vec<Vec<f32>>, String> {
        self.onnx.policy_logits(obs)
    }
    fn forward_threads(&mut self, obs: &[&Obs], threads: usize) -> Result<Vec<Vec<f32>>, String> {
        self.onnx.policy_logits_threads(obs, threads)
    }
    fn value(&mut self, obs: &[&Obs]) -> Result<Vec<f32>, String> {
        self.onnx.values(obs)
    }
}

impl PlayerNets for ProductNets {
    fn human(&mut self, obs: &Obs) -> Result<i32, String> {
        let n = obs.action_mask.iter().filter(|&&x| x != 0).count();
        if n == 0 {
            return Err("product seat: no legal option for the unguarded seat".into());
        }
        Ok((self.human.next() % n as u64) as i32)
    }
}

/// The product bot: one seat of a room duel, played by `play::SeatState`.
struct ProductSeat {
    /// The engine the adopted belief worlds live on (the Rust core; `None` = the reality's engine).
    worlds: Option<&'static Engine>,
    search: WindowSearch<'static>,
    nets: ProductNets,
    params: PlayParams,
    st: Option<SeatState<'static>>,
    s1: Option<S1Rule>,
    prior: Option<DeckPrior>,
    prior_exclude: HashSet<String>,
    belief_timeout: f64,
    belief_stop_first_fail: bool,
    /// Every core message the host sent this seat, as hex, in order.
    host_hex: Vec<String>,
    /// Fixed RPS throw (1..=3); 0 = a random one per round.
    rps: u8,
    rps_rng: RandomAgent,
    me: u8,
    /// One entry per searched decision in this duel (seconds).
    lat: Vec<f64>,
    /// `--raw`: the same nets, argmax, no search/S1/prior/belief.
    raw: bool,
    /// Per-decision lines (`--stats-out`): searched, skipped, override, seconds.
    stats: Option<std::io::BufWriter<std::fs::File>>,
    /// Per-duel totals, printed and written to `--out`.
    games: usize,
    out: Option<std::io::BufWriter<std::fs::File>>,
    game_index: u64,
}

impl ProductSeat {
    /// The stream the seat feeds `seat_items` must be the host's own bytes: checked on every decision (a
    /// divergence is a bug in this seat, never a game to finish).
    fn check_stream(&self) -> Result<(), String> {
        let Some(st) = self.st.as_ref() else { return Ok(()) };
        let ours = st.seat_msg_hexes();
        if ours.len() > self.host_hex.len() {
            return Err(format!(
                "ALERT product_host: the seat stream has {} messages, the host sent {}",
                ours.len(),
                self.host_hex.len()
            ));
        }
        for (i, m) in ours.iter().enumerate() {
            if &self.host_hex[i] != m {
                return Err(format!(
                    "ALERT product_host: seat stream message {i} is not the host's: seat {} vs host {}",
                    &m[..m.len().min(64)],
                    &self.host_hex[i][..self.host_hex[i].len().min(64)]
                ));
            }
        }
        Ok(())
    }

    fn counters_line(&self) -> String {
        let Some(st) = self.st.as_ref() else { return "no seat state".into() };
        let r = &st.res;
        let skips: BTreeMap<&String, usize> = r.belief_reasons.iter().filter(|(_, v)| **v > 0).map(|(k, v)| (k, *v)).collect();
        format!(
            "decisions={} searched={} overrides={} worlds={} proposals={} early_stops={} skips={skips:?} \
             det_skip={} s1_skip={} branches={} capped={}",
            r.choices.len(),
            r.n_searched,
            r.n_override,
            r.det_accepted,
            r.det_proposals,
            r.belief_early_stops,
            r.det_skipped,
            r.n_s1_skipped,
            r.n_branches,
            r.n_capped
        )
    }
}

impl Agent for ProductSeat {
    fn act(&mut self, _n_options: usize) -> usize {
        // Never used by a product seat (`decide` answers every prompt); index 0 is always legal.
        0
    }

    fn rps(&mut self) -> u8 {
        if self.rps != 0 {
            return self.rps;
        }
        1 + (self.rps_rng.act(3) as u8)
    }

    fn begin(
        &mut self,
        config: &DuelConfig,
        me: u8,
        own_main: &[u32],
        own_extra: &[u32],
    ) -> Result<(), String> {
        self.me = me;
        let seed = config.seed;
        self.search.seed = seed;
        self.search.belief_engine = self.worlds;
        self.host_hex.clear();
        self.lat.clear();
        let mut params = if self.raw {
            PlayParams::raw(me as i32, seed)
        } else {
            let mut p = PlayParams::product(me as i32, seed);
            p.s1 = self.s1.clone();
            p.ho = Some(HonestRule::default());
            p.opp_prior = self.prior.clone();
            p.prior_exclude = self.prior_exclude.clone();
            p.belief = Some(BeliefParams {
                stream: "seat".into(),
                timeout: self.belief_timeout,
                stop_first_fail: self.belief_stop_first_fail,
            });
            p
        };
        let own = (own_main.to_vec(), own_extra.to_vec());
        params.own_decks = Some([own.clone(), own]);
        self.params = params;
        // The live env answers singleton prompts itself (a room sends them; `product_games`' env auto-settles
        // them), so the seat stream replays the host's full choice list.
        self.st = Some(SeatState::new(&self.params, seed, config, false));
        Ok(())
    }

    fn seat_msg(&mut self, payload: &[u8]) -> Result<(), String> {
        self.host_hex.push(hex(payload));
        Ok(())
    }

    fn decide(&mut self, env: &Env<'_>, obs: &Obs, me: u8) -> Result<Option<usize>, String> {
        let n = obs.action_mask.iter().filter(|&&x| x != 0).count();
        if n == 0 {
            return Err("ALERT product_host: the bot's decision has no legal option".into());
        }
        if n == 1 {
            // A room's singleton prompt (`auto_single` settles these in `product_games`).
            return Ok(Some(0));
        }
        let t = std::time::Instant::now();
        let (a, k, searched, override_, s1_skipped) = {
            let st = self.st.as_mut().ok_or("ALERT product_host: decide before begin")?;
            let n_log = st.res.log.len();
            let a = st.decide(&mut self.search, &mut self.nets, &self.params, env, obs, me as i32)?;
            let last = st.res.log.last();
            let searched = st.res.log.len() > n_log && last.is_some_and(|e| e.searched);
            let s1_skipped = st.res.log.len() > n_log
                && last.is_some_and(|e| !e.searched && e.s1_score.is_some());
            let override_ = last.is_some_and(|e| e.searched && e.chosen != e.played);
            (a, st.res.decisions.len().saturating_sub(1), searched, override_, s1_skipped)
        };
        let secs = t.elapsed().as_secs_f64();
        if std::env::var_os("DECKLIGHT_PLAY_TIMING").is_some() {
            eprintln!("product_host: decision k={k} t={secs:.3}s");
        }
        if let Some(w) = self.stats.as_mut() {
            let line = json!({
                "kind": "decision", "g": self.game_index, "k": k, "turn": obs.global[2],
                "seat": me, "options": n, "searched": searched, "skipped": !searched,
                "s1_skipped": s1_skipped, "override": override_,
                "seconds": secs,
            });
            writeln!(w, "{line}").ok();
            w.flush().ok();
        }
        self.check_stream()?;
        Ok(Some(a as usize))
    }

    fn stepped(&mut self, env: &Env<'_>, obs_before: &Obs, me: u8, choice: usize) -> Result<(), String> {
        if let Some(st) = self.st.as_mut() {
            st.stepped(env, obs_before, me as i32, choice)?;
        }
        Ok(())
    }

    fn end(&mut self, winner: Option<i32>) -> Result<(), String> {
        self.check_stream()?;
        let Some(st) = self.st.as_ref() else { return Ok(()) };
        let r = &st.res;
        let mut lat = r.lat_search.clone();
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |q: f64| -> f64 {
            if lat.is_empty() {
                0.0
            } else {
                lat[((lat.len() as f64 - 1.0) * q).round() as usize]
            }
        };
        self.lat.extend(lat.iter().copied());
        println!(
            "product_host: game {} seat {} winner {winner:?} turns {} {} latency p50 {:.3}s p90 {:.3}s max {:.3}s",
            self.games + 1,
            self.me,
            r.turns,
            self.counters_line(),
            pct(0.5),
            pct(0.9),
            lat.last().copied().unwrap_or(0.0)
        );
        if let Some(w) = self.out.as_mut() {
            let line = json!({
                "kind": "game", "g": self.game_index, "s_seat": self.me, "seed": self.params.game_seed,
                "winner": winner, "truncated": r.truncated, "turns": r.turns,
                "choices": r.choices, "actors": r.actors, "decision_turns": r.decision_turns,
                "n_searched": r.n_searched, "n_override": r.n_override, "n_branches": r.n_branches,
                "n_capped": r.n_capped, "det_proposals": r.det_proposals, "det_accepted": r.det_accepted,
                "det_fallbacks": r.det_fallbacks, "det_skipped": r.det_skipped,
                "n_s1_skipped": r.n_s1_skipped, "search_cut": r.search_cut,
                "lat_search_bits": r.lat_search.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
                "lat_raw_bits": r.lat_raw.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
                "lat_turn_bits": r.lat_turn.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
            });
            writeln!(w, "{line}").ok();
            w.flush().ok();
        }
        self.games += 1;
        Ok(())
    }
}

/// An engine on the dlopened Rust core (`libygoenv_capi_rs.so`), built from the same cards and scripts as the
/// statically linked C++ one (the adopted belief worlds' engine).
fn engine_on(abi: &'static ygoenv_sys::Abi, cards: &BTreeMap<u32, CardData>, scripts: &BTreeMap<String, ScriptRef>) -> Engine {
    let mut e = Engine::with_abi(abi);
    for cd in cards.values() {
        e.add_card(cd);
    }
    for (name, source) in scripts {
        match source {
            ScriptRef::File(p) => e.set_script(name, &p.to_string_lossy()),
            ScriptRef::Packed { pack, offset, len } => e.set_script_range(name, &pack.to_string_lossy(), *offset, *len),
        }
    }
    e.finalize();
    e
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut deck: Option<String> = None;
    let mut cdb = root().join("third_party/BabelCDB");
    let mut scripts = root().join("third_party/CardScripts");
    let mut extra: Vec<PathBuf> = Vec::new();
    let mut onnx = root().join("data/cache/onnx/tw40");
    let mut s1_path: Option<PathBuf> = Some(root().join("config/wsp/s1_lookup.json"));
    let mut prior_dirs: Option<String> = Some("data/cache/wsp_prior/public".to_string());
    let mut belief_timeout = 2.0f64;
    let mut belief_stop_first_fail = true;
    let mut out_path: Option<PathBuf> = None;
    let mut stats_path: Option<PathBuf> = None;
    let mut game_index = 0u64;
    let mut rps = 0u8;
    let mut opp_name: Option<String> = None;
    let mut opp_decks: Vec<String> = Vec::new();
    let mut raw = false;
    let mut cfg = HostConfig {
        record_root: root().join("runs/edopro"),
        // A product seat searches: a duel is minutes, not the 2-minute default that suits a scripted bot.
        duel_timeout: Duration::from_secs(3600),
        ..HostConfig::default()
    };
    let mut i = 0;
    while i < argv.len() {
        let a = argv[i].clone();
        let mut need = || {
            i += 1;
            if i >= argv.len() {
                die(&format!("{a} needs a value"));
            }
            argv[i].clone()
        };
        match a.as_str() {
            "--deck" => deck = Some(need()),
            "--port" => cfg.port = need().parse().unwrap_or_else(|_| die("--port")),
            "--bind" => cfg.bind = need(),
            "--name" => cfg.name = need(),
            "--seed" => cfg.seed = Some(need().parse().unwrap_or_else(|_| die("--seed"))),
            "--raw" => raw = true,
            "--flags" => {
                let s = need();
                cfg.flags = parse_u64(&s).unwrap_or_else(|| die(&format!("--flags {s:?}")));
            }
            "--lp" => cfg.lp = need().parse().unwrap_or_else(|_| die("--lp")),
            "--hand" => cfg.hand = need().parse().unwrap_or_else(|_| die("--hand")),
            "--draw" => cfg.draw = need().parse().unwrap_or_else(|_| die("--draw")),
            "--duel-rule" => {
                cfg.duel_rule = Some(need().parse().unwrap_or_else(|_| die("--duel-rule")))
            }
            "--seat" => {
                cfg.seat = Some(match need().as_str() {
                    "first" => decklight_edopro::host::SeatChoice::First,
                    "second" => decklight_edopro::host::SeatChoice::Second,
                    x => die(&format!("--seat {x:?} (first|second)")),
                })
            }
            "--bot-second" => cfg.bot_second = true,
            "--once" => cfg.once = true,
            "--max-duels" => cfg.max_duels = need().parse().unwrap_or_else(|_| die("--max-duels")),
            "--duel-timeout" | "--duel-timeout-s" => {
                cfg.duel_timeout =
                    Duration::from_secs_f64(need().parse().unwrap_or_else(|_| die("--duel-timeout-s")))
            }
            "--response-timeout-s" => {
                cfg.response_timeout = Some(Duration::from_secs_f64(
                    need().parse().unwrap_or_else(|_| die("--response-timeout-s")),
                ))
            }
            "--record-out" => cfg.record_out = Some(PathBuf::from(need())),
            "--stats-out" => stats_path = Some(PathBuf::from(need())),
            "--record-root" => cfg.record_root = PathBuf::from(need()),
            "--no-replay" => cfg.send_replay = false,
            "--packet-log" => cfg.packet_log = Some(PathBuf::from(need())),
            "--no-discovery" => cfg.discovery = false,
            "--rps" => {
                rps = need().parse().unwrap_or_else(|_| die("--rps"));
                if rps > 3 {
                    die("--rps must be 0 (a random throw each round), 1 (scissors), 2 (rock) or 3 (paper)");
                }
            }
            "--opp-name" => opp_name = Some(need()),
            // The prior names decks by `.ydk` stem, not by the room's player name.
            "--opp-deck" => opp_decks.extend(need().split(',').filter(|s| !s.is_empty()).map(String::from)),
            "--cdb-dir" => cdb = PathBuf::from(need()),
            "--scripts-dir" => scripts = PathBuf::from(need()),
            "--extra-dir" => extra.push(PathBuf::from(need())),
            "--onnx" => onnx = PathBuf::from(need()),
            "--s1-table" => s1_path = Some(PathBuf::from(need())),
            "--no-s1" => s1_path = None,
            "--opp-deck-prior" => prior_dirs = Some(need()),
            "--no-prior" => prior_dirs = None,
            "--belief-timeout" => {
                belief_timeout = need().parse().unwrap_or_else(|_| die("--belief-timeout"))
            }
            "--belief-stop-first-fail" => {
                belief_stop_first_fail = need().parse::<i64>().unwrap_or_else(|_| die("--belief-stop-first-fail")) != 0
            }
            "--out" => out_path = Some(PathBuf::from(need())),
            "--game-index" => game_index = need().parse().unwrap_or_else(|_| die("--game-index")),
            "--help" | "-h" => {
                println!("{}", include_str!("product_host.rs").lines().take(40).collect::<Vec<_>>().join("\n"));
                return;
            }
            s => die(&format!("unknown argument {s}")),
        }
        i += 1;
    }
    let Some(dref) = deck else { die("--deck is required (the product seat's deck)") };

    // Every piece the product needs, checked before the host listens: fail loud with what to do.
    if !onnx.is_dir() {
        die(&format!(
            "--onnx {} is not a directory: export the product's nets there (scripts/release/export_onnx.py) or pass --onnx",
            onnx.display()
        ));
    }
    let s1_rule = if raw {
        None
    } else {
        match &s1_path {
            Some(p) => Some(S1Rule::load(p).unwrap_or_else(|e| {
                die(&format!(
                    "{}: the S1 trigger table is missing or bad. Pass --s1-table config/wsp/s1_lookup.json, or \
                     --no-s1 to play without the trigger",
                    inner(&e)
                ))
            })),
            None => {
                eprintln!(
                    "ALERT product_host: S1 trigger disabled (--no-s1): this is NOT the product's configuration"
                );
                None
            }
        }
    };
    if !raw {
        if let Err(e) = decklight_search::belief_world::belief_lib() {
            die(&format!(
                "{}: the belief worlds' library is not usable. Build it with scripts/dev/build_rust_core.sh (its path \
                 defaults to build/rust/libocgcore_rs.so), or set YGO_OCGCORE_RS",
                inner(&e)
            ));
        }
    }

    let cards = load_cards(&default_cdbs(&cdb, &extra)).unwrap_or_else(|e| die(&e));
    if cards.is_empty() {
        die("no cards loaded (check --cdb-dir)");
    }
    let index = index_scripts(&scripts, &extra).unwrap_or_else(|e| die(&e));
    if index.is_empty() {
        die("no scripts loaded (check --scripts-dir)");
    }
    // The one analysis context finishes every record (table + §5 gate) before it is written; its engine and card
    // store are also the reality's, so the record rebuilds against exactly the duel that was played.
    let ctx: &'static decklight_analysis::Ctx = Box::leak(Box::new(decklight_analysis::ctx_of_tool(
        build_engine(&cards, &index),
        cards,
        &cdb,
        &extra,
        &PathBuf::from("third_party/edopro-strings.conf"),
    )));
    // The record writer stamps today's TCG rules into `rules`; this room may be MR1, so the four fields are written
    // from the room's config before the v2 completion rebuilds anything. The match line carries the same values.
    cfg.record_sink = Some(decklight_edopro::record::RecordSink::new({
        let complete = decklight_analysis::completing_sink(ctx);
        let rules = decklight_edopro::host::room_rules(cfg.flags, cfg.lp, cfg.hand, cfg.draw);
        move |mut rec, path| {
            rec["rules"] = rules.clone();
            (complete.0)(rec, path)
        }
    }));
    let cards: &'static BTreeMap<u32, CardData> = &ctx.cards;
    let index: &'static BTreeMap<String, ScriptRef> = Box::leak(Box::new(index));
    // The reality's engine, leaked for the process: the host and the product seat share one engine object.
    let engine: &'static Engine = &ctx.engine;
    // The worlds' engine: the Rust core the belief reconstruction and the adopted duels run on (a C++ reality).
    // A raw seat never builds a world, so it does not need the Rust core at all.
    let worlds: Option<&'static Engine> = if raw {
        None
    } else {
        Some({
            let rc = ygoenv_sys::rs::RustCore::open_default().unwrap_or_else(|e| {
                die(&format!(
                    "the Rust-core world engine did not load: {}. Build the env library \
                     (scripts/dev/build_ext.sh with YGO_CORE=rust YGO_CAPI_RS=1) or set YGO_CAPI_RS",
                    inner(&e)
                ))
            });
            let abi = rc.abi();
            // The ABI table is `'static` and leaked on purpose: the process's worlds outlive every duel.
            std::mem::forget(rc);
            Box::leak(Box::new(engine_on(abi, cards, index)))
        })
    };

    let dpath = resolve_deck(&dref);
    let text = std::fs::read_to_string(&dpath).unwrap_or_else(|e| die(&format!("{}: {e}", dpath.display())));
    let mut bot_deck = parse_ydk(&text);
    decklight_edopro::host::normalize_deck(&mut bot_deck);
    if let Some((t, cur, min, max, code)) =
        check_deck(&bot_deck.main, &bot_deck.extra, cards, None)
    {
        die(&format!(
            "the bot deck {} is illegal: DeckError type {t} (current {cur}, allowed {min}..={max}, card {code})",
            dpath.display()
        ));
    }
    let bot_name = dpath.file_stem().and_then(|s| s.to_str()).unwrap_or("product").to_string();

    let prior = if raw {
        None
    } else {
        match &prior_dirs {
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
                // A stray weights.json silently changes the prior; the match plan needs it uniform, one list per
                // deck (review A minor, 2026-12-06).
                for d in &dirs {
                    if d.join("weights.json").exists() {
                        die(&format!(
                            "{} has a weights.json: the match prior must be uniform (one list per deck). Remove it \
                             or point --opp-deck-prior at the pool without weights",
                            d.display()
                        ));
                    }
                }
                let known = |c: u32| engine.card_type(c).is_some();
                Some(DeckPrior::from_dirs(&dirs, Some(&known), true, 0.02).unwrap_or_else(|e| {
                    die(&format!(
                        "{}: the opponent-deck prior is missing or unreadable. Pass --opp-deck-prior <pool dir>",
                        inner(&e)
                    ))
                }))
            }
            None => {
                die(
                    "ALERT --world belief-adopt needs --opp-deck-prior: the worlds' opponent list is drawn from the \
                     prior (the true list is never read). Pass --opp-deck-prior <pool dir>",
                )
            }
        }
    };
    let mut prior_exclude: HashSet<String> = HashSet::new();
    if let Some(n) = &opp_name {
        prior_exclude.insert(n.clone());
    }
    for n in &opp_decks {
        prior_exclude.insert(n.clone());
    }
    eprintln!(
        "product_host: prior {} lists ({} dropped: unknown cards); excluded {prior_exclude:?}",
        prior.as_ref().map_or(0, |p| p.decks.len()),
        prior.as_ref().map_or(0, |p| p.dropped.len()),
    );

    let onnx_nets = OnnxNets::load_with_threads(&onnx, &root(), 1).unwrap_or_else(|e| {
        die(&format!(
            "ALERT cannot load the ONNX nets from {}: {e}. Export them (scripts/release/export_onnx.py) or pass --onnx",
            onnx.display()
        ))
    });
    let (policy_hist, value_hist) = onnx_nets.history_sources();
    eprintln!("product_host: nets {} (policy history {policy_hist}, value {value_hist})", onnx.display());

    let open = |p: &PathBuf| {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).ok();
        }
        std::io::BufWriter::new(
            std::fs::File::create(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display()))),
        )
    };
    let mut out = out_path.as_ref().map(|p| open(p));
    let stats = stats_path.as_ref().map(|p| open(p));

    let seat = ProductSeat {
        worlds,
        // The product's search (`scripts/app/product.sh`): honest k4 s4 h1, rollout temp 1, batch 300, value net.
        search: WindowSearch::new(engine, 4, 1, 4, 1.0, 300, cfg.seed.unwrap_or(0), None, true),
        nets: ProductNets { onnx: onnx_nets, human: SplitMix::new(0) },
        params: if raw {
            PlayParams::raw(0, cfg.seed.unwrap_or(0))
        } else {
            PlayParams::product(0, cfg.seed.unwrap_or(0))
        },
        st: None,
        s1: s1_rule,
        prior,
        prior_exclude,
        belief_timeout,
        belief_stop_first_fail,
        host_hex: Vec::new(),
        rps,
        rps_rng: RandomAgent::from_time(),
        me: 0,
        lat: Vec::new(),
        raw,
        stats,
        games: 0,
        out: out.take(),
        game_index,
    };

    let mut host = DuelHost::new(engine, cards, None, cfg, Some(bot_deck), bot_name);
    host.set_bot_agent(Box::new(seat));
    println!(
        "product_host: the product seat is {} on the C++ room core (flags 0x{:X}, rule {}); port {}",
        if raw {
            "the raw policy (ONNX argmax, no search)".to_string()
        } else {
            "tw40 + S1 + prior + belief-adopt (2 s/world, stop-first-fail); worlds on the Rust core".to_string()
        },
        host.config.flags,
        host.config.duel_rule(),
        host.config.port
    );
    match host.serve() {
        Ok(()) => {}
        Err(e) => die(&e),
    }
    let _ = std::io::stdout().flush();
}
