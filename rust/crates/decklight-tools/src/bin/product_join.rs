//! The product seat in **other people's rooms** (shared-engine plan step 4, part B2): `edopro_join`'s room
//! client with S2's search where the raw policy used to be.
//!
//! A joined room has no local duel: the opponent's deck, the deal seed and the opponent's responses are
//! unknown. What the seat does have is its own received stream. This binary therefore plays
//! **tw40 ONNX + S1 trigger + opponent-deck prior + belief-adopt worlds from the received bytes + 2 s per world +
//! stop after a failed first try** — the same `play::SeatState` `product_host` uses, on
//! `stream_reality::LiveStream` instead of an env (`play::SeatState::decide_stream`):
//!
//! - the world source's items are the `STOC_GAME_MSG` payloads plus this seat's own responses (a room's
//!   server blanks a message per seat exactly like `filter::filtered_message`, the bytes `product_host`'s
//!   `check_stream` proved equal to `SeatStream`'s replay);
//! - the policy's observation is `decklight_view::StreamObs` (byte-equal to Python's `StreamView`);
//! - the adopted worlds take a viewer book encoded from the seat's own observable history and hand memory,
//!   and are checked against the seat's stream observation on the columns a stream carries.
//!
//!   product_join --deck decks/pool/blue-eyes.ydk --host eu.projectignis.org --port 7911 --roomid N \
//!                [--name NAME] [--password P] [--hand 1..3] [--timeout 30] [--lobby-timeout 15] \
//!                [--side-timeout 300] [--clock-cap 900] [--think 0.8,2.5] [--record-dir DIR] [--seed S] \
//!                [--onnx DIR] [--s1-table PATH | --no-s1] --opp-deck-prior DIRS \
//!                [--belief-timeout 2] [--belief-stop-first-fail 1] [--belief-permuted 0|1] \
//!                [--search-budget 120] [--max-searches 0] [--conf-skip 0.9] [--out FILE.jsonl] \
//!                [--stale-cards-ok]
//!
//! The room clock: `--clock-cap` caps the wait for the opponent (and, minus a 30 s reserve, bounds a turn's
//! own searching); `--search-budget` (default 120 s **per turn**: EDOPro resets both clocks at each new turn) is
//! the wall time the search may spend in one turn, and the seat's own clock as the server reports it
//! (`STOC_TIME_LIMIT`) minus a 60 s reserve bounds it too. When a search does not fit, the decision plays the
//! policy's pick instead (reported as `clock_fallbacks`; each decision record carries the own clock left).
//!
//! `--out` gets one `"kind": "game"` record (and stdout one `product_join: game N` line) **per duel**: a Bo3
//! room plays several duels on one connection, and each duel's counters (`skips`, searched decisions, latency)
//! belong to that duel only. A duel is closed on its `MSG_WIN`; `duel` is its number in the room, and `seed`
//! is `--seed` + the room's game index + that number, so the duels do not search the same worlds.
//!
//! Build it with the Rust-core world engine (`--features dyn-rust-core`): the worlds are adopted Rust-core
//! duels. Fail loud: a missing model, S1 table, prior, belief library or stale card data stops the process
//! before it connects, with what to do.

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use decklight_cards::{build_engine, default_cdbs, index_scripts, load_cards, parse_ydk, CardData, ScriptRef};
use decklight_edopro::agent::StreamAgent;
use decklight_edopro::client::{ClientConfig, ClientSession};
use decklight_edopro::protocol::{HostInfo, ProtocolConfig};
use decklight_onnx::OnnxNets;
use decklight_search::deck_prior::DeckPrior;
use decklight_search::honest::HonestRule;
use decklight_search::play::{BeliefParams, PlayParams, PlayerNets, SeatState};
use decklight_search::s1::S1Rule;
use decklight_search::stream_reality::{LiveStream, RoomRules};
use decklight_search::window::{Nets, WindowSearch};
use decklight_view::StreamObs;
use serde_json::json;
use ygoenv_sys::{DuelConfig, Engine, Obs};

/// The least wall time a searched decision needs to be worth starting (a below-this budget plays the policy).
const MIN_SEARCH_S: f64 = 3.0;
/// The clock the search leaves for the answers and the network after its budget (a room's turn clock is 180 s).
const CLOCK_RESERVE_S: f64 = 30.0;
/// What a search leaves of the seat's own reported clock for the rest of its turn: the think pauses and the
/// policy's answers of a long combo (EDOPro resets both clocks at each MSG_NEW_TURN, generic_duel.cpp).
const TURN_CLOCK_RESERVE_S: f64 = 60.0;

fn die(msg: &str) -> ! {
    eprintln!("ALERT product_join: {msg}");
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
    /// A uniform draw in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The same nets `product_host` and `product_games` play with (`decklight-onnx` has no `Nets` impl of its own).
struct ProductNets {
    onnx: OnnxNets,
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
    fn human(&mut self, _obs: &Obs) -> Result<i32, String> {
        // The other seat is a person in another room: this build never answers for it.
        Err("product_join: the unguarded seat is remote (no local opponent to play)".into())
    }
}

/// The product bot in one joined seat: the room stream is its whole reality.
struct ProductSeat {
    search: WindowSearch<'static>,
    nets: ProductNets,
    params: PlayParams,
    s1: Option<S1Rule>,
    prior: Option<DeckPrior>,
    prior_exclude: HashSet<String>,
    belief_timeout: f64,
    belief_stop_first_fail: bool,
    belief_permuted: bool,
    /// The policy's confidence below which a decision is searched (`--conf-skip`, the product's 0.9).
    conf_skip: f64,
    /// `--max-searches`: stop searching after this many decisions a duel (0 = no bound; the room clock decides).
    max_searches: usize,
    /// Uniform `[lo, hi]` wait before each real choice (joined rooms), a third of it for later picks.
    think: Option<(f64, f64)>,
    think_rng: SplitMix,
    /// Seconds the search may spend per turn (`--search-budget`; the room's clock resets every turn); `None` = no
    /// bound but the room clock.
    search_budget: Option<f64>,
    /// This seat's own clock as the server last reported it, and when.
    own_clock: Option<(f64, Instant)>,
    /// The lowest own clock the server reported this duel (seconds).
    clock_min: Option<u16>,
    /// The turn being played and the search time already spent when it began (the per-turn budget's base).
    turn: i32,
    turn_used0: f64,
    clock_cap: Option<f64>,
    st: Option<SeatState<'static>>,
    live: Option<LiveStream>,
    /// `StreamObs.history` rows already handed to the seat stream's book.
    hist_seen: usize,
    /// Picks made in the current message batch (the think pause's first/later factor).
    picks_in_batch: usize,
    /// The observation of the decision being answered (`chose` journals its step with it).
    last_obs: Option<Obs>,
    me: u8,
    game_seed: u64,
    /// The room's rules from its `STOC_JOIN_GAME` (the world must play the room's game, not ours).
    rules: Option<RoomRules>,
    /// The search's RNG seed: a room has no deal seed, so this is the run's `--seed` + the game index.
    cfg: DuelConfig,
    /// One entry per searched decision in this duel (seconds).
    lat: Vec<f64>,
    /// Decisions whose search did not fit the room clock (the policy's pick was played).
    clock_fallbacks: usize,
    /// The seed of the duel being played: `game_seed` + the duels this seat already closed in the room (a Bo3
    /// room plays several duels on one connection, and the second one must not repeat the first's worlds).
    duel_seed: u64,
    /// The duel's own ending, read from its MSG_WIN, and whether its `game` line and record were already written.
    duel_winner: Option<i32>,
    duel_reason: Option<u8>,
    duel_closed: bool,
    /// Duels this seat closed (the `product_join: game N` lines and `"kind": "game"` records written).
    games: usize,
    out: Option<std::io::BufWriter<std::fs::File>>,
    game_index: u64,
}

impl ProductSeat {
    fn counters_line(&self) -> String {
        let Some(st) = self.st.as_ref() else { return "no seat state".into() };
        let r = &st.res;
        let skips: BTreeMap<&String, usize> =
            r.belief_reasons.iter().filter(|(_, v)| **v > 0).map(|(k, v)| (k, *v)).collect();
        format!(
            "decisions={} searched={} overrides={} worlds={} proposals={} early_stops={} skips={skips:?} \
             det_skip={} s1_skip={} branches={} capped={} clock_fallbacks={}",
            r.choices.len(),
            r.n_searched,
            r.n_override,
            r.det_accepted,
            r.det_proposals,
            r.belief_early_stops,
            r.det_skipped,
            r.n_s1_skipped,
            r.n_branches,
            r.n_capped,
            self.clock_fallbacks
        )
    }

    /// The turn's search budget: `--search-budget`, capped by `--clock-cap` minus the reserve.
    fn budget(&self) -> Option<f64> {
        match (self.search_budget, self.clock_cap) {
            (Some(b), Some(c)) => Some(b.min(c - CLOCK_RESERVE_S).max(0.0)),
            (Some(b), None) => Some(b),
            (None, Some(c)) => Some((c - CLOCK_RESERVE_S).max(0.0)),
            (None, None) => None,
        }
    }

    /// Close the duel being played: its `product_join: game N` line and its `"kind": "game"` record, with this
    /// duel's own counters. A Bo3 room plays several duels on one connection and sends no duel end between them,
    /// so a duel's MSG_WIN closes it here; `end` closes the last one (a room that closes on its win, or a duel cut
    /// short), and `begin` is the safety net for a duel that ended without a MSG_WIN.
    fn close_duel(&mut self, winner: Option<i32>, reason: Option<u8>) {
        if self.duel_closed {
            return;
        }
        self.duel_closed = true;
        let Some(st) = self.st.as_ref() else { return };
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
            "product_join: game {} seat {} winner {winner:?} reason {reason:?} turns {} {} latency p50 {:.3}s p90 \
             {:.3}s max {:.3}s",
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
                "kind": "game", "g": self.game_index, "duel": self.games, "s_seat": self.me,
                "seed": self.duel_seed,
                "winner": winner, "reason": reason, "truncated": r.truncated, "turns": r.turns,
                "choices": r.choices, "actors": r.actors, "decision_turns": r.decision_turns,
                "n_searched": r.n_searched, "n_override": r.n_override, "n_branches": r.n_branches,
                "n_capped": r.n_capped, "det_proposals": r.det_proposals, "det_accepted": r.det_accepted,
                "det_fallbacks": r.det_fallbacks, "det_skipped": r.det_skipped,
                "n_s1_skipped": r.n_s1_skipped, "search_cut": r.search_cut,
                "belief_early_stops": r.belief_early_stops, "belief_reasons": r.belief_reasons,
                "clock_fallbacks": self.clock_fallbacks, "clock_min": self.clock_min,
                "lat_search_bits": r.lat_search.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
                "lat_raw_bits": r.lat_raw.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
                "lat_turn_bits": r.lat_turn.iter().map(|&x| x.to_bits()).collect::<Vec<u64>>(),
            });
            writeln!(w, "{line}").ok();
            w.flush().ok();
        }
        self.games += 1;
    }
}

impl StreamAgent for ProductSeat {
    fn room(&mut self, info: &HostInfo) -> Result<(), String> {
        let r = RoomRules::from_host(info);
        eprintln!(
            "product_join: room rules flags {:#x} hand {} draw {} (best of {})",
            r.flags, r.start_hand, r.draw_per_turn, info.best_of
        );
        self.rules = Some(r);
        Ok(())
    }

    fn clock(&mut self, secs_left: u16) -> Result<(), String> {
        self.own_clock = Some((secs_left as f64, Instant::now()));
        self.clock_min = Some(self.clock_min.map_or(secs_left, |m| m.min(secs_left)));
        Ok(())
    }

    fn begin(&mut self, seat: u8, main: &[u32], extra: &[u32], start: &[u8]) -> Result<(), String> {
        // A new duel on this connection: the previous one's line and record first (it ended on its MSG_WIN),
        // then this duel's own counters and its own search/world seed.
        self.close_duel(self.duel_winner, self.duel_reason);
        self.duel_seed = self.game_seed.wrapping_add(self.games as u64);
        self.duel_winner = None;
        self.duel_reason = None;
        self.duel_closed = false;
        self.me = seat;
        let rules = self.rules.ok_or(
            "product_join: MSG_START before the room's STOC_JOIN_GAME, so its duel rules (flags, hand, draw) are \
             unknown and no world can match the room; this is a client bug, report it with the stream file",
        )?;
        self.live = Some(LiveStream::new(seat, main, extra, start, &rules)?);
        self.hist_seen = 0;
        self.picks_in_batch = 0;
        self.last_obs = None;
        self.lat.clear();
        self.clock_fallbacks = 0;
        self.own_clock = None;
        self.clock_min = None;
        self.turn = -1;
        self.turn_used0 = 0.0;
        self.search.seed = self.duel_seed;
        self.search.belief_engine = None; // the worlds live on `engine` (the room runs the standard core)
        let mut params = PlayParams::product(seat as i32, self.duel_seed);
        params.s1 = self.s1.clone();
        params.ho = Some(HonestRule::default());
        params.opp_prior = self.prior.clone();
        params.prior_exclude = self.prior_exclude.clone();
        params.belief = Some(BeliefParams {
            stream: "seat".into(),
            timeout: self.belief_timeout,
            stop_first_fail: self.belief_stop_first_fail,
        });
        params.belief_permuted = self.belief_permuted;
        params.max_searches = self.max_searches;
        params.conf_skip = self.conf_skip;
        let own = (main.to_vec(), extra.to_vec());
        params.own_decks = Some([own.clone(), own]);
        self.params = params;
        self.st = Some(SeatState::new(&self.params, self.duel_seed, &self.cfg, false));
        Ok(())
    }

    fn msg(&mut self, payload: &[u8]) -> Result<(), String> {
        self.picks_in_batch = 0;
        // MSG_WIN (player u8, reason u8) is a duel's last message: write that duel's counters now, before the
        // room's next MSG_START replaces them.
        if payload.len() >= 3 && payload[0] as u32 == decklight_core::constants::MSG_WIN {
            self.duel_winner = Some(payload[1] as i32);
            self.duel_reason = Some(payload[2]);
            self.close_duel(self.duel_winner, self.duel_reason);
        }
        match self.live.as_mut() {
            Some(l) => l.msg(payload),
            None => Ok(()),
        }
    }

    fn fed(&mut self, _payload: &[u8], view: &StreamObs<'_>) -> Result<(), String> {
        let Some(live) = self.live.as_mut() else { return Ok(()) };
        if view.history.len() > self.hist_seen {
            live.note_rows(&view.history[self.hist_seen..], true);
            self.hist_seen = view.history.len();
        }
        Ok(())
    }

    fn decide(&mut self, view: &StreamObs<'_>) -> Result<usize, String> {
        let n = view.n_opts();
        if n == 0 {
            return Err("product_join: the decision has no legal option".into());
        }
        if n == 1 {
            return Ok(0);
        }
        let obs = view.obs()?;
        // A person waits for every real move: the think pause (before the search, as Python's client sleeps
        // before `agent.act`).
        if let Some((lo, hi)) = self.think {
            let f = if self.picks_in_batch == 0 { 1.0 } else { 1.0 / 3.0 };
            let wait = (lo + (hi - lo) * self.think_rng.unit()) * f;
            if wait > 0.0 {
                std::thread::sleep(Duration::from_secs_f64(wait));
            }
        }
        self.picks_in_batch += 1;
        self.last_obs = Some(obs.clone());
        let budget = self.budget();
        let me = self.me;
        let ProductSeat {
            search,
            nets,
            params,
            st,
            live,
            out,
            game_index,
            own_clock,
            turn: cur_turn,
            turn_used0,
            clock_fallbacks,
            ..
        } = self;
        let st = st.as_mut().ok_or("ALERT product_join: decide before begin")?;
        let live = live.as_mut().ok_or("ALERT product_join: decide without a seat stream")?;
        // This decision's view of the seat's own state: the book the adopted worlds take, and the codes the
        // deck prior may condition on.
        live.begin_decision(&view.state)?;
        // The room clock: a search that would overrun it plays the policy's pick instead. The budget is per turn
        // (both seats' clocks reset at each new turn), and the seat's own reported clock bounds it too.
        let used = st.res.det_s + st.res.search_s;
        let turn = obs.global[2];
        if turn != *cur_turn {
            *cur_turn = turn;
            *turn_used0 = used;
        }
        let clock_left = own_clock.map(|(s, t)| s - t.elapsed().as_secs_f64() - TURN_CLOCK_RESERVE_S);
        let left = match budget {
            Some(b) => b - (used - *turn_used0),
            None => f64::INFINITY,
        }
        .min(clock_left.unwrap_or(f64::INFINITY));
        let clock_now = own_clock.map(|(s, t)| (s - t.elapsed().as_secs_f64()).max(0.0));
        let mut p = params.clone();
        if left < MIN_SEARCH_S {
            p.conf_skip = 0.0; // never searches: the policy's argmax is played
            *clock_fallbacks += 1;
            eprintln!(
                "product_join: clock fallback at decision {} turn {turn} ({:.1}s left of the turn's {:.0}s search \
                 budget, own clock {}): playing the policy's pick",
                st.res.choices.len(),
                left.max(0.0),
                budget.unwrap_or(0.0),
                clock_now.map_or("unreported".to_string(), |c| format!("{c:.0}s"))
            );
        } else if let Some(bp) = p.belief.as_mut() {
            // A bound the search itself enforces: worlds per try x tries must fit the remaining budget.
            let tries = search.samples.max(1) as f64;
            bp.timeout = bp.timeout.min((left / tries).max(0.05));
        }
        let n_log0 = st.res.log.len();
        let k = st.res.choices.len();
        let a = st.decide_stream(search, nets, &p, live, &obs, me as i32)?;
        let searched = st.res.log.len() > n_log0 && st.res.log.last().is_some_and(|e| e.searched);
        // One line per decision of this seat, as `product_games`' dump carries them (`--moves` compares a local
        // game's whole choice list; a joined seat only ever sees its own decisions).
        if let Some(w) = out.as_mut() {
            let line = json!({
                "kind": "decision", "g": game_index, "k": k, "actor": me, "turn": turn, "n": n,
                "chosen": a, "searched": searched, "n_searched": st.res.n_searched,
                "clock": clock_now.map(|c| (c * 10.0).round() / 10.0),
            });
            writeln!(w, "{line}").ok();
            w.flush().ok(); // a dropped connection or a kill must not lose the duel's decisions
        }
        Ok(a as usize)
    }

    fn chose(
        &mut self,
        view: &StreamObs<'_>,
        choice: usize,
        _response: Option<&[u8]>,
    ) -> Result<(), String> {
        if let Some(st) = self.st.as_mut() {
            // The seat's own pick: `StreamObs` recorded it in its history (`obs_history` flag 0).
            if view.history.len() > self.hist_seen {
                if let Some(live) = self.live.as_mut() {
                    live.note_rows(&view.history[self.hist_seen..], false);
                }
                self.hist_seen = view.history.len();
            }
            let obs = match self.last_obs.take() {
                Some(o) => o,
                None => view.obs()?,
            };
            st.stepped_stream(&obs, self.me as i32, choice)?;
        }
        Ok(())
    }

    fn sent(&mut self, response: &[u8]) -> Result<(), String> {
        if let Some(live) = self.live.as_mut() {
            live.response(response);
        }
        Ok(())
    }

    fn end(&mut self, winner: Option<i32>, reason: Option<u8>) -> Result<(), String> {
        // The duel's own line and record (already written on its MSG_WIN; this covers a room that closed right
        // on the win, and a duel the room cut short).
        let (w, r) = (winner.or(self.duel_winner), reason.or(self.duel_reason));
        self.duel_winner = w;
        self.duel_reason = r;
        self.close_duel(w, r);
        Ok(())
    }
}

/// An engine on the dlopened Rust core (`libygoenv_capi_rs.so`), built from the same cards and scripts as the
/// statically linked C++ one (the adopted belief worlds' engine; `product_host`'s `engine_on`).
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

/// Is our card data (BabelCDB, CardScripts) behind what ProjectIgnis serves? A remote room plays the latest
/// cards; stale data breaks the stream mid-duel (`src/decklight/engine/card_freshness.py`, user 2026-11-20).
fn stale_cards() -> Vec<String> {
    let mut out = Vec::new();
    for (name, dir) in [("BabelCDB", "third_party/BabelCDB"), ("CardScripts", "third_party/CardScripts")] {
        let run = |args: &[&str]| -> Option<String> {
            let o = std::process::Command::new("timeout")
                .arg("25")
                .arg("git")
                .args(args)
                .current_dir(root().join(dir))
                .output()
                .ok()?;
            if !o.status.success() {
                return None;
            }
            Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
        };
        let Some(local) = run(&["rev-parse", "HEAD"]) else { continue };
        let Some(url) = run(&["remote", "get-url", "origin"]) else { continue };
        let Some(line) = run(&["ls-remote", &url, "refs/heads/master"]) else {
            out.push(format!("{name}: cannot reach {url} to check for updates"));
            continue;
        };
        let upstream = line.split_whitespace().next().unwrap_or("").to_string();
        if !upstream.is_empty() && upstream != local {
            out.push(format!("{name} is behind ProjectIgnis ({local} != {upstream})"));
        }
    }
    out
}

/// The process must map exactly one `libocgcore_rs.so` file. The env library (`$YGO_CAPI_RS`) links the core by
/// the absolute path it was built against, and the belief worlds dlopen `$YGO_OCGCORE_RS`: two different files
/// are two copies of the Rust std, and the first panic that crosses them aborts the process ("Rust cannot catch
/// foreign exceptions", NOTEBOOK 2026-11-23). Checked once both libraries are loaded.
fn one_core_copy() -> Result<(), String> {
    let maps = std::fs::read_to_string("/proc/self/maps").map_err(|e| format!("/proc/self/maps: {e}"))?;
    let mut files: BTreeMap<String, String> = BTreeMap::new(); // inode -> path
    for line in maps.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() >= 6 && f[5].contains("libocgcore_rs") {
            files.entry(format!("{} {}", f[3], f[4])).or_insert_with(|| f[5].to_string());
        }
    }
    match files.len() {
        1 => Ok(()),
        0 => Err("no libocgcore_rs.so is mapped after loading the belief and env libraries".into()),
        _ => Err(format!(
            "two different copies of the Rust core are loaded ({}), which aborts the process at the first panic. \
             Point YGO_OCGCORE_RS at the file YGO_CAPI_RS links (readelf -d $YGO_CAPI_RS | grep NEEDED)",
            files.values().cloned().collect::<Vec<_>>().join(", ")
        )),
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = ClientConfig::default();
    cfg.stream_record = true; // the seat's received stream, recorded for the viewer and the analysis tools
    let mut deck: Option<String> = None;
    let mut cdb = root().join("third_party/BabelCDB");
    let mut scripts = root().join("third_party/CardScripts");
    let mut extra: Vec<PathBuf> = Vec::new();
    let mut onnx = root().join("data/cache/onnx/tw40");
    let mut s1_path: Option<PathBuf> = Some(root().join("config/wsp/s1_lookup.json"));
    // No default: the prior is a private deck store, so the caller always names it (the product's launcher passes
    // `--opp-deck-prior`); without the flag the process exits with an error naming the flag.
    let mut prior_dirs: Option<String> = None;
    let mut belief_timeout = 2.0f64;
    let mut belief_stop_first_fail = true;
    let mut belief_permuted = false;
    let mut search_budget: Option<f64> = Some(120.0);
    let mut max_searches = 0usize;
    let mut conf_skip = 0.9f64;
    let mut out_path: Option<PathBuf> = None;
    let mut game_index = 0u64;
    let mut seed = 0u64;
    let mut opp_name: Option<String> = None;
    let mut think: Option<(f64, f64)> = None;
    let mut stale_ok = false;
    let mut rule: u8 = 3;
    let mut start_lp: u32 = 8000;
    let mut create = false;
    let mut windbot_version: Option<u32> = None;
    let mut pro_version: Option<u16> = None;
    let mut client_version: Option<(u8, u8, u8, u8)> = None;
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
            "--name" => cfg.name = need(),
            "--deck" | "--deckfile" => deck = Some(need()),
            "--host" => cfg.host = need(),
            "--port" => cfg.port = need().parse().unwrap_or_else(|_| die("--port")),
            "--password" | "--hostinfo" => cfg.password = need(),
            "--roomid" | "--room-id" => cfg.gameid = need().parse().unwrap_or_else(|_| die("--roomid")),
            "--room-notes" => cfg.room_notes = need(),
            "--hand" => cfg.hand = need().parse().unwrap_or_else(|_| die("--hand")),
            "--timeout" => {
                cfg.timeout = Duration::from_secs_f64(need().parse().unwrap_or_else(|_| die("--timeout")))
            }
            "--lobby-timeout" => {
                cfg.lobby_timeout = Some(Duration::from_secs_f64(
                    need().parse().unwrap_or_else(|_| die("--lobby-timeout")),
                ))
            }
            "--side-timeout" => {
                cfg.side_timeout = Duration::from_secs_f64(
                    need().parse().unwrap_or_else(|_| die("--side-timeout")),
                )
            }
            "--clock-cap" => cfg.clock_cap = Some(need().parse().unwrap_or_else(|_| die("--clock-cap"))),
            "--record-dir" => cfg.record_dir = PathBuf::from(need()),
            "--packet-log" => cfg.packet_log = Some(PathBuf::from(need())),
            "--no-stream-record" => cfg.stream_record = false,
            "--think" => {
                let v = need();
                let (lo, hi) = v.split_once(',').unwrap_or_else(|| die("--think needs LO,HI"));
                think = Some((
                    lo.trim().parse().unwrap_or_else(|_| die("--think LO")),
                    hi.trim().parse().unwrap_or_else(|_| die("--think HI")),
                ));
            }
            "--seed" => seed = need().parse().unwrap_or_else(|_| die("--seed")),
            "--create" => create = true,
            "--rule" => rule = need().parse().unwrap_or_else(|_| die("--rule")),
            "--start-lp" => start_lp = need().parse().unwrap_or_else(|_| die("--start-lp")),
            "--version" => windbot_version = Some(need().parse().unwrap_or_else(|_| die("--version"))),
            "--pro-version" => {
                let v = need();
                pro_version = Some(
                    i64::from_str_radix(v.trim().trim_start_matches("0x"), 16)
                        .or_else(|_| v.trim().parse())
                        .unwrap_or_else(|_| die("--pro-version")) as u16,
                )
            }
            "--client-version" => {
                client_version = Some(ProtocolConfig::parse_version(&need()).unwrap_or_else(|e| die(&e)))
            }
            "--cdb-dir" => cdb = PathBuf::from(need()),
            "--scripts-dir" => scripts = PathBuf::from(need()),
            "--extra-dir" => extra.push(PathBuf::from(need())),
            "--onnx" => onnx = PathBuf::from(need()),
            "--s1-table" => s1_path = Some(PathBuf::from(need())),
            "--no-s1" => s1_path = None,
            "--opp-deck-prior" => prior_dirs = Some(need()),
            "--no-prior" => prior_dirs = None,
            "--opp-name" => opp_name = Some(need()),
            "--belief-timeout" => {
                belief_timeout = need().parse().unwrap_or_else(|_| die("--belief-timeout"))
            }
            "--belief-stop-first-fail" => {
                belief_stop_first_fail =
                    need().parse::<i64>().unwrap_or_else(|_| die("--belief-stop-first-fail")) != 0
            }
            "--belief-permuted" => {
                belief_permuted = need().parse::<i64>().unwrap_or_else(|_| die("--belief-permuted")) != 0
            }
            "--search-budget" => {
                let v: f64 = need().parse().unwrap_or_else(|_| die("--search-budget"));
                search_budget = if v <= 0.0 { None } else { Some(v) };
            }
            "--conf-skip" => conf_skip = need().parse().unwrap_or_else(|_| die("--conf-skip")),
            "--max-searches" => {
                max_searches = need().parse().unwrap_or_else(|_| die("--max-searches"))
            }
            "--out" => out_path = Some(PathBuf::from(need())),
            "--game-index" => game_index = need().parse().unwrap_or_else(|_| die("--game-index")),
            "--stale-cards-ok" => stale_ok = true,
            "--help" | "-h" => {
                println!("{}", include_str!("product_join.rs").lines().take(30).collect::<Vec<_>>().join("\n"));
                return;
            }
            s => die(&format!("unknown argument {s}")),
        }
        i += 1;
    }
    let Some(dref) = deck else { die("--deck is required (the product seat's deck)") };

    // A remote room plays ProjectIgnis' latest cards; stale data breaks our view mid-duel.
    if !stale_ok && !matches!(cfg.host.as_str(), "127.0.0.1" | "localhost" | "::1") {
        let problems = stale_cards();
        for line in &problems {
            eprintln!("ALERT product_join: {line} (or pass --stale-cards-ok)");
        }
        if !problems.is_empty() {
            die(
                "our card data is behind ProjectIgnis: update with `uv run python scripts/data/cards_fresh.py --update` \
                 (then commit third_party/BabelCDB and CardScripts), or pass --stale-cards-ok",
            );
        }
    }

    // Every piece the product needs, checked before connecting: fail loud with what to do.
    if !onnx.is_dir() {
        die(&format!(
            "--onnx {} is not a directory: export the product's nets there (scripts/release/export_onnx.py) or pass --onnx",
            onnx.display()
        ));
    }
    let s1_rule = match &s1_path {
        Some(p) => Some(S1Rule::load(p).unwrap_or_else(|e| {
            die(&format!(
                "{}: the S1 trigger table is missing or bad. Pass --s1-table config/wsp/s1_lookup.json, or --no-s1 \
                 to play without the trigger",
                inner(&e)
            ))
        })),
        None => {
            eprintln!("ALERT product_join: S1 trigger disabled (--no-s1): this is NOT the product's configuration");
            None
        }
    };
    if let Err(e) = decklight_search::belief_world::belief_lib() {
        die(&format!(
            "{}: the belief worlds' library is not usable. Build it with scripts/dev/build_rust_core.sh (its path \
             defaults to build/rust/libocgcore_rs.so), or set YGO_OCGCORE_RS",
            inner(&e)
        ));
    }

    let cards = load_cards(&default_cdbs(&cdb, &extra)).unwrap_or_else(|e| die(&e));
    if cards.is_empty() {
        die("no cards loaded (check --cdb-dir)");
    }
    let index = index_scripts(&scripts, &extra).unwrap_or_else(|e| die(&e));
    if index.is_empty() {
        die("no scripts loaded (check --scripts-dir)");
    }
    // The one analysis context finishes every imported record (table + §5 gate) before it is written; its engine
    // and card store are also the decision view's, so the record rebuilds against the core the client parsed.
    let ctx: &'static decklight_analysis::Ctx = Box::leak(Box::new(decklight_analysis::ctx_of_tool(
        build_engine(&cards, &index),
        cards,
        &cdb,
        &extra,
        &PathBuf::from("third_party/edopro-strings.conf"),
    )));
    cfg.record_sink = Some(decklight_analysis::completing_sink(ctx));
    let cards: &'static BTreeMap<u32, CardData> = &ctx.cards;
    let index: &'static BTreeMap<String, ScriptRef> = Box::leak(Box::new(index));
    // The decision view's engine (a room runs the standard core: the client parses its messages here).
    let reality: &'static Engine = &ctx.engine;
    // The worlds' engine: the Rust core the belief reconstruction and the adopted duels run on.
    let worlds: &'static Engine = {
        let rc = ygoenv_sys::rs::RustCore::open_default().unwrap_or_else(|e| {
            die(&format!(
                "the Rust-core world engine did not load: {}. Build the env library (scripts/dev/build_ext.sh with \
                 YGO_CORE=rust YGO_CAPI_RS=1) or set YGO_CAPI_RS",
                inner(&e)
            ))
        });
        let abi = rc.abi();
        // The ABI table is `'static` and leaked on purpose: the process's worlds outlive every duel.
        std::mem::forget(rc);
        Box::leak(Box::new(engine_on(abi, cards, index)))
    };
    one_core_copy().unwrap_or_else(|e| die(&e));

    let dpath = resolve_deck(&dref);
    let text = std::fs::read_to_string(&dpath).unwrap_or_else(|e| die(&format!("{}: {e}", dpath.display())));
    let bot_deck = parse_ydk(&text);
    let missing: Vec<u32> =
        bot_deck.main.iter().chain(&bot_deck.extra).copied().filter(|c| !cards.contains_key(c)).collect();
    if !missing.is_empty() {
        die(&format!(
            "deck {} has {} codes missing from the card DB, e.g. {:?} (update third_party/BabelCDB)",
            dpath.display(),
            missing.len(),
            &missing[..missing.len().min(3)]
        ));
    }

    let prior = match &prior_dirs {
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
            let known = |c: u32| worlds.card_type(c).is_some();
            Some(DeckPrior::from_dirs(&dirs, Some(&known), true, 0.02).unwrap_or_else(|e| {
                die(&format!(
                    "{}: the opponent-deck prior is missing or unreadable. Pass --opp-deck-prior \
                     data/cache/wsp_prior/public",
                    inner(&e)
                ))
            }))
        }
        None => {
            die(
                "ALERT --world belief-adopt needs --opp-deck-prior: the worlds' opponent list is drawn from the \
                 prior (the true list is never read). Pass --opp-deck-prior data/cache/wsp_prior/public",
            )
        }
    };
    let mut prior_exclude: HashSet<String> = HashSet::new();
    if let Some(n) = &opp_name {
        prior_exclude.insert(n.clone());
    }
    eprintln!(
        "product_join: prior {} lists ({} dropped: unknown cards); excluded {prior_exclude:?}",
        prior.as_ref().map_or(0, |p| p.decks.len()),
        prior.as_ref().map_or(0, |p| p.dropped.len()),
    );

    let onnx_nets = {
        // `ort` loads libonnxruntime.so at run time; without it the loader panics instead of failing with an action.
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            let libs: Vec<PathBuf> = std::fs::read_dir(root().join(".venv/lib"))
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path().join("site-packages/onnxruntime/capi"))
                .filter(|p| p.is_dir())
                .collect();
            let found = libs.iter().flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten())
                .map(|e| e.path())
                .find(|p| p.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.starts_with("libonnxruntime.so")));
            let Some(lib) = found else {
                die(
                    "no ONNX Runtime library: set ORT_DYLIB_PATH=<libonnxruntime.so> (this checkout's is \
                     .venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1)",
                )
            };
            unsafe { std::env::set_var("ORT_DYLIB_PATH", lib) };
        }
        OnnxNets::load_with_threads(&onnx, &root(), 1).unwrap_or_else(|e| {
            die(&format!(
                "ALERT cannot load the ONNX nets from {}: {e}. Export them (scripts/release/export_onnx.py) or pass --onnx",
                onnx.display()
            ))
        })
    };
    let (policy_hist, value_hist) = onnx_nets.history_sources();
    eprintln!("product_join: nets {} (policy history {policy_hist}, value {value_hist})", onnx.display());

    if let Some(v) = windbot_version {
        cfg.proto = ProtocolConfig::from_windbot_version(v);
    }
    if let Some(v) = pro_version {
        cfg.proto.pro_version = v;
    }
    if let Some(v) = client_version {
        cfg.proto.client_version = v;
    }
    if create {
        if cfg.room_notes.is_empty() {
            cfg.room_notes = "decklight".to_string();
        }
        let flags = ygoenv_sys::TCG_FLAGS;
        cfg.create = Some(HostInfo {
            rule,
            start_lp,
            duel_flag_low: (flags & 0xFFFF_FFFF) as u32,
            duel_flag_high: (flags >> 32) as u32,
            ..HostInfo::default()
        });
    }

    let out = out_path.as_ref().map(|p| {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).ok();
        }
        std::io::BufWriter::new(
            std::fs::File::create(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display()))),
        )
    });

    // A joined room has no deal seed: `--seed` + the game index seeds the search's own RNG streams.
    let game_seed = seed.wrapping_add(game_index);
    let seat = ProductSeat {
        // The product's search (`scripts/app/product.sh`): honest k4 s4 h1, rollout temp 1, batch 300, value net.
        search: WindowSearch::new(worlds, 4, 1, 4, 1.0, 300, game_seed, None, true),
        nets: ProductNets { onnx: onnx_nets },
        params: PlayParams::product(0, game_seed),
        s1: s1_rule,
        prior: Some(prior.expect("checked above")),
        prior_exclude,
        belief_timeout,
        belief_stop_first_fail,
        belief_permuted,
        conf_skip,
        max_searches,
        think,
        think_rng: SplitMix::new(game_seed ^ 0x5EED_1234),
        search_budget,
        own_clock: None,
        clock_min: None,
        turn: -1,
        turn_used0: 0.0,
        clock_cap: cfg.clock_cap,
        st: None,
        live: None,
        hist_seen: 0,
        picks_in_batch: 0,
        last_obs: None,
        me: 0,
        game_seed,
        // The stream reality never reads it (`SeatState.config` feeds only the Determinizer and the
        // `det_fallback="true"` replay); the seat's own deck keeps it honest if that ever changes.
        cfg: DuelConfig {
            main0: bot_deck.main.clone(),
            extra0: bot_deck.extra.clone(),
            main1: Vec::new(),
            extra1: Vec::new(),
            seed: game_seed,
            flags: ygoenv_sys::TCG_FLAGS,
            lp: 8000,
            hand: 5,
            draw: 1,
            seed_state: None,
            team_order: [0, 1],
            edopro_add: false,
        },
        lat: Vec::new(),
        clock_fallbacks: 0,
        duel_seed: game_seed,
        rules: None,
        duel_winner: None,
        duel_reason: None,
        duel_closed: false,
        games: 0,
        out,
        game_index,
    };

    let mut session = ClientSession::new_stream(
        reality,
        cards,
        cfg.clone(),
        bot_deck.main,
        bot_deck.extra,
        bot_deck.side,
        Box::new(seat),
    );
    println!(
        "product_join: joining {}:{} room {} as {} with {} (tw40 + S1 + opponent-deck prior + belief-adopt \
         {belief_timeout} s/world, stop-first-fail {belief_stop_first_fail}, permuted {belief_permuted}); search \
         budget {:?} s",
        cfg.host,
        cfg.port,
        cfg.gameid,
        cfg.name,
        dpath.display(),
        search_budget,
    );
    let code = session.run();
    let w = session.record.winner.map(|(a, b)| format!("{a}:{b}")).unwrap_or_else(|| "-".into());
    println!(
        "product_join: client exit {code} (winner {w}, {} responses, {} retries)",
        session.record.n_responses, session.record.retries
    );
    std::process::exit(code);
}
