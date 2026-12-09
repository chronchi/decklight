//! Port of `decklight.search.play.search_game_gen` for the product path.
//!
//! Honest search + `ho` + `det_fallback="skip"` + `conf_skip`, prefix replay, `guard_mode`
//! shared/per_seat and `unguarded_seat`, latency timings. Errors (NaN logits, an `ho` pick not among the
//! candidates, replay errors) are `Err`, never panics.

use std::collections::BTreeMap;
use std::time::Instant;

use ygoenv_sys::{DuelConfig, Env, Obs};

use crate::belief_world::{BeliefWorldSource, SeatStream};
use crate::deck_prior::DeckPrior;
use crate::determinize::{key_rank_of_choice, Determinizer, SeenTracker, WorldConfig};
use crate::honest::{decide, decide_pair, semantic_key, HonestRule};
use crate::loopguard::{LoopGuard, StateKey};
use crate::pyrandom::Random;
use crate::s1::{tie_key, S1Rule};
use crate::select::{argmax_select, masked, softmax_conf};
use crate::stream_reality::LiveStream;
use crate::window::{is_window, Branch, Nets, WindowSearch, World};

/// The game loop also needs the human seat's one-hot choice (as `ProductDriver._forward` routes it).
pub trait PlayerNets: Nets {
    /// The unguarded seat's next choice (a one-hot logit row is built from it).
    fn human(&mut self, obs: &Obs) -> Result<i32, String>;

    /// One live (multi-option) decision, in decision order, before it is answered. The EDOPro host mirrors this
    /// log to check lockstep with its own env (`ProductDriver.decision`).
    fn decision(&mut self, _obs: &Obs, _actor: i32) -> Result<(), String> {
        Ok(())
    }

    /// The searching seat's chosen action, in decision order (`ProductDriver.played`'s bot entries).
    fn bot_choice(&mut self, _obs: &Obs, _choice: i32) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HoLog {
    pub status: &'static str,
    pub gap: f64,
    pub se: Option<f64>,
    pub n: usize,
    pub challenger: Option<i32>,
    pub rounds: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LogEntry {
    pub k: usize,
    pub seat: i32,
    pub kind: &'static str,
    pub turn: i32,
    pub cands: Vec<i32>,
    pub scores: Vec<f64>,
    pub scores_all: BTreeMap<String, Vec<f64>>,
    pub chosen: i32,
    pub played: i32,
    pub best: i32,
    pub samples: Vec<Vec<f64>>,
    pub ho: Option<HoLog>,
    /// The S1 trigger's score of the candidate set (None without a table, or with fewer than 2 candidates).
    pub s1_score: Option<f64>,
    /// False for an S1-skipped decision (the log keeps its candidates, the policy's move and the score).
    pub searched: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DecisionRec {
    pub k: usize,
    pub actor: i32,
    pub turn: i32,
    pub n_options: usize,
    pub chosen: i32,
    pub searched: bool,
}

#[derive(Clone, Debug, Default)]
pub struct GameResult {
    pub winner: Option<i32>,
    pub truncated: bool,
    pub turns: i32,
    pub choices: Vec<i32>,
    pub actors: Vec<i32>,
    pub n_searched: usize,
    /// S1 trigger: eligible decisions not searched (below theta, or a lost tie draw).
    pub n_s1_skipped: usize,
    pub n_override: usize,
    pub search_s: f64,
    pub n_branches: usize,
    pub n_capped: usize,
    pub searched_idx: Vec<usize>,
    pub det_proposals: usize,
    pub det_accepted: usize,
    pub det_fallbacks: usize,
    pub det_skipped: usize,
    pub det_s: f64,
    /// The part of `det_s` spent on decisions skipped for lack of worlds (not searched moves).
    pub det_skip_s: f64,
    pub choice_keys: Vec<([i32; 8], i32)>,
    pub log: Vec<LogEntry>,
    pub decision_turns: Vec<i32>,
    pub search_cut: bool,
    pub decisions: Vec<DecisionRec>,
    pub lat_raw: Vec<f64>,
    pub lat_search: Vec<f64>,
    pub lat_turn: Vec<f64>,
    /// `--world belief-adopt`: the source's early stops (a failed first try skipped the other tries).
    pub belief_early_stops: usize,
    /// `--world belief-adopt`: skips by reason, summed over the game's per-decision sources.
    pub belief_reasons: BTreeMap<String, usize>,
}

/// `--world belief-adopt` settings (`search_match.py --belief-stream/--belief-timeout/--belief-stop-first-fail`).
#[derive(Clone, Debug)]
pub struct BeliefParams {
    /// Where the searcher's stream comes from; the Rust port implements `"seat"` only.
    pub stream: String,
    /// Seconds per reconstruction.
    pub timeout: f64,
    /// 1 = a failed first try skips the decision's other tries.
    pub stop_first_fail: bool,
}

/// The product's `search_game_gen` settings (`product_search_kwargs`).
#[derive(Clone, Debug)]
pub struct PlayParams {
    pub s_seat: i32,
    pub game_seed: u64,
    pub own_turn1: bool,
    pub conf_skip: f64,
    pub own_frac: f64,
    pub max_decisions: usize,
    pub auto_single: bool,
    pub honest: bool,
    pub det_tries: usize,
    pub det_fallback: String,
    /// Rollout forward batch split across this many inference workers (1 = today's single batched call).
    pub search_threads: usize,
    pub prefix: Vec<i32>,
    pub guard_mode: String,
    pub unguarded_seat: Option<i32>,
    pub margin: f64,
    pub max_search_turn: i32,
    pub max_searches: usize,
    pub ho: Option<HonestRule>,
    pub latency: bool,
    /// The served S1 trigger (None = search every accepted decision, the pre-S1 behaviour).
    pub s1: Option<S1Rule>,
    /// `--opp-deck-prior`: honest worlds draw the opponent's list from this prior instead of using its true list.
    pub opp_prior: Option<DeckPrior>,
    /// Deck names the prior may never pick (the opponent's own deck name, `determinize._propose_prior`).
    pub prior_exclude: std::collections::HashSet<String>,
    /// Lists the prior may never pick (the opponent's own main+extra; the app's human list), exact or >= 90 %
    /// near-duplicate: `search_match --prior-exclude-opponent-list 1`.
    pub prior_exclude_lists: Vec<Vec<u32>>,
    /// `--world belief-adopt`: the decision's worlds are the belief replay's adopted duels (None = Determinizer).
    pub belief: Option<BeliefParams>,
    /// Accept a world whose root options are the seat's in another order. `true` is the committed behaviour
    /// (`product_games`, `product_host`: NOTEBOOK 2026-11-23 00:33); `product_join --belief-permuted 0` is the
    /// exact public root check (S2's configuration before option-perm).
    pub belief_permuted: bool,
    /// Each seat's decklist in `.ydk` order (`main`, `extra`): the belief seat stream's own `init` (its own list
    /// and Extra Deck order), never the core-order config. Needed by `belief` only.
    pub own_decks: Option<[(Vec<u32>, Vec<u32>); 2]>,
}

impl PlayParams {
    /// The head-to-head raw arm: the same nets as [`PlayParams::product`], argmax at every decision and no search.
    /// `conf_skip = 0.0` keeps `softmax_conf(..) < conf_skip` false for every decision, so no candidate set, S1,
    /// prior or world source is ever built; `honest = false` keeps the tracker and the Determinizer out too.
    pub fn raw(s_seat: i32, game_seed: u64) -> PlayParams {
        PlayParams {
            s_seat,
            game_seed,
            own_turn1: false,
            conf_skip: 0.0,
            own_frac: 1.0,
            max_decisions: 3000,
            auto_single: true,
            honest: false,
            det_tries: 0,
            det_fallback: "skip".to_string(),
            search_threads: 1,
            prefix: Vec::new(),
            guard_mode: "per_seat".to_string(),
            unguarded_seat: Some(1 - s_seat),
            margin: 0.0,
            max_search_turn: 0,
            max_searches: 0,
            ho: None,
            latency: true,
            s1: None,
            opp_prior: None,
            prior_exclude: std::collections::HashSet::new(),
            prior_exclude_lists: Vec::new(),
            belief: None,
            belief_permuted: true,
            own_decks: None,
        }
    }

    pub fn product(s_seat: i32, game_seed: u64) -> PlayParams {
        PlayParams {
            s_seat,
            game_seed,
            own_turn1: false,
            conf_skip: 0.9,
            own_frac: 1.0,
            max_decisions: 3000,
            auto_single: true,
            honest: true,
            det_tries: 32,
            det_fallback: "skip".to_string(),
            search_threads: 1,
            prefix: Vec::new(),
            guard_mode: "per_seat".to_string(),
            unguarded_seat: Some(1 - s_seat),
            margin: 0.0,
            max_search_turn: 0,
            max_searches: 0,
            ho: Some(HonestRule::default()),
            latency: true,
            s1: None,
            opp_prior: None,
            prior_exclude: std::collections::HashSet::new(),
            prior_exclude_lists: Vec::new(),
            belief: None,
            belief_permuted: true,
            own_decks: None,
        }
    }
}

/// The decision's world source: the Determinizer (prefix replays) or the belief replay's adopted worlds (each
/// world carries its own root env, which the branches clone). Both are shaped as `Determinizer.sample_many`.
/// `'l` is the live env's lifetime (the engine's in `search_game`; any borrow in a host that owns the duel).
enum Sources<'a, 'e, 'l> {
    Det(Determinizer<'e>),
    Belief(BeliefWorldSource<'a, 'e, 'l>),
}

impl<'a, 'e, 'l> Sources<'a, 'e, 'l> {
    /// (proposals, accepted, fallbacks): the counters `GameResult.det_*` sum, same fields in both sources.
    fn counters(&self) -> (usize, usize, usize) {
        match self {
            Sources::Det(d) => (d.proposals, d.accepted, d.fallbacks),
            Sources::Belief(b) => (b.proposals, b.accepted, 0),
        }
    }

    fn sample_many(&mut self, n: usize) -> Result<Vec<Option<World<'e>>>, String> {
        Ok(match self {
            Sources::Det(d) => d
                .sample_many(n)
                .into_iter()
                .map(|got| got.map(|r| World::replay(r.world.to_env_config(), r.resolved)))
                .collect(),
            Sources::Belief(b) => b
                .sample_many(n)?
                .into_iter()
                .map(|got| {
                    got.map(|w| {
                        if w.map.is_empty() {
                            World::adopted(w.cfg, w.resolved, w.env)
                        } else {
                            World::adopted_mapped(w.cfg, w.resolved, w.env, w.map)
                        }
                    })
                })
                .collect(),
        })
    }

    fn note_belief(&mut self, res: &mut GameResult) {
        if let Sources::Belief(b) = self {
            // Deltas: a decision's HO extra rounds call this again, and the source's counters are cumulative.
            res.belief_early_stops += b.early_stops - b.noted_early_stops;
            b.noted_early_stops = b.early_stops;
            for (k, v) in &b.reasons {
                let seen = b.noted_reasons.get(k).copied().unwrap_or(0);
                if *v > seen {
                    *res.belief_reasons.entry(k.clone()).or_insert(0) += v - seen;
                    b.noted_reasons.insert(k.clone(), *v);
                }
            }
        }
    }
}

fn n_legal(obs: &Obs) -> usize {
    obs.action_mask.iter().filter(|&&x| x != 0).count()
}

fn world_config(c: &DuelConfig) -> WorldConfig {
    WorldConfig {
        main0: c.main0.clone(),
        extra0: c.extra0.clone(),
        main1: c.main1.clone(),
        extra1: c.extra1.clone(),
        seed: c.seed,
        flags: c.flags,
        lp: c.lp,
        hand: c.hand,
        draw: c.draw,
        seed_state: c.seed_state,
        team_order: c.team_order,
        edopro_add: c.edopro_add,
    }
}

/// The game loop's NaN gate: any NaN in the masked logits is an `Err`, never a panic.
pub fn check_nan(z: &[f64], decision: usize, game_seed: u64) -> Result<(), String> {
    if z.iter().any(|v| v.is_nan()) {
        return Err(format!(
            "ALERT search_match: NaN logits at decision {decision} (game_seed={game_seed})"
        ));
    }
    Ok(())
}

/// `round(x, 4)` (CPython's decimal round-half-even); used for the log's rounded fields.
pub fn round4(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.4}").parse::<f64>().unwrap_or(x)
}

fn choice_row(obs: &Obs, idx: usize) -> Vec<f32> {
    let mut row = vec![0f32; obs.action_mask.len()];
    row[idx] = 1.0;
    row
}

/// The searcher's reality for one decision: a local env (self-play, our host) or a joined room's stream only
/// (the shared-engine plan step 4 B2). The decision logic is one function; only what it may read differs.
pub enum Reality<'a, 'l> {
    Env(&'a Env<'l>),
    Stream(&'a mut LiveStream),
}

/// The per-decision state of one product seat: the half of `search_game` that does not own the env.
///
/// `search_game` (one process plays both seats on its own env) and a host that already owns the live duel
/// (the EDOPro room's product seat, `product_host`) run the *same* code: [`SeatState::decide`] for a decision,
/// the caller's `env.step`, then [`SeatState::stepped`]. Everything the loop keeps across decisions is here
/// (the RNG stream, the honest tracker, the loop guard, the game's seat stream, the journals and the latency
/// buckets), so there is one search loop and one set of logs.
///
/// A room host answers singleton prompts itself (`Env::new(.., auto_single = false)`, the walk a real client
/// takes) while the search's replays auto-settle them (`PlayParams::auto_single`). The journals therefore
/// record only decisions with two or more options (`stepped`), which is exactly the decision list a
/// `search_game` env (auto-single) steps through, so prefixes, `k` values and the guard stay identical.
pub struct SeatState<'e> {
    s_seat: i32,
    game_seed: u64,
    config: DuelConfig,
    /// `SeatStream::new`'s `auto_single`: the *live env's* setting (a host that answers singletons itself),
    /// not `PlayParams::auto_single` (the search's replays).
    stream_auto_single: bool,
    rng: Random,
    tracker: Option<SeenTracker>,
    guard: LoopGuard,
    seat: Option<SeatStream<'e>>,
    /// The game's journals and counters, the same `GameResult` `search_game` returns.
    pub res: GameResult,
    /// `decide` already journaled the pending step (so `stepped` only finishes it).
    recorded: bool,
    lat_open_turn: Option<i32>,
    lat_open_start: Option<Instant>,
    lat_last_end: Option<Instant>,
    /// `(start, searched, is_own, turn)` of the decision whose step has not finished yet.
    lat_pending: Option<(Instant, bool, bool, i32)>,
}

impl<'e> SeatState<'e> {
    /// A fresh seat state for one game. `window_seed` is `WindowSearch::seed` (the game's deal seed), and
    /// `params` carries the seat, the game seed, the honest flag and the `.ydk` decklists (belief only).
    pub fn new(params: &PlayParams, window_seed: u64, config: &DuelConfig, stream_auto_single: bool) -> SeatState<'e> {
        SeatState {
            s_seat: params.s_seat,
            game_seed: params.game_seed,
            config: config.clone(),
            stream_auto_single,
            rng: Random::from_i128((window_seed as i128) * 1_000_003 + params.game_seed as i128),
            tracker: if params.honest { Some(SeenTracker::new(params.s_seat as u8)) } else { None },
            guard: LoopGuard::new(),
            seat: None,
            res: GameResult { turns: 1, ..Default::default() },
            recorded: false,
            lat_open_turn: None,
            lat_open_start: None,
            lat_last_end: None,
            lat_pending: None,
        }
    }

    /// Journal a forced choice (`PlayParams::prefix`) before its step; `stepped` finishes it.
    pub fn record_forced(&mut self, o: &Obs, me: i32, c: i32) {
        let n = n_legal(o);
        let turn = o.global[2];
        self.res.decisions.push(DecisionRec {
            k: self.res.choices.len(),
            actor: me,
            turn,
            n_options: n,
            chosen: c,
            searched: false,
        });
        if self.tracker.is_some() {
            self.res.choice_keys.push(key_rank_of_choice(o, c as usize));
        }
        self.res.choices.push(c);
        self.res.actors.push(me);
        self.res.decision_turns.push(turn);
        self.recorded = true;
    }

    fn journal(&mut self, o: &Obs, me: i32, turn: i32, n: usize, a: i32, searched: bool) {
        self.res.decisions.push(DecisionRec {
            k: self.res.choices.len(),
            actor: me,
            turn,
            n_options: n,
            chosen: a,
            searched,
        });
        if self.tracker.is_some() {
            self.res.choice_keys.push(key_rank_of_choice(o, a as usize));
        }
        self.res.choices.push(a);
        self.res.actors.push(me);
        self.res.decision_turns.push(turn);
    }

    /// One decision for the acting seat `me`: the policy row, the guard, the candidates, the S1 trigger, the
    /// world source and the honest rollouts. Journals the decision; the caller steps the env and calls
    /// [`SeatState::stepped`].
    pub fn decide<'l, N: PlayerNets>(
        &mut self,
        search: &mut WindowSearch<'e>,
        nets: &mut N,
        params: &PlayParams,
        env: &Env<'l>,
        o: &Obs,
        me: i32,
    ) -> Result<i32, String> {
        self.decide_inner(search, nets, params, &mut Reality::Env(env), o, me)
    }

    /// The same decision in a joined room: no env, only the seat's received stream (`product_join`). The
    /// policy row, the guard, the candidates, S1, the world source and the rollouts are the same code; the
    /// worlds are adopted from the stream's own view of the duel (`Live::Stream`).
    pub fn decide_stream<N: PlayerNets>(
        &mut self,
        search: &mut WindowSearch<'e>,
        nets: &mut N,
        params: &PlayParams,
        live: &mut LiveStream,
        o: &Obs,
        me: i32,
    ) -> Result<i32, String> {
        self.decide_inner(search, nets, params, &mut Reality::Stream(live), o, me)
    }

    fn decide_inner<'l, N: PlayerNets>(
        &mut self,
        search: &mut WindowSearch<'e>,
        nets: &mut N,
        params: &PlayParams,
        reality: &mut Reality<'_, 'l>,
        o: &Obs,
        me: i32,
    ) -> Result<i32, String> {
        let t_dec = if params.latency { Some(Instant::now()) } else { None };
        let n_log0 = self.res.log.len();
        let is_own = params.latency && me == self.s_seat && o.global[5] == 1;
        let turn = o.global[2];
        let n = n_legal(o);
        if n == 0 {
            return Err(format!("search_game: no legal option at decision {}", self.res.choices.len()));
        }
        nets.decision(o, me)?;
        let row = if Some(me) == params.unguarded_seat {
            let h = nets.human(o)?;
            if h < 0 || h as usize >= n {
                return Err(format!("human returned illegal index {h}"));
            }
            choice_row(o, h as usize)
        } else {
            let rows = nets.forward(&[o])?;
            rows.into_iter().next().ok_or("search_game: no outer logits")?
        };
        let mask: Vec<bool> = o.action_mask.iter().map(|&x| x != 0).collect();
        let z = masked(&row, &mask)?;
        check_nan(&z, self.res.choices.len(), self.game_seed)?;
        let gslot = if params.guard_mode == "per_seat" { me } else { 0 };
        let guarded = Some(me) != params.unguarded_seat;
        let (z_g, key): (Vec<f64>, Option<StateKey>) = if guarded {
            let (zz, k) = self.guard.mask(gslot, o, &z);
            (zz, Some(k))
        } else {
            (z, None)
        };
        let a_pol = argmax_select(&z_g).ok_or("search_game: no legal option after guard")? as i32;
        let mut a = a_pol;
        if me == self.s_seat {
            let window = is_window(o, me);
            let own = o.global[5] == 1
                && n >= 2
                && turn >= if params.own_turn1 { 1 } else { 2 }
                && self.rng.random() < params.own_frac;
            if params.max_searches > 0 && self.res.n_searched + self.res.det_skipped >= params.max_searches {
                self.res.search_cut = true;
            } else if (window || own)
                && softmax_conf(&z_g) < params.conf_skip
                && !(params.max_search_turn > 0 && turn > params.max_search_turn)
            {
                let cands: Vec<i32> = search
                    .candidates(&z_g, o, window, params.ho.as_ref().is_some_and(|h| h.merge))
                    .into_iter()
                    .map(|x| x as i32)
                    .collect();
                if cands.len() >= 2 {
                    let k = self.res.choices.len();
                    // S1 (`play.py` s1_table): score the candidate set after `candidates` (side-effect free) and
                    // before any world is sampled; below theta (or a lost tie draw) the policy's move is played.
                    let s1_score = match params.s1.as_ref() {
                        Some(rule) => Some(rule.score(o, &cands)?),
                        None => None,
                    };
                    let take = match (params.s1.as_ref(), s1_score) {
                        (Some(rule), Some(score)) => rule.takes(score, Some(&tie_key(self.game_seed, k)))?,
                        _ => true,
                    };
                    if !take {
                        self.res.n_s1_skipped += 1;
                        self.res.log.push(LogEntry {
                            k,
                            seat: me,
                            kind: if window { "window" } else { "own" },
                            turn,
                            cands,
                            scores: Vec::new(),
                            scores_all: BTreeMap::new(),
                            chosen: a_pol,
                            played: a_pol,
                            best: a_pol,
                            samples: Vec::new(),
                            ho: None,
                            s1_score,
                            searched: false,
                        });
                    } else {
                        if std::env::var("YGO_PLAY_TRACE").is_ok() {
                            eprintln!("play: search k={} cands={cands:?}", self.res.choices.len());
                        }
                        let t0 = Instant::now();
                        let mut branches: Vec<Branch> = Vec::with_capacity(cands.len() * search.samples);
                        for (j, &x) in cands.iter().enumerate() {
                            for s in 0..search.samples {
                                branches.push(Branch {
                                    prefix: self.res.choices.iter().copied().chain(std::iter::once(x)).collect(),
                                    cand_idx: j,
                                    cand_action: x,
                                    sample: s,
                                });
                            }
                        }
                        let mut worlds: Option<Vec<World<'e>>> = None;
                        let mut det: Option<Sources<'_, 'e, 'l>> = None;
                        // Holds the belief source's own prior (the Determinizer takes a clone too): it must
                        // outlive `det`, and `det` is declared after it so it drops first.
                        let mut sampler_holder: Option<DeckPrior>;
                        let mut skip_search = false;
                        let t_det = Instant::now();
                        if params.honest {
                            let seen = self.tracker.as_ref().ok_or("honest search without a tracker")?.seen.clone();
                            let prefix_keys = self.res.choice_keys.clone();
                            let det_rng = Random::from_str(&format!("{}:{}:{}:det", search.seed, self.game_seed, k));
                            if let Some(bp) = &params.belief {
                                // `play.py`'s `world_source(...)`: one source per decision over this game's seat
                                // stream, the opponent list from the MyCard prior, rng `{seed}:{game_seed}:{k}:belief`.
                                let decks = params.own_decks.as_ref().ok_or(
                                    "ALERT search_game: --world belief-adopt needs the seats' .ydk decklists \
                                     (PlayParams.own_decks)",
                                )?;
                                let own = &decks[me as usize % 2];
                                let prior = params.opp_prior.as_ref().ok_or(
                                    "ALERT search_game: --world belief-adopt needs --opp-deck-prior (each \
                                     world's opponent list is drawn from the prior)",
                                )?;
                                sampler_holder = Some(prior.clone());
                                let rng_b = Random::from_str(&format!("{}:{}:{}:belief", search.seed, self.game_seed, k));
                                // The worlds are adopted Rust-core duels even when the real duel is the C++ core
                                // (`belief_engine`): Python's `CppEnv.adopted` always uses `module("rust")`.
                                let mut source = match reality {
                                    Reality::Env(env) => {
                                        if self.seat.is_none() {
                                            self.seat = Some(SeatStream::new(
                                                search.engine,
                                                &self.config,
                                                me as u8,
                                                &own.0,
                                                &own.1,
                                                self.stream_auto_single,
                                            )?);
                                        }
                                        BeliefWorldSource::new(
                                            search.engine,
                                            search.engine.abi(),
                                            me as u8,
                                            env,
                                            self.seat.as_mut().expect("seat stream just built"),
                                            o,
                                            &seen,
                                            // Python's play.py passes no `opp_floating` to a world source (only the
                                            // Determinizer gets it); keep the reconstruction's completion identical.
                                            &[],
                                            sampler_holder.as_mut().expect("just set"),
                                            params.prior_exclude.clone(),
                                            rng_b,
                                            bp.timeout,
                                            params.auto_single,
                                            true, // rehydrate (the production setting)
                                            bp.stop_first_fail,
                                            params.belief_permuted,
                                        )?
                                    }
                                    // A joined room: the seat stream is the received bytes, the book is the
                                    // seat's own observable history (`stream_reality::LiveStream`), and the
                                    // worlds are adopted on `search.engine` (the room runs the standard core).
                                    Reality::Stream(live) => BeliefWorldSource::new_stream(
                                        search.engine,
                                        me as u8,
                                        live,
                                        o,
                                        sampler_holder.as_mut().expect("just set"),
                                        params.prior_exclude.clone(),
                                        rng_b,
                                        bp.timeout,
                                        params.auto_single,
                                        true,
                                        bp.stop_first_fail,
                                        params.belief_permuted,
                                    )?,
                                };
                                source = source
                                    .with_prior_exclude_lists(params.prior_exclude_lists.clone());
                                if let Some(worlds_on) = search.belief_engine {
                                    source = source.on_core(worlds_on);
                                }
                                det = Some(Sources::Belief(source));
                            } else {
                                det = Some(Sources::Det(Determinizer::new_with_prior(
                                    search.engine,
                                    world_config(&self.config),
                                    params.auto_single,
                                    me as u8,
                                    &self.res.choices,
                                    &seen,
                                    o,
                                    det_rng,
                                    params.det_tries,
                                    Some(&prefix_keys),
                                    params.opp_prior.clone(),
                                    params.prior_exclude.clone(),
                                )?));
                                let d = match det.as_mut() {
                                    Some(Sources::Det(d)) => d,
                                    _ => return Err("search_game: determinizer source missing".into()),
                                };
                                d.replay_threads = search.replay_threads;
                            }
                            let source = det.as_mut().expect("a world source was just built");
                            let (p0, a0, f0) = source.counters();
                            let mut ws: Vec<World<'e>> = Vec::new();
                            for got in source.sample_many(search.samples)? {
                                match got {
                                    Some(w) => ws.push(w),
                                    None => {
                                        if params.det_fallback == "true" {
                                            ws.push(World::replay(self.config.clone(), self.res.choices.clone()));
                                        }
                                    }
                                }
                            }
                            let (p1, a1, f1) = det.as_ref().expect("source").counters();
                            self.res.det_proposals += p1 - p0;
                            self.res.det_accepted += a1 - a0;
                            self.res.det_fallbacks += f1 - f0;
                            self.res.det_s += t_det.elapsed().as_secs_f64();
                            det.as_mut().expect("source").note_belief(&mut self.res);
                            if std::env::var("YGO_PLAY_TRACE").is_ok() {
                                eprintln!(
                                    "play: det k={} worlds={} prop={} acc={} fb={} t={:.2}s",
                                    k,
                                    ws.len(),
                                    p1,
                                    a1,
                                    f1,
                                    t_det.elapsed().as_secs_f64()
                                );
                            }
                            if params.det_fallback == "skip" && ws.is_empty() {
                                self.res.det_skipped += 1;
                                self.res.det_skip_s += t_det.elapsed().as_secs_f64();
                                skip_search = true;
                            }
                            worlds = Some(ws);
                        }
                        if !skip_search {
                            let mut out = search.rollouts_gen(
                                &self.config,
                                params.auto_single,
                                &branches,
                                me,
                                turn,
                                self.game_seed,
                                k,
                                worlds.as_deref(),
                                nets,
                            )?;
                            self.res.search_s += t0.elapsed().as_secs_f64();
                            let sel_key = search.select_key();
                            let sel_scores = out
                                .scores
                                .get(&sel_key)
                                .ok_or_else(|| format!("search: no selection key {sel_key}"))?
                                .clone();
                            let mut best = 0usize;
                            for j in 1..cands.len() {
                                if sel_scores[j] > sel_scores[best] {
                                    best = j;
                                }
                            }
                            if std::env::var("YGO_PLAY_TRACE").is_ok() {
                                eprintln!("play: rollouts k={} scores={:?}", k, sel_scores);
                            }
                            let mut chosen = cands[best];
                            let mut ho_log: Option<HoLog> = None;
                            let mut samples_for_log = out.last_samples.clone();
                            if let Some(ho) = &params.ho {
                                let mut samples = out.last_samples.clone();
                                let kp = semantic_key(o, a_pol as usize, None);
                                let pick_j = cands
                                    .iter()
                                    .position(|&x| semantic_key(o, x as usize, None) == kp)
                                    .ok_or_else(|| {
                                        format!(
                                            "ALERT search_match: ho pick not among candidates (game_seed={}, k={k})",
                                            self.game_seed
                                        )
                                    })?;
                                if samples.len() != cands.len() {
                                    return Err(format!(
                                        "ALERT search_match: ho samples/candidates mismatch (game_seed={}, k={k})",
                                        self.game_seed
                                    ));
                                }
                                let t_ho = Instant::now();
                                let mut dec = decide(&samples, pick_j, ho);
                                let mut rounds = 0usize;
                                while dec.status == "undecided" && dec.n < ho.s_max {
                                    let n0 = dec.n;
                                    let extra = ho.step.min(ho.s_max - dec.n);
                                    let challenger = dec.challenger_j.ok_or_else(|| {
                                        format!(
                                            "ALERT search_match: undecided ho without a challenger (game_seed={}, k={k})",
                                            self.game_seed
                                        )
                                    })?;
                                    let pair = [pick_j, challenger];
                                    if let (Some(d), Some(ws)) = (det.as_mut(), worlds.as_mut()) {
                                        let (p0, a0, f0) = d.counters();
                                        let t_d = Instant::now();
                                        for got in d.sample_many(extra)? {
                                            match got {
                                                Some(w) => ws.push(w),
                                                None => {
                                                    if params.det_fallback == "true" {
                                                        ws.push(World::replay(
                                                            self.config.clone(),
                                                            self.res.choices.clone(),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                        let (p1, a1, f1) = d.counters();
                                        self.res.det_proposals += p1 - p0;
                                        self.res.det_accepted += a1 - a0;
                                        self.res.det_fallbacks += f1 - f0;
                                        self.res.det_s += t_d.elapsed().as_secs_f64();
                                        d.note_belief(&mut self.res);
                                    }
                                    let mut xb: Vec<Branch> = Vec::new();
                                    for &j in &pair {
                                        for s in n0..n0 + extra {
                                            xb.push(Branch {
                                                prefix: self
                                                    .res
                                                    .choices
                                                    .iter()
                                                    .copied()
                                                    .chain(std::iter::once(cands[j]))
                                                    .collect(),
                                                cand_idx: j,
                                                cand_action: cands[j],
                                                sample: s,
                                            });
                                        }
                                    }
                                    let out2 = search.rollouts_gen(
                                        &self.config,
                                        params.auto_single,
                                        &xb,
                                        me,
                                        turn,
                                        self.game_seed,
                                        k,
                                        worlds.as_deref(),
                                        nets,
                                    )?;
                                    for &j in &pair {
                                        samples[j].extend_from_slice(&out2.last_samples[j]);
                                    }
                                    self.res.n_branches += xb.len();
                                    rounds += 1;
                                    dec = decide_pair(&samples, pick_j, challenger, ho);
                                }
                                chosen = if dec.chosen_j != pick_j { cands[dec.chosen_j] } else { a_pol };
                                ho_log = Some(HoLog {
                                    status: dec.status,
                                    gap: round4(dec.gap),
                                    se: if dec.se.is_infinite() { None } else { Some(round4(dec.se)) },
                                    n: dec.n,
                                    challenger: dec.challenger_j.map(|j| cands[j]),
                                    rounds,
                                });
                                samples_for_log = samples;
                                self.res.search_s += t_ho.elapsed().as_secs_f64();
                            } else if params.margin > 0.0 && chosen != a_pol {
                                if let Some(idx) = cands.iter().position(|&x| x == a_pol) {
                                    if sel_scores[best] - sel_scores[idx] < params.margin {
                                        chosen = a_pol;
                                    }
                                }
                            }
                            self.res.n_searched += 1;
                            self.res.n_branches += branches.len();
                            self.res.searched_idx.push(k);
                            self.res.log.push(LogEntry {
                                k,
                                seat: me,
                                kind: if window { "window" } else { "own" },
                                turn,
                                cands: cands.iter().map(|&x| x as i32).collect(),
                                scores: sel_scores,
                                scores_all: std::mem::take(&mut out.scores),
                                chosen,
                                played: a_pol,
                                best: cands[best],
                                samples: samples_for_log,
                                ho: ho_log,
                                s1_score,
                                searched: true,
                            });
                            a = chosen;
                            if a != a_pol {
                                self.res.n_override += 1;
                            }
                        }
                    }
                }
            }
        }
        if guarded {
            if let Some(k) = key {
                self.guard.note(gslot, k, a);
            }
        }
        if me == self.s_seat {
            nets.bot_choice(o, a)?;
        }
        // An S1-skipped decision also gets a log entry; only a `searched: true` entry counts as a search.
        let searched_now = self.res.log.len() > n_log0 && self.res.log.last().is_some_and(|e| e.searched);
        self.journal(o, me, turn, n, a, searched_now);
        self.recorded = true;
        self.lat_pending = t_dec.map(|t| (t, searched_now, is_own, turn));
        Ok(a)
    }

    /// The step of a journaled decision (`decide`/`record_forced`), or of a choice the caller made itself
    /// (a room's human seat): the honest tracker and the latency buckets.
    ///
    /// A step the caller did not journal is recorded only when it had two or more options, the same set an
    /// auto-single env surfaces (a room sends its singleton prompts too; they are not decisions here).
    pub fn stepped(&mut self, env: &Env<'_>, obs_before: &Obs, me: i32, choice: usize) -> Result<(), String> {
        self.step_common(Some(env), obs_before, me, choice)
    }

    /// The step of a decision in a joined room: no env exists, so the honest tracker keeps nothing (a stream
    /// reality's known codes come from the stream itself); the journal and the latency buckets are the same.
    pub fn stepped_stream(&mut self, obs_before: &Obs, me: i32, choice: usize) -> Result<(), String> {
        self.step_common(None, obs_before, me, choice)
    }

    fn step_common(&mut self, env: Option<&Env<'_>>, obs_before: &Obs, me: i32, choice: usize) -> Result<(), String> {
        self.res.turns = obs_before.global[2];
        if !self.recorded {
            let n = n_legal(obs_before);
            if n >= 2 {
                self.journal(obs_before, me, obs_before.global[2], n, choice as i32, false);
            }
        }
        self.recorded = false;
        if let Some(env) = env {
            if let Some(t) = self.tracker.as_mut() {
                t.update(env);
            }
        }
        if let Some((t_dec, searched_now, is_own, turn)) = self.lat_pending.take() {
            let w_end = Instant::now();
            let secs = w_end.duration_since(t_dec).as_secs_f64();
            let target = if searched_now { &mut self.res.lat_search } else { &mut self.res.lat_raw };
            // Speed checks only (DECKLIGHT_PLAY_TIMING): one line per searched move so a client can tell a bot
            // move that searched from one that did not, and time them apart. Never affects a choice.
            if searched_now && std::env::var_os("DECKLIGHT_PLAY_TIMING").is_some() {
                eprintln!("product: search k={} t={:.4}", self.res.choices.len(), secs);
            }
            target.push(round4(secs));
            if is_own {
                if self.lat_open_turn != Some(turn) {
                    if let (Some(a), Some(b)) = (self.lat_open_start, self.lat_last_end) {
                        self.res.lat_turn.push(round4((b - a).as_secs_f64()));
                    }
                    self.lat_open_turn = Some(turn);
                    self.lat_open_start = Some(t_dec);
                }
                self.lat_last_end = Some(w_end);
            }
        }
        Ok(())
    }

    /// The game's trailing own-turn latency (`search_game`'s last `lat_turn` row).
    pub fn close_turn_latency(&mut self) {
        if let (Some(a), Some(b)) = (self.lat_open_start, self.lat_last_end) {
            self.res.lat_turn.push(round4((b - a).as_secs_f64()));
        }
    }

    /// Every core message the seat stream has produced so far, as lowercase hex, in order (the `{"msg"}`
    /// events without the seat's own responses). A host compares this against the bytes it sent the seat.
    pub fn seat_msg_hexes(&self) -> Vec<String> {
        self.seat.as_ref().map(|s| s.msg_hexes().into_iter().map(str::to_string).collect()).unwrap_or_default()
    }
}

/// Play one product game; S = `params.s_seat` searches, R = `params.unguarded_seat` answers through `nets.human`.
pub fn search_game<'e, N: PlayerNets>(
    search: &mut WindowSearch<'e>,
    config: &DuelConfig,
    nets: &mut N,
    params: &PlayParams,
) -> Result<GameResult, String> {
    search_game_hooked(search, config, nets, params, |_, _, _| None)
}

/// `search_game` with a per-decision hook: `hook(&result_so_far, me, turn)` may return the params for that one
/// decision (the app's per-turn search budget lowers `conf_skip` or the belief timeout through it). Prefix
/// choices never reach the hook.
pub fn search_game_hooked<'e, N: PlayerNets, F>(
    search: &mut WindowSearch<'e>,
    config: &DuelConfig,
    nets: &mut N,
    params: &PlayParams,
    mut hook: F,
) -> Result<GameResult, String>
where
    F: FnMut(&GameResult, i32, i32) -> Option<PlayParams>,
{
    if params.guard_mode != "shared" && params.guard_mode != "per_seat" {
        return Err(format!(
            "guard_mode must be 'shared' or 'per_seat', got {:?}",
            params.guard_mode
        ));
    }
    if params.det_fallback != "true" && params.det_fallback != "skip" {
        return Err(format!(
            "det_fallback must be 'true' or 'skip', got {:?}",
            params.det_fallback
        ));
    }
    if params.opp_prior.is_some() && !params.honest {
        return Err("opp_prior needs honest search (it samples the hidden opponent list)".into());
    }
    search.search_threads = params.search_threads.max(1);
    let mut st = SeatState::new(params, search.seed, config, params.auto_single);
    let mut env = Env::new(search.engine, config, params.auto_single)?;
    let mut raw_obs = Obs::zeroed();
    let pending = env.reset(&mut raw_obs)?;
    let mut obs: Option<Obs> = if pending { Some(*raw_obs) } else { None };
    if let Some(t) = st.tracker.as_mut() {
        t.update(&env);
    }
    let capped0 = search.capped;

    for &c in &params.prefix {
        let Some(o) = obs.as_ref() else {
            return Err("search_game: game ended inside the prefix".into());
        };
        let n = n_legal(o);
        if c < 0 || c as usize >= n {
            return Err(format!("search_game: prefix choice {c} illegal with {n} options"));
        }
        let me = env.player();
        st.record_forced(o, me, c);
        let mut next = Obs::zeroed();
        let pending = env.step(c, &mut next)?;
        st.stepped(&env, o, me, c as usize)?;
        obs = if pending { Some(*next) } else { None };
    }

    while let Some(o) = obs.clone() {
        if st.res.choices.len() >= params.max_decisions {
            break;
        }
        let me = env.player();
        let turn = o.global[2];
        st.res.turns = turn;
        if std::env::var("YGO_PLAY_TRACE").is_ok() {
            eprintln!("play: k={} me={} turn={} n={}", st.res.choices.len(), me, turn, n_legal(&o));
        }
        let over = hook(&st.res, me, turn);
        let a = st.decide(search, nets, over.as_ref().unwrap_or(params), &env, &o, me)?;
        let mut next = Obs::zeroed();
        let pending = env.step(a, &mut next)?;
        st.stepped(&env, &o, me, a as usize)?;
        obs = if pending { Some(*next) } else { None };
    }
    if params.latency && st.lat_open_turn.is_some() {
        st.close_turn_latency();
    }
    st.res.truncated = obs.is_some();
    st.res.winner = if st.res.truncated { None } else { Some(env.winner()) };
    st.res.n_capped = search.capped - capped0;
    Ok(st.res)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_params_never_search_and_ask_no_world_for_a_prior() {
        let p = PlayParams::raw(0, 7);
        assert!(!p.honest);
        assert_eq!(p.conf_skip, 0.0); // softmax_conf is in (0, 1]: the search branch cannot open
        assert!(p.s1.is_none() && p.ho.is_none() && p.belief.is_none() && p.opp_prior.is_none());
        assert_eq!(p.unguarded_seat, Some(1));
        let prod = PlayParams::product(0, 7);
        assert!(prod.honest && prod.s1.is_none() && prod.ho.is_some());
        assert!(prod.conf_skip > 0.0);
    }

    #[test]
    fn nan_logits_are_an_error() {
        assert!(check_nan(&[0.0, f64::NAN], 7, 11).is_err());
        assert!(check_nan(&[0.0, f64::NEG_INFINITY], 7, 11).is_ok());
    }

    #[test]
    fn round4_matches_python_examples() {
        assert_eq!(round4(1.23456), 1.2346);
        assert_eq!(round4(-1.23445), -1.2345);
        assert_eq!(round4(0.0), 0.0);
        assert_eq!(round4(f64::INFINITY), f64::INFINITY);
    }
}
