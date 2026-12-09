//! `mode: product`'s search worker: the A3b-1 game loop (`decklight_search::play::search_game`) in a thread, the
//! human's choices through channels, exactly like `ProductDriver` in `decklight.edopro.product_bot`.
//!
//! The host env (`auto_single=false`) stays in the server's duel thread. The worker's product env
//! (`auto_single=true`) skips single-option prompts, so only multi-option decisions are exchanged. The worker
//! reports every decision before answering it; the host compares `(actor, options)` with its own pre-step state
//! (lockstep) and the worker's bot choices arrive in order.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use decklight_cards::{CardData, ScriptRef};
use decklight_onnx::Pooled;
use decklight_search::deck_prior::DeckPrior;
use decklight_search::honest::HonestRule;
use decklight_search::play::{self, BeliefParams, GameResult, PlayParams, PlayerNets};
use decklight_search::s1::S1Rule;
use decklight_search::window::{Nets, WindowSearch};
use ygoenv_sys::{DuelConfig, Engine, Obs};

/// Below this much of the turn's search time a decision is not searched (`product_join::MIN_SEARCH_S`).
const MIN_SEARCH_S: f64 = 3.0;

#[derive(Default)]
pub struct ProductControl {
    /// Set by a host-side stop that ends the duel thread (disconnect, new game, server shutdown).
    pub cancel: AtomicBool,
    /// A surrender on its way to the duel thread: stops the search like `cancel`, but the thread lives on (review,
    /// what-if) and clears it once the surrender is recorded.
    pub surrender: AtomicBool,
    pub disconnect: AtomicBool,
    /// Commands that can make the bot play (the opening advance, `choose`, `undo`) sent to the duel thread and not
    /// yet finished: the socket adds one per send, the duel thread takes it off when the command is done. Non-zero
    /// = the bot may be playing, so `hint`/`undo` answer at once like the Python server (`self.advancing`) instead
    /// of queueing behind the search.
    pub advancing: AtomicUsize,
    /// The session's game has ended (the duel thread keeps running for review and what-if): the socket answers
    /// `surrender` itself instead of stopping the thread.
    pub game_over: AtomicBool,
    /// Counts of `advancing` the duel thread has taken on and not yet given back. They are given back the moment
    /// the human's prompt (or the end) is reached, before its frame is sent, so a client that answers that frame
    /// with `hint`/`undo` never finds the count still up.
    pub owed: AtomicUsize,
    /// A worker's control points to its duel session's: the socket stops the session, and every worker the session
    /// starts (a new one per undo) sees it, while a worker closing (`close` sets its own `cancel`) stops only itself.
    pub parent: Option<Arc<ProductControl>>,
}

impl ProductControl {
    /// Give back every count the duel thread owes (see `owed`). Saturating: a mispaired count can never wrap the
    /// `usize` to a huge value and leave `hint`/`undo` refused for the rest of the session.
    pub fn settle_advancing(&self) {
        let n = self.owed.swap(0, Ordering::SeqCst);
        if n == 0 {
            return;
        }
        let mut cur = self.advancing.load(Ordering::SeqCst);
        loop {
            debug_assert!(cur >= n, "settle_advancing: owing {n} of only {cur} advancing");
            let next = cur.saturating_sub(n);
            match self.advancing.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn stopping(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
            || self.surrender.load(Ordering::SeqCst)
            || self.parent.as_ref().is_some_and(|p| p.stopping())
    }
}

/// The product's search-time configuration, loaded once per server process: the S1 trigger, the MyCard prior,
/// the Rust-core engine the adopted belief worlds live on, and the belief/budget settings. This is `product_host`'s
/// setup (`product_host::main`): the app's bot plays exactly that product, never the Determinizer against the
/// human's true list.
pub struct ProductBelief {
    /// The served S1 trigger (`config/wsp/s1_lookup.json`).
    pub s1: S1Rule,
    /// The MyCard prior each world's opponent list is drawn from (the true list is never read).
    pub prior: DeckPrior,
    /// The Rust core's engine for the belief reconstruction and the adopted worlds (`WindowSearch::belief_engine`).
    pub worlds: &'static Engine,
    /// Seconds per belief world.
    pub timeout: f64,
    /// A failed first try skips the decision's other tries.
    pub stop_first_fail: bool,
    /// Seconds of search per turn (`0` = no bound; parity against `product_games`).
    pub budget_s: f64,
}

/// The product's settings as the server carries them (`Config` -> `App` -> the loader).
#[derive(Clone)]
pub struct ProductConf {
    pub s1_table: Option<PathBuf>,
    pub opp_prior: Option<String>,
    pub timeout: f64,
    pub stop_first_fail: bool,
    pub budget_s: f64,
}

/// What a build without the product's belief search must say, and what the user can do about it.
pub fn belief_refusal() -> String {
    "ALERT product: this build of the app has no belief search (tw40 + S1 + MyCard prior + Rust-core worlds), so it \
     will not play the old product, whose search read your real decklist. Rebuild the server with `cargo build \
     --release -p decklight-server --features belief` (YGO_OCGCORE_RS=build/rust/libocgcore_rs.so, \
     ORT_DYLIB_PATH=<the venv's libonnxruntime>) to play the product bot."
        .into()
}

/// `mode: product` is only allowed in a build that can play the product.
pub fn belief_ready() -> Result<(), String> {
    #[cfg(feature = "belief")]
    {
        Ok(())
    }
    #[cfg(not(feature = "belief"))]
    {
        Err(belief_refusal())
    }
}

/// An engine on the dlopened Rust core (`libygoenv_capi_rs.so`), built from the same cards and scripts as the
/// statically linked C++ one (`product_host`'s `engine_on`).
#[cfg(feature = "belief")]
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

/// The `--opp-deck-prior` directory list, relative paths resolved against the app's root.
#[cfg(feature = "belief")]
fn prior_dirs(spec: &str, root: &Path) -> Result<Vec<PathBuf>, String> {
    let dirs: Vec<PathBuf> = spec
        .split(',')
        .filter(|x| !x.is_empty())
        .map(|x| {
            let p = PathBuf::from(x);
            if p.exists() { p } else { root.join(x) }
        })
        .collect();
    if dirs.is_empty() {
        return Err("DECKLIGHT_OPP_PRIOR needs at least one .ydk directory".into());
    }
    Ok(dirs)
}

/// Load the product's belief configuration, failing loud with the path and the action (product_host's checks,
/// returned instead of `exit`). Errors reach the client as the game-start error.
#[cfg(feature = "belief")]
#[allow(clippy::too_many_arguments)]
pub fn load_product_belief(
    cards: &BTreeMap<u32, CardData>,
    scripts: &BTreeMap<String, ScriptRef>,
    root: &Path,
    s1_table: Option<&Path>,
    prior_spec: Option<&str>,
    timeout: f64,
    stop_first_fail: bool,
    budget_s: f64,
) -> Result<ProductBelief, String> {
    let s1_path = s1_table.ok_or_else(|| {
        "ALERT product: no S1 trigger table configured. Pass --s1-table config/wsp/s1_lookup.json (or set \
         DECKLIGHT_S1_TABLE); the product's configuration needs it."
            .to_string()
    })?;
    let s1 = S1Rule::load(s1_path).map_err(|e| {
        format!(
            "ALERT product: {}: the S1 trigger table is missing or bad. Pass --s1-table \
             config/wsp/s1_lookup.json (or set DECKLIGHT_S1_TABLE). {e}",
            s1_path.display()
        )
    })?;
    let prior_spec = prior_spec.ok_or_else(|| {
        "ALERT product: no opponent-deck prior configured. Pass --opp-deck-prior \
         data/cache/wsp_prior/public (or set DECKLIGHT_OPP_PRIOR): every world's opponent list is drawn from the \
         public deck prior, never from your own list."
            .to_string()
    })?;
    if let Err(e) = decklight_search::belief_world::belief_lib() {
        return Err(format!(
            "ALERT product: {e}: the belief worlds' library is not usable. Build it with \
             scripts/dev/build_rust_core.sh (its path defaults to build/rust/libocgcore_rs.so), or set YGO_OCGCORE_RS."
        ));
    }
    let rc = ygoenv_sys::rs::RustCore::open_default().map_err(|e| {
        format!(
            "ALERT product: the Rust-core world engine did not load: {e}. Build the env library \
             (scripts/dev/build_ext.sh with YGO_CORE=rust YGO_CAPI_RS=1) or set YGO_CAPI_RS."
        )
    })?;
    let abi = rc.abi();
    // The ABI table is `'static` and leaked on purpose: the worlds outlive every duel.
    std::mem::forget(rc);
    let worlds: &'static Engine = Box::leak(Box::new(engine_on(abi, cards, scripts)));
    let dirs = prior_dirs(prior_spec, root)?;
    let known = |c: u32| worlds.card_type(c).is_some();
    let prior = DeckPrior::from_dirs(&dirs, Some(&known), true, 0.02).map_err(|e| {
        format!(
            "ALERT product: {e}: the public deck prior is missing or unreadable. Pass --opp-deck-prior \
             data/cache/wsp_prior/public (or set DECKLIGHT_OPP_PRIOR)."
        )
    })?;
    eprintln!(
        "product: belief worlds loaded: S1 {} rule {}, prior {} lists ({} dropped: unknown cards), \
         {:.1}s/world, stop-first-fail {}, search budget {}",
        s1_path.display(),
        s1.rule.len(),
        prior.decks.len(),
        prior.dropped.len(),
        timeout,
        stop_first_fail,
        if budget_s > 0.0 { format!("{budget_s:.0}s/turn") } else { "unbounded".to_string() },
    );
    Ok(ProductBelief { s1, prior, worlds, timeout, stop_first_fail, budget_s })
}

/// Without the `belief` feature the loader still exists (server.rs is shared), and it says how to build it.
#[cfg(not(feature = "belief"))]
#[allow(clippy::too_many_arguments)]
pub fn load_product_belief(
    _cards: &BTreeMap<u32, CardData>,
    _scripts: &BTreeMap<String, ScriptRef>,
    _root: &Path,
    _s1_table: Option<&Path>,
    _prior_spec: Option<&str>,
    _timeout: f64,
    _stop_first_fail: bool,
    _budget_s: f64,
) -> Result<ProductBelief, String> {
    Err(belief_refusal())
}

/// What starting a product worker needs beyond the duel itself. The worker refuses without `belief`: there is no
/// silent fallback to the old search.
pub struct ProductStart {
    pub search: Pooled,
    pub replay_threads: usize,
    /// Product-space choices replayed verbatim (undo / what-if), with their `(actor, options)`.
    pub prefix: Vec<i32>,
    pub prefix_decisions: Vec<(i32, usize)>,
    pub session: Option<Arc<ProductControl>>,
    /// The bot's own decklist in `.ydk` order (the belief seat stream's `init`; never the shuffled config).
    pub own_deck: (Vec<u32>, Vec<u32>),
    /// Deck names the prior may never pick (the opponent's deck, by name only).
    pub prior_exclude: HashSet<String>,
    /// Lists the prior may never pick (the human's own main+extra; exact or >= 90 % near-duplicate).
    pub prior_exclude_lists: Vec<Vec<u32>>,
    /// The product's belief search. `None` is refused: it would be the old leaking search.
    pub belief: Option<Arc<ProductBelief>>,
}

/// The product's `PlayParams`, `product_host`'s `begin`: S1 trigger, honest rule, MyCard prior, belief-adopt from
/// the seat stream, and the BOT's own decklist for both seats. The human's true list never appears here: the seat
/// stream's `init` reads `own_decks` and every world's opponent list comes from `opp_prior`.
pub fn product_params(
    belief: &ProductBelief,
    bot_seat: i32,
    game_seed: u64,
    own_deck: (Vec<u32>, Vec<u32>),
    prior_exclude: HashSet<String>,
    prior_exclude_lists: Vec<Vec<u32>>,
    search_threads: usize,
) -> PlayParams {
    let mut params = PlayParams::product(bot_seat, game_seed);
    params.search_threads = search_threads;
    params.s1 = Some(belief.s1.clone());
    params.ho = Some(HonestRule::default());
    params.opp_prior = Some(belief.prior.clone());
    params.prior_exclude = prior_exclude;
    params.prior_exclude_lists = prior_exclude_lists;
    params.belief = Some(BeliefParams {
        stream: "seat".into(),
        timeout: belief.timeout,
        stop_first_fail: belief.stop_first_fail,
    });
    params.own_decks = Some([own_deck.clone(), own_deck]);
    params
}

#[derive(Default)]
pub struct Share {
    decisions: Mutex<Vec<(i32, usize)>>,
    cond: Condvar,
    error: Mutex<Option<String>>,
    finished: AtomicBool,
}

impl Share {
    fn push_decision(&self, actor: i32, n: usize) {
        self.decisions.lock().unwrap().push((actor, n));
        self.cond.notify_all();
    }

    fn set_error(&self, e: String) {
        *self.error.lock().unwrap() = Some(e);
        self.finished.store(true, Ordering::SeqCst);
        self.cond.notify_all();
    }

    fn set_finished(&self) {
        self.finished.store(true, Ordering::SeqCst);
        self.cond.notify_all();
    }

    fn error(&self) -> Option<String> {
        self.error.lock().unwrap().clone()
    }

    pub fn finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }
}

/// The host-side handle of one duel's product worker.
pub struct ProductDriver {
    human_tx: mpsc::Sender<i32>,
    bot_rx: mpsc::Receiver<i32>,
    pub share: Arc<Share>,
    pub control: Arc<ProductControl>,
    join: Option<JoinHandle<Result<GameResult, String>>>,
    pub game_seed: u64,
    pub ws_seed: u64,
    pub replay_threads: usize,
    pub policy_sha256: String,
    pub value_sha256: String,
}

impl ProductDriver {
    /// Load the graphs and start the worker. Errors (missing/invalid ONNX files, the belief configuration) surface
    /// here, before any duel.
    ///
    /// `start.prefix` (product-space choices) is replayed verbatim, never searched (undo / what-if: Python
    /// `ProductDriver(prefix=..., prefix_decisions=...)`); `start.prefix_decisions` holds its `(actor, options)` per
    /// choice and pre-fills the lockstep log, so outer decision `k` keeps its index across the restart.
    pub fn start(
        engine: &'static Engine,
        config: &DuelConfig,
        bot_seat: i32,
        game_seed: u64,
        ws_seed: u64,
        start: ProductStart,
    ) -> Result<ProductDriver, String> {
        if start.replay_threads < 1 {
            return Err(format!("replay_threads must be >= 1, got {}", start.replay_threads));
        }
        let policy_sha256 = start.search.policy_sha256.clone();
        let value_sha256 = start.search.value_sha256.clone();
        let replay_threads = start.replay_threads;
        let (human_tx, human_rx) = mpsc::channel::<i32>();
        let (bot_tx, bot_rx) = mpsc::channel::<i32>();
        if start.prefix.len() != start.prefix_decisions.len() {
            return Err(format!(
                "prefix_decisions has {} entries for {} prefix choices",
                start.prefix_decisions.len(),
                start.prefix.len()
            ));
        }
        let share = Arc::new(Share::default());
        *share.decisions.lock().unwrap() = start.prefix_decisions.clone();
        let control = Arc::new(ProductControl { parent: start.session.clone(), ..Default::default() });
        let cfg = config.clone();
        let share_w = share.clone();
        let control_w = control.clone();
        let join = std::thread::Builder::new()
            .name("product-search".into())
            .spawn(move || {
                run_worker(engine, cfg, bot_seat, game_seed, ws_seed, start, human_rx, bot_tx, share_w, control_w)
            })
            .map_err(|e| format!("could not start the product worker: {e}"))?;
        Ok(ProductDriver {
            human_tx,
            bot_rx,
            share,
            control,
            join: Some(join),
            game_seed,
            ws_seed,
            replay_threads,
            policy_sha256,
            value_sha256,
        })
    }

    /// The next bot choice (blocking, cancel-aware).
    pub fn next_bot(&self) -> Result<i32, String> {
        loop {
            if self.control.stopping() {
                return Err("product worker stopped".into());
            }
            if let Some(e) = self.share.error() {
                return Err(e);
            }
            match self.bot_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(c) => return Ok(c),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(self
                        .share
                        .error()
                        .unwrap_or_else(|| "product worker ended before its next decision".into()));
                }
            }
        }
    }

    /// Enqueue a human choice (host/product option index are the same at a multi-option decision).
    pub fn feed_human(&self, index: i32) -> Result<(), String> {
        self.human_tx.send(index).map_err(|_| "product worker is gone".to_string())
    }

    /// The worker's outer decision `k` must match the host's pre-step `(actor, options)`.
    pub fn check_decision(&self, k: usize, pre: (i32, usize)) -> Result<(), String> {
        let t0 = Instant::now();
        loop {
            if self.control.stopping() {
                return Err("product worker stopped".into());
            }
            if let Some(e) = self.share.error() {
                return Err(e);
            }
            {
                let d = self.share.decisions.lock().unwrap();
                if let Some(&(actor, n)) = d.get(k) {
                    if (actor, n) != pre {
                        return Err(format!(
                            "outer decision {k}: host (player={}, options={}) vs product (player={actor}, options={n})",
                            pre.0, pre.1
                        ));
                    }
                    return Ok(());
                }
            }
            if self.share.finished() {
                return Err(format!("product game ended before outer decision {k}"));
            }
            if t0.elapsed() > Duration::from_secs(600) {
                return Err(format!("timed out waiting for product outer decision {k}"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Stop the worker and join it (idempotent). Returns the worker's error, if any.
    pub fn close(&mut self) -> Option<String> {
        self.control.cancel.store(true, Ordering::SeqCst);
        let _ = self.human_tx.send(-1);
        let join = self.join.take()?;
        match join.join() {
            Ok(Ok(_)) => None,
            Ok(Err(e)) => Some(e),
            Err(_) => Some("product worker panicked".into()),
        }
    }
}

impl Drop for ProductDriver {
    fn drop(&mut self) {
        if let Some(e) = self.close() {
            if !self.control.stopping() {
                eprintln!("ALERT product: worker error on drop: {e}");
            }
        }
    }
}

struct WorkerNets {
    onnx: Pooled,
    human_rx: mpsc::Receiver<i32>,
    bot_tx: mpsc::Sender<i32>,
    share: Arc<Share>,
    control: Arc<ProductControl>,
}

impl WorkerNets {
    fn check(&self) -> Result<(), String> {
        if self.control.stopping() { Err("product worker stopped".into()) } else { Ok(()) }
    }
}

fn n_legal(obs: &Obs) -> usize {
    obs.action_mask.iter().filter(|&&x| x != 0).count()
}

impl Nets for WorkerNets {
    fn forward(&mut self, obs: &[&Obs]) -> Result<Vec<Vec<f32>>, String> {
        self.check()?;
        self.onnx.policy_logits(obs)
    }
    fn forward_threads(&mut self, obs: &[&Obs], threads: usize) -> Result<Vec<Vec<f32>>, String> {
        self.check()?;
        self.onnx.policy_logits_threads(obs, threads)
    }
    fn value(&mut self, obs: &[&Obs]) -> Result<Vec<f32>, String> {
        self.check()?;
        self.onnx.values(obs)
    }
}

impl PlayerNets for WorkerNets {
    fn human(&mut self, obs: &Obs) -> Result<i32, String> {
        let n = n_legal(obs);
        loop {
            self.check()?;
            match self.human_rx.recv_timeout(Duration::from_millis(50)) {
                Ok(-1) => return Err("product worker stopped".into()),
                Ok(i) => {
                    if i < 0 || i as usize >= n {
                        return Err(format!("human returned illegal index {i} of {n}"));
                    }
                    return Ok(i);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("product host went away".into())
                }
            }
        }
    }

    fn decision(&mut self, obs: &Obs, actor: i32) -> Result<(), String> {
        self.check()?;
        self.share.push_decision(actor, n_legal(obs));
        Ok(())
    }

    fn bot_choice(&mut self, _obs: &Obs, choice: i32) -> Result<(), String> {
        self.check()?;
        self.bot_tx.send(choice).map_err(|_| "product host went away".to_string())
    }
}

/// One product game on the worker's own env (`play::search_game_hooked`, the loop product_games runs) with the
/// app's per-turn search budget, `product_join`'s rule: past the turn's search time the policy's pick is played and
/// counted. Only the searching seat's decisions are charged; 0 = unbounded (the parity setting).
fn search_loop<'e, N: PlayerNets>(
    search: &mut WindowSearch<'e>,
    config: &DuelConfig,
    nets: &mut N,
    params: &PlayParams,
    budget_s: f64,
) -> Result<(GameResult, usize), String> {
    let budget = if budget_s > 0.0 { Some(budget_s) } else { None };
    let tries = search.samples.max(1) as f64;
    let (mut turn, mut turn_used0) = (-1i32, 0.0f64);
    let mut budget_fallbacks = 0usize;
    let res = play::search_game_hooked(search, config, nets, params, |res, me, turn_now| {
        let b = budget?;
        if me != params.s_seat {
            return None;
        }
        let used = res.det_s + res.search_s;
        if turn_now != turn {
            turn = turn_now;
            turn_used0 = used;
        }
        let left = b - (used - turn_used0);
        let mut p = params.clone();
        if left < MIN_SEARCH_S {
            p.conf_skip = 0.0; // never searches: the policy's argmax is played
            budget_fallbacks += 1;
            eprintln!(
                "product: budget fallback at decision {} turn {turn_now} ({:.1}s left of the turn's {b:.0}s search \
                 budget): playing the policy's pick",
                res.choices.len(),
                left.max(0.0),
            );
        } else if let Some(bp) = p.belief.as_mut() {
            // A bound the search itself enforces: worlds per try x tries must fit the remaining budget.
            bp.timeout = bp.timeout.min((left / tries).max(0.05));
        }
        Some(p)
    })?;
    Ok((res, budget_fallbacks))
}

/// Append one `"kind": "game"` line to `DECKLIGHT_PRODUCT_DUMP` (the app side of the `product_games` parity gate,
/// `scripts/app/product_games_compare.py --moves`).
fn dump_game(path: &Path, line: &serde_json::Value) {
    use std::io::Write;
    let opened = std::fs::OpenOptions::new().create(true).append(true).open(path);
    match opened {
        Ok(mut f) => {
            if writeln!(f, "{line}").is_err() {
                eprintln!("ALERT product: {}: could not write the game line", path.display());
            }
        }
        Err(e) => eprintln!("ALERT product: {}: {e}", path.display()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    engine: &'static Engine,
    config: DuelConfig,
    bot_seat: i32,
    game_seed: u64,
    ws_seed: u64,
    start: ProductStart,
    human_rx: mpsc::Receiver<i32>,
    bot_tx: mpsc::Sender<i32>,
    share: Arc<Share>,
    control: Arc<ProductControl>,
) -> Result<GameResult, String> {
    // No product worker without the belief configuration: the old search reads the human's true list, which is a
    // leak, so it is never a fallback.
    let belief = start.belief.ok_or_else(|| {
        if cfg!(feature = "belief") {
            "ALERT product: the product worker was started without its belief configuration (internal error); \
             no search was played"
                .to_string()
        } else {
            belief_refusal()
        }
    })?;
    let replay_threads = start.replay_threads;
    let mut nets = WorkerNets { onnx: start.search, human_rx, bot_tx, share: share.clone(), control };
    let mut search = WindowSearch::new(engine, 4, 1, 4, 1.0, 300, ws_seed, None, true);
    search.replay_threads = replay_threads;
    // The adopted belief worlds are Rust-core duels; the real duel stays on the app's C++ core (product_host).
    search.belief_engine = Some(belief.worlds);
    // DECKLIGHT_PLAY_PROF=1 aggregates WindowSearch's timing fields over the game (report-only, never a choice).
    if std::env::var_os("DECKLIGHT_PLAY_PROF").is_some() {
        search.prof = Some(decklight_search::window::Prof::default());
    }
    let mut params = product_params(
        &belief,
        bot_seat,
        game_seed,
        start.own_deck,
        start.prior_exclude,
        start.prior_exclude_lists,
        std::env::var("DECKLIGHT_SEARCH_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1),
    );
    params.prefix = start.prefix;
    // A panic in the search ends the game with an error the client shows, instead of a bot that never answers.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        search_loop(&mut search, &config, &mut nets, &params, belief.budget_s)
    }))
    .unwrap_or_else(|p| Err(format!("the bot stopped: {}", decklight_onnx::panic_text(&*p))));
    match &res {
        Ok((r, budget_fallbacks)) => {
            // One line per game for speed checks on devices (the app writes stderr to its log).
            let lat = &r.lat_search;
            if !lat.is_empty() {
                let mut s = lat.clone();
                s.sort_by(f64::total_cmp);
                let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
                let budget = if belief.budget_s > 0.0 {
                    format!("{:.0}s/turn", belief.budget_s)
                } else {
                    "unbounded".to_string()
                };
                eprintln!(
                    "product: decisions={} searched={} s1_skipped={} budget_fallbacks={} budget={budget} \
                     s/search mean={:.3} p50={:.3} p90={:.3} max={:.3} replay_threads={}",
                    r.choices.len(),
                    lat.len(),
                    r.n_s1_skipped,
                    budget_fallbacks,
                    lat.iter().sum::<f64>() / lat.len() as f64,
                    q(0.5),
                    q(0.9),
                    s[s.len() - 1],
                    replay_threads
                );
            }
            if let Some(p) = search.prof.as_ref() {
                eprintln!(
                    "product: prof replay={:.3} step={:.3} fwd={:.3} value={:.3} rollout={:.3} steps={} fwd_calls={} fwd_obs={} value_calls={} value_obs={}",
                    p.replay_s, p.step_s, p.fwd_s, p.value_s, p.rollout_s, p.steps, p.fwd_calls, p.fwd_obs,
                    p.value_calls, p.value_obs
                );
            }
            if let Some(path) = std::env::var_os("DECKLIGHT_PRODUCT_DUMP") {
                // Same keys `product_games` writes (wall-time fields excluded): `g` is the deal seed, so a harness
                // can run product_games with `--seed 0 --game-offset <seed>` and compare the two dumps.
                let line = serde_json::json!({
                    "kind": "game", "g": game_seed, "s_seat": bot_seat, "seed": game_seed,
                    "winner": r.winner, "truncated": r.truncated, "turns": r.turns,
                    "choices": r.choices, "actors": r.actors, "decision_turns": r.decision_turns,
                    "n_searched": r.n_searched, "n_override": r.n_override, "n_branches": r.n_branches,
                    "n_capped": r.n_capped, "det_proposals": r.det_proposals, "det_accepted": r.det_accepted,
                    "det_fallbacks": r.det_fallbacks, "det_skipped": r.det_skipped,
                    "n_s1_skipped": r.n_s1_skipped, "search_cut": r.search_cut,
                    "budget_fallbacks": budget_fallbacks,
                });
                dump_game(Path::new(&path), &line);
            }
            share.set_finished();
        }
        Err(e) => share.set_error(e.clone()),
    }
    res.map(|(r, _)| r)
}

// ---------------------------------------------------------------- win chance calibration (port of decklight.eval.winchance)

/// The first `[...]` after `text`, as f64s parsed by Rust (correctly rounded), plus the remaining text.
fn parse_number_array(text: &str) -> Result<(Vec<f64>, &str), String> {
    let lo = text.find('[').ok_or_else(|| "winchance map: missing [".to_string())?;
    let hi = text[lo..].find(']').ok_or_else(|| "winchance map: missing ]".to_string())? + lo;
    let body = &text[lo + 1..hi];
    let mut out = Vec::new();
    for part in body.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<f64>().map_err(|e| format!("winchance map: {p:?}: {e}"))?);
    }
    Ok((out, &text[hi + 1..]))
}

/// `CalibMap`: one piecewise-linear knot map per turn bucket, flat extrapolation, clipped to [P_LO, P_HI].
#[derive(Clone)]
pub struct WcMap {
    knots: [(Vec<f64>, Vec<f64>); 3],
}

pub const P_LO: f64 = 0.03;
pub const P_HI: f64 = 0.97;

impl WcMap {
    pub fn load(path: &Path) -> Result<WcMap, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // Parse the decimal strings ourselves: serde_json's fast float path can be one ulp off
        // (`0.9127155172413793` -> ...92), and the map is compared bit-for-bit with numpy.interp.
        let start = text.find("\"knots\"").ok_or_else(|| "winchance map: no map.knots".to_string())?;
        let mut rest = &text[start..];
        let mut out: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        for _ in 0..3 {
            let xi = rest.find("\"x\"").ok_or_else(|| "winchance map: knots.x".to_string())?;
            let (xs, after_x) = parse_number_array(&rest[xi + 3..])?;
            let yi = after_x.find("\"y\"").ok_or_else(|| "winchance map: knots.y".to_string())?;
            let (ys, after_y) = parse_number_array(&after_x[yi + 3..])?;
            if xs.is_empty() || xs.len() != ys.len() {
                return Err("winchance map: bad knots".into());
            }
            if ys.windows(2).any(|w| w[1] < w[0]) {
                return Err("winchance map: non-monotone map".into());
            }
            out.push((xs, ys));
            rest = after_y;
        }
        let [a, b, c] = <[(Vec<f64>, Vec<f64>); 3]>::try_from(out)
            .map_err(|_| "winchance map: bucket count".to_string())?;
        Ok(WcMap { knots: [a, b, c] })
    }

    pub fn bucket_of(turn: i32) -> usize {
        if turn <= 2 {
            0
        } else if turn <= 4 {
            1
        } else {
            2
        }
    }

    /// `CalibMap.p`: raw value -> p_raw, then the turn bucket's map.
    pub fn p(&self, v: f64, turn: i32) -> f64 {
        let p_raw = (v + 1.0) / 2.0;
        let (xs, ys) = &self.knots[Self::bucket_of(turn)];
        interp(p_raw, xs, ys).clamp(P_LO, P_HI)
    }
}

/// `numpy.interp` for one point: linear between knots, flat extrapolation outside.
fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let hi = xs.partition_point(|&v| v <= x);
    let lo = hi - 1;
    let dx = xs[hi] - xs[lo];
    if dx == 0.0 {
        ys[hi]
    } else {
        // numpy.interp's exact operation order: slope * (x - x_lo) + y_lo.
        let slope = (ys[hi] - ys[lo]) / dx;
        slope * (x - xs[lo]) + ys[lo]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use decklight_onnx::NetsPool;

    #[test]
    fn bucket_edges_match_python() {
        assert_eq!(WcMap::bucket_of(1), 0);
        assert_eq!(WcMap::bucket_of(2), 0);
        assert_eq!(WcMap::bucket_of(3), 1);
        assert_eq!(WcMap::bucket_of(4), 1);
        assert_eq!(WcMap::bucket_of(5), 2);
    }

    #[test]
    fn interp_matches_the_observed_point() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let m = WcMap::load(&root.join("src/decklight/web/winchance_calib.json")).unwrap();
        let (xs, ys) = &m.knots[1];
        assert_eq!(ys[32].to_bits(), 0x3fed34f72c234f73, "float parsed one ulp off");
        let x = 0.8197485208511353f64;
        let p = interp(x, xs, ys);
        assert_eq!(p.to_bits(), 0x3feb4cebe291253b);
    }

    #[test]
    fn interp_matches_numpy_examples() {
        let xs = [0.0, 0.5, 1.0];
        let ys = [0.1, 0.4, 0.9];
        assert!((interp(0.25, &xs, &ys) - 0.25).abs() < 1e-12);
        assert_eq!(interp(-1.0, &xs, &ys), 0.1);
        assert_eq!(interp(2.0, &xs, &ys), 0.9);
    }

    #[test]
    fn settling_advancing_gives_back_only_what_is_owed() {
        let c = ProductControl::default();
        c.advancing.store(2, Ordering::SeqCst);
        c.owed.store(1, Ordering::SeqCst);
        c.settle_advancing();
        assert_eq!(c.advancing.load(Ordering::SeqCst), 1);
        c.settle_advancing(); // nothing owed now: must not subtract again
        assert_eq!(c.advancing.load(Ordering::SeqCst), 1);
        c.owed.store(1, Ordering::SeqCst);
        c.settle_advancing();
        assert_eq!(c.advancing.load(Ordering::SeqCst), 0);
        c.settle_advancing(); // must not wrap around to usize::MAX
        assert_eq!(c.advancing.load(Ordering::SeqCst), 0);
    }

    #[cfg(feature = "belief")]
    fn threads_named(name: &str) -> usize {
        let mut n = 0;
        if let Ok(rd) = std::fs::read_dir("/proc/self/task") {
            for e in rd.flatten() {
                if let Ok(comm) = std::fs::read_to_string(e.path().join("comm")) {
                    if comm.trim() == name {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    #[test]
    fn cancel_joins_the_search_worker() {
        use decklight_cards::{build_engine, default_cdbs, index_scripts, load_cards, parse_ydk, shuffle_main};
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        if std::env::var("ORT_DYLIB_PATH").is_err() {
            let dylib = root.join(
                ".venv/lib/python3.14/site-packages/onnxruntime/capi/libonnxruntime.so.1.31.1",
            );
            if !dylib.is_file() {
                eprintln!("skip: no ONNX Runtime dylib (set ORT_DYLIB_PATH)");
                return;
            }
            // SAFETY: set before any ORT session is created (the only ORT user in these tests).
            unsafe { std::env::set_var("ORT_DYLIB_PATH", &dylib) };
        }
        let cards = load_cards(&default_cdbs(&root.join("third_party/BabelCDB"), &[])).unwrap();
        let index = index_scripts(&root.join("third_party/CardScripts"), &[]).expect("card scripts (dir or .pack) unreadable");
        let engine: &'static Engine = Box::leak(Box::new(build_engine(&cards, &index)));
        let read = |name: &str| {
            parse_ydk(&std::fs::read_to_string(root.join("decks/pool").join(name)).unwrap())
        };
        let (d0, d1) = (read("blue-eyes.ydk"), read("dark-magician.ydk"));
        let (mut main0, mut main1) = (d0.main.clone(), d1.main.clone());
        shuffle_main(&mut main0, 7600, 0);
        shuffle_main(&mut main1, 7600, 1);
        let cfg = DuelConfig {
            main0,
            extra0: d0.extra.clone(),
            main1,
            extra1: d1.extra.clone(),
            seed: 7600,
            ..DuelConfig::default()
        };
        // Without the product's belief search the worker must refuse (never the old Determinizer search).
        #[cfg(not(feature = "belief"))]
        {
            assert!(belief_ready().is_err(), "mode product must be refused without the belief feature");
            let mut driver = ProductDriver::start(
                engine,
                &cfg,
                0,
                7600,
                7600,
                ProductStart {
                    search: NetsPool::new(&root.join("data/cache/onnx/r1"), &root, 1).take().unwrap(),
                    replay_threads: 1,
                    prefix: Vec::new(),
                    prefix_decisions: Vec::new(),
                    session: None,
                    own_deck: (d0.main.clone(), d0.extra.clone()),
                    prior_exclude: HashSet::new(),
                    prior_exclude_lists: Vec::new(),
                    belief: None,
                },
            )
            .expect("the worker starts and refuses inside");
            let e = driver.close().expect("a product worker without the belief feature must not start");
            assert!(e.contains("--features belief"), "unclear refusal: {e}");
        }
        #[cfg(feature = "belief")]
        {
            let belief = Arc::new(
                load_product_belief(
                    &cards,
                    &index,
                    &root,
                    Some(&root.join("config/wsp/s1_lookup.json")),
                    Some("rust/crates/decklight-server/tests/fixtures/prior"),
                    2.0,
                    true,
                    0.0,
                )
                .expect("the repo's product configuration loads"),
            );
            let mut driver = ProductDriver::start(
                engine,
                &cfg,
                0,
                7600,
                7600,
                ProductStart {
                    search: NetsPool::new(&root.join("data/cache/onnx/r1"), &root, 1).take().unwrap(),
                    replay_threads: 1,
                    prefix: Vec::new(),
                    prefix_decisions: Vec::new(),
                    session: None,
                    own_deck: (d0.main.clone(), d0.extra.clone()),
                    prior_exclude: HashSet::new(),
                    prior_exclude_lists: Vec::new(),
                    belief: Some(belief),
                },
            )
            .unwrap();
            let t0 = Instant::now();
            while threads_named("product-search") == 0 && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(threads_named("product-search"), 1, "worker thread not running");
            std::thread::sleep(Duration::from_millis(200));
            driver.control.cancel.store(true, Ordering::SeqCst);
            let _ = driver.close();
            // `join` returned; /proc can list the exited task for a moment longer.
            let t1 = Instant::now();
            while threads_named("product-search") > 0 && t1.elapsed() < Duration::from_secs(5) {
                std::thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(threads_named("product-search"), 0, "worker thread leaked");
        }
    }

    /// The human's true list must never reach the search: the parameters carry the bot's own `.ydk` list in both
    /// seat slots (the seat stream's `init`) and draw the opponent from the prior. This fails if the code ever
    /// passes the duel config's opponent list.
    #[cfg(feature = "belief")]
    #[test]
    fn product_params_never_carry_the_human_list() {
        use decklight_cards::{default_cdbs, load_cards};
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let cards = load_cards(&default_cdbs(&root.join("third_party/BabelCDB"), &[])).unwrap();
        let scripts = decklight_cards::index_scripts(&root.join("third_party/CardScripts"), &[]).unwrap();
        let belief = load_product_belief(
            &cards,
            &scripts,
            &root,
            Some(&root.join("config/wsp/s1_lookup.json")),
            Some("rust/crates/decklight-server/tests/fixtures/prior"),
            2.0,
            true,
            0.0,
        )
        .unwrap();
        let bot = (vec![89631139u32, 89631139, 46986414], vec![23995346u32]);
        // A sentinel only the human could ever have: if it appears in own_decks, the true list leaked.
        let human_sentinel = 12345678u32;
        let human = (vec![human_sentinel, 89631139], vec![23995346u32]);
        let params = product_params(
            &belief,
            0,
            7600,
            bot.clone(),
            HashSet::new(),
            vec![human.0.clone(), human.1.clone()],
            1,
        );
        let own = params.own_decks.as_ref().expect("the belief path needs own_decks");
        for seat in own {
            assert!(!seat.0.contains(&human_sentinel), "the human's list reached own_decks");
            assert_eq!(seat, &bot, "own_decks must be the bot's own .ydk list");
        }
        assert!(params.opp_prior.is_some(), "the opponent must come from the prior");
        assert_eq!(
            params.prior_exclude_lists,
            vec![human.0.clone(), human.1],
            "the human's own list is excluded from every prior pick (A-M6)"
        );
        assert_eq!(
            params.belief.as_ref().map(|b| b.stream.as_str()),
            Some("seat"),
            "the worlds must come from the seat stream"
        );
        assert!(params.s1.is_some(), "the product's S1 trigger must be set");
        assert!(params.ho.is_some(), "the product's honest rule must be set");
    }

    #[test]
    fn missing_onnx_files_are_a_clear_error() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let engine: &'static Engine = Box::leak(Box::new(Engine::new()));
        let _ = engine;
        let e = match NetsPool::new(&root.join("data/cache/onnx/definitely-missing"), &root, 1).take() {
            Ok(_) => panic!("missing ONNX files must fail"),
            Err(e) => e,
        };
        assert!(e.contains("manifest") || e.contains("No such file"), "unclear error: {e}");
    }

    #[test]
    fn loads_the_committed_map() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let m = WcMap::load(&root.join("src/decklight/web/winchance_calib.json")).unwrap();
        let p = m.p(0.0, 1);
        assert!((P_LO..=P_HI).contains(&p));
    }
}
