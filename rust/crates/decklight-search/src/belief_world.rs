//! Port of `decklight.search.belief_world.BeliefWorldSource` (wsp adopt path, `stream="seat"`).
//!
//! The product's world source reconstructs both decklists and their orders from the searcher's own
//! observation stream (`stream="seat"`: one seat's filtered messages + its own responses), asks tsoj's
//! belief replay (inside `libocgcore_rs.so`) for the duel it built, and adopts that duel as an env at
//! the live decision. This module reproduces the Python oracle's order of operations and RNG use so
//! the Rust bot gets the same worlds:
//!
//! 1. `SeatStream` replays the true game incrementally on an env of the *reality's* core (same config,
//!    same choice prefix) and keeps the viewer's filtered messages and its own responses in arrival
//!    order — the `events` list `OCG_ExtBeliefSeatItems` turns into `items` (exactly what the Python
//!    `SeatStream` does with a Python `Duel`). `init` is the seat's own knowledge only. The request says
//!    which core's byte formats the stream carries (`core`), so a C++ reality's standard messages are
//!    read by the same `seat_items`.
//! 2. `_completion`: the opponent's list from `DeckPrior::pick`, conditioned on the opponent cards the
//!    viewer knows of (seen cardids + public board) plus the floating codes, with the source's `rng`.
//! 3. The adopt request (`mode/viewer/items/init/cut/completion/timeout_s/rehydrate/core`) goes to
//!    `OCG_ExtBeliefAdopt`; its `handle`/`pending` are adopted through `ygo_env_adopt_book` with the
//!    live env's serialized `viewer_book`. The worlds are always Rust-core duels (`on_core`): with
//!    `--reality cpp` the real duel runs on the C++ core and only the worlds are Rust, as in Python.
//! 4. The adopted world must have the viewer's public root observation (`root_obs_equal_public`); the
//!    counters (`proposals`, `accepted`, `early_stops`, reasons) match the Python source's.
//!
//! `WORLD_SEQ` inside `belief.rs` gives every proposal its own hidden fill; exact parity with Python
//! is possible only if both processes call the reconstruction in the same order (same decisions, same
//! tries, same stop-first-fail) from a fresh process. The parity test does exactly that.
//!
//! The reconstruction's entry points are looked up in `libocgcore_rs.so` (which the Rust-core env
//! library links) and are never linked into this binary.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use decklight_core::messages;
use decklight_edopro::filter::filtered_message;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ygoenv_sys::{Abi, DebugCard, DuelConfig, Env, Engine, Obs};

use crate::deck_prior::DeckPrior;
use crate::pyrandom::Random;

/// The belief replay's own core seed (Python `belief_world.CORE_SEED`): every world uses it.
pub const CORE_SEED: [u64; 4] = [0x1234, 0x5678, 0x9ABC, 0xDEF0];

const _HAND: u32 = 0x2;
const _MZONE: u32 = 0x4;
const _SZONE: u32 = 0x8;
const _GRAVE: u32 = 0x10;
const _REMOVED: u32 = 0x20;
const _EXTRA: u32 = 0x40;
const _POS_FACEUP: u32 = 0x5;

/// Columns of an option row that describe what the option *means* (Python `determinize._CMP_COLS`).
const CMP_COLS: [usize; 8] = [0, 2, 3, 4, 5, 6, 7, 8];

// ---------------------------------------------------------------- hashing (the parity gate)

/// SHA-256 of a JSON value with one canonical, cross-language encoding (worlds request, init, items).
pub fn value_sha(v: &Value) -> [u8; 32] {
    let mut h = Sha256::new();
    hash_value(&mut h, v);
    h.finalize().into()
}

fn hash_value(h: &mut Sha256, v: &Value) {
    match v {
        Value::Null => h.update(b"n"),
        Value::Bool(b) => {
            h.update(b"b");
            h.update([u8::from(*b)]);
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                h.update(b"i");
                h.update(i.to_string().as_bytes());
            } else if let Some(u) = n.as_u64() {
                h.update(b"i");
                h.update(u.to_string().as_bytes());
            } else if let Some(f) = n.as_f64() {
                h.update(b"f");
                h.update(f.to_bits().to_le_bytes());
            } else {
                h.update(b"x");
            }
        }
        Value::String(s) => {
            h.update(b"s");
            h.update((s.len() as u32).to_le_bytes());
            h.update(s.as_bytes());
        }
        Value::Array(a) => {
            h.update(b"[");
            h.update((a.len() as u32).to_le_bytes());
            for x in a {
                hash_value(h, x);
            }
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            h.update(b"{");
            h.update((keys.len() as u32).to_le_bytes());
            for k in keys {
                h.update((k.len() as u32).to_le_bytes());
                h.update(k.as_bytes());
                hash_value(h, &o[k]);
            }
        }
    }
}

/// SHA-256 of the public observation arrays (same field order and widths as the Python dump's
/// `obs_public_sha`): the history windows and `priv_code` are private and skipped.
pub fn obs_public_sha(o: &Obs) -> [u8; 32] {
    let mut h = Sha256::new();
    for x in &o.cards {
        h.update(x.to_le_bytes());
    }
    h.update(o.card_mask);
    h.update(o.card_known);
    for x in &o.known_code {
        h.update(x.to_le_bytes());
    }
    for x in &o.global {
        h.update(x.to_le_bytes());
    }
    for x in &o.chain {
        h.update(x.to_le_bytes());
    }
    h.update(o.chain_mask);
    for x in &o.actions {
        h.update(x.to_le_bytes());
    }
    h.update(o.action_mask);
    for x in &o.obs_history {
        h.update(x.to_le_bytes());
    }
    h.update(o.obs_history_mask);
    h.finalize().into()
}

fn cmp_actions_equal(a: &Obs, b: &Obs) -> bool {
    for row in 0..a.actions.len() / 10 {
        for &c in &CMP_COLS {
            if a.actions[row * 10 + c] != b.actions[row * 10 + c] {
                return false;
            }
        }
    }
    true
}

/// `determinize.root_obs_equal_public`: what the viewer can observe (no history windows, no `priv_code`).
pub fn root_obs_equal_public(a: Option<&Obs>, b: Option<&Obs>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.cards == b.cards
                && a.card_mask == b.card_mask
                && a.card_known == b.card_known
                && a.known_code == b.known_code
                && a.global == b.global
                && a.chain == b.chain
                && a.chain_mask == b.chain_mask
                && cmp_actions_equal(a, b)
                && a.action_mask == b.action_mask
                && a.obs_history == b.obs_history
                && a.obs_history_mask == b.obs_history_mask
        }
        _ => false,
    }
}

/// `determinize.root_obs_equal_public_unordered`: the public root observation with `actions` as a multiset
/// keyed by the option's observable identity (the `CMP_COLS` meaning columns). Returns a seat->world index map
/// (`None` when not equal); identical lists give the identity map. Two options with the same key are
/// interchangeable and are mapped in order. Python: the same function in `determinize.py`.
pub fn root_obs_equal_public_unordered(a: Option<&Obs>, b: Option<&Obs>) -> Option<Vec<usize>> {
    let (Some(a), Some(b)) = (a, b) else {
        return if a.is_none() && b.is_none() { Some(Vec::new()) } else { None };
    };
    if a.cards != b.cards
        || a.card_mask != b.card_mask
        || a.card_known != b.card_known
        || a.known_code != b.known_code
        || a.global != b.global
        || a.chain != b.chain
        || a.chain_mask != b.chain_mask
        || a.action_mask != b.action_mask
        || a.obs_history != b.obs_history
        || a.obs_history_mask != b.obs_history_mask
    {
        return None;
    }
    root_obs_equal_public_actions(a, b)
}

/// The option-list half of the root check: the same multiset of option identities (the `CMP_COLS` meaning
/// columns, which leave out the card-table row and the step), with the seat->world index map. `None` when the
/// lists differ. Shared by `root_obs_equal_public_unordered` (the env-backed path) and the stream reality's
/// `root_obs_equal_stream`.
pub fn root_obs_equal_public_actions(a: &Obs, b: &Obs) -> Option<Vec<usize>> {
    let rows = a.actions.len() / 10;
    if b.actions.len() / 10 != rows || a.action_mask.len() != rows || b.action_mask.len() != rows {
        return None;
    }
    let key = |o: &Obs, i: usize| -> Vec<i32> { CMP_COLS.iter().map(|&c| o.actions[i * 10 + c]).collect() };
    let mut world_by_key: HashMap<Vec<i32>, std::collections::VecDeque<usize>> = HashMap::new();
    for j in 0..rows {
        if b.action_mask[j] != 0 {
            world_by_key.entry(key(b, j)).or_default().push_back(j);
        }
    }
    let mut out: Vec<usize> = (0..rows).collect();
    for i in 0..rows {
        if a.action_mask[i] == 0 {
            // Padding rows are compared exactly, as in the old all-rows check.
            if key(a, i) != key(b, i) {
                return None;
            }
            continue;
        }
        out[i] = world_by_key.get_mut(&key(a, i))?.pop_front()?;
    }
    if world_by_key.values().any(|q| !q.is_empty()) {
        return None;
    }
    Some(out)
}

/// `determinize._is_public` (mirror of `Board::is_public`).
fn is_public(loc: u32, pos: u32, is_pub: bool) -> bool {
    if loc == _GRAVE {
        return true;
    }
    if is_pub {
        return true;
    }
    if loc == _HAND {
        return false;
    }
    (pos & _POS_FACEUP) != 0
}

// ---------------------------------------------------------------- libocgcore_rs.so (belief entry points)

/// The in-process belief reconstruction's C entry points (exported by `libocgcore_rs.so`).
pub struct BeliefLib {
    _lib: libloading::Library,
    adopt: unsafe extern "C" fn(*const u8, usize) -> *mut c_char,
    seat_items: unsafe extern "C" fn(*const u8, usize) -> *mut c_char,
    free_str: unsafe extern "C" fn(*mut c_char),
    free_duel: unsafe extern "C" fn(*mut c_void),
}

static BELIEF: OnceLock<Result<BeliefLib, String>> = OnceLock::new();

/// The repository root for the defaults: `YGO_ZERO_ROOT`, the nearest ancestor of the executable's directory or the
/// working directory that has `third_party/BabelCDB/cards.cdb`. No compile-time path: the APK library and
/// `decklight-serve` must not bake the builder's checkout (plan §1.4, §4.6). The core comes from
/// `$YGO_OCGCORE_RS` and the card data from `$YGO_ROOT` when they are set (the app sets both).
fn repo_root() -> PathBuf {
    if let Some(r) = std::env::var_os("YGO_ZERO_ROOT")
        && !r.is_empty()
    {
        return PathBuf::from(r);
    }
    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        starts.push(dir.to_path_buf());
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    for start in starts {
        for dir in start.ancestors() {
            if dir.join("third_party/BabelCDB/cards.cdb").is_file() {
                return dir.to_path_buf();
            }
        }
    }
    // Last resort: the working directory; the caller's error names the missing file and the env override.
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

/// `$YGO_OCGCORE_RS`, else this checkout's `build/rust/libocgcore_rs.so`.
fn ogcore_path() -> PathBuf {
    match std::env::var_os("YGO_OCGCORE_RS") {
        Some(p) => PathBuf::from(p),
        None => repo_root().join("build/rust/libocgcore_rs.so"),
    }
}

/// The card-data root tsoj's code reads (`$YGO_ROOT/external/{BabelCDB,CardScripts}`), created under
/// `build/` once (Python `belief_world.belief_root`). Must run before the first reconstruction call.
fn ensure_belief_root() -> Result<PathBuf, String> {
    let repo = repo_root();
    let root = match std::env::var_os("YGO_ROOT") {
        Some(p) => PathBuf::from(p),
        None => repo.join("build/belief/ygo_root"),
    };
    let ext = root.join("external");
    std::fs::create_dir_all(&ext).map_err(|e| format!("belief root {}: {e}", ext.display()))?;
    for (name, target) in [
        ("BabelCDB", repo.join("third_party/BabelCDB")),
        ("CardScripts", repo.join("third_party/CardScripts")),
    ] {
        let link = ext.join(name);
        if !link.exists() {
            std::os::unix::fs::symlink(&target, &link)
                .map_err(|e| format!("belief root: symlink {} -> {}: {e}", link.display(), target.display()))?;
        }
    }
    let lua = repo.join("third_party/tsoj-belief/lua_fixes");
    let lua_link = root.join("lua_fixes");
    if lua.exists() && !lua_link.exists() {
        std::os::unix::fs::symlink(&lua, &lua_link)
            .map_err(|e| format!("belief root: symlink {} -> {}: {e}", lua_link.display(), lua.display()))?;
    }
    if !lua_link.exists() {
        return Err(format!(
            "belief_adopt: no lua_fixes under {} (third_party/tsoj-belief/lua_fixes)",
            root.display()
        ));
    }
    if !ext.join("BabelCDB").exists() {
        return Err(format!("belief_adopt: no card database under {} (set YGO_ROOT)", ext.display()));
    }
    // SAFETY: the caller runs before the first reconstruction (and before any worker thread); the
    // reconstruction's `ygo_arbiter::init` reads this once per process.
    unsafe { std::env::set_var("YGO_ROOT", &root) };
    Ok(root)
}

impl BeliefLib {
    /// dlopen `libocgcore_rs.so` (or `$YGO_OCGCORE_RS`) and resolve the four belief symbols.
    pub fn open() -> Result<BeliefLib, String> {
        ensure_belief_root()?;
        let path = ogcore_path();
        if !path.is_file() {
            return Err(format!(
                "belief worlds: {} is missing (build it with scripts/dev/build_rust_core.sh, or set YGO_OCGCORE_RS)",
                path.display()
            ));
        }
        let path = std::fs::canonicalize(&path).unwrap_or(path);
        // SAFETY: dlopen runs the library's initialisers; this is the .so the Rust-core env library links.
        let lib = unsafe { libloading::Library::new(&path) }
            .map_err(|e| format!("belief worlds: dlopen {}: {e}", path.display()))?;
        unsafe {
            let adopt = *lib
                .get(b"OCG_ExtBeliefAdopt\0")
                .map_err(|e| format!("belief worlds: {}: OCG_ExtBeliefAdopt: {e}", path.display()))?;
            let seat_items = *lib
                .get(b"OCG_ExtBeliefSeatItems\0")
                .map_err(|e| format!("belief worlds: {}: OCG_ExtBeliefSeatItems: {e}", path.display()))?;
            let free_str = *lib
                .get(b"OCG_ExtBeliefFreeStr\0")
                .map_err(|e| format!("belief worlds: {}: OCG_ExtBeliefFreeStr: {e}", path.display()))?;
            let free_duel = *lib
                .get(b"OCG_ExtBeliefFreeDuel\0")
                .map_err(|e| format!("belief worlds: {}: OCG_ExtBeliefFreeDuel: {e}", path.display()))?;
            Ok(BeliefLib { _lib: lib, adopt, seat_items, free_str, free_duel })
        }
    }

    fn take_string(&self, p: *mut c_char) -> Result<String, String> {
        if p.is_null() {
            return Err("belief reconstruction returned no string".into());
        }
        // SAFETY: every `OCG_ExtBelief*` returns a NUL-terminated C string owned by us.
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        unsafe { (self.free_str)(p) };
        Ok(s)
    }

    fn call(&self, f: unsafe extern "C" fn(*const u8, usize) -> *mut c_char, req: &Value) -> Result<Value, String> {
        let bytes = serde_json::to_vec(req).map_err(|e| format!("belief request: {e}"))?;
        let p = unsafe { f(bytes.as_ptr(), bytes.len()) };
        let text = self.take_string(p)?;
        serde_json::from_str(&text).map_err(|e| format!("belief reply is not JSON: {e}: {text}"))
    }

    /// `BeliefAdopt.world(req)`: the reconstruction and the duel it built.
    pub fn adopt(&self, req: &Value) -> Result<Value, String> {
        self.call(self.adopt, req)
    }

    /// `BeliefAdopt.seat_items({"viewer", "events"})`: the viewer's `items` from its seat stream.
    pub fn seat_items(&self, req: &Value) -> Result<Value, String> {
        self.call(self.seat_items, req)
    }

    /// Drop a reconstructed duel no env took (adoption failed).
    pub fn free_duel(&self, handle: u64) {
        if handle == 0 {
            return;
        }
        unsafe { (self.free_duel)(handle as usize as *mut c_void) };
    }
}

/// The process's belief library (loaded once; fails loud with the path and symbol).
pub fn belief_lib() -> Result<&'static BeliefLib, String> {
    match BELIEF.get_or_init(BeliefLib::open) {
        Ok(l) => Ok(l),
        Err(e) => Err(e.clone()),
    }
}

// ---------------------------------------------------------------- seat stream

fn to_hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &c in b {
        s.push(H[(c >> 4) as usize] as char);
        s.push(H[(c & 15) as usize] as char);
    }
    s
}

/// The Python `edopro.filter.filtered_message` for `viewer`: the shared Rust filter, which carries
/// every branch of the Python oracle (differential gate `tests/filter_parity.rs`).
fn seat_filtered(raw: &[u8], viewer: u8) -> Result<Option<Vec<u8>>, String> {
    filtered_message(raw, viewer)
}

/// One seat's stream of a live game, replayed incrementally on the reality's core (`belief_world.SeatStream`).
///
/// Holds an env of the true game (same config) on the core the real env runs (`engine`), and feeds it the
/// live env's own choice prefix; keeps what `viewer`'s seat receives: every raw core message
/// `seat_filtered` passes to it as `{"msg": hex}`, and its own responses as `{"response": hex}`, in
/// arrival order.
pub struct SeatStream<'e> {
    viewer: u8,
    init: Value,
    env: Env<'e>,
    events: Vec<Value>,
    trace_seen: usize,
    prompts_seen: usize,
    /// The prompt this stream last stopped at (the live decision): its own response is appended on
    /// the next `advance`, before that step's new messages (Python `SeatStream.advance`).
    pending_prompt: Option<(usize, bool)>,
}

impl<'e> SeatStream<'e> {
    /// `SeatStream(engine, config, viewer, core)`: a fresh replay of the true game at its start.
    ///
    /// `own_main`/`own_extra` are the viewer's decklist in its `.ydk` order (Python uses
    /// `config.deck0.main`; the core-order lists are the shuffled `DuelConfig` ones).
    pub fn new(
        engine: &'e Engine,
        config: &DuelConfig,
        viewer: u8,
        own_main: &[u32],
        own_extra: &[u32],
        auto_single: bool,
    ) -> Result<SeatStream<'e>, String> {
        let mut env = Env::new(engine, config, auto_single)?;
        env.set_record_trace(true);
        let mut obs = Obs::zeroed();
        let _ = env.reset(&mut obs)?;
        let table = env.cards();
        let init = seat_init(viewer, own_main, own_extra, config, &table);
        Ok(SeatStream { viewer, init, env, events: Vec::new(), trace_seen: 0, prompts_seen: 0, pending_prompt: None })
    }

    /// `SeatStream.init`: tsoj's `InitInfo` from this seat's own knowledge only.
    pub fn init(&self) -> &Value {
        &self.init
    }

    /// Every core message this seat's stream has produced so far (the `{"msg"}` events, in order, as the
    /// lowercase hex the requests carry; the seat's own `{"response"}` events are left out). A host compares
    /// this against the bytes it actually sent the seat: the stream must be the room's, never the duel's.
    pub fn msg_hexes(&self) -> Vec<&str> {
        self.events.iter().filter_map(|e| e.get("msg").and_then(Value::as_str)).collect()
    }

    /// `SeatStream.advance(env)`: bring the replay to `env`'s live decision; return the seat's stream so far.
    pub fn advance(&mut self, live: &Env<'_>) -> Result<&[Value], String> {
        let want = live.choices();
        let mut obs = Obs::zeroed();
        while self.env.choices().len() < want.len() {
            let i = self.env.choices().len();
            if !self.env.step(want[i], &mut obs)? {
                return Err(format!(
                    "seat stream: the replay ended at choice {i}, the env answered {}",
                    want.len()
                ));
            }
        }
        if self.env.choices() != want {
            return Err("seat stream: the replay and the env answered different choices".into());
        }
        // In step at the live decision: same pending message type and player (the Python check).
        let (a, b) = (self.env.decision(), live.decision());
        if a.is_none() != b.is_none() {
            return Err("seat stream out of step: one replay is pending, the other over (different duels)".into());
        }
        if let (Some(a), Some(b)) = (&a, &b) {
            if a.msg_type != b.msg_type || a.player != b.player {
                return Err(format!(
                    "seat stream out of step: replay awaits message {} for player {}, the env {} for player {}",
                    a.msg_type, a.player, b.msg_type, b.player
                ));
            }
        } else {
            return Ok(&self.events);
        }
        // The last decision's own response is now in the replay: append it before this step's messages.
        // A second call at the same decision (another `sample_many`) has no response yet: keep it pending.
        if let Some((idx, is_viewer)) = self.pending_prompt.take() {
            if idx >= self.env.num_responses() {
                self.pending_prompt = Some((idx, is_viewer));
                return Ok(&self.events);
            }
            if is_viewer {
                let resp = self.env.response(idx);
                self.events.push(json!({"response": to_hex(&resp)}));
            }
        }
        let n = self.env.trace_len();
        let mut i = self.trace_seen;
        while i < n {
            let raw = self.env.trace_msg(i);
            i += 1;
            if let Some(m) = seat_filtered(&raw, self.viewer)? {
                self.events.push(json!({"msg": to_hex(&m)}));
            }
            let t = raw.first().copied().unwrap_or(0) as u32;
            if messages::is_select_type(t) {
                let idx = self.prompts_seen;
                self.prompts_seen += 1;
                let answered = self.env.num_responses();
                if idx < answered {
                    if raw.get(1).copied() == Some(self.viewer) {
                        let resp = self.env.response(idx);
                        self.events.push(json!({"response": to_hex(&resp)}));
                    }
                } else {
                    // The decision's own prompt: its response is not in the stream yet.
                    self.pending_prompt = Some((idx, raw.get(1).copied() == Some(self.viewer)));
                    self.trace_seen = i;
                    return Ok(&self.events);
                }
            }
        }
        self.trace_seen = i;
        Ok(&self.events)
    }
}

fn seat_init(viewer: u8, own_main: &[u32], own_extra: &[u32], config: &DuelConfig, table: &[DebugCard]) -> Value {
    let me = viewer as u32;
    let extra_order: Vec<u32> =
        table.iter().filter(|c| c.controller == me && c.location == _EXTRA).map(|c| c.code).collect();
    // The opponent's pile sizes are public at the start and are the full lists (the Python
    // `SeatStream` queries them after `OCG_StartDuel`, before the opening draw is processed).
    let (opp_main, opp_extra) = if me == 0 {
        (config.main1.len(), config.extra1.len())
    } else {
        (config.main0.len(), config.extra0.len())
    };
    json!({
        "player": viewer,
        "deck": {"name": "", "main": own_main, "extra": own_extra},
        "extra_order": extra_order,
        "opponent_deck_size": opp_main,
        "opponent_extra_size": opp_extra,
        "config": {
            "flags": config.flags,
            "start_lp": config.lp,
            "start_hand": config.hand,
            "draw_per_turn": config.draw,
        },
    })
}

// ---------------------------------------------------------------- the world source

/// One proposal's adopt call, as the parity test compares it.
#[derive(Clone, Debug)]
pub struct CallInfo {
    pub request_sha: [u8; 32],
    pub items_sha: [u8; 32],
    pub init_sha: [u8; 32],
    pub completion: (Vec<u32>, Vec<u32>),
    pub init: Value,
    /// The reconstruction said yes (`ok`).
    pub ok: bool,
    pub error: String,
    /// The reconstruction's `stage` on failure (e.g. "replay").
    pub stage: String,
    /// A world was adopted and passed the public root-obs check.
    pub world: bool,
    /// Why no world: `adopt` (reconstruction said no), `replay_error`, `obs_mismatch`.
    pub reason: Option<String>,
    pub book_sha: Option<[u8; 32]>,
    pub obs_sha: Option<[u8; 32]>,
}

/// One adopted world, shaped as `Determinizer.sample_many`'s `(config, resolved, env)`.
pub struct AdoptedWorld<'e> {
    pub cfg: DuelConfig,
    pub resolved: Vec<i32>,
    pub env: Env<'e>,
    /// Seat option index -> world option index (`root_obs_equal_public_unordered`); empty = identity.
    pub map: Vec<usize>,
}

/// Where the searcher's reality is: a local env (self-play, or a host that owns the duel) or a joined room's
/// stream alone (the shared-engine plan step 4 B2).
///
/// `Env` is the original path, unchanged: `SeatStream` replays the true duel on the reality's core, the honest
/// tracker reads the live env's card table, and the adopted worlds take the live env's serialized
/// `viewer_book`. `Stream` has no env at all: the events are the received bytes, the book is encoded from the
/// seat's own observable history and hand memory (`stream_reality::LiveStream`), and the adoption check
/// compares the world with the seat's stream observation on the columns the stream can carry
/// (`stream_reality::root_obs_equal_stream`).
pub enum Live<'a, 'e, 'l> {
    /// A local env: the seat stream is its replay, the book and the known codes come from it.
    Env { live: &'a Env<'l>, seat: &'a mut SeatStream<'e> },
    /// A joined room: the seat's received stream (`product_join`).
    Stream { live: &'a mut crate::stream_reality::LiveStream },
}

/// `BeliefWorldSource` in adopt mode (`stream="seat"`, `adopt=BeliefAdopt()`).
///
/// `'l` is the live env's own lifetime: inside `search_game` it is the engine's (`'e`), but a host that
/// already owns the duel (the EDOPro room host) hands the same source a short-lived `&Env` while the seat
/// stream and the worlds still live on the process-long engine.
pub struct BeliefWorldSource<'a, 'e, 'l> {
    /// The engine the adopted world envs are made on (Python `CppEnv.adopted`'s `module("rust")`): the Rust
    /// core, which may be a *different* engine from the reality's (`on_core`).
    world_engine: &'e Engine,
    /// The Rust-core C ABI (the reconstruction's duel and the world env live on it).
    world_abi: &'static Abi,
    /// The reality core's name (`"cpp"`/`"rust"`): what the seat stream's bytes are, and what every
    /// request tells the reconstruction (Python `self.core` / `req["core"]`).
    core: String,
    me: u8,
    live: Live<'a, 'e, 'l>,
    root_obs: Obs,
    seen: HashSet<u32>,
    opp_floating: Vec<u32>,
    sampler: &'a mut DeckPrior,
    prior_exclude: HashSet<String>,
    /// Lists the prior may never pick (the gate's true opponent list; the app's human list) and their >= 90 %
    /// near-duplicates, by the prior's own rule (`DeckPrior::near`).
    prior_exclude_lists: Vec<Vec<u32>>,
    completion_rule: String,
    opp_true: Option<(Vec<u32>, Vec<u32>)>,
    rng: Random,
    timeout: f64,
    auto_single: bool,
    rehydrate: bool,
    stop_first_fail: bool,
    /// Optional stream cut (Python `cut=`; default `len(items)`).
    cut: Option<usize>,
    /// `"vanilla"` (the author's effect-less stand-ins, production) or `"list"` (diagnostic).
    stand_ins: String,
    /// Accept a root option list that is the seat's multiset in another order (`--belief-permuted`).
    permuted_allowed: bool,
    lib: &'static BeliefLib,
    /// Python counters, same names.
    pub proposals: usize,
    pub accepted: usize,
    pub early_stops: usize,
    /// Adopted worlds whose option list was the same multiset in another order (the root check accepted a
    /// permutation; the branch candidate goes through its seat->world map). Also in `reasons["permuted"]`.
    pub permuted: usize,
    pub reasons: HashMap<String, usize>,
    /// What `note_belief` already added to the `GameResult` (the reasons map is cumulative, so a decision's
    /// extra HO rounds must add only the delta, as Python sums each source once).
    pub noted_early_stops: usize,
    pub noted_reasons: HashMap<String, usize>,
    pub calls: Vec<CallInfo>,
    pub rehydrated: usize,
    pub stand_ins_seen: usize,
    pub rehydrate_left: usize,
    pub rehydrate_problems: Vec<String>,
    /// SHA-256 of the adopted world's public root obs (set by `adopt_world` for the parity dump).
    last_world_obs: Option<[u8; 32]>,
}

impl<'a, 'e, 'l> BeliefWorldSource<'a, 'e, 'l> {
    /// The Python constructor's fields the adopt path uses. `config` is passed to `SeatStream`.
    ///
    /// `engine` is the *reality's* engine (the one the live env and the seat stream run on) only for its
    /// name: its core (`"cpp"`/`"rust"`) is what the requests carry, and `world_abi` is the engine the
    /// worlds are adopted on (the Rust core; `on_core` replaces it when the reality is the C++ one).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: &'e Engine,
        world_abi: &'static Abi,
        me: u8,
        live: &'a Env<'l>,
        seat: &'a mut SeatStream<'e>,
        root_obs: &Obs,
        seen: &HashSet<u32>,
        opp_floating: &[u32],
        sampler: &'a mut DeckPrior,
        prior_exclude: HashSet<String>,
        rng: Random,
        timeout: f64,
        auto_single: bool,
        rehydrate: bool,
        stop_first_fail: bool,
        permuted: bool,
    ) -> Result<BeliefWorldSource<'a, 'e, 'l>, String> {
        Self::build(
            engine,
            world_abi,
            me,
            Live::Env { live, seat },
            engine.core_name(),
            root_obs,
            seen,
            opp_floating,
            sampler,
            prior_exclude,
            rng,
            timeout,
            auto_single,
            rehydrate,
            stop_first_fail,
            permuted,
        )
    }

    /// The same source over a joined room's stream alone (`product_join`): no env, no replay. `world_engine` is
    /// the Rust core the worlds are adopted on (the reality is the room's standard core, `"cpp"`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_stream(
        world_engine: &'e Engine,
        me: u8,
        live: &'a mut crate::stream_reality::LiveStream,
        root_obs: &Obs,
        sampler: &'a mut DeckPrior,
        prior_exclude: HashSet<String>,
        rng: Random,
        timeout: f64,
        auto_single: bool,
        rehydrate: bool,
        stop_first_fail: bool,
        permuted: bool,
    ) -> Result<BeliefWorldSource<'a, 'e, 'l>, String> {
        Self::build(
            world_engine,
            world_engine.abi(),
            me,
            Live::Stream { live },
            crate::stream_reality::ROOM_CORE.to_string(),
            root_obs,
            &HashSet::new(),
            &[],
            sampler,
            prior_exclude,
            rng,
            timeout,
            auto_single,
            rehydrate,
            stop_first_fail,
            permuted,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        engine: &'e Engine,
        world_abi: &'static Abi,
        me: u8,
        live: Live<'a, 'e, 'l>,
        core: String,
        root_obs: &Obs,
        seen: &HashSet<u32>,
        opp_floating: &[u32],
        sampler: &'a mut DeckPrior,
        prior_exclude: HashSet<String>,
        rng: Random,
        timeout: f64,
        auto_single: bool,
        rehydrate: bool,
        stop_first_fail: bool,
        permuted: bool,
    ) -> Result<BeliefWorldSource<'a, 'e, 'l>, String> {
        let lib = belief_lib()?;
        let mut reasons = HashMap::new();
        for k in ["bridge", "raw", "no_key", "replay_error", "obs_mismatch", "adopt", "permuted"] {
            reasons.insert(k.to_string(), 0);
        }
        Ok(BeliefWorldSource {
            world_engine: engine,
            world_abi,
            core,
            me,
            live,
            root_obs: root_obs.clone(),
            seen: seen.clone(),
            opp_floating: opp_floating.to_vec(),
            sampler,
            prior_exclude,
            prior_exclude_lists: Vec::new(),
            completion_rule: "prior".to_string(),
            opp_true: None,
            rng,
            timeout,
            auto_single,
            rehydrate,
            stop_first_fail,
            cut: None,
            stand_ins: "vanilla".to_string(),
            permuted_allowed: permuted,
            lib,
            proposals: 0,
            accepted: 0,
            early_stops: 0,
            permuted: 0,
            reasons,
            noted_early_stops: 0,
            noted_reasons: HashMap::new(),
            calls: Vec::new(),
            rehydrated: 0,
            stand_ins_seen: 0,
            rehydrate_left: 0,
            rehydrate_problems: Vec::new(),
            last_world_obs: None,
        })
    }

    /// `completion="true"` (the control only): use the true opponent list instead of the prior.
    pub fn with_true_completion(mut self, main: Vec<u32>, extra: Vec<u32>) -> Self {
        self.completion_rule = "true".to_string();
        self.opp_true = Some((main, extra));
        self
    }

    /// Adopt the worlds on another core's engine than the reality's (Python `CppEnv.adopted` always uses
    /// `module("rust")`: the reconstruction's duel is a Rust `OCG_Duel`, so with `--reality cpp` the real
    /// duel runs on the C++ core while the worlds stay on the Rust core). The requests keep the reality's
    /// `core`, because the seat stream's bytes are the reality's.
    pub fn on_core(mut self, world_engine: &'e Engine) -> Self {
        self.world_engine = world_engine;
        self.world_abi = world_engine.abi();
        self
    }

    /// Python `cut=`: keep only the first `cut` stream items.
    pub fn with_cut(mut self, cut: usize) -> Self {
        self.cut = Some(cut);
        self
    }

    /// Python `stand_ins=` (default "vanilla"; "list" is the leak audit's diagnostic mode).
    pub fn with_stand_ins(mut self, stand_ins: &str) -> Self {
        self.stand_ins = stand_ins.to_string();
        self
    }

    /// Lists the prior may never pick (the app's human main+extra; the gate's true opponent list): exact picks and
    /// lists sharing >= `DeckPrior::NEAR_DUP` of the excluded list's copies are refused by `DeckPrior::pick_index`.
    pub fn with_prior_exclude_lists(mut self, lists: Vec<Vec<u32>>) -> Self {
        self.prior_exclude_lists = lists;
        self
    }

    fn bump(&mut self, reason: &str) {
        *self.reasons.entry(reason.to_string()).or_insert(0) += 1;
    }

    /// `_stream()`: the viewer's `items` and `init` at the live decision.
    fn stream(&mut self) -> Result<(Vec<Value>, Value), String> {
        match &mut self.live {
            Live::Env { live, seat } => {
                let events = seat.advance(live)?.to_vec();
                // The stream's bytes are the reality core's: `seat_items` must read its message formats (Python
                // `_seat_dump`: `{"viewer", "core": st.core, "events"}`).
                let out = self
                    .lib
                    .seat_items(&json!({"viewer": self.me, "core": self.core.as_str(), "events": events}))?;
                if let Some(f) = out.get("fatal") {
                    return Err(format!("belief seat items: {f}"));
                }
                let items = out.get("items").and_then(Value::as_array).cloned().unwrap_or_default();
                Ok((items, seat.init().clone()))
            }
            // A joined room: the events *are* the received bytes, and the seat's `init` was built at MSG_START.
            Live::Stream { live } => live.items(self.lib),
        }
    }

    /// `_completion()`: the opponent decklist for this world.
    fn completion(&mut self) -> Result<(Vec<u32>, Vec<u32>), String> {
        if self.completion_rule == "true" {
            let (m, x) = self.opp_true.clone().ok_or("completion='true' needs the true list")?;
            return Ok((m, x));
        }
        let mut codes = self.opp_known_codes();
        codes.extend_from_slice(&self.opp_floating);
        let d = self
            .sampler
            .pick(&mut self.rng, &codes, &self.prior_exclude, &self.prior_exclude_lists, None)
            .map_err(|e| format!("belief completion: {e}"))?;
        Ok((d.main.clone(), d.extra.clone()))
    }

    /// `_opp_known_codes()`: the opponent's codes the viewer knows (seen ids, or public where they lie).
    fn opp_known_codes(&self) -> Vec<u32> {
        match &self.live {
            // A joined room: a stream carries an opponent card's code only when this seat saw it.
            Live::Stream { live } => live.opp_known_codes().to_vec(),
            Live::Env { live, .. } => {
                let opp = 1 - self.me as u32;
                live.cards()
                    .into_iter()
                    .filter(|c| {
                        c.controller == opp
                            && c.code != 0
                            && (self.seen.contains(&c.cardid)
                                || is_public(c.location, c.position, c.is_public != 0))
                    })
                    .map(|c| c.code)
                    .collect()
            }
        }
    }

    fn adopt_config(res: &Value) -> Result<DuelConfig, String> {
        let decks = res
            .get("decks")
            .and_then(Value::as_array)
            .ok_or("adopt: no decks")?;
        let deck = |p: usize| -> Result<(Vec<u32>, Vec<u32>), String> {
            let d = decks.get(p).and_then(Value::as_array).ok_or("adopt: decks[p]")?;
            let main = codes_of(d.first().ok_or("adopt: decks[p][0]")?)?;
            let extra = codes_of(d.get(1).ok_or("adopt: decks[p][1]")?)?;
            Ok((main, extra))
        };
        let (main0, extra0) = deck(0)?;
        let (main1, extra1) = deck(1)?;
        let c = res.get("config").ok_or("adopt: no config")?;
        let num = |k: &str| -> Result<u32, String> {
            c.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as u32)
                .ok_or_else(|| format!("adopt: config.{k}"))
        };
        Ok(DuelConfig {
            main0,
            extra0,
            main1,
            extra1,
            seed: CORE_SEED[0],
            flags: num("flags")? as u64,
            lp: num("start_lp")?,
            hand: num("start_hand")?,
            draw: num("draw_per_turn")?,
            seed_state: Some(CORE_SEED),
            team_order: [0, 1],
            edopro_add: false,
        })
    }

    fn viewer_book(&self) -> Result<Vec<u8>, String> {
        let live = match &self.live {
            // A joined room: the book encoded from this seat's own observable history and hand memory.
            Live::Stream { live } => return Ok(live.book().to_vec()),
            Live::Env { live, .. } => live,
        };
        // The live env's own library (the reality's): with a C++ reality the world's Rust-core `adopt`
        // reads the book these C++ bytes carry (Python `CppEnv.adopted`'s `source.viewer_book()`).
        let abi = live.abi();
        let n = unsafe { (abi.ygo_env_viewer_book)(live.raw(), std::ptr::null_mut(), 0) };
        if n == 0 {
            return Err("viewer_book: the live env has no duel (reset it first)".into());
        }
        let mut out = vec![0u8; n];
        let k = unsafe { (abi.ygo_env_viewer_book)(live.raw(), out.as_mut_ptr(), n) };
        if k != n {
            return Err(format!("viewer_book: needed {n} bytes, the copy reports {k}"));
        }
        Ok(out)
    }

    /// `_adopt_world(res)`: adopt the reconstruction's duel and check the viewer's public root obs.
    /// `Ok((Some(world), None))` on success, `Ok((None, Some(reason)))` when no world is usable.
    fn adopt_world(&mut self, res: &Value) -> Result<(Option<AdoptedWorld<'e>>, Option<&'static str>), String> {
        let cfg = Self::adopt_config(res)?;
        let handle = res.get("handle").and_then(Value::as_u64).ok_or("adopt: no handle")?;
        if let Some(rh) = res.get("rehydrate") {
            self.rehydrated += rh.get("swapped").and_then(Value::as_u64).unwrap_or(0) as usize;
            self.stand_ins_seen += rh.get("stand_ins").and_then(Value::as_u64).unwrap_or(0) as usize;
            self.rehydrate_left += rh.get("left").and_then(Value::as_u64).unwrap_or(0) as usize;
            if let Some(probs) = rh.get("problems").and_then(Value::as_array) {
                for p in probs {
                    if self.rehydrate_problems.len() < 20 {
                        self.rehydrate_problems.push(p.as_str().unwrap_or("").to_string());
                    }
                }
            }
        }
        let pending = res.get("pending").and_then(Value::as_str).ok_or("adopt: no pending prompt")?;
        let pending = CString::new(pending).map_err(|e| format!("adopt: pending prompt: {e}"))?;
        let book = self.viewer_book()?;
        let seed_state = CORE_SEED;
        let mut err = vec![0u8; 1024];
        let raw = unsafe {
            (self.world_abi.ygo_env_adopt_book)(
                self.world_engine.raw(),
                cfg.main0.as_ptr(),
                cfg.main0.len(),
                cfg.extra0.as_ptr(),
                cfg.extra0.len(),
                cfg.main1.as_ptr(),
                cfg.main1.len(),
                cfg.extra1.as_ptr(),
                cfg.extra1.len(),
                cfg.seed,
                cfg.flags,
                cfg.lp,
                cfg.hand,
                cfg.draw,
                seed_state.as_ptr(),
                4,
                cfg.team_order.as_ptr(),
                2,
                cfg.edopro_add as i32,
                book.as_ptr(),
                book.len(),
                self.me as i32,
                handle,
                pending.as_ptr(),
                self.auto_single as i32,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        if raw.is_null() {
            self.lib.free_duel(handle);
            return Err(format!("adopt: {}", err_string(&err)));
        }
        // SAFETY: the ABI returned a fresh env on `world_abi`; the engine outlives it through `'e`.
        let mut env = unsafe { Env::from_raw(raw, self.world_abi) };
        let Some(player) = env.decision().map(|d| d.player) else {
            return Ok((None, Some("replay_error"))); // obs_now() == None in Python
        };
        let mut obs = Obs::zeroed();
        if env.observe_as(player, &mut obs).is_err() {
            return Ok((None, Some("replay_error")));
        }
        // The options may be listed in another order (the core enumerates effects by their creation-order id,
        // `effect_sort_id`, processor.cpp; the reconstruction builds its cards in its own order). That order is
        // not a fact the seat can observe: accept the same multiset and carry the seat->world map.
        //
        // A joined room's seat observation is the *stream's*: an env-built world can only be compared on the
        // columns the stream carries (`stream_reality::root_obs_equal_stream`). The env-backed path keeps the
        // exact check.
        let stream_reality = matches!(self.live, Live::Stream { .. });
        let checked = if stream_reality {
            crate::stream_reality::root_obs_equal_stream(Some(&self.root_obs), Some(&obs))
        } else if self.permuted_allowed {
            root_obs_equal_public_unordered(Some(&self.root_obs), Some(&obs))
        } else {
            // `--belief-permuted 0`: the exact public check (S2's measured configuration before option-perm).
            root_obs_equal_public(Some(&self.root_obs), Some(&obs)).then(|| (0..self.root_obs.actions.len() / 10).collect())
        };
        let Some(opt_map) = checked else {
            if stream_reality && std::env::var_os("DL_OBS_DIFF").is_some() {
                eprintln!(
                    "product_join: obs_mismatch {}",
                    crate::stream_reality::stream_obs_diff(&self.root_obs, &obs).join(" ")
                );
            }
            return Ok((None, Some("obs_mismatch")));
        };
        let permuted = opt_map.iter().enumerate().any(|(i, &j)| i != j);
        if permuted {
            self.permuted += 1;
            self.bump("permuted");
        }
        self.last_world_obs = Some(obs_public_sha(&obs));
        // The identity map is the old world (no branch translation, as Python's 3-tuple).
        Ok((Some(AdoptedWorld {
            cfg,
            resolved: Vec::new(),
            env,
            map: if permuted { opt_map } else { Vec::new() },
        }), None))
    }

    /// `sample_many(n)`: `n` worlds (or `None` per try), shaped as `Determinizer.sample_many` with keep_env.
    pub fn sample_many(&mut self, n: usize) -> Result<Vec<Option<AdoptedWorld<'e>>>, String> {
        let (items, init) = self.stream()?;
        let cut = self.cut.unwrap_or(items.len()).min(items.len());
        let items = &items[..cut];
        let mut out: Vec<Option<AdoptedWorld<'e>>> = Vec::with_capacity(n);
        for i in 0..n {
            if self.stop_first_fail && i == 1 && out[0].is_none() {
                self.early_stops += 1;
                out.extend((1..n).map(|_| None));
                break;
            }
            self.proposals += 1;
            let completion = self.completion()?;
            let mut completion_value = json!({"main": completion.0.clone(), "extra": completion.1.clone()});
            // A joined room: the opponent cards public right now, one code per card, so the library can make the
            // picked list hold every revealed copy (`ocgshim::belief::patch_completion`; the prior's list is
            // only conditioned on them). The env path keeps Python's request shape (parity tests).
            if matches!(self.live, Live::Stream { .. }) {
                completion_value["known"] = json!(self.opp_known_codes());
            }
            let mut req = json!({
                "mode": "world",
                "viewer": self.me,
                "items": items,
                "init": init.clone(),
                "cut": cut,
                "completion": completion_value,
                "timeout_s": self.timeout,
                "rehydrate": self.rehydrate,
                // The items' core (the reality's): the reconstruction applies that core's message formats
                // and its `std_core` tolerances (`step.rs::same_observed`; Python `req["core"] = self.core`).
                "core": self.core.as_str(),
            });
            if self.stand_ins != "vanilla" {
                req["stand_ins"] = json!(self.stand_ins);
            }
            let mut call = CallInfo {
                request_sha: value_sha(&req),
                items_sha: value_sha(&req["items"]),
                init_sha: value_sha(&req["init"]),
                completion,
                init: init.clone(),
                ok: false,
                error: String::new(),
                stage: String::new(),
                world: false,
                reason: None,
                book_sha: None,
                obs_sha: None,
            };
            let res = self.lib.adopt(&req)?;
            dump_adopt_call(&req, &res);
            if res.get("ok").and_then(Value::as_bool) != Some(true) {
                call.error = res.get("error").and_then(Value::as_str).unwrap_or("").to_string();
                call.stage = res.get("stage").and_then(Value::as_str).unwrap_or("").to_string();
                // A card the opponent showed has no script in this core (`ocgshim::belief::world`): its own reason,
                // so a report says which build gap cost the search, not a generic refusal.
                let reason = if call.stage == "no_script" { "no_script" } else { "adopt" };
                self.bump(reason);
                call.reason = Some(reason.into());
                if std::env::var_os("DL_OBS_DIFF").is_some() {
                    eprintln!("product_join: adopt refused at stage {:?}: {}", call.stage, call.error);
                }
                self.calls.push(call);
                out.push(None);
                continue;
            }
            call.ok = true;
            self.last_world_obs = None;
            match self.adopt_world(&res)? {
                (Some(world), _) => {
                    self.accepted += 1;
                    call.world = true;
                    call.book_sha = Some(sha256(&self.viewer_book_of(&world.env)?));
                    call.obs_sha = self.last_world_obs;
                    self.calls.push(call);
                    out.push(Some(world));
                }
                (None, Some(reason)) => {
                    self.bump(reason);
                    call.reason = Some(reason.into());
                    self.calls.push(call);
                    out.push(None);
                }
                (None, None) => {
                    return Err("adopt_world: no world and no reason (bug)".into());
                }
            }
        }
        Ok(out)
    }

    fn viewer_book_of(&self, env: &Env<'e>) -> Result<Vec<u8>, String> {
        let abi = self.world_abi;
        let n = unsafe { (abi.ygo_env_viewer_book)(env.raw(), std::ptr::null_mut(), 0) };
        if n == 0 {
            return Err("viewer_book: the adopted world has no duel".into());
        }
        let mut out = vec![0u8; n];
        let k = unsafe { (abi.ygo_env_viewer_book)(env.raw(), out.as_mut_ptr(), n) };
        if k != n {
            return Err(format!("viewer_book: needed {n} bytes, the copy reports {k}"));
        }
        Ok(out)
    }
}

/// `DL_ADOPT_DUMP=<dir>`: write every adopt call and its reply, one file per call, so a refusal can be
/// replayed offline against any built core (`data/cache/briefs/adopt-fix/adopt_replay.py`). The file
/// is `{"request": <exact request object>, "response": <reply>}`; `DL_ADOPT_TAG` labels the game.
fn dump_adopt_call(req: &Value, res: &Value) {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(dir) = std::env::var_os("DL_ADOPT_DUMP") else { return };
    if dir.is_empty() {
        return;
    }
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tag = std::env::var("DL_ADOPT_TAG").unwrap_or_else(|_| "adopt".to_string());
    let path = PathBuf::from(dir).join(format!("{tag}-{:05}-{n:05}.json", std::process::id() as usize));
    let body = json!({"request": req, "response": res});
    if let Err(e) = std::fs::write(&path, body.to_string()) {
        eprintln!("DL_ADOPT_DUMP: write {}: {e}", path.display());
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().into()
}

fn err_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

fn codes_of(v: &Value) -> Result<Vec<u32>, String> {
    v.as_array()
        .ok_or("adopt: expected a list of codes")?
        .iter()
        .map(|x| x.as_u64().map(|c| c as u32).ok_or_else(|| format!("adopt: bad code {x}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_hash_is_order_independent_and_exact() {
        let a = json!({"b": 1, "a": [true, 2.0, "x", null]});
        let b = json!({"a": [true, 2.0, "x", null], "b": 1});
        assert_eq!(value_sha(&a), value_sha(&b));
        let c = json!({"a": [true, 2.0, "x", null], "b": 2});
        assert_ne!(value_sha(&a), value_sha(&c));
        // 2 and 2.0 are different values in the canonical encoding
        assert_ne!(value_sha(&json!(2)), value_sha(&json!(2.0)));
    }

    #[test]
    fn root_public_skips_private_windows() {
        let a = Obs::zeroed();
        let mut b = Obs::zeroed();
        b.history[0] = 7;
        b.hist_long[0] = 9;
        b.priv_code[0] = 12345;
        assert!(root_obs_equal_public(Some(&a), Some(&b)));
        b.actions[1] = 99; // row_of: not a meaning column
        assert!(root_obs_equal_public(Some(&a), Some(&b)));
        b.actions[2] = 7;
        assert!(!root_obs_equal_public(Some(&a), Some(&b)));
    }

    fn two_options(c1: i32, c2: i32) -> Box<Obs> {
        let mut o = Obs::zeroed();
        o.action_mask[0] = 1;
        o.action_mask[1] = 1;
        o.actions[0] = 2;
        o.actions[2] = c1;
        o.actions[1 * 10] = 2;
        o.actions[1 * 10 + 2] = c2;
        o
    }

    #[test]
    fn unordered_check_accepts_a_permutation_with_its_map() {
        let a = two_options(111, 222);
        let mut b = two_options(222, 111);
        b.actions[1 * 10 + 1] = 7; // row index differs too: not an identity column
        let m = root_obs_equal_public_unordered(Some(&a), Some(&b)).expect("a permutation must be accepted");
        assert_eq!(&m[..2], &[1, 0]);
        // The exact check still rejects it (the Determinizer's path is unchanged).
        assert!(!root_obs_equal_public(Some(&a), Some(&b)));
    }

    #[test]
    fn unordered_check_rejects_a_different_multiset() {
        let a = two_options(111, 222);
        let b = two_options(111, 333);
        assert!(root_obs_equal_public_unordered(Some(&a), Some(&b)).is_none());
    }

    #[test]
    fn unordered_check_identity_map_keeps_identical_rows() {
        let a = two_options(111, 222);
        let b = two_options(111, 222);
        let m = root_obs_equal_public_unordered(Some(&a), Some(&b)).expect("identical rows are accepted");
        assert_eq!(&m[..2], &[0, 1]);
        assert!(root_obs_equal_public(Some(&a), Some(&b)));
    }
}
