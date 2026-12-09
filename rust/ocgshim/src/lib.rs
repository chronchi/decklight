//! A C-ABI shim (`ocgcore_rs`) over the Rust port (`ygo-core` + `ygo-cards`).
//!
//! It exports the OCG C API our C++ env (`cpp/ygoenv`) talks to (see
//! `third_party/ygopro-core/ocgapi.h`), plus one new function `OCG_DuelClone`.
//! Card data comes from one process-wide [`CardDb`] (`$YGO_RS_CDB_DIR`, default
//! `<repo>/third_party/BabelCDB`); scripts are compiled into the port, so
//! `OCG_LoadScript` is a no-op returning success.
//!
//! Every entry point catches panics: the error reaches the duel's `logHandler`
//! as `OCG_LOG_TYPE_ERROR`, and that duel's `OCG_DuelProcess` returns END
//! afterwards. Never unwinds into C++.

use std::ffi::{CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

#[cfg(feature = "belief")]
use serde_json::{Value, json};
use ygo_core::api::{NewCardInfo, QueryInfo};
use ygo_core::carddb::CardDb;
use ygo_core::duel::{Duel, DuelOptions, PlayerOptions, Xoshiro256};
use ygo_core::processor1::Status;
use ygo_core::script::Scripts;

/// tsoj's belief reconstruction, in this library (wsp: adopt its duel). Built only with
/// `--features belief` (the phone app and default builds never compile it).
#[cfg(feature = "belief")]
pub mod belief;
/// The viewer's observation stream for the reconstruction (the bridge's `items` mode, in-process).
#[cfg(feature = "belief")]
pub mod belief_items;
/// A seat's card tracker: the codes its own stream showed it, for the blanks the server makes.
#[cfg(feature = "belief")]
pub mod seat_track;
/// The standard (edo9300 C++ core) message formats, where the patched Rust core's differ.
#[cfg(feature = "belief")]
pub mod std_msgs;


/// `LOCATION_DECK` (`third_party/ygopro-core/ocgapi_constants.h`), for the root reshuffle.
const LOCATION_DECK: u32 = 0x01;

#[allow(non_camel_case_types)] // the name is the OCG C API's
pub type OCG_Duel = *mut c_void;

/// `OCG_Player` (`third_party/ygopro-core/ocgapi_types.h`): field order and types as in the header.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OCG_Player {
    pub starting_lp: u32,
    pub starting_draw_count: u32,
    pub draw_count_per_turn: u32,
}

/// `OCG_DuelOptions`: function pointers are opaque here (`cardReader`/`scriptReader`
/// are ignored: card data comes from the global [`CardDb`], scripts are built in).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OCG_DuelOptions {
    pub seed: [u64; 4],
    pub flags: u64,
    pub team1: OCG_Player,
    pub team2: OCG_Player,
    pub card_reader: *const c_void,
    pub payload1: *mut c_void,
    pub script_reader: *const c_void,
    pub payload2: *mut c_void,
    pub log_handler: Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int)>,
    pub payload3: *mut c_void,
    pub card_reader_done: *const c_void,
    pub payload4: *mut c_void,
    pub enable_unsafe_libraries: u8,
}

/// `OCG_NewCardInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OCG_NewCardInfo {
    pub team: u8,
    pub duelist: u8,
    pub code: u32,
    pub con: u8,
    pub loc: u32,
    pub seq: u32,
    pub pos: u32,
}

/// `OCG_QueryInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct OCG_QueryInfo {
    pub flags: u32,
    pub con: u8,
    pub loc: u32,
    pub seq: u32,
    pub overlay_seq: u32,
}

fn cdb_dir() -> PathBuf {
    if let Ok(d) = std::env::var("YGO_RS_CDB_DIR") {
        return PathBuf::from(d);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../third_party/BabelCDB")
}

fn global_db() -> Arc<CardDb> {
    static CELL: OnceLock<Arc<CardDb>> = OnceLock::new();
    CELL.get_or_init(|| {
        // CardDb::load of a folder without .cdb files is an empty DB, not an error: every duel then fails later
        // with "card N is not in the card DB" (a core built in a removed worktree, NOTEBOOK 2026-11-25).
        let dir = cdb_dir();
        let has_cdb = std::fs::read_dir(&dir)
            .map(|it| it.flatten().any(|e| e.path().extension().is_some_and(|x| x == "cdb")))
            .unwrap_or(false);
        assert!(
            has_cdb,
            "ocgshim: no card DB (.cdb files) in {}: set YGO_RS_CDB_DIR to a checkout's third_party/BabelCDB, \
             or rebuild the full core in this checkout",
            dir.display()
        );
        Arc::new(CardDb::load(&dir).expect("ocgshim: cannot load card DB"))
    })
    .clone()
}

fn global_scripts() -> Arc<Scripts> {
    static CELL: OnceLock<Arc<Scripts>> = OnceLock::new();
    CELL.get_or_init(|| Arc::new(ygo_cards::scripts())).clone()
}

struct DuelHandle {
    duel: Duel,
    log_handler: Option<unsafe extern "C" fn(*mut c_void, *const c_char, c_int)>,
    payload: *mut c_void,
    failed: bool,
    msg_buf: Vec<u8>,
    query_buf: Vec<u8>,
}

fn report(handle: &DuelHandle, msg: &str, typ: c_int) {
    if let Some(f) = handle.log_handler {
        if let Ok(c) = CString::new(msg) {
            // The handler is synchronous: `c` outlives the call.
            unsafe { f(handle.payload, c.as_ptr(), typ) };
        }
    }
}

/// Pass the port's queued log messages to the stored `logHandler` (script errors
/// have type 0 = `OCG_LOG_TYPE_ERROR`).
fn drain_logs(handle: &mut DuelHandle) {
    for (typ, msg) in std::mem::take(&mut handle.duel.logs) {
        report(handle, &msg, typ as c_int);
    }
}

fn fail(handle: &mut DuelHandle, msg: &str) {
    handle.failed = true;
    report(handle, msg, 0);
}

unsafe fn handle_of(duel: OCG_Duel) -> Option<&'static mut DuelHandle> {
    if duel.is_null() {
        return None;
    }
    // SAFETY: every non-null OCG_Duel came from Box::into_raw below and is
    // destroyed exactly once by OCG_DestroyDuel; callers never touch a duel
    // from two threads at once (same contract as the C++ core).
    unsafe { (duel as *mut DuelHandle).as_mut() }
}

/// Run `f` on the handle; on a panic mark the duel failed and report it.
/// Returns `dflt` on a null duel or a panic.
fn with_handle<R>(duel: OCG_Duel, dflt: R, f: impl FnOnce(&mut DuelHandle) -> R) -> R {
    let h = match unsafe { handle_of(duel) } {
        Some(h) => h,
        None => return dflt,
    };
    match catch_unwind(AssertUnwindSafe(|| f(h))) {
        Ok(r) => r,
        Err(_) => {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                if let Some(h) = unsafe { handle_of(duel) } {
                    fail(h, "ocgshim: engine panic");
                }
            }));
            dflt
        }
    }
}

fn player_of(p: &OCG_Player) -> PlayerOptions {
    PlayerOptions {
        starting_lp: p.starting_lp,
        starting_draw_count: p.starting_draw_count,
        draw_count_per_turn: p.draw_count_per_turn,
    }
}

unsafe fn read_new_card(info: *const OCG_NewCardInfo) -> Option<NewCardInfo> {
    if info.is_null() {
        return None;
    }
    let i = unsafe { &*info };
    Some(NewCardInfo {
        team: i.team,
        duelist: i.duelist,
        code: i.code,
        con: i.con,
        loc: i.loc,
        seq: i.seq,
        pos: i.pos,
    })
}

unsafe fn read_query(info: *const OCG_QueryInfo) -> Option<QueryInfo> {
    if info.is_null() {
        return None;
    }
    let i = unsafe { &*info };
    Some(QueryInfo {
        flags: i.flags,
        con: i.con,
        loc: i.loc,
        seq: i.seq,
        overlay_seq: i.overlay_seq,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_GetVersion(major: *mut c_int, minor: *mut c_int) {
    let _ = catch_unwind(|| {
        // Same version as the C++ core this API mirrors (ocgapi_types.h).
        if !major.is_null() {
            unsafe { *major = 11 };
        }
        if !minor.is_null() {
            unsafe { *minor = 0 };
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_CreateDuel(out: *mut OCG_Duel, options: *const OCG_DuelOptions) -> c_int {
    if out.is_null() || options.is_null() {
        return 2; // OCG_DUEL_CREATION_NOT_CREATED
    }
    let opts = unsafe { &*options };
    let (seed, flags, t1, t2, log_handler, payload) =
        (opts.seed, opts.flags, opts.team1, opts.team2, opts.log_handler, opts.payload3);
    match catch_unwind(AssertUnwindSafe(|| {
        let options = DuelOptions {
            seed,
            flags,
            team1: player_of(&t1),
            team2: player_of(&t2),
        };
        let mut duel = Duel::new(&options, global_db(), global_scripts());
        ygo_cards::load_global_scripts(&mut duel);
        let mut h = DuelHandle {
            duel,
            log_handler,
            payload,
            failed: false,
            msg_buf: Vec::new(),
            query_buf: Vec::new(),
        };
        drain_logs(&mut h);
        unsafe { *out = Box::into_raw(Box::new(h)) as OCG_Duel };
        0 // OCG_DUEL_CREATION_SUCCESS
    })) {
        Ok(r) => r,
        Err(_) => 2,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DestroyDuel(duel: OCG_Duel) {
    if duel.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        unsafe { drop(Box::from_raw(duel as *mut DuelHandle)) };
    }));
}

/// Fail fast on a card the build left out (`YGO_CARDS_ONLY`): the port would play it without
/// effects, silently. Same script choice as `Duel::new_card` (an alternative artwork uses the
/// original's script). Normal (non-Pendulum) monsters and tokens need no script.
fn missing_script(code: u32) -> Option<String> {
    use ygo_core::constants::{TYPE_NORMAL, TYPE_PENDULUM, TYPE_TOKEN};
    if code == 0 {
        return None;
    }
    let data = global_db().get(code);
    if data.type_ == 0 {
        return Some(format!("ocgshim: card {code} is not in the card DB"));
    }
    let alias = data.alias;
    let script = if alias != 0 && alias < code + 10 && code < alias + 10 { alias } else { code };
    let vanilla = data.type_ & TYPE_TOKEN != 0
        || (data.type_ & TYPE_NORMAL != 0 && data.type_ & TYPE_PENDULUM == 0);
    if vanilla || global_scripts().get(script).is_some() {
        return None;
    }
    Some(format!("ocgshim: card {code} has no compiled script (rebuild with it in YGO_CARDS_ONLY or FULL=1)"))
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelNewCard(duel: OCG_Duel, info: *const OCG_NewCardInfo) {
    with_handle(duel, (), |h| {
        if let Some(i) = unsafe { read_new_card(info) } {
            h.duel.ocg_new_card(&i);
            drain_logs(h);
            if let Some(msg) = missing_script(i.code) {
                report(h, &msg, 0);
            }
        }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_StartDuel(duel: OCG_Duel) {
    with_handle(duel, (), |h| {
        h.duel.ocg_start_duel();
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelProcess(duel: OCG_Duel) -> c_int {
    with_handle(duel, 0, |h| {
        if h.failed {
            return 0; // OCG_DUEL_STATUS_END after a failure
        }
        let status = h.duel.ocg_process();
        drain_logs(h);
        match status {
            Status::End => 0,
            Status::Awaiting => 1,
            Status::Continue => 2,
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelGetMessage(duel: OCG_Duel, length: *mut u32) -> *const c_void {
    with_handle(duel, std::ptr::null(), |h| {
        h.msg_buf = h.duel.ocg_get_message().to_vec();
        if !length.is_null() {
            unsafe { *length = h.msg_buf.len() as u32 };
        }
        h.msg_buf.as_ptr() as *const c_void
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelSetResponse(duel: OCG_Duel, buffer: *const c_void, length: u32) {
    with_handle(duel, (), |h| {
        if buffer.is_null() {
            h.duel.ocg_set_response(&[]);
            return;
        }
        let bytes = unsafe { std::slice::from_raw_parts(buffer as *const u8, length as usize) };
        h.duel.ocg_set_response(bytes);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_LoadScript(
    _duel: OCG_Duel,
    _buffer: *const c_char,
    _length: u32,
    _name: *const c_char,
) -> c_int {
    // The port compiles its scripts in: nothing to load.
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelQueryCount(duel: OCG_Duel, team: u8, loc: u32) -> u32 {
    with_handle(duel, 0, |h| h.duel.ocg_query_count(team, loc))
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelQuery(
    duel: OCG_Duel,
    length: *mut u32,
    info: *const OCG_QueryInfo,
) -> *const c_void {
    with_handle(duel, std::ptr::null(), |h| {
        match unsafe { read_query(info) } {
            Some(qi) => h.query_buf = h.duel.ocg_query(&qi),
            None => h.query_buf.clear(),
        }
        if !length.is_null() {
            unsafe { *length = h.query_buf.len() as u32 };
        }
        h.query_buf.as_ptr() as *const c_void
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelQueryLocation(
    duel: OCG_Duel,
    length: *mut u32,
    info: *const OCG_QueryInfo,
) -> *const c_void {
    with_handle(duel, std::ptr::null(), |h| {
        match unsafe { read_query(info) } {
            Some(qi) => h.query_buf = h.duel.ocg_query_location(&qi),
            None => h.query_buf.clear(),
        }
        if !length.is_null() {
            unsafe { *length = h.query_buf.len() as u32 };
        }
        h.query_buf.as_ptr() as *const c_void
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelQueryField(duel: OCG_Duel, length: *mut u32) -> *const c_void {
    with_handle(duel, std::ptr::null(), |h| {
        h.query_buf = h.duel.ocg_query_field();
        if !length.is_null() {
            unsafe { *length = h.query_buf.len() as u32 };
        }
        h.query_buf.as_ptr() as *const c_void
    })
}

/// A new, independent handle holding `duel.clone()` (destroy each with
/// `OCG_DestroyDuel`). `payload3` is the clone's own `logHandler` payload: the
/// original's points at the original C++ `Duel`, which may die first.
/// Declared for C++ in `cpp/ygoenv/ocg_clone.h`.
#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelClone(duel: OCG_Duel, payload3: *mut c_void) -> OCG_Duel {
    with_handle(duel, std::ptr::null_mut(), |h| {
        let h2 = DuelHandle {
            duel: h.duel.clone(),
            log_handler: h.log_handler,
            payload: payload3,
            failed: h.failed,
            msg_buf: Vec::new(),
            query_buf: Vec::new(),
        };
        Box::into_raw(Box::new(h2)) as OCG_Duel
    })
}

fn splitmix64(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn seed_words(x: u64) -> [u64; 4] {
    let mut x = x;
    let mut out = [0u64; 4];
    for w in out.iter_mut() {
        *w = splitmix64(&mut x);
    }
    out
}

/// Root reshuffle of one deck (ygo-zero honest search, `cpp/ygoenv/engine.cpp`): Fisher-Yates over the
/// cards still in `p`'s deck with a splitmix64 stream, no core RNG and no message, then reset their
/// sequences and clear a pending core shuffle. `keep_top` leaves the top card (last) in place.
/// Returns 1 on success, 0 when the handle is invalid (a panic is reported as a duel error).
#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelShuffleDeck(duel: OCG_Duel, p: u8, seed: u64, keep_top: u8) -> c_int {
    with_handle(duel, 0, |h| {
        let d = &mut h.duel;
        {
            let deck = &mut d.player[p as usize].list_main;
            let n = deck.len() - usize::from(keep_top != 0 && !deck.is_empty());
            let mut st = seed;
            for k in (2..=n).rev() {
                let j = (splitmix64(&mut st) % k as u64) as usize;
                deck.swap(k - 1, j);
            }
        }
        d.reset_sequence(p, LOCATION_DECK as u8);
        d.core.shuffle_deck_check[p as usize] = false;
        1
    })
}

/// Adopt: the reconstruction runs in this library (`belief::world`), so the duel it builds is
/// driven by the same `ygo-core` copy as every other duel of the env. Returns a JSON C string
/// (free it with `OCG_ExtBeliefFreeStr`); on success it carries `handle` (an `OCG_Duel`; free it
/// with `OCG_ExtBeliefFreeDuel` when no env took it).
#[cfg(feature = "belief")]
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtBeliefAdopt(req: *const u8, len: usize) -> *mut c_char {
    let (duel, mut out) = catch_unwind(AssertUnwindSafe(|| {
        if req.is_null() {
            return (None, json!({"ok": false, "error": "adopt: null request"}));
        }
        let bytes = unsafe { std::slice::from_raw_parts(req, len) };
        let v: Value = match serde_json::from_slice(bytes) {
            Ok(v) => v,
            Err(e) => return (None, json!({"ok": false, "error": format!("adopt: bad json: {e}")})),
        };
        match belief::world(&v) {
            Ok((duel, j)) => (duel, j),
            Err(e) => (None, json!({"ok": false, "error": e})),
        }
    }))
    .unwrap_or_else(|_| (None, json!({"ok": false, "error": "adopt: the reconstruction panicked"})));
    if let Some(duel) = duel {
        let h = DuelHandle {
            duel,
            log_handler: None,
            payload: std::ptr::null_mut(),
            failed: false,
            msg_buf: Vec::new(),
            query_buf: Vec::new(),
        };
        out["handle"] = json!(Box::into_raw(Box::new(h)) as u64);
    }
    CString::new(out.to_string()).unwrap_or_default().into_raw()
}

/// The viewer's observation stream (`{"record", "responses", "viewer", "stop_after"}` in,
/// `{items, init, prompts, ...}` or `{"fatal": ...}` out), as the bridge's `items` mode. A JSON C
/// string; free it with `OCG_ExtBeliefFreeStr`.
#[cfg(feature = "belief")]
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtBeliefItems(req: *const u8, len: usize) -> *mut c_char {
    let out = catch_unwind(AssertUnwindSafe(|| {
        if req.is_null() {
            return json!({"fatal": "items: null request"});
        }
        let bytes = unsafe { std::slice::from_raw_parts(req, len) };
        match serde_json::from_slice::<Value>(bytes) {
            Ok(v) => belief_items::dump_items(&v).unwrap_or_else(|e| json!({"fatal": e})),
            Err(e) => json!({"fatal": format!("items: bad json: {e}")}),
        }
    }))
    .unwrap_or_else(|_| json!({"fatal": "items: the replay panicked"}));
    CString::new(out.to_string()).unwrap_or_default().into_raw()
}

/// The viewer's observation stream rebuilt from one seat's stream
/// (`{"viewer", "events": [{"msg"|"response": hex}, ...]}` in, `{items, skipped, misses}` or
/// `{"fatal": ...}` out): what a room client receives, with no duel and no record (shared-engine
/// plan step 1). A JSON C string; free it with `OCG_ExtBeliefFreeStr`.
#[cfg(feature = "belief")]
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtBeliefSeatItems(req: *const u8, len: usize) -> *mut c_char {
    let out = catch_unwind(AssertUnwindSafe(|| {
        if req.is_null() {
            return json!({"fatal": "seat_items: null request"});
        }
        let bytes = unsafe { std::slice::from_raw_parts(req, len) };
        match serde_json::from_slice::<Value>(bytes) {
            Ok(v) => belief_items::seat_items(&v).unwrap_or_else(|e| json!({"fatal": e})),
            Err(e) => json!({"fatal": format!("seat_items: bad json: {e}")}),
        }
    }))
    .unwrap_or_else(|_| json!({"fatal": "seat_items: the rebuild panicked"}));
    CString::new(out.to_string()).unwrap_or_default().into_raw()
}

/// Free a string returned by `OCG_ExtBeliefAdopt`.
#[cfg(feature = "belief")]
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtBeliefFreeStr(p: *mut c_char) {
    if p.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(CString::from_raw(p)) }));
}

/// Drop an adopted duel no env took (the reconstruction succeeded but adoption failed).
#[cfg(feature = "belief")]
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtBeliefFreeDuel(duel: OCG_Duel) {
    if duel.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(Box::from_raw(duel as *mut DuelHandle)) }));
}

/// Set a player's pile order (deck or Extra Deck) to `codes` (bottom first): the belief-replay
/// world export creates cards in the reconstruction's creation order and then applies its pile
/// order. Returns 1 on success, 0 when the handle is invalid or the pile does not hold those codes.
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtSetLocationOrder(duel: OCG_Duel, p: u8, loc: u32, codes: *const u32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(codes) = (unsafe { codes.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(codes, n) }) else {
            return 0;
        };
        h.duel.ext_set_location_order(p, loc, codes) as c_int
    })
}

/// Queue forced shuffle outcomes (the belief-replay world's observed shuffles), so our replay of
/// the same stream comes out the same. `codes` is the pile order. Returns 1.
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtPushForcedShuffle(duel: OCG_Duel, p: u8, loc: u32, codes: *const u32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(codes) = (unsafe { codes.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(codes, n) }) else {
            return 0;
        };
        h.duel.ext_push_forced_shuffle(p, loc, codes);
        1
    })
}

/// Queue a forced face-down-cards shuffle (OCG_ExtPushForcedSetCardShuffle).
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtPushForcedSetCardShuffle(duel: OCG_Duel, codes: *const u32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(codes) = (unsafe { codes.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(codes, n) }) else {
            return 0;
        };
        h.duel.ext_push_forced_set_card_shuffle(codes);
        1
    })
}

/// Queue forced coin/dice results (`kind`: 0 coin, 1 dice).
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtPushForcedInts(duel: OCG_Duel, kind: u32, values: *const i32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(values) = (unsafe { values.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(values, n) }) else {
            return 0;
        };
        h.duel.ext_push_forced_ints(kind as usize, values);
        1
    })
}

/// Queue forced random selections (pairs of (con, loc, seq, pos + 1) — the core's ForcedLoc).
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtPushForcedRandomSelect(duel: OCG_Duel, locs: *const u32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(locs) = (unsafe { locs.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(locs, n) }) else {
            return 0;
        };
        let v: Vec<ygo_core::ext::ForcedLoc> = locs
            .chunks_exact(4)
            .map(|c| ygo_core::ext::ForcedLoc { con: c[0] as u8, loc: c[1] as u8, seq: c[2], overlay_seq: c[3] })
            .collect();
        h.duel.ext_push_forced_random_select(&v);
        1
    })
}

/// Set a player's pile order by unique card id (bottom first): the belief-replay world export does
/// this so duplicate codes keep the reconstruction's copy identities. Returns 1 on success.
#[unsafe(no_mangle)]
pub extern "C" fn OCG_ExtSetLocationOrderById(duel: OCG_Duel, p: u8, loc: u32, ids: *const u32, n: usize) -> c_int {
    with_handle(duel, 0, |h| {
        let Some(ids) = (unsafe { ids.as_ref() }).map(|_| unsafe { std::slice::from_raw_parts(ids, n) }) else {
            return 0;
        };
        h.duel.ext_set_location_order_by_id(p, loc, ids) as c_int
    })
}

/// Replace the duel's RNG state (ygo-zero honest search: one future coin/dice stream per world; the C
/// core has no API for this). Returns 1 on success, 0 when the handle is invalid.
#[unsafe(no_mangle)]
pub extern "C" fn OCG_DuelReseed(duel: OCG_Duel, seed: u64) -> c_int {
    with_handle(duel, 0, |h| {
        h.duel.random = Xoshiro256::new(seed_words(seed));
        1
    })
}
