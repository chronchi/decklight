//! The decision table (`docs/design/analysis-v1.md` §2): one row per decision of either seat, in
//! engine order. The Python reference is `src/decklight/analysis/table.py`.
//!
//! Sources:
//! - [`table_from_full`]: our engine and `.yrpX` records, both seats, replayed through
//!   `ygoenv_sys::Env` to every recorded response.
//! - [`table_from_seat`]: a captured client stream (`kind:"seat"`), rebuilt from the stored
//!   `messages` through `decklight_view::stream::StreamSource`; viewer rows only.
//! - A MyCard record cannot be replayed by our core: [`table_of`] returns its stored table and
//!   refuses a rebuild with an action.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use decklight_cards::CardData;
use decklight_core::constants as C;
use decklight_core::query as Q;
use decklight_view::ViewSource;
use decklight_view::stream::{StreamSource, StreamState};
use serde_json::Value;
use ygoenv_sys::{Decision, DecisionState, DuelConfig, Engine, Env, Obs, Opt as SysOpt};

use crate::record::{Opt, Pick, Record, Row, Valid, hex_decode};

// Core message/phase constants (`decklight.engine.constants`), exactly `table.py`.
const BATTLE: i64 = 0xA;
const IDLE: i64 = 0xB;
const CHAIN: i64 = 0x10;
const SELECT: [i64; 2] = [0xF, 0x1A];
const YESNO: [i64; 3] = [0xC, 0xD, 0xE];
const HAND: i64 = 0x2;

/// `Kind` names in `actions.py` order; index `kind - 1`.
const KIND_NAMES: [&str; 27] = [
    "summon", "spsummon", "repos", "mset", "sset", "activate", "attack", "to_battle", "to_main2",
    "to_end", "pass", "yes", "no", "option", "select", "unselect", "finish", "cancel", "place",
    "position", "number", "attribute", "race", "declare", "sort", "counter", "rps",
];

/// The decision's window kind: the 8-way split shared by the divergence profile and `card_use.py`.
pub fn window(seat: i64, msg: i64, turn_player: i64, opts: &[Opt]) -> &'static str {
    let own = seat == turn_player;
    if msg == BATTLE {
        return "battle";
    }
    if msg == IDLE {
        return "own_main";
    }
    if msg == CHAIN {
        if !own && opts.iter().any(|o| o.0 == "activate" && o.2 == HAND) {
            return "handtrap";
        }
        return if own { "own_chain" } else { "opp_chain" };
    }
    if SELECT.contains(&msg) {
        return "select";
    }
    if YESNO.contains(&msg) {
        return "yesno";
    }
    "other"
}

/// One row, in §2 order, JSON-ready. The `window` is computed from the final `opts`.
#[allow(clippy::too_many_arguments)]
pub fn row(
    k: i64, turn: i64, seat: i64, tp: i64, phase: i64, msg: i64, chain: i64, lp: [i64; 2],
    count: [[i64; 7]; 2], opts: Vec<Opt>, pick: Pick, valid: Valid, forced: bool,
) -> Row {
    let window = window(seat, msg, tp, &opts).to_string();
    Row { k, turn, seat, tp, phase, msg, window, chain, lp, count, opts, pick, valid, forced }
}

fn signed(v: u32) -> i64 {
    if v >= 1 << 31 { v as i64 - (1i64 << 32) } else { v as i64 }
}

fn kind_name(kind: i32) -> &'static str {
    if kind >= 1 && (kind as usize) <= KIND_NAMES.len() {
        KIND_NAMES[kind as usize - 1]
    } else {
        "other"
    }
}

/// `[kind, code, loc, seq]` as `behaviour_log` and `table._opt_rows` write it.
pub fn opt_rows(opts: &[SysOpt]) -> Vec<Opt> {
    opts.iter()
        .map(|o| {
            let (code, loc, seq) = if o.has_card != 0 {
                ((o.code & 0x7FFF_FFFF) as i64, o.location as i64, o.sequence as i64)
            } else {
                ((o.opt_code & 0x7FFF_FFFF) as i64, 0, 0)
            };
            Opt(kind_name(o.kind).to_string(), code, loc, seq)
        })
        .collect()
}

pub use decklight_edopro::inverse::same;
use decklight_edopro::inverse::match_path as invert;

// Per response, across all iterative-deepening passes. See docs/design/scoring/v1.md.
const SEARCH_BUDGET: i64 = 1_000_000;

pub fn match_path_public(
    dec: &Decision, want: &[u8], depth: usize, budget: &mut i64,
) -> Result<Option<Vec<i64>>, String> {
    Ok(match_path(dec, want, depth, budget)?.map(|v| v.into_iter().map(|i| i as i64).collect()))
}

fn match_path(
    dec: &Decision, want: &[u8], depth: usize, budget: &mut i64,
) -> Result<Option<Vec<usize>>, String> {
    invert(dec, want, false, depth + 1, budget)
}

fn field_lp_chain(env: &Env<'_>) -> Result<([i64; 2], i64), String> {
    let field = env.query_field().map_err(|e| format!("cannot read the duel's field: {e}"))?;
    let (a, b) = Q::lps(&field).map_err(|e| format!("cannot read life points: {e}"))?;
    let chain = Q::parse_chain(&field).map_err(|e| format!("cannot read the chain: {e}"))?.len() as i64;
    Ok(([signed(a), signed(b)], chain))
}

/// Public counts per seat, seat 0 first: `[hand, deck, extra, gy, banished, mzone, szone]`.
fn duel_counts(env: &Env<'_>) -> [[i64; 7]; 2] {
    let locs = [
        C::LOCATION_HAND,
        C::LOCATION_DECK,
        C::LOCATION_EXTRA,
        C::LOCATION_GRAVE,
        C::LOCATION_REMOVED,
        C::LOCATION_MZONE,
        C::LOCATION_SZONE,
    ];
    let mut out = [[0i64; 7]; 2];
    for (p, row) in out.iter_mut().enumerate() {
        for (j, loc) in locs.iter().enumerate() {
            let cards = <Env<'_> as ViewSource>::query_location(env, p as i32, *loc);
            row[j] = cards.iter().filter(|c| c.is_some()).count() as i64;
        }
    }
    out
}

fn raw_value(rec: &Record) -> Value {
    if rec.raw.is_null() {
        serde_json::to_value(rec).unwrap_or(Value::Null)
    } else {
        rec.raw.clone()
    }
}

/// The table of a `full` record of ours (source engine/yrpx/converted), both seats, one replay.
pub fn table_from_full(rec: &Record, ctx: &Ctx) -> Result<Vec<Row>, String> {
    walk_full(rec, ctx, None)
}

pub(crate) fn walk_full(
    rec: &Record, ctx: &Ctx, mut on_step: Option<&mut dyn FnMut(usize, &Row, &Obs)>,
) -> Result<Vec<Row>, String> {
    if rec.kind != "full" {
        return Err(format!("table_from_full: kind is {:?}, not full", rec.kind));
    }
    match rec.source.as_str() {
        "engine" | "yrpx" | "converted" => {}
        "mycard" => {
            return Err(format!(
                "{}: a MyCard record replays only in MyCard's core of its date ({}); use its stored table",
                rec.id.as_deref().unwrap_or("<record>"),
                rec.engine.core
            ));
        }
        other => {
            return Err(format!(
                "source {other:?} replays only in its own core ({}), not ours; use a stored table",
                rec.engine.core
            ));
        }
    }
    let cfg: DuelConfig = decklight_edopro::record::config_of(&raw_value(rec))
        .map_err(|e| format!("this game cannot be replayed: {e}"))?;
    let responses: Vec<Vec<u8>> = rec
        .responses
        .iter()
        .map(|r| {
            hex_decode(&r.r)
                .map_err(|e| format!("response {:?}: {e}; the record's response is corrupt", r.r))
        })
        .collect::<Result<_, _>>()?;
    if responses.is_empty() {
        return Err("the record has no responses; a full record needs its replay".into());
    }
    let mut env = Env::new(&ctx.engine, &cfg, false)
        .map_err(|e| format!("could not start the replay: {e}"))?;
    let mut obs = Obs::zeroed();
    let mut pending = env.reset(&mut obs).map_err(|e| format!("could not start the replay: {e}"))?;
    let mut rows: Vec<Row> = Vec::new();
    while pending && env.num_responses() < responses.len() {
        let k = env.num_responses();
        let want = &responses[k];
        let msg = env.decision().ok_or("missing pending select")?.msg_type;
        let opt = rec.responses[k].opt.clone();
        let path: Vec<i64> = match opt {
            Some(o) => o,
            None => {
                let dec = Decision::from_env(&env)?.ok_or_else(|| {
                    format!("response {k}: the duel has no pending decision to answer")
                })?;
                let mut budget = SEARCH_BUDGET;
                match match_path(&dec, want, 8, &mut budget).map_err(|e| {
                    format!("response {k} ({}): option search failed: {e}", crate::record::hex_encode(want))
                })? {
                    Some(p) => p.into_iter().map(|i| i as i64).collect(),
                    None => {
                        return Err(format!(
                            "response {k} ({}): no option reproduces it at turn {}; the record does not replay in our engine",
                            crate::record::hex_encode(want),
                            env.duel_state().map(|s| s.turn).unwrap_or(0)
                        ));
                    }
                }
            }
        };
        for (step, &ii) in path.iter().enumerate() {
            if env.num_responses() != k || !pending {
                return Err(format!("response {k}: trailing options after the engine reply"));
            }
            if ii < 0 || ii >= ygoenv_sys::MAX_OPTIONS as i64 {
                return Err(format!("response {k}: option {ii} beyond MAX_OPTIONS"));
            }
            let i = ii as usize;
            let dec_state = env
                .decision()
                .ok_or_else(|| format!("response {k}: the duel has no pending decision"))?;
            let opts = opt_rows(&dec_state.options);
            if i >= opts.len() {
                return Err(format!("response {k}: option {i} of {}; the record's opt is out of range", opts.len()));
            }
            if step == 0 || on_step.is_some() {
                let st = env.duel_state()
                    .map_err(|e| format!("response {k}: cannot read the duel state: {e}"))?;
                let (lp, chain) = field_lp_chain(&env).map_err(|e| format!("response {k}: {e}"))?;
                let current = row(
                    k as i64, st.turn as i64, env.player() as i64, st.turn_player as i64,
                    st.phase as i64, dec_state.msg_type as i64, chain, lp, duel_counts(&env),
                    opts, Pick::One(ii), Valid::all_true(), dec_state.options.len() == 1,
                );
                if let Some(on_step) = &mut on_step { on_step(step, &current, &obs); }
                if step == 0 { rows.push(current); }
            }
            if step != 0 {
                let prev = rows.last_mut().expect("the first step pushed a row");
                let mut picks = prev.pick.as_list();
                picks.push(ii);
                prev.pick = Pick::Many(picks);
                prev.forced = false;
            }
            pending = env
                .step(i as i32, &mut obs)
                .map_err(|e| format!("response {k} option {i}: the replay failed: {e}"))?;
        }
        if env.num_responses() != k + 1 {
            return Err(format!(
                "response {k}: took {} responses for one recorded one (the record's opt {:?} does not answer it)",
                env.num_responses().saturating_sub(k),
                rec.responses[k].opt
            ));
        }
        if !same(msg, &env.response(k), want) {
            return Err(format!(
                "response {k}: our replay answered {}, record {}; the record does not replay in this engine",
                crate::record::hex_encode(&env.response(k)),
                crate::record::hex_encode(want)
            ));
        }
    }
    if env.num_responses() != responses.len() {
        return Err(format!(
            "the replay took {} responses of {} and they differ from the record",
            env.num_responses(),
            responses.len()
        ));
    }
    Ok(rows)
}

fn stream_counts(state: &StreamState<'_>, extra_left: i64) -> [[i64; 7]; 2] {
    let list = |p: u32, loc: u32| state.lists.get(&(p, loc)).map_or(0, Vec::len) as i64;
    let slots = |p: u32, loc: u32| {
        state
            .slots
            .get(&(p, loc))
            .map_or(0, |v| v.iter().filter(|c| c.is_some()).count()) as i64
    };
    let mut out = [[0i64; 7]; 2];
    for p in 0..2u32 {
        let extra = if p == state.seat { extra_left } else { list(p, C::LOCATION_EXTRA) };
        out[p as usize] = [
            list(p, C::LOCATION_HAND),
            state.deck_count[p as usize] as i64,
            extra,
            list(p, C::LOCATION_GRAVE),
            list(p, C::LOCATION_REMOVED),
            slots(p, C::LOCATION_MZONE),
            slots(p, C::LOCATION_SZONE),
        ];
    }
    out
}

/// The viewer's rows of a captured client stream (`kind:"seat"`), from the stored `messages` and
/// `responses`. Matches `table.read_seat_stream`/`from_seat_stream` row for row.
pub fn table_from_seat(rec: &Record, ctx: &Ctx) -> Result<Vec<Row>, String> {
    if rec.kind != "seat" {
        return Err(format!("table_from_seat: kind is {:?}, not seat", rec.kind));
    }
    let viewer = rec.viewer.ok_or_else(|| {
        "a seat record needs viewer 0/1; add it at import (or rebuild from the stream file)".to_string()
    })?;
    let deck = rec
        .decks
        .first()
        .ok_or_else(|| "a seat record needs the viewer's deck in decks[0]".to_string())?;
    let outs: Vec<Vec<u8>> = rec
        .responses
        .iter()
        .map(|r| hex_decode(&r.r).map_err(|e| format!("response {:?}: {e}", r.r)))
        .collect::<Result<_, _>>()?;
    let mut source: Option<StreamSource<'_>> = None;
    let mut rows: Vec<Row> = Vec::new();
    let mut k = 0usize;
    let mut extra_left = deck.extra.len() as i64;
    let mut stopped: Option<String> = None;
    for (mi, hex) in rec.messages.iter().enumerate() {
        let p = hex_decode(hex).map_err(|e| format!("message {mi}: {e}"))?;
        if p.is_empty() {
            continue;
        }
        if p[0] as u32 == C::MSG_START {
            let seat = (p[1] & 0xF) as u32;
            if seat as i64 != viewer {
                return Err(format!(
                    "message {mi}: the stream starts as seat {seat} but the record says viewer {viewer}; re-import the stream"
                ));
            }
            extra_left = deck.extra.len() as i64;
            let mut src = StreamSource::new(&deck.main, &deck.extra, &ctx.cards, seat, &ctx.engine);
            src.feed(&p).map_err(|e| format!("message {mi} (start): {e}"))?;
            source = Some(src);
            continue;
        }
        if p[0] as u32 == C::MSG_MOVE && p.len() == 1 + 4 + 10 + 10 + 4 {
            let (from_con, from_loc) = (p[5], p[6]);
            let (to_con, to_loc) = (p[15], p[16]);
            if from_con as u32 == viewer as u32 && from_loc as u32 == C::LOCATION_EXTRA {
                extra_left -= 1;
            }
            if to_con as u32 == viewer as u32 && to_loc as u32 == C::LOCATION_EXTRA {
                extra_left += 1;
            }
        }
        let Some(src) = source.as_mut() else { continue };
        src.feed(&p).map_err(|e| format!("message {mi}: {e}"))?;
        // The client answers every single-option step itself; those consume response slots but are
        // not table rows (`StreamView.take_auto`).
        loop {
            if !src.needs_answer() || src.n_opts() != 1 {
                break;
            }
            let msg = src.pending_state().ok_or("missing pending select")?.msg_type;
            let resp = match src.take(0).map_err(|e| format!("message {mi}: {e}"))? {
                Some(r) => r,
                None => continue, // another step of the same response
            };
            if k >= outs.len() {
                stopped = Some("the stream ends waiting for the viewer's response (no_response)".into());
                break;
            }
            if !same(msg, &resp, &outs[k]) {
                return Err(format!(
                    "message {mi}: an automatic answer is not the stream's response {k}; the stream disagrees with the record"
                ));
            }
            k += 1;
        }
        if stopped.is_some() {
            break;
        }
        while src.needs_answer() {
            if k >= outs.len() {
                stopped = Some("the stream ends waiting for the viewer's response (no_response)".into());
                break;
            }
            let want = &outs[k];
            let dec = src
                .pending_decision()
                .map_err(|e| format!("message {mi}: {e}"))?
                .ok_or_else(|| format!("message {mi}: a pending select has no decision"))?;
            let state = src
                .pending_state()
                .cloned()
                .ok_or_else(|| format!("message {mi}: a pending select has no options"))?;
            let path_opts = state.options.clone();
            let mut budget = SEARCH_BUDGET;
            let picks = match match_path(&dec, want, 6, &mut budget)? {
                Some(p) => p,
                None => {
                    return Err(format!(
                        "message {mi}: no option reproduces response {k} ({}) at turn {} (msg {:#x}, {} options); the stream disagrees with the record",
                        crate::record::hex_encode(want),
                        src.state.turn,
                        state.msg_type,
                        path_opts.len()
                    ));
                }
            };
            let pick = if picks.len() > 1 {
                Pick::Many(picks.iter().map(|x| *x as i64).collect())
            } else {
                Pick::One(picks[0] as i64)
            };
            rows.push(row(
                k as i64,
                src.state.turn as i64,
                src.state.seat as i64,
                src.state.turn_player as i64,
                src.state.phase as i64,
                state.msg_type as i64,
                src.state.chain.len() as i64,
                [src.state.lp[0], src.state.lp[1]],
                stream_counts(&src.state, extra_left),
                opt_rows(&path_opts),
                pick,
                Valid::all_true(),
                path_opts.len() == 1,
            ));
            let mut generated = None;
            for &i in &picks {
                if generated.is_some() || !src.needs_answer() {
                    return Err(format!("message {mi}: trailing options after response {k}"));
                }
                generated = src.take(i).map_err(|e| format!("message {mi}: {e}"))?;
            }
            if !generated.is_some_and(|reply| same(state.msg_type, &reply, want)) {
                return Err(format!("message {mi}: the rebuilt decision did not produce response {k}"));
            }
            k += 1;
        }
        if stopped.is_some() {
            break;
        }
    }
    if source.is_none() {
        return Err("the record has no MSG_START; it is not a captured game stream".into());
    }
    Ok(rows)
}

/// The table of a record: the stored one, or (with `rebuild`) the one rebuilt for its source.
///
/// MyCard records cannot be replayed by our core (`table_from_full` returns the action error).
pub fn table_of(rec: &Record, ctx: &Ctx, rebuild: bool) -> Result<Vec<Row>, String> {
    if !rebuild {
        return Ok(rec.table.clone());
    }
    if rec.source == "mycard" {
        return Err(format!(
            "{}: a MyCard record replays only in MyCard's core of its date ({}); use the stored table (drop --rebuild)",
            rec.id.as_deref().unwrap_or("<record>"),
            rec.engine.core
        ));
    }
    match rec.kind.as_str() {
        "full" => table_from_full(rec, ctx),
        "seat" => table_from_seat(rec, ctx),
        other => Err(format!("kind {other:?} is neither full nor seat; fix the record or re-import it")),
    }
}

/// The card store and engine the replays need. Loading runs `decklight-cards`, never a second card
/// reader.
pub struct Ctx {
    pub engine: Engine,
    pub cards: BTreeMap<u32, CardData>,
    pub texts: decklight_cards::texts::Texts,
    /// MyCard's alt-art map (`YGO_CODE_MAP`, private data outside this repository): the server's code -> ours. Empty
    /// when the variable is unset or the file is missing: none of the map's keys is in our card DB, so only MyCard
    /// records use it.
    pub code_map: BTreeMap<u32, u32>,
    /// Card codes, sorted, for the "lowest code within 20" fallback of `canonical_code`.
    codes_sorted: Vec<u32>,
    root: PathBuf,
}

impl Ctx {
    /// A context with no cards or scripts, for reading a stored table (`table_of(..., false)` never
    /// touches it).
    pub fn empty() -> Ctx {
        Ctx {
            engine: Engine::new(),
            cards: BTreeMap::new(),
            texts: decklight_cards::texts::Texts::default(),
            code_map: BTreeMap::new(),
            codes_sorted: Vec::new(),
            root: PathBuf::new(),
        }
    }

    /// Load the repo's cards and scripts. `root` is the repository root (the folder that contains
    /// `third_party/BabelCDB` and `third_party/CardScripts`).
    pub fn load(root: &Path) -> Result<Ctx, String> {
        let cdb = root.join("third_party/BabelCDB");
        let scripts = root.join("third_party/CardScripts");
        if !cdb.join("cards.cdb").is_file() {
            return Err(format!(
                "{} is not the repository root (no third_party/BabelCDB/cards.cdb); run from the repo or set YGO_ZERO_ROOT",
                root.display()
            ));
        }
        let cards = decklight_cards::load_cards(&decklight_cards::default_cdbs(&cdb, &[]))
            .map_err(|e| format!("cannot load the card database: {e}"))?;
        if cards.is_empty() {
            return Err(format!("no cards loaded from {}; check the card pack", cdb.display()));
        }
        let index = decklight_cards::index_scripts_layered(&scripts, &[], &[])
            .map_err(|e| format!("cannot load the card scripts: {e}"))?;
        let engine = decklight_cards::build_engine(&cards, &index);
        let texts = decklight_cards::texts::Texts::load(&cdb, &[], &root.join("third_party/edopro-strings.conf"))
            .unwrap_or_default();
        let code_map = std::env::var_os("YGO_CODE_MAP")
            .map(PathBuf::from)
            .map(|p| load_code_map(&p))
            .unwrap_or_default();
        let codes_sorted: Vec<u32> = cards.keys().copied().collect();
        Ok(Ctx { engine, cards, texts, code_map, codes_sorted, root: root.to_path_buf() })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `play.stream.canonical_code`: a code in our DB's terms (MyCard alt-art map, DB alias, then the lowest
    /// code within 20); a code with no neighbour stays raw.
    pub fn canon(&self, code: u32) -> u32 {
        if self.cards.contains_key(&code) && !self.code_map.contains_key(&code) {
            return code;
        }
        let base = self.code_map.get(&code).copied().unwrap_or(code);
        if base == code && self.cards.contains_key(&code) {
            return code;
        }
        if self.cards.contains_key(&base) {
            return base;
        }
        if let Some(d) = self.cards.get(&code)
            && d.alias != 0
            && self.cards.contains_key(&d.alias)
            && base.abs_diff(d.alias) < 20
        {
            return d.alias;
        }
        let lo = base.saturating_sub(20);
        let start = self.codes_sorted.partition_point(|&c| c <= lo);
        let mut best: Option<u32> = None;
        for &c in &self.codes_sorted[start..] {
            if c >= base + 20 {
                break;
            }
            if c != base && c > lo {
                best = Some(best.map_or(c, |b| b.min(c)));
            }
        }
        best.unwrap_or(base)
    }
}

fn load_code_map(path: &Path) -> BTreeMap<u32, u32> {
    let Ok(text) = fs::read_to_string(path) else { return BTreeMap::new() };
    text.lines()
        .skip(1)
        .filter_map(|ln| {
            let mut it = ln.split('\t');
            let code = it.next()?.parse().ok()?;
            let our = it.next()?.parse().ok()?;
            Some((code, our))
        })
        .collect()
}

/// The repository root: `YGO_ZERO_ROOT`, the nearest ancestor of the working directory that has
/// `third_party/BabelCDB/cards.cdb`. No compile-time path: a shipped binary must not bake the builder's checkout
/// (plan §1.4/§4.6); set `YGO_ZERO_ROOT` when the tree is not an ancestor of the working directory.
pub fn find_root() -> Result<PathBuf, String> {
    if let Ok(r) = std::env::var("YGO_ZERO_ROOT")
        && !r.is_empty()
    {
        return Ok(PathBuf::from(r));
    }
    if let Ok(cwd) = std::env::current_dir() {
        for dir in cwd.ancestors() {
            if dir.join("third_party/BabelCDB/cards.cdb").is_file() {
                return Ok(dir.to_path_buf());
            }
        }
    }
    Err("cannot find the repository root (third_party/BabelCDB/cards.cdb); run from the ygo-zero checkout or set YGO_ZERO_ROOT".into())
}

/// A decision's `DecisionState` options as table rows, for tests and future screens.
pub fn decision_options(dec: &DecisionState) -> Vec<Opt> {
    opt_rows(&dec.options)
}
