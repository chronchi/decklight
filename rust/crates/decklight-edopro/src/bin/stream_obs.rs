//! Step 4 part B (piece 1) gate: the policy's `Obs` built from a room's packet stream.
//!
//!     stream_obs --pairs A:B ... --games N --seed S --choice-seed C [--game-offset O]
//!                [--cdb-dir DIR] [--scripts-dir DIR] [--extra-dir DIR]...
//!                --packets FILE.gz --dump FILE.gz [--state FILE.gz]
//!
//! Plays games like `stream_frames` (same host packet stream for both seats), but the seat side is the full
//! `decklight_view::StreamObs` port of Python's `StreamView`. At every seat decision with more than one option
//! it writes the engine seat's observation next to the stream-built one, so `scripts/app/stream_obs_parity.py`
//! can compare three sides (env, Python `StreamView`, Rust `StreamObs`).
//!
//! `--packets` is the same packet file `stream_frames` writes (START, filtered messages, before/after refresh
//! packets), so `stream_dump.py` / `stream_compare.py` can read it. `--dump` is framed binary JSON+blob
//! records: a `layout` record (field offsets), a `game` record per game (post-shuffle deck lists, seed, the
//! agent's choices), one `obs` record per compared decision (blob = env Obs bytes ++ stream Obs bytes) and a
//! `take` record per pick (a multi-pick decision needs every pick to replay the packet stream in Python).
//!
//! Debug: `--state FILE.gz` writes the `stream_frames` state log after every packet; `STREAM_OBS_TRACE=1` adds
//! a `pick` record per env decision (message, step, option counts, packet index).

use std::io::Write;
use std::path::PathBuf;

use decklight_cards::{build_engine, default_cdbs, index_scripts, load_cards, parse_ydk, shuffle_main};
use decklight_core::constants as C;
use decklight_edopro::filter::{self, Refresh};
use decklight_edopro::protocol;
use decklight_view::StreamObs;
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};
use ygoenv_sys::{
    ACTION_COLS, CARD_COLS, CHAIN_COLS, DuelConfig, Env, GLOBAL_COLS, HISTORY, HISTORY_COLS, HISTORY_MAX,
    MAX_CARDS, MAX_CHAIN, MAX_OPTIONS, Obs, TCG_FLAGS,
};

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn die(msg: &str) -> ! {
    eprintln!("ALERT stream_obs: {msg}");
    std::process::exit(2)
}

fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push(char::from_digit((x >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((x & 15) as u32, 16).unwrap());
    }
    s
}


fn card_json(c: &decklight_core::query::CardState) -> Value {
    json!({
        "controller": c.controller, "location": c.location, "sequence": c.sequence, "code": c.code,
        "position": c.position, "type": c.type_, "level": c.level, "rank": c.rank,
        "attribute": c.attribute, "race": c.race, "attack": c.attack, "defense": c.defense,
        "base_attack": c.base_attack, "base_defense": c.base_defense, "owner": c.owner,
        "status": c.status, "public": c.public, "lscale": c.lscale, "rscale": c.rscale,
        "link": c.link, "link_marker": c.link_marker, "overlay": c.overlay,
        "overlay_index": c.overlay_index,
    })
}

/// The `stream_frames` state log shape, for debugging a state divergence (`--state`).
fn state_json(g: u64, seat: u8, i: usize, st: &decklight_view::StreamState) -> Value {
    let mut loc = Vec::new();
    for p in 0..2i32 {
        for location in [
            C::LOCATION_DECK, C::LOCATION_HAND, C::LOCATION_MZONE, C::LOCATION_SZONE,
            C::LOCATION_GRAVE, C::LOCATION_REMOVED, C::LOCATION_EXTRA,
        ] {
            let cards: Vec<Value> = decklight_view::StreamState::query_location(st, p as u32, location)
                .iter()
                .map(|c| c.as_ref().map(card_json).unwrap_or(Value::Null))
                .collect();
            loc.push(json!([p, location, cards]));
        }
    }
    let ((lp0, lp1), chain) = decklight_view::StreamState::field_state(st);
    json!({
        "k": "state", "g": g, "s": seat, "i": i,
        "turn": st.turn, "phase": st.phase, "first_player": st.first_player,
        "turn_player": st.turn_player,
        "field": {"lp": [lp0, lp1], "chain": chain.iter().map(|c| json!({
            "code": c.code, "controller": c.controller, "location": c.location,
            "sequence": c.sequence, "position": c.position,
            "triggering_controller": c.triggering_controller,
            "triggering_location": c.triggering_location,
            "triggering_sequence": c.triggering_sequence, "description": c.description,
        })).collect::<Vec<_>>()},
        "loc": loc,
        "memory": {"known": [st.memory.known[0], st.memory.known[1]],
                   "codes": [st.memory.codes[0], st.memory.codes[1]]},
    })
}

fn resolve_deck(s: &str) -> PathBuf {
    let p = PathBuf::from(s);
    if p.exists() {
        return p;
    }
    let pool = PathBuf::from("decks/pool").join(format!("{s}.ydk"));
    if pool.exists() { pool } else { die(&format!("deck not found: {s}")) }
}

fn deck_name(p: &PathBuf) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The raw bytes of one `Obs` (`#[repr(C)]`, all integer arrays; `check_layout` pins the C++ layout to it).
fn obs_bytes(o: &Obs) -> &[u8] {
    // SAFETY: every field is an integer array; Obs has no pointers and no interior padding (size = 48624,
    // checked by `ygoenv_sys::check_layout` against the C++ struct).
    unsafe { std::slice::from_raw_parts(o as *const Obs as *const u8, std::mem::size_of::<Obs>()) }
}

fn layout_json() -> Value {
    let f = |name: &str, off: usize, count: usize, ty: &str| json!([name, off, count, ty]);
    json!({
        "k": "layout",
        "size": std::mem::size_of::<Obs>(),
        "fields": [
            f("cards", std::mem::offset_of!(Obs, cards), MAX_CARDS * CARD_COLS, "i32"),
            f("card_mask", std::mem::offset_of!(Obs, card_mask), MAX_CARDS, "u8"),
            f("card_known", std::mem::offset_of!(Obs, card_known), MAX_CARDS, "u8"),
            f("known_code", std::mem::offset_of!(Obs, known_code), MAX_CARDS, "i32"),
            f("priv_code", std::mem::offset_of!(Obs, priv_code), MAX_CARDS, "i32"),
            f("global", std::mem::offset_of!(Obs, global), GLOBAL_COLS, "i32"),
            f("chain", std::mem::offset_of!(Obs, chain), MAX_CHAIN * CHAIN_COLS, "i32"),
            f("chain_mask", std::mem::offset_of!(Obs, chain_mask), MAX_CHAIN, "u8"),
            f("actions", std::mem::offset_of!(Obs, actions), MAX_OPTIONS * ACTION_COLS, "i32"),
            f("action_mask", std::mem::offset_of!(Obs, action_mask), MAX_OPTIONS, "u8"),
            f("history", std::mem::offset_of!(Obs, history), HISTORY * HISTORY_COLS, "i32"),
            f("history_mask", std::mem::offset_of!(Obs, history_mask), HISTORY, "u8"),
            f("hist_long", std::mem::offset_of!(Obs, hist_long), HISTORY_MAX * HISTORY_COLS, "i32"),
            f("hist_long_mask", std::mem::offset_of!(Obs, hist_long_mask), HISTORY_MAX, "u8"),
            f("obs_history", std::mem::offset_of!(Obs, obs_history), HISTORY * HISTORY_COLS, "i32"),
            f("obs_history_mask", std::mem::offset_of!(Obs, obs_history_mask), HISTORY, "u8"),
        ],
    })
}

struct Dump {
    enc: GzEncoder<Box<dyn Write>>,
}

impl Dump {
    fn new(path: &PathBuf) -> Dump {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let f = std::fs::File::create(path).unwrap_or_else(|e| die(&format!("{}: {e}", path.display())));
        Dump { enc: GzEncoder::new(Box::new(std::io::BufWriter::with_capacity(1 << 20, f)), Compression::new(6)) }
    }

    /// One framed record: u32 header length, header JSON, u32 blob length, blob.
    fn rec(&mut self, v: &Value, blob: &[u8]) {
        let hdr = serde_json::to_vec(v).unwrap_or_else(|e| die(&format!("serialize: {e}")));
        let ok = self
            .enc
            .write_all(&(hdr.len() as u32).to_le_bytes())
            .and_then(|_| self.enc.write_all(&hdr))
            .and_then(|_| self.enc.write_all(&(blob.len() as u32).to_le_bytes()))
            .and_then(|_| self.enc.write_all(blob));
        ok.unwrap_or_else(|e| die(&format!("write: {e}")));
    }

    fn finish(mut self) {
        self.enc.try_finish().unwrap_or_else(|e| die(&e.to_string()));
    }
}

fn card_tuple(o: &ygoenv_sys::Opt) -> (i32, u64, i64, Option<(u32, u32, u32)>) {
    (
        o.kind,
        o.desc,
        o.arg,
        (o.has_card != 0).then_some((o.controller, o.location, o.sequence)),
    )
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let (mut cdb, mut scripts) = (None, None);
    let mut pairs_s: Vec<String> = Vec::new();
    let (mut games, mut seed, mut cseed, mut offset) = (1u64, 0u64, 0u64, 0u64);
    let mut extra: Vec<PathBuf> = Vec::new();
    let (mut packets, mut dump, mut state_out) = (None, None, None);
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
            "--cdb-dir" => cdb = Some(PathBuf::from(need())),
            "--scripts-dir" => scripts = Some(PathBuf::from(need())),
            "--pairs" => {
                while i + 1 < argv.len() && !argv[i + 1].starts_with("--") {
                    i += 1;
                    pairs_s.push(argv[i].clone());
                }
            }
            "--games" => games = need().parse().unwrap_or_else(|_| die("--games")),
            "--seed" => seed = need().parse().unwrap_or_else(|_| die("--seed")),
            "--choice-seed" => cseed = need().parse().unwrap_or_else(|_| die("--choice-seed")),
            "--game-offset" => offset = need().parse().unwrap_or_else(|_| die("--game-offset")),
            "--extra-dir" => extra.push(PathBuf::from(need())),
            "--packets" => packets = Some(PathBuf::from(need())),
            "--dump" => dump = Some(PathBuf::from(need())),
            "--state" => state_out = Some(PathBuf::from(need())),
            s => die(&format!("unknown argument {s}")),
        }
        i += 1;
    }
    if pairs_s.is_empty() {
        die("--pairs is required");
    }
    let pair_list: Vec<(PathBuf, PathBuf)> = pairs_s
        .iter()
        .map(|it| {
            let (a, b) = it.split_once(':').unwrap_or_else(|| die(&format!("--pairs entry {it:?} needs A:B")));
            (resolve_deck(a), resolve_deck(b))
        })
        .collect();
    let cdb = cdb.unwrap_or_else(|| PathBuf::from("third_party/BabelCDB"));
    let scripts = scripts.unwrap_or_else(|| PathBuf::from("third_party/CardScripts"));
    let cards = load_cards(&default_cdbs(&cdb, &extra)).unwrap_or_else(|e| die(&e));
    let index = index_scripts(&scripts, &extra).unwrap_or_else(|e| die(&e));
    let engine = build_engine(&cards, &index);
    if cards.is_empty() || index.is_empty() {
        die("no cards or no scripts loaded");
    }
    let read = |p: &PathBuf| {
        parse_ydk(&std::fs::read_to_string(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display()))))
    };
    let decks: Vec<_> = pair_list.iter().map(|(a, b)| (read(a), read(b))).collect();

    let (pp, pd) = match (packets, dump) {
        (Some(a), Some(b)) => (a, b),
        _ => die("--packets and --dump are required"),
    };
    if let Some(parent) = pp.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let pf = std::fs::File::create(&pp).unwrap_or_else(|e| die(&format!("{}: {e}", pp.display())));
    let mut packets_out = GzEncoder::new(
        Box::new(std::io::BufWriter::with_capacity(1 << 20, pf)) as Box<dyn Write>,
        Compression::new(6),
    );
    let mut state_enc = state_out.as_ref().map(|p| {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let f = std::fs::File::create(p).unwrap_or_else(|e| die(&format!("{}: {e}", p.display())));
        GzEncoder::new(Box::new(std::io::BufWriter::with_capacity(1 << 20, f)) as Box<dyn Write>,
                       Compression::new(6))
    });
    let mut d = Dump::new(&pd);
    d.rec(&layout_json(), &[]);

    let mut env_obs = Obs::zeroed();
    let trace = std::env::var_os("STREAM_OBS_TRACE").is_some();
    let mut n_games = 0usize;
    let mut n_decisions = 0usize;
    let mut opt_total = 0usize;
    let mut opt_bad = 0usize;
    let mut missing_pending = 0usize;
    for gi in 0..games {
        let g = offset + gi;
        let (deck0, deck1) = &decks[(g as usize) % decks.len()];
        let s = seed + g;
        let (mut m0, mut m1) = (deck0.main.clone(), deck1.main.clone());
        shuffle_main(&mut m0, s, 0);
        shuffle_main(&mut m1, s, 1);
        let cfg = DuelConfig {
            main0: m0.clone(),
            extra0: deck0.extra.clone(),
            main1: m1.clone(),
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
        // auto_single: the env gives one decision per outer decision, exactly what Python's truth replay sees.
        let mut env = Env::new(&engine, &cfg, true).unwrap_or_else(|e| die(&e));
        env.set_record_trace(true);
        let pending = env.reset(&mut env_obs).unwrap_or_else(|e| die(&e));

        let mut views = [
            StreamObs::new(&m0, &deck0.extra, &cards, 0, &engine),
            StreamObs::new(&m1, &deck1.extra, &cards, 1, &engine),
        ];
        let mut pkt_i = [0usize; 2];
        let mut decisions = [0usize; 2];

        let write = |enc: &mut GzEncoder<Box<dyn Write>>, v: &Value| {
            let mut buf = serde_json::to_vec(v).unwrap_or_else(|e| die(&format!("serialize: {e}")));
            buf.push(b'\n');
            enc.write_all(&buf).unwrap_or_else(|e| die(&format!("write: {e}")));
        };
        // Deck header for Python + the same START/extra packets client_parity feeds.
        for seat in 0..2u8 {
            write(
                &mut packets_out,
                &json!({"k": "stream", "g": g, "s": seat, "main": if seat == 0 { m0.clone() } else { m1.clone() },
                        "extra": if seat == 0 { deck0.extra.clone() } else { deck1.extra.clone() }}),
            );
        }
        let feed = |seat: u8, payload: Vec<u8>,
                        views: &mut [StreamObs; 2],
                        pkt_i: &mut [usize; 2],
                        enc: &mut GzEncoder<Box<dyn Write>>,
                        state_enc: &mut Option<GzEncoder<Box<dyn Write>>>| {
            let si = seat as usize;
            views[si].feed(&payload).unwrap_or_else(|e| die(&format!("stream seat {seat}: {e}")));
            write(enc, &json!({"k": "pkt", "g": g, "s": seat, "i": pkt_i[si], "msg": hex(&payload)}));
            if let Some(se) = state_enc.as_mut() {
                let mut v = state_json(g, seat, pkt_i[si], &views[si].state);
                v["g"] = json!(g);
                write(se, &v);
            }
            pkt_i[si] += 1;
        };
        let lp = cfg.lp;
        for seat in 0..2u8 {
            let start = protocol::build_start(
                lp,
                m0.len() as u32,
                deck0.extra.len() as u32,
                m1.len() as u32,
                deck1.extra.len() as u32,
                seat,
            );
            feed(seat, start, &mut views, &mut pkt_i, &mut packets_out, &mut state_enc);
            for p in 0..2u8 {
                if let Some(pkt) =
                    filter::refresh_packet(&env, refresh_loc(p, C::LOCATION_EXTRA), seat).unwrap_or_else(|e| die(&e))
                {
                    feed(seat, pkt, &mut views, &mut pkt_i, &mut packets_out, &mut state_enc);
                }
            }
        }

        let mut sent = 0usize;
        let mut choices: Vec<i32> = Vec::new();
        let pump = |env: &Env<'_>, sent: &mut usize,
                        views: &mut [StreamObs; 2],
                        pkt_i: &mut [usize; 2],
                        enc: &mut GzEncoder<Box<dyn Write>>,
                        state_enc: &mut Option<GzEncoder<Box<dyn Write>>>| {
            while *sent < env.trace_len() {
                let raw = env.trace_msg(*sent);
                *sent += 1;
                let before = filter::before_refreshes(&raw).unwrap_or_else(|e| die(&e));
                let after = filter::after_refreshes(&raw).unwrap_or_else(|e| die(&e));
                for seat in 0..2u8 {
                    for r in &before {
                        if let Some(pkt) = filter::refresh_packet(env, *r, seat).unwrap_or_else(|e| die(&e)) {
                            feed(seat, pkt, views, pkt_i, enc, state_enc);
                        }
                    }
                    if let Some(msg) = filter::filtered_message(&raw, seat).unwrap_or_else(|e| die(&e)) {
                        feed(seat, msg, views, pkt_i, enc, state_enc);
                    }
                    for r in &after {
                        if let Some(pkt) = filter::refresh_packet(env, *r, seat).unwrap_or_else(|e| die(&e)) {
                            feed(seat, pkt, views, pkt_i, enc, state_enc);
                        }
                    }
                    // The client flushes singleton responses before the next message is read.
                    let si = seat as usize;
                    while views[si].take_auto().is_some() {}
                }
            }
        };

        if pending {
            let mut rng = SplitMix(cseed ^ g);
            let mut last_seq = i64::MIN;
            loop {
                pump(&env, &mut sent, &mut views, &mut pkt_i, &mut packets_out, &mut state_enc);
                let Some(dec) = env.decision() else { break };
                let n = env.num_options();
                if n <= 0 {
                    die(&format!("game {g}: a pending decision with no options"));
                }
                let idx = (rng.next() % n as u64) as i32;
                let seat = dec.player;
                if !(0..2).contains(&seat) {
                    die(&format!("game {g}: decision for player {seat}"));
                }
                let si = seat as usize;
                // client_parity compares the first pick of each multi-pick decision (multi-step picks keep
                // the decision id, so `dec_seq` names the outer decision).
                let seq = env.decision_seq();
                let first_pick = seq != last_seq;
                last_seq = seq;
                if trace {
                    d.rec(
                        &json!({"k": "pick", "g": g, "s": seat, "msg": dec.msg_type, "step": dec.step,
                                "n": n, "seq": seq, "first": first_pick, "pkt_i": pkt_i[si],
                                "stream_needs": views[si].needs_answer(), "stream_n": views[si].n_opts()}),
                        &[],
                    );
                }
                if views[si].needs_answer() {
                    let sopts = views[si].opts().to_vec();
                    if sopts.len() != n as usize {
                        die(&format!(
                            "game {g} seat {seat}: stream offers {} options, env {n}",
                            sopts.len()
                        ));
                    }
                    opt_total += 1;
                    let same = sopts.iter().zip(dec.options.iter()).all(|(a, b)| card_tuple(a) == card_tuple(b));
                    if !same {
                        opt_bad += 1;
                    }
                    if first_pick && n > 1 {
                        let stream_obs = views[si]
                            .obs()
                            .unwrap_or_else(|e| die(&format!("game {g} seat {seat}: obs: {e}")));
                        d.rec(
                            &json!({"k": "obs", "g": g, "s": seat, "i": decisions[si], "msg": dec.msg_type,
                                    "step": dec.step, "n": n, "choice": idx, "pkt_i": pkt_i[si],
                                    "len": obs_bytes(&stream_obs).len()}),
                            &[obs_bytes(&env_obs), obs_bytes(&stream_obs)].concat(),
                        );
                        decisions[si] += 1;
                        n_decisions += 1;
                    }
                    // Every pick is replayed from the packet stream by the Python oracle: a multi-pick
                    // decision needs every take, not only the dumped first one.
                    d.rec(
                        &json!({"k": "take", "g": g, "s": seat, "pkt_i": pkt_i[si], "msg": dec.msg_type,
                                "step": dec.step, "n": n, "choice": idx, "i": decisions[si]}),
                        &[],
                    );
                    if let Err(e) = views[si].take(idx as usize) {
                        die(&format!("game {g} seat {seat}: take: {e}"));
                    }
                } else if first_pick && n > 1 {
                    missing_pending += 1;
                }
                choices.push(idx);
                let more = env.step(idx, &mut env_obs).unwrap_or_else(|e| die(&e));
                if !more {
                    break;
                }
            }
        }
        pump(&env, &mut sent, &mut views, &mut pkt_i, &mut packets_out, &mut state_enc);
        let winner = env.winner();
        for seat in 0..2 {
            if views[seat].winner() != Some(winner) {
                die(&format!(
                    "game {g} seat {seat}: stream winner {:?} != env {winner}",
                    views[seat].winner()
                ));
            }
        }
        d.rec(
            &json!({"k": "game", "g": g, "seed": s, "choice_seed": cseed,
                    "name0": deck_name(&pair_list[(g as usize) % pair_list.len()].0),
                    "name1": deck_name(&pair_list[(g as usize) % pair_list.len()].1),
                    "main0": m0, "extra0": deck0.extra.clone(), "main1": m1,
                    "extra1": deck1.extra.clone(),
                    "flags": cfg.flags, "lp": cfg.lp, "hand": cfg.hand, "draw": cfg.draw,
                    "choices": choices, "winner": winner, "decisions": [decisions[0], decisions[1]]}),
            &[],
        );
        n_games += 1;
        println!(
            "{{\"game\":{g},\"decisions\":[{},{}],\"winner\":{winner}}}",
            decisions[0], decisions[1]
        );
        let _ = std::io::stdout().flush();
    }
    packets_out.try_finish().unwrap_or_else(|e| die(&e.to_string()));
    if let Some(se) = state_enc.as_mut() {
        se.try_finish().unwrap_or_else(|e| die(&e.to_string()));
    }
    d.finish();
    println!(
        "{}",
        json!({"games": n_games, "decisions": n_decisions, "opt_pairs": opt_total,
               "opt_tuple_mismatches": opt_bad, "missing_pending": missing_pending,
               "packets": pp.to_string_lossy(), "dump": pd.to_string_lossy()})
    );
}

fn refresh_loc(player: u8, location: u32) -> Refresh {
    Refresh::Loc { player, location }
}
