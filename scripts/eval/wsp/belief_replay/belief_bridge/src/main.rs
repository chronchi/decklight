//! Spike bridge (2026-11-21): one decklight game, replayed on tsoj's engine, then his belief
//! reconstruction (bot::belief::check::check_prefix) run on the searcher's observation stream.
//!
//! Input (one JSON file, arg 1): one job from the belief-replay harness's internal job builder.
//!
//!     belief-bridge job.json > out.json
//!
//! The game is replayed with the *core response bytes* the decklight replay submitted (PyEnv's
//! `Duel.respond` bytes, 1:1 with the core's prompts), so no option-order translation is needed to
//! reproduce it. For the belief checks each response is also turned into the bot-space `Response`
//! the arbiter logs (canonical option order, `observe::option_order`), and `encode(to_core_response)`
//! is compared with the recorded bytes: a mismatch fails that game loudly (never silently).

use std::collections::BTreeMap;
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};

use bot::belief::check::check_prefix;
use bot::belief::completion::{Completion, card};
use bot::belief::replay::BeliefReplay;
use bot::belief::tracker::PoolLoc;
use ygo_arbiter::actions::{Command, Response, encode};
use ygo_arbiter::game::{GameRecord, ObsItem, ObservationLog, Observer, init_info, run_until_prompt, setup_duel};
use ygo_arbiter::messages::Msg;
use ygo_core::constants::{LOCATION_DECK, LOCATION_EXTRA, LOCATION_OVERLAY};
use ygo_arbiter::observe::{is_hidden_prompt, option_order, to_core_response};

#[derive(Deserialize)]
struct Job {
    record: Value,
    /// the decklight replay's responses, in core-prompt order: {"player": 0|1, "hex": "..."}
    responses: Vec<Resp>,
    /// our game's result, to compare: {"winner": 0|1|2|null, "decisions": n}
    #[serde(default)]
    expect: BTreeMap<String, Value>,
    #[serde(default)]
    checks: Vec<Check>,
}

#[derive(Deserialize)]
struct Resp {
    player: u32,
    hex: String,
}

#[derive(Deserialize)]
struct Check {
    /// which viewer's stream
    viewer: u32,
    /// the global prompt ordinal of the viewer's decision (the n-th response the core asked for)
    prompt_ordinal: usize,
    /// "vanilla" | "corpus" | "fixed"
    completion: String,
    #[serde(default)]
    main: Vec<u32>,
    #[serde(default)]
    extra: Vec<u32>,
    #[serde(default = "default_timeout")]
    timeout_s: f64,
}

fn default_timeout() -> f64 {
    120.0
}

/// A completion that fills the unknown cards from a given decklist (the opponent's true list, or a
/// list our sampler proposed): the multiset difference between it and the cards already revealed.
struct FixedCompletion {
    main: Vec<u32>,
    extra: Vec<u32>,
    label: String,
}

fn canon(c: u32) -> u32 {
    match card(c) {
        Some(d) if d.alias != 0 => d.alias,
        _ => c,
    }
}

fn diff_fill(pool: &[u32], known: &[u32], n: usize, label: &str) -> Result<Vec<u32>, String> {
    // the decklist minus the copies already revealed (`known`): the cards left to guess
    let mut have: BTreeMap<u32, u32> = BTreeMap::new();
    for &c in pool {
        *have.entry(canon(c)).or_default() += 1;
    }
    let mut revealed: BTreeMap<u32, u32> = BTreeMap::new();
    for &c in known {
        *revealed.entry(canon(c)).or_default() += 1;
    }
    let mut left: BTreeMap<u32, u32> = BTreeMap::new();
    let mut out = Vec::new();
    for (&code, &count) in &have {
        let seen = revealed.get(&code).copied().unwrap_or(0).min(count);
        let k = count - seen;
        left.insert(code, k);
    }
    // in decklist order, up to n (a card never more often than its copies in the list)
    for &c in pool {
        if out.len() >= n {
            break;
        }
        let k = left.entry(canon(c)).or_default();
        if *k > 0 {
            *k -= 1;
            out.push(c);
        }
    }
    if out.len() < n {
        return Err(format!("completion {label}: {} cards left after {} revealed, {n} needed", out.len(), known.len()));
    }
    Ok(out)
}

impl Completion for FixedCompletion {
    fn complete(&self, known_main: &[u32], known_extra: &[u32], n_main: usize, n_extra: usize, _present: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
        Ok((diff_fill(&self.main, known_main, n_main, &self.label)?, diff_fill(&self.extra, known_extra, n_extra, &self.label)?))
    }
}

fn i32_at(b: &[u8], o: usize) -> Result<i32, String> {
    b.get(o..o + 4).map(|s| i32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| format!("short response ({})", b.len()))
}

/// the canonical position of a core index in an option list (`observe::option_order`)
fn inv(order: &[usize], core: i64) -> Result<i64, String> {
    order.iter().position(|&x| x as i64 == core).map(|p| p as i64).ok_or_else(|| format!("core index {core} not in the player's option list"))
}

/// The `Response` the arbiter's observation log records for the core response `raw`: the one whose
/// `to_core_response` encodes back to `raw`. Verified by the caller.
fn response_from_core(m: &Msg, viewer: u32, raw: &[u8]) -> Result<Response, String> {
    let orders = option_order(m, viewer);
    let order = |key: &str| orders.get(key).map(Vec::as_slice).unwrap_or(&[]);
    Ok(match m {
        Msg::SelectIdlecmd { .. } | Msg::SelectBattlecmd { .. } => {
            let v = i32_at(raw, 0)?;
            let action = (v & 0xffff) as usize;
            let index = (v >> 16) as i64;
            let cmds: &[Command] = if matches!(m, Msg::SelectIdlecmd { .. }) { &Command::IDLE } else { &Command::BATTLE };
            let cmd = *cmds.get(action).ok_or_else(|| format!("command {action} out of range"))?;
            match cmd.list_name() {
                Some(key) => Response::command(cmd, Some(inv(order(key), index)? as usize)),
                None => Response::command(cmd, None),
            }
        }
        Msg::SelectEffectyn { .. } | Msg::SelectYesno { .. } => Response::yes(i32_at(raw, 0)? != 0),
        Msg::SelectChain { .. } => {
            let i = i32_at(raw, 0)? as i64;
            if i < 0 { Response::pass() } else { Response::index(inv(order("chains"), i)? as usize) }
        }
        Msg::SelectOption { .. } => Response::index(i32_at(raw, 0)?.max(0) as usize),
        Msg::AnnounceNumber { .. } => Response::index(inv(order("values"), i32_at(raw, 0)? as i64)? as usize),
        Msg::SelectCard { .. } | Msg::SelectTribute { .. } | Msg::SelectSum { .. } => {
            if raw.len() == 4 && i32_at(raw, 0)? == -1 {
                Response { cancel: Some(true), ..Response::default() }
            } else {
                let n = u32::from_le_bytes(raw.get(4..8).ok_or("short select")?.try_into().unwrap()) as usize;
                let idx = raw.get(8..8 + n).ok_or("short select indexes")?;
                let mut out = Vec::with_capacity(n);
                for &i in idx {
                    out.push(inv(order("cards"), i as i64)? as usize);
                }
                Response::cards(out)
            }
        }
        Msg::SelectUnselectCard { .. } => {
            let flag = i32_at(raw, 0)?;
            if flag < 0 {
                Response { finish: Some(true), ..Response::default() }
            } else {
                let core = i32_at(raw, 4)? as i64;
                let sel = order("select_cards");
                let unsel = order("unselect_cards");
                let i = if (core as usize) < sel.len() { inv(sel, core)? } else { sel.len() as i64 + inv(unsel, core - sel.len() as i64)? };
                Response::index(i as usize)
            }
        }
        Msg::SelectPlace { .. } | Msg::SelectDisfield { .. } => {
            let places = raw.chunks_exact(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect::<Vec<_>>();
            Response { places: Some(places), ..Response::default() }
        }
        Msg::SelectPosition { .. } => Response { position: Some(i32_at(raw, 0)? as i64), ..Response::default() },
        Msg::SelectCounter { .. } => {
            let counts = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i64).collect::<Vec<_>>();
            Response { counts: Some(counts), ..Response::default() }
        }
        Msg::SortCard { .. } | Msg::SortChain { .. } => {
            let order = if raw == [0xff] { None } else { Some(raw.iter().map(|&b| b as i8 as i64).collect::<Vec<_>>()) };
            Response { order, ..Response::default() }
        }
        Msg::AnnounceRace { .. } => Response { mask: Some(u64::from_le_bytes(raw.get(0..8).ok_or("short race")?.try_into().unwrap())), ..Response::default() },
        Msg::AnnounceAttrib { .. } => Response { mask: Some(u32::from_le_bytes(raw.get(0..4).ok_or("short attrib")?.try_into().unwrap()) as u64), ..Response::default() },
        Msg::AnnounceCard { .. } => Response { code: Some(i32_at(raw, 0)? as i64), ..Response::default() },
        Msg::RockPaperScissors { .. } => Response { hand: Some(i32_at(raw, 0)? as i64), ..Response::default() },
        other => return Err(format!("no response conversion for {}", other.name())),
    })
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--serve") {
        serve();
        return;
    }
    let arg = std::env::args().nth(1).expect("usage: belief-bridge job.json | --serve");
    let job: Job = serde_json::from_str(&std::fs::read_to_string(&arg).expect("read job")).expect("parse job");
    let mut debug: Vec<Value> = Vec::new();
    match run(&job, &mut debug) {
        Ok(mut v) => {
            v["debug"] = Value::Array(debug);
            println!("{}", serde_json::to_string(&v).unwrap())
        }
        Err(e) => {
            println!("{}", json!({"fatal": e, "debug": debug}));
            std::process::exit(2);
        }
    }
}

/// `NAME` or `NAME(code)` for the messages that carry a card: what the state change involved.
fn msg_brief(m: &Msg) -> String {
    match m {
        Msg::Move { code, .. } | Msg::PosChange { code, .. } | Msg::Set { code, .. } | Msg::Summoning { code, .. }
        | Msg::Spsummoning { code, .. } | Msg::Flipsummoning { code, .. } | Msg::Chaining { code, .. } => format!("{}({code})", m.name()),
        _ => m.name().to_string(),
    }
}

fn prompt_cards(m: &Msg) -> (Vec<Value>, Vec<Value>) {
    let card = |c: &ygo_arbiter::messages::Card| json!({"code": c.code, "con": c.con, "loc": c.loc, "seq": c.seq});
    match m {
        Msg::SelectChain { chains, .. } => (
            vec![],
            chains.iter().map(|c| json!({"code": c.code, "con": c.con, "loc": c.loc, "seq": c.seq, "desc": c.desc})).collect(),
        ),
        Msg::SelectCard { cards, .. } | Msg::SelectTribute { cards, .. } | Msg::SelectSum { cards, .. } => (cards.iter().map(card).collect(), vec![]),
        Msg::SelectUnselectCard { select_cards, unselect_cards, .. } => (select_cards.iter().chain(unselect_cards).map(card).collect(), vec![]),
        _ => (vec![], vec![]),
    }
}

fn run(job: &Job, debug: &mut Vec<Value>) -> Result<Value, String> {
    let record: GameRecord = serde_json::from_value(job.record.clone()).map_err(|e| format!("record: {e}"))?;
    // The record carries the decklists and the *main* deck order only; `record.setup(None)` also
    // sorts and reshuffles the Extra Deck with `PyRandom(core_seed[0] + 1)` (game.rs:150-159), so an
    // Extra-Deck position in a SELECT_CARD picks a different monster than in our (C++) engine, where
    // the Extra Deck keeps the decklist's order. Rebuild the duel in our engine's creation order:
    // the recorded (shuffled) main deck, then the decklist's extra deck, per player. Card creation
    // order is what loads the scripts, i.e. what fixes the effect ids, i.e. the SELECT_CHAIN option
    // order (`chain_operation_sort` by effect id) -- our env creates the main deck in its shuffled
    // order (src/decklight/engine/duel.py `_add_cards(team, DECK, config.main_of(team))`).
    let creation: Vec<(u8, u32, u32)> = (0..2u8)
        .flat_map(|p| {
            let d = &record.decks[p as usize];
            record.deck_orders[p as usize]
                .iter()
                .map(move |&c| (p, LOCATION_DECK, c))
                .chain(d.extra.iter().map(move |&c| (p, LOCATION_EXTRA, c)))
        })
        .collect();
    let mut duel = setup_duel(&record.decks, record.core_seed, &record.config, &record.deck_orders, None, Some(creation.clone()), None)
        .map_err(|e| e.0)?;
    duel.ocg_start_duel();
    let mut logs = [ObservationLog::new(0, true), ObservationLog::new(1, true)];
    // (viewer, prompt ordinal, item index) of every prompt the viewer is shown
    let mut shown: Vec<(u32, usize, usize)> = Vec::new();
    let mut prompt: Option<Msg> = None;
    let mut used = 0usize;
    let (mut winner, mut turns, mut retries) = (None::<u32>, 0usize, 0usize);
    let mut bad: Vec<String> = Vec::new();
    let mut recent: Vec<String> = Vec::new();
    let mut last_sub: Option<(usize, String, String, u32, Vec<String>)> = None;
    let mut first_retry: Option<serde_json::Value> = None;
    loop {
        let step = run_until_prompt(&mut duel, prompt.as_ref()).map_err(|e| e.0)?;
        for m in &step.messages {
            recent.push(msg_brief(m));
            if recent.len() > 16 {
                recent.remove(0);
            }
            match m {
                Msg::Win { player, .. } => winner = Some(*player),
                Msg::NewTurn { .. } => turns += 1,
                Msg::Retry {} => {
                    retries += 1;
                    if first_retry.is_none()
                        && let Some((u, name, hexs, player, ctx)) = &last_sub
                    {
                        first_retry = Some(json!({"prompt": u, "name": name, "hex": hexs, "player": player, "context": ctx}));
                    }
                }
                _ => {}
            }
            for log in logs.iter_mut() {
                log.message(m);
            }
        }
        if step.ended {
            break;
        }
        if winner.is_some() {
            // a WIN arrived but the port still asks for a response (our core ends the duel there:
            // the record has no response for it). Not part of the game; noted, not answered.
            bad.push(format!("prompt {used} asked after the duel's WIN ({})", step.prompt.as_ref().map(Msg::name).unwrap_or("-")));
            break;
        }
        let p = step.prompt.ok_or("core awaits a response with no prompt")?;
        let ord = used;
        let hidden = is_hidden_prompt(&p);
        for (i, log) in logs.iter_mut().enumerate() {
            let before = log.items.len();
            log.prompt(&p, &mut duel);
            if p.player() == Some(i as u32) && !hidden && log.items.len() > before && matches!(log.items.last(), Some(ObsItem::Prompt(..))) {
                shown.push((i as u32, ord, log.items.len() - 1));
            }
        }
        let (cards, chains) = prompt_cards(&p);
        debug.push(json!({"ord": used, "name": p.name(), "player": p.player(), "state": duel.ext_get_info(), "cards": cards, "chains": chains, "recent": recent}));
        let r = job.responses.get(used).ok_or_else(|| format!("the core asked prompt {used}, the record has {}", job.responses.len()))?;
        if p.player() != Some(r.player) {
            return Err(format!(
                "prompt {used} ({}) is for player {:?}, the record answered it as player {}; state {:?}, recent {:?}",
                p.name(), p.player(), r.player, duel.ext_get_info(), recent
            ));
        }
        let raw = hex(&r.hex)?;
        let bot = match response_from_core(&p, r.player, &raw) {
            Ok(x) => x,
            Err(e) => {
                bad.push(format!("prompt {used} ({}): {e}", p.name()));
                Default::default()
            }
        };
        // the invariant: the bot-space response the arbiter would log encodes back to the same bytes
        if let Ok(core) = to_core_response(&p, r.player, &bot)
            && let Ok(again) = encode(&p, &core)
            && again != raw
        {
            bad.push(format!("prompt {used} ({}): response round trip differs ({:?} vs {:?})", p.name(), again, raw));
        }
        for log in logs.iter_mut() {
            log.response(r.player, &bot);
        }
        last_sub = Some((used, p.name().to_string(), r.hex.clone(), r.player, recent.clone()));
        duel.ocg_set_response(&raw);
        prompt = Some(p);
        used += 1;
        if used > 20_000 {
            return Err("more than 20000 prompts".into());
        }
    }
    let mut out = json!({
        "prompts": used,
        "responses": job.responses.len(),
        "turns": turns,
        "winner": winner,
        "retries": retries,
        "items": [logs[0].items.len(), logs[1].items.len()],
        "bad": bad,
        "first_retry": first_retry,
        "expect": job.expect,
    });
    if !job.checks.is_empty() {
        let init_duel = setup_duel(&record.decks, record.core_seed, &record.config, &record.deck_orders, None, Some(creation.clone()), None)
            .map_err(|e| e.0)?;
        let mut results = Vec::new();
        for c in &job.checks {
            let cut = shown.iter().find(|&&(v, o, _)| v == c.viewer && o == c.prompt_ordinal).map(|&(_, _, i)| i + 1);
            let Some(cut) = cut else {
                results.push(json!({"viewer": c.viewer, "prompt_ordinal": c.prompt_ordinal, "ok": false, "error": "prompt not shown to the viewer"}));
                continue;
            };
            let init = init_info(&record, &init_duel, c.viewer);
            let fixed = Box::leak(Box::new(FixedCompletion { main: c.main.clone(), extra: c.extra.clone(), label: c.completion.clone() }));
            let completion: Option<&'static dyn Completion> = match c.completion.as_str() {
                "vanilla" => None,
                "corpus" => Some(bot::belief::completion::CorpusCompletion::get().map_err(|e| e)?),
                "fixed" => Some(fixed),
                other => return Err(format!("unknown completion {other}")),
            };
            let t0 = std::time::Instant::now();
            let res = check_prefix(&init, &logs[c.viewer as usize].items, cut, false, completion, Some(Duration::from_secs_f64(c.timeout_s)));
            results.push(json!({
                "viewer": c.viewer, "prompt_ordinal": c.prompt_ordinal, "cut": cut, "completion": c.completion,
                "ok": res.ok, "stage": res.stage, "error": res.error, "seconds": res.seconds,
                "restarts": res.restarts, "fixes": res.fixes, "repairs": res.repairs,
                "end_ignored": res.end_ignored, "timeout": res.timeout,
                "first_difference": res.details.get("first_difference"),
                "wall": t0.elapsed().as_secs_f64(),
            }));
        }
        out["checks"] = Value::Array(results);
    }
    Ok(out)
}

fn to_hex(b: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &c in b {
        s.push(H[(c >> 4) as usize] as char);
        s.push(H[(c & 15) as usize] as char);
    }
    s
}

fn hex(s: &str) -> Result<Vec<u8>, String> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2).ok_or("odd hex")?, 16).map_err(|e| e.to_string())).collect()
}

// ---------------------------------------------------------------------------------------------
// Step 2 of docs/briefs/wsp-belief-search.md: a persistent process that (a) dumps one player's
// observation stream of a decklight record (`items`) and (b) reconstructs a world from that stream
// alone (`world`). The two modes are separate calls so the reconstruction never receives the true
// seed, the opponent's stream or the true deck orders: `world` refuses any other field, and a
// separate `items` call (which owns the record) produces its input.
// ---------------------------------------------------------------------------------------------

fn serve() {
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let out = match serde_json::from_str::<Value>(&line) {
            Ok(v) => match v.get("mode").and_then(Value::as_str).unwrap_or("") {
                "items" => dump_items(&v),
                "world" => belief_world(&v),
                other => Err(format!("unknown mode {other:?}")),
            },
            Err(e) => Err(format!("bad json: {e}")),
        };
        let out = out.unwrap_or_else(|e| json!({"fatal": e}));
        let _ = writeln!(stdout, "{}", serde_json::to_string(&out).unwrap());
        let _ = stdout.flush();
    }
}

/// `{"mode":"items","record":...,"responses":[...],"viewer":0|1}`: replay the record and return
/// `{items, init, prompts, turns, winner, retries}` for that viewer. The record is needed only
/// here: `items` is the player's own observation stream, `init` what the player knows before the
/// duel (own deck, own Extra Deck order, the opponent's deck sizes, the duel's settings).
fn dump_items(v: &Value) -> Result<Value, String> {
    let record: GameRecord = serde_json::from_value(v.get("record").cloned().ok_or("items: no record")?).map_err(|e| format!("record: {e}"))?;
    let responses: Vec<Resp> = serde_json::from_value(v.get("responses").cloned().ok_or("items: no responses")?).map_err(|e| format!("responses: {e}"))?;
    let viewer = v.get("viewer").and_then(Value::as_u64).ok_or("items: no viewer")? as u32;
    if viewer > 1 {
        return Err("items: viewer must be 0 or 1".into());
    }
    // Stop once this many core prompts have been answered: the next prompt is the decision. The
    // searcher's live env reports `core_responses`, so the dump needs no knowledge of the future.
    let stop_after = v.get("stop_after").and_then(Value::as_u64).map(|n| n as usize);
    let creation: Vec<(u8, u32, u32)> = (0..2u8)
        .flat_map(|p| {
            let d = &record.decks[p as usize];
            record.deck_orders[p as usize]
                .iter()
                .map(move |&c| (p, LOCATION_DECK, c))
                .chain(d.extra.iter().map(move |&c| (p, LOCATION_EXTRA, c)))
        })
        .collect();
    let mut duel = setup_duel(&record.decks, record.core_seed, &record.config, &record.deck_orders, None, Some(creation.clone()), None).map_err(|e| e.0)?;
    duel.ocg_start_duel();
    let mut logs = [ObservationLog::new(0, true), ObservationLog::new(1, true)];
    let mut prompt: Option<Msg> = None;
    let mut used = 0usize;
    let (mut winner, mut turns, mut retries) = (None::<u32>, 0usize, 0usize);
    loop {
        let step = run_until_prompt(&mut duel, prompt.as_ref()).map_err(|e| e.0)?;
        for m in &step.messages {
            match m {
                Msg::Win { player, .. } => winner = Some(*player),
                Msg::NewTurn { .. } => turns += 1,
                Msg::Retry {} => retries += 1,
                _ => {}
            }
            for log in logs.iter_mut() {
                log.message(m);
            }
        }
        if step.ended || winner.is_some() {
            break;
        }
        let p = step.prompt.ok_or("core awaits a response with no prompt")?;
        for log in logs.iter_mut() {
            log.prompt(&p, &mut duel);
        }
        if stop_after == Some(used) {
            break; // this prompt is the decision: its response is not part of the stream yet
        }
        let r = responses.get(used).ok_or_else(|| format!("the core asked prompt {used}, the record has {}", responses.len()))?;
        let raw = hex(&r.hex)?;
        // the arbiter's observation log wants the bot-space response (canonical option order)
        if let Ok(bot) = response_from_core(&p, p.player().unwrap_or(0), &raw) {
            for log in logs.iter_mut() {
                log.response(p.player().unwrap_or(0), &bot);
            }
        }
        duel.ocg_set_response(&raw);
        prompt = Some(p);
        used += 1;
        if used > 20_000 {
            return Err("more than 20000 prompts".into());
        }
    }
    let fresh = setup_duel(&record.decks, record.core_seed, &record.config, &record.deck_orders, None, Some(creation), None).map_err(|e| e.0)?;
    let init = init_info(&record, &fresh, viewer);
    Ok(json!({
        "viewer": viewer,
        "items": logs[viewer as usize].items,
        "init": init,
        "prompts": used,
        "turns": turns,
        "winner": winner,
        "retries": retries,
    }))
}

/// `{"mode":"world", "viewer", "items", "init", "cut", "completion": {"main","extra"}|null,
///   "timeout_s"}`: reconstruct the world from the viewer's own stream and return the recipe our
/// env needs: both decklists, the main-deck orders (bottom first), the Extra-Deck orders and the
/// duel settings. Refuses anything else: the true seed and the true deck orders must never reach
/// this function (docs/briefs/wsp-belief-search.md step 3).
fn belief_world(v: &Value) -> Result<Value, String> {
    const ALLOWED: [&str; 8] = ["mode", "viewer", "items", "init", "cut", "completion", "timeout_s", "label"];
    if let Some(obj) = v.as_object() {
        for k in obj.keys() {
            if !ALLOWED.contains(&k.as_str()) {
                return Err(format!(
                    "world: forbidden field {k:?} reached the reconstruction (allowed: {ALLOWED:?}); pass the viewer's stream and init only, never the record, the seed or deck orders"
                ));
            }
        }
    }
    let viewer = v.get("viewer").and_then(Value::as_u64).ok_or("world: no viewer")? as u32;
    if viewer > 1 {
        return Err("world: viewer must be 0 or 1".into());
    }
    let init: ygo_arbiter::game::InitInfo = serde_json::from_value(v.get("init").cloned().ok_or("world: no init")?).map_err(|e| format!("world: init: {e}"))?;
    let mut items: Vec<ObsItem> = serde_json::from_value(v.get("items").cloned().ok_or("world: no items")?).map_err(|e| format!("world: items: {e}"))?;
    if init.player != viewer {
        return Err(format!("world: init.player {} != viewer {}", init.player, viewer));
    }
    let cut = v.get("cut").and_then(Value::as_u64).map(|c| c as usize).unwrap_or(items.len());
    if cut > items.len() {
        return Err(format!("world: cut {cut} > {} items", items.len()));
    }
    items.truncate(cut);
    let completion: Option<&'static dyn Completion> = match v.get("completion") {
        None | Some(Value::Null) => None,
        Some(c) => {
            let main: Vec<u32> = serde_json::from_value(c.get("main").cloned().ok_or("world: completion.main")?).map_err(|e| e.to_string())?;
            let extra: Vec<u32> = serde_json::from_value(c.get("extra").cloned().unwrap_or_else(|| json!([]))).map_err(|e| e.to_string())?;
            Some(Box::leak(Box::new(FixedCompletion { main, extra, label: "sampled".into() })))
        }
    };
    let timeout = v.get("timeout_s").and_then(Value::as_f64).unwrap_or(120.0);
    let t0 = std::time::Instant::now();
    let mut br = BeliefReplay::new(viewer, init.clone(), items, completion);
    br.deadline = Some(t0 + Duration::from_secs_f64(timeout));
    let outcome = br.build_hypothesis().and_then(|_| br.run());
    let seconds = t0.elapsed().as_secs_f64();
    let Some(h) = br.hypothesis.clone() else {
        return Ok(json!({"ok": false, "seconds": seconds, "error": "no hypothesis", "stage": "hypothesis"}));
    };
    match outcome {
        Ok(duel) => {
            // The exact pile orders by unique card id: our env creates the cards in the same
            // creation order (so the ids match), then applies these (duplicate codes need it).
            // A fresh build of the same hypothesis: full piles (the replayed duel has drawn from them),
            // with the reconstruction's copy identities, before StartDuel.
            let fresh = br.build_duel().ok();
            let ids = |p: u32, loc: u32| -> Vec<u32> {
                let d = fresh.as_ref().unwrap_or(&duel);
                d.location_cards(p, loc).iter().map(|x| x.1).collect()
            };
            // The observed random outcomes of the stream (his build_duel pushes them the same way)
            // and the shuffle outcomes of the hypothesis: our env queues them before the duel starts.
            let (mut coins, mut dice, mut rsel): (Vec<u32>, Vec<u32>, Vec<Value>) = (vec![], vec![], vec![]);
            for item in &br.items {
                let ObsItem::Msg(m) = item else { continue };
                match m {
                    Msg::TossCoin { results, .. } => coins.extend(results),
                    Msg::TossDice { results, .. } => dice.extend(results),
                    Msg::RandomSelected { cards, .. } => {
                        for c in cards {
                            let pos = if c.loc & LOCATION_OVERLAY != 0 { c.pos } else { 0 };
                            rsel.push(json!([c.con, c.loc, c.seq, pos]));
                        }
                    }
                    _ => {}
                }
            }
            let forced_shuffles: Vec<Value> = h
                .shuffles
                .iter()
                .filter_map(|sh| match sh.location {
                    PoolLoc::Loc(l) => Some(json!([sh.player, l, sh.codes])),
                    PoolLoc::Set => None,
                })
                .collect();
            Ok(json!({
            "ok": true,
            "seconds": seconds,
            "restarts": br.stats.restarts,
            "unknown_atoms": h.unknown_atoms,
            "decks": h.decks.iter().map(|(m, e)| json!([m, e])).collect::<Vec<_>>(),
            "deck_orders": h.deck_orders,
            "extra_orders": h.extra_orders,
            "config": init.config,
            "viewer": viewer,
            // every response the reconstruction submitted, in order (player, core bytes, prompt):
            // our env replays this stream exactly (cpp/ygoenv Env::replay_raw).
            "trace": br.trace.iter().map(|(p, b, n)| json!([p, to_hex(b), n])).collect::<Vec<_>>(),
            "deck_ids": [ids(0, LOCATION_DECK), ids(1, LOCATION_DECK)],
            "extra_ids": [ids(0, LOCATION_EXTRA), ids(1, LOCATION_EXTRA)],
            "forced_shuffles": forced_shuffles,
            "forced_set_shuffles": h.set_card_shuffles,
            "forced_coins": coins,
            "forced_dice": dice,
            "forced_random_selects": rsel,
            }))
        }
        Err(e) => Ok(json!({
            "ok": false,
            "seconds": seconds,
            "restarts": br.stats.restarts,
            "error": format!("{e}"),
            "unknown_atoms": h.unknown_atoms,
        })),
    }
}
