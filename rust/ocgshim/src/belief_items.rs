//! The viewer's observation stream (`items` + `init`) for the belief reconstruction, in this
//! library (wsp). Ported from the internal belief bridge (`items` mode) so a search
//! world needs no second process or second Rust build: `OCG_ExtBeliefItems` (lib.rs) replays the
//! game record on the arbiter's own duel and returns the stream tsoj's `ObservationLog` records
//! for one viewer. The record (true seed and deck orders) is needed only HERE; the world call
//! (`belief::world`) never receives it (leak rule, docs/briefs/wsp-belief-search.md step 3).
//!
//! Based on tsoj's yugioh_ai (AGPL-3.0-or-later, c3551dc7; third_party/tsoj-belief/README.md).

use serde::Deserialize;
use serde_json::{Value, json};
use ygo_arbiter::actions::{Command, Response, encode};
use ygo_arbiter::game::{GameRecord, ObsItem, ObservationLog, Observer, init_info, run_until_prompt, setup_duel};
use ygo_arbiter::messages::Msg;
use ygo_arbiter::observe::{filter_message, filter_prompt, is_hidden_prompt, option_order, to_core_response};
use ygo_core::constants::{LOCATION_DECK, LOCATION_EXTRA, MSG_UPDATE_CARD, MSG_UPDATE_DATA};

use crate::seat_track::SeatTrack;
use crate::std_msgs::{Core, parse_message};

#[derive(Deserialize)]
struct Resp {
    #[allow(dead_code)]
    player: u32,
    hex: String,
}

fn hex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err(format!("odd hex length {}", s.len()));
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| format!("bad hex: {e}"))).collect()
}

fn i32_at(b: &[u8], o: usize) -> Result<i32, String> {
    b.get(o..o + 4).map(|s| i32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| format!("short response ({})", b.len()))
}

/// the canonical position of a core index in an option list (`observe::option_order`)
fn inv(order: &[usize], core: i64) -> Result<i64, String> {
    order.iter().position(|&x| x as i64 == core).map(|p| p as i64).ok_or_else(|| format!("core index {core} not in the player's option list"))
}

/// The arbiter's encoder's bytes for `bot`, and whether they carry the same choice as `raw`.
///
/// The bytes need not be identical: a SELECT_CARD/SELECT_TRIBUTE response can list its indices as
/// u8 (typ 2, what our C++ env sends), u16 or u32 (typ 0, what `encode` writes), and all are valid
/// core responses for the same choice. A response that does not convert, or whose re-encoding does
/// not decode back to the same `Response`, is a miss.
fn reencoded(m: &Msg, viewer: u32, bot: &Response, raw: &[u8]) -> Result<(Vec<u8>, bool), String> {
    let back = to_core_response(m, viewer, bot).map_err(|e| e.0).and_then(|c| encode(m, &c).map_err(|e| e.0))?;
    let same = back == raw || response_from_core(m, viewer, &back).is_ok_and(|b| &b == bot);
    Ok((back, same))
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
            // [typ i32][count u32][count indices]: typ 0 = u32, 1 = u16, 2 = u8; -1 = cancel.
            let typ = i32_at(raw, 0)?;
            if typ == -1 {
                Response { cancel: Some(true), ..Response::default() }
            } else {
                let n = u32::from_le_bytes(raw.get(4..8).ok_or("short select")?.try_into().unwrap()) as usize;
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let core = match typ {
                        0 => u32::from_le_bytes(raw.get(8 + 4 * i..12 + 4 * i).ok_or("short select indexes")?.try_into().unwrap()) as i64,
                        1 => u16::from_le_bytes(raw.get(8 + 2 * i..10 + 2 * i).ok_or("short select indexes")?.try_into().unwrap()) as i64,
                        _ => *raw.get(8 + i).ok_or("short select indexes")? as i64,
                    };
                    out.push(inv(order("cards"), core)? as usize);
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


/// `{"mode":"items","record":...,"responses":[...],"viewer":0|1}`: replay the record and return
/// `{items, init, prompts, turns, winner, retries}` for that viewer. The record is needed only
/// here: `items` is the player's own observation stream, `init` what the player knows before the
/// duel (own deck, own Extra Deck order, the opponent's deck sizes, the duel's settings).
pub fn dump_items(v: &Value) -> Result<Value, String> {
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
    // with_state (default true): prompts carry the viewer's board snapshot read from the duel. false = the stream
    // a room client receives without a local duel (shared-engine plan step 1 asks whether the snapshots matter).
    let with_state = v.get("with_state").and_then(Value::as_bool).unwrap_or(true);
    let mut logs = [ObservationLog::new(0, with_state), ObservationLog::new(1, with_state)];
    let mut prompt: Option<Msg> = None;
    let mut used = 0usize;
    let mut misses: Vec<Value> = Vec::new();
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
        // A response that does not convert (or does not encode back to the same bytes) would be missing from
        // the logs: the reconstruction then cannot see that choice. Record every such prompt (G2 follow-up).
        let who = p.player().unwrap_or(0);
        match response_from_core(&p, who, &raw) {
            Ok(bot) => {
                match reencoded(&p, who, &bot, &raw) {
                    Ok((_, true)) => {}
                    Ok((back, false)) => misses.push(json!({"prompt": used, "player": who, "msg": p.name(), "error": "round trip",
                                       "raw": r.hex, "back": back.iter().map(|x| format!("{x:02x}")).collect::<String>()})),
                    Err(e) => misses.push(json!({"prompt": used, "player": who, "msg": p.name(), "error": e, "raw": r.hex})),
                }
                for log in logs.iter_mut() {
                    log.response(who, &bot);
                }
            }
            Err(e) => misses.push(json!({"prompt": used, "player": who, "msg": p.name(), "error": e, "raw": r.hex})),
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
        "misses": misses,
    }))
}

/// One event of a seat's stream: one core message the server sent that seat, or that seat's own
/// response to its latest prompt (in arrival order).
#[derive(Deserialize)]
struct SeatEvent {
    #[serde(default)]
    msg: Option<String>,
    #[serde(default)]
    response: Option<String>,
}

/// A message the core sends to ask a player for a response (the arbiter's prompt types; the same
/// set `response_from_core` converts, and `decklight.engine.messages.SELECT_TYPES`).
fn is_prompt(m: &Msg) -> bool {
    use Msg::*;
    matches!(
        m,
        SelectBattlecmd { .. }
            | SelectIdlecmd { .. }
            | SelectEffectyn { .. }
            | SelectYesno { .. }
            | SelectOption { .. }
            | SelectCard { .. }
            | SelectChain { .. }
            | SelectPlace { .. }
            | SelectPosition { .. }
            | SelectTribute { .. }
            | SortChain { .. }
            | SelectCounter { .. }
            | SelectSum { .. }
            | SelectDisfield { .. }
            | SortCard { .. }
            | SelectUnselectCard { .. }
            | RockPaperScissors { .. }
            | AnnounceRace { .. }
            | AnnounceAttrib { .. }
            | AnnounceCard { .. }
            | AnnounceNumber { .. }
    )
}

/// `{"viewer":0|1,"core":"rust"|"cpp","events":[{"msg":"<hex>"}|{"response":"<hex>"},...]}`: the
/// viewer's observation stream (`items`) rebuilt from the stream its seat receives, without a duel
/// (shared-engine plan step 1). Mirrors `ObservationLog` as `dump_items` drives it with
/// `with_state = false`: a message goes through `filter_message`, a prompt (addressed to the
/// viewer) through `filter_prompt` and is pushed without a snapshot, and the viewer's response
/// converts with `response_from_core` (only when the latest prompt is not hidden). The server's
/// board refresh packets (MSG_UPDATE_DATA / MSG_UPDATE_CARD, which the core never emits) are
/// skipped and counted in `skipped`.
///
/// `core` says which core's bytes the events are: `"rust"` (default; this library's patched core)
/// or `"cpp"` (the standard edo9300 core, what EDOPro's server sends and the product plays). Their
/// formats differ for SHUFFLE_HAND / SHUFFLE_EXTRA / SHUFFLE_SET_CARD (`std_msgs.rs`).
///
/// The server also blanks codes the arbiter's view keeps (MSG_SET's, and a card-selection
/// prompt's opponent cards); a real client knows them from its own stream, so [`SeatTrack`] fills
/// them back before filtering (`restored` / `unrestorable` count those fills). Fields only the
/// patched core's trailers carry are filled from that same seat knowledge where they can be
/// (`filled`) or left as the arbiter hides them (`unknown`).
pub fn seat_items(v: &Value) -> Result<Value, String> {
    let core = Core::of_request(v).map_err(|e| format!("seat_items: {e}"))?;
    let viewer = v.get("viewer").and_then(Value::as_u64).ok_or("seat_items: no viewer")? as u32;
    if viewer > 1 {
        return Err("seat_items: viewer must be 0 or 1".into());
    }
    let events: Vec<SeatEvent> =
        serde_json::from_value(v.get("events").cloned().ok_or("seat_items: no events")?).map_err(|e| format!("events: {e}"))?;
    let mut items: Vec<ObsItem> = Vec::new();
    let mut skipped: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut misses: Vec<Value> = Vec::new();
    let mut track = SeatTrack::new(viewer);
    // ObservationLog's state: the latest prompt's hidden flag and the prompt a response answers.
    let mut hidden = false;
    let mut prompt: Option<Msg> = None;
    let mut used = 0usize; // the viewer's prompts seen (its responses' index; a seat sees only its own)
    for ev in &events {
        match (&ev.msg, &ev.response) {
            (Some(h), None) => {
                let raw = hex(h)?;
                // Server-only refresh packets: the core never emits these, so they have no Msg.
                match raw.first().copied() {
                    Some(t) if t as u32 == MSG_UPDATE_DATA => {
                        *skipped.entry("UPDATE_DATA".into()).or_default() += 1;
                        continue;
                    }
                    Some(t) if t as u32 == MSG_UPDATE_CARD => {
                        *skipped.entry("UPDATE_CARD".into()).or_default() += 1;
                        continue;
                    }
                    _ => {}
                }
                let mut m = parse_message(&raw, core).map_err(|e| format!("seat_items: message: {e}"))?;
                // The codes the server blanked but this seat's stream already showed it, filled
                // before the filter (a prompt's canonical order sorts by code). The patched core's
                // trailers (a hand shuffle's `prev`) come from that same seat knowledge first.
                track.fill(&mut m);
                track.fill_trailers(&mut m);
                track.observe(&m);
                if is_prompt(&m) {
                    // ObservationLog::prompt: the hidden flag is set for every prompt; only the
                    // viewer's visible prompt becomes an item (dump_items never passes a prompt
                    // through message(): run_until_prompt pops it from Step.messages).
                    hidden = is_hidden_prompt(&m);
                    let who = m.player().unwrap_or(viewer);
                    prompt = Some(m.clone());
                    if who == viewer {
                        if !hidden {
                            items.push(ObsItem::Prompt(filter_prompt(&m, viewer), None));
                        }
                        used += 1;
                    }
                    continue;
                } else if let Some(o) = filter_message(&m, viewer) {
                    items.push(ObsItem::Msg(o));
                }
            }
            (None, Some(h)) => {
                let raw = hex(h)?;
                let p = prompt.as_ref().ok_or("seat_items: a response with no prompt")?;
                let who = p.player().unwrap_or(viewer);
                if who != viewer {
                    continue; // another seat's response (the seat stream never carries one)
                }
                // As dump_items: convert every response it can see (a miss is recorded even for a
                // hidden prompt), and push it only when that prompt was visible.
                match response_from_core(p, who, &raw) {
                    Ok(bot) => {
                        match reencoded(p, who, &bot, &raw) {
                            Ok((_, true)) => {}
                            Ok((back, false)) => misses.push(json!({"prompt": used.saturating_sub(1), "player": who, "msg": p.name(), "error": "round trip",
                                               "raw": h, "back": back.iter().map(|x| format!("{x:02x}")).collect::<String>()})),
                            Err(e) => misses.push(json!({"prompt": used.saturating_sub(1), "player": who, "msg": p.name(), "error": e, "raw": h})),
                        }
                        if !hidden {
                            items.push(ObsItem::Response(bot));
                        }
                    }
                    Err(e) => misses.push(json!({"prompt": used.saturating_sub(1), "player": who, "msg": p.name(), "error": e, "raw": h})),
                }
            }
            _ => return Err("seat_items: an event needs exactly one of msg/response".into()),
        }
    }
    Ok(json!({"viewer": viewer, "core": core.name(), "items": items, "skipped": skipped, "misses": misses,
              "restored": track.restored, "unrestorable": track.unrestorable,
              "filled": track.filled, "unknown": track.unknown}))
}
