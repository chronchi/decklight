//! tsoj's belief reconstruction, in this library (wsp: adopt the reconstructed duel).
//!
//! `OCG_ExtBeliefAdopt` (lib.rs) runs `BeliefReplay` on the viewer's stream exactly like
//! the internal belief bridge's `world` mode (leak rule: only items + init + a
//! decklist completion, never the record, the seed or the true deck orders) and hands back the
//! reconstruction's own `ygo_core::duel::Duel` as an `OCG_Duel` our C++ env drives
//! (`cpp/ygoenv Env::adopt`). The duel is the same type and the same ygo-core copy as the env's
//! duels: no response stream is replayed, and a script panic/stop unwinds inside this copy.
//!
//! The reconstruction writes its own card database/scripts (`$YGO_ROOT/external`, ygo-arbiter);
//! `search/belief_world.BeliefAdopt` sets `YGO_ROOT` before the first call.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bot::belief::completion::{Completion, VanillaCompletion, card, fits_need, is_extra_deck};
use bot::belief::replay::BeliefReplay;
use bot::belief::tracker::{Guess, Need};
use serde_json::{Value, json};
use ygo_arbiter::game::{InitInfo, ObsItem};
use ygo_arbiter::messages::{parse, split_messages};

/// Rotates the stand-in among the completion's fitting cards, one per world: two worlds of the same
/// decision then differ in the identities they never saw (and a true-list control can hit the true
/// code, as a fair sampler does), instead of every world sharing one effect-less stand-in.
static WORLD_SEQ: AtomicU64 = AtomicU64::new(0);

struct FixedCompletion {
    main: Vec<u32>,
    extra: Vec<u32>,
    label: String,
    turn: AtomicU64,
    seed: u64,  // this world's WORLD_SEQ: the fill's random draw (fixed per world)
    stand_pool: Vec<u32>,  // sorted, distinct main-deck codes (filtered per need)
    // List stand-ins are a diagnostic mode (the leak audit's true-list control): the author's
    // replay fills never-revealed hidden cards with effect-less stand-ins so their identity can
    // never change the duel, and real cards can make a prefix replay diverge. Production worlds
    // keep the authored behaviour; the audit opts in to see the true list's cards and measure a
    // chance-level control instead of a structural zero.
    list_stand_ins: bool,
}

fn canon(c: u32) -> u32 {
    match card(c) {
        Some(d) if d.alias != 0 => d.alias,
        _ => c,
    }
}

fn mix64(mut h: u64) -> u64 {
    h ^= 0x9E37_79B9_7F4A_7C15;
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// The list minus what the viewer saw, `n` of them. When there are fewer slots than cards (the
/// reconstruction's typed stand-ins hold the rest), WHICH cards are left out is a seeded random draw
/// (`seed`: one per world). Taking the first n in decklist order (before, Claude 2026-11-22) always
/// dropped the list's tail, i.e. the traps of a .ydk, so the true Set trap was never in the world.
fn diff_fill(pool: &[u32], known: &[u32], n: usize, label: &str, seed: u64) -> Result<Vec<u32>, String> {
    let mut have: BTreeMap<u32, u32> = BTreeMap::new();
    for &c in pool {
        *have.entry(canon(c)).or_default() += 1;
    }
    let mut revealed: BTreeMap<u32, u32> = BTreeMap::new();
    for &c in known {
        *revealed.entry(canon(c)).or_default() += 1;
    }
    let mut left = have.clone();
    for (code, count) in have {
        let seen = revealed.get(&code).copied().unwrap_or(0).min(count);
        left.insert(code, count - seen);
    }
    let mut rest = Vec::new();
    for &c in pool {
        let k = left.entry(canon(c)).or_default();
        if *k > 0 {
            *k -= 1;
            rest.push(c);
        }
    }
    // seeded Fisher-Yates, then the first n
    let mut h = seed;
    for i in (1..rest.len()).rev() {
        h = mix64(h.wrapping_add(i as u64));
        rest.swap(i, (h % (i as u64 + 1)) as usize);
    }
    let mut out: Vec<u32> = rest.into_iter().take(n).collect();
    // A list shorter than the opponent's (public) pile size: pad with seeded draws, with replacement, from the
    // list's own cards, as the Determinizer does (deck_prior.fill_codes). G2 run 2: every 60-card opponent got no
    // world from a 40-card guessed list ("40 cards left after 8 revealed, 52 needed").
    if out.len() < n {
        if pool.is_empty() {
            return Err(format!("completion {label}: empty list, {n} needed"));
        }
        while out.len() < n {
            h = mix64(h.wrapping_add(out.len() as u64 + 0xA5A5));
            out.push(pool[(h % pool.len() as u64) as usize]);
        }
    }
    Ok(out)
}

impl Completion for FixedCompletion {
    fn complete(&self, known_main: &[u32], known_extra: &[u32], n_main: usize, n_extra: usize, _present: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
        let seed = self.seed;
        Ok((diff_fill(&self.main, known_main, n_main, &self.label, seed)?,
            diff_fill(&self.extra, known_extra, n_extra, &self.label, seed ^ 0x5EED)?))
    }

    fn stand_ins(&self, need: Need, _known: &[u32]) -> Vec<u32> {
        if !self.list_stand_ins {
            return VanillaCompletion::get().stand_ins(need, &[]);
        }
        // Diagnostic: a hidden card of a known kind drawn from this completion's own list (the true
        // list in the audit control), rotated per world so a control can hit the true code. Falls
        // back to the effect-less stand-ins when the list has no fitting card.
        let mut cands: Vec<u32> = self.stand_pool.iter().copied().filter(|&c| fits_need(card(c), need, true)).collect();
        if cands.is_empty() {
            return VanillaCompletion::get().stand_ins(need, &[]);
        }
        let k = self.turn.fetch_add(1, Ordering::Relaxed) as usize % cands.len();
        cands.rotate_left(k);
        cands
    }
}

// --- rehydration ---------------------------------------------------------------------------
//
// The reconstruction keeps its never-identified face-down cards as effect-less stand-ins, because
// a real card in that zone would emit prompts/triggers during the replay of the past and break the
// exact prefix (`STEER 2`, 2026-11-22 02:57; docs/briefs/wsp-belief-adopt-fix-report.md). After a
// consistent reconstruction the past is done, so only the FUTURE (the rollouts from the viewer's
// decision) is left: there each such zone can hold a real card of the completion's list that fits
// the same need (Set S/T vs Set monster), and the stand-in goes where that card was (hand/deck).
//
// The physical card objects are exchanged, so the world's card multiset is unchanged; only which
// object is in the zone changes. `ext_swap_cards` cannot do it (it refuses two different
// locations), so it is two silent `ext_place_card` moves plus an order restore by card id.

/// What one world's rehydration did (reported in the adopt JSON and the audit's counts).
#[derive(Default)]
struct Rehydrated {
    /// opponent face-down cards whose identity the viewer never saw (the stand-ins in zones)
    stand_ins: usize,
    /// those that now hold a real card of the completion's list
    swapped: usize,
    /// those left as stand-ins (no fitting hidden list card, or a move the core refused)
    left: usize,
    problems: Vec<String>,
}

/// Move `id` back to `slot` of pile `loc` of player `p` and keep the rest of the order (deck/hand
/// sequences name the physical copies the stream talks about).
fn order_into_slot(d: &mut ygo_core::duel::Duel, p: u32, loc: u32, id: u32, slot: u32) -> bool {
    let mut ids: Vec<u32> = d.ext_get_location_cards(p as u8, loc).iter().map(|&(_, cid)| cid).collect();
    ids.retain(|&x| x != id);
    let at = (slot as usize).min(ids.len());
    ids.insert(at, id);
    d.ext_set_location_order_by_id(p as u8, loc, &ids)
}

fn rehydrate(d: &mut ygo_core::duel::Duel, viewer: u32, guessed: &[(u32, Guess)], world: u64) -> Rehydrated {
    use ygo_core::constants::{LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE, POS_FACEDOWN, POS_FACEDOWN_DEFENSE};
    let opp = 1 - viewer;
    let mut out = Rehydrated::default();
    // The completion's own cards: the plain hidden slots it filled (need None). The viewer never
    // identified them, so each may take a Set card's place.
    let facts: BTreeMap<u32, &Guess> = guessed
        .iter()
        .filter(|(_, g)| g.need.is_none() && !g.extra && g.player == opp)
        .map(|(id, g)| (*id, g))
        .collect();
    let mut at: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
    for c in d.ext_get_all_cards() {
        if c[3] == 0 {
            at.insert(c[5], (c[0], c[1], c[2]));
        }
    }
    // The opponent's typed guesses (stand-ins), in card-id order: a deterministic base per world.
    let mut stands: Vec<(u32, Need, Vec<u32>)> = Vec::new();
    for (id, g) in guessed {
        let Some(need) = g.need else { continue };
        if g.player != opp {
            continue;
        }
        let Some(&(p, loc, _seq)) = at.get(id) else { continue };
        if p != opp || (loc != LOCATION_MZONE && loc != LOCATION_SZONE) {
            continue;
        }
        stands.push((*id, need, g.excluded.clone()));
    }
    stands.sort();
    out.stand_ins = stands.len();
    for (k, (sid, need, excluded)) in stands.iter().enumerate() {
        // (each swap moved cards: take the state again, by card id)
        let mut at: BTreeMap<u32, (u32, u32, u32, u32)> = BTreeMap::new();  // id -> (p, loc, seq, code)
        for c in d.ext_get_all_cards() {
            if c[3] == 0 {
                at.insert(c[5], (c[0], c[1], c[2], c[4]));
            }
        }
        let Some(&(p, zloc, zseq, _)) = at.get(sid) else {
            out.left += 1;
            continue;
        };
        if zloc != LOCATION_MZONE && zloc != LOCATION_SZONE {
            out.left += 1;  // moved out of its zone during the replay: no longer a Set card
            continue;
        }
        // candidates: the completion's cards still in the opponent's hidden piles that fit the need
        let mut cands: Vec<(u32, u32, u32, u32)> = Vec::new();  // (seq, code, id, loc), sorted
        for (id, &(cp, cloc, cseq, code)) in &at {
            if *id == *sid || cp != opp || !facts.contains_key(id) {
                continue;
            }
            if cloc != LOCATION_HAND && cloc != LOCATION_DECK {
                continue;  // a hidden list card that already showed up (field/GY) is not a candidate
            }
            if !fits_need(card(code), *need, true) || excluded.contains(&code) {
                continue;
            }
            cands.push((cseq, code, *id, cloc));
        }
        cands.sort();
        if std::env::var_os("BOT_REHYDRATE_LOG").is_some() {
            eprintln!("rehydrate: stand-in {sid} need {need:?} excluded {excluded:?} cands {:?}",
                      cands.iter().map(|&(seq, code, id, loc)| (code, loc, seq, id)).collect::<Vec<_>>());
        }
        if cands.is_empty() {
            out.left += 1;
            continue;
        }
        // A seeded uniform pick per (world, stand-in): each physical candidate equally likely, so a code
        // with more hidden copies is proportionally likelier. (A rotation from a fixed start, used before,
        // only ever reached the lowest positions: the audit control was 0/104, Claude 2026-11-22.)
        let mut h = world ^ ((k as u64) << 32) ^ ((*sid as u64) << 48) ^ 0x9E37_79B9_7F4A_7C15;
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let (cseq, ccode, cid, cloc) = cands[(h % cands.len() as u64) as usize];
        let zpos = if zloc == LOCATION_SZONE { POS_FACEDOWN } else { POS_FACEDOWN_DEFENSE };
        // The stand-in leaves its zone first (ext_place_card refuses a zone another card holds), the
        // real card takes the zone, then the stand-in goes to the replaced card's own slot.
        if !d.ext_place_card(*sid, p as u8, cloc, 0, POS_FACEDOWN) {
            out.problems.push(format!("stand-in {sid} into pile {cloc} refused"));
            out.left += 1;
            continue;
        }
        if !d.ext_place_card(cid, p as u8, zloc, zseq, zpos) {
            // (a half swap must not stay: the stand-in goes back to its zone)
            let _ = d.ext_place_card(*sid, p as u8, zloc, zseq, zpos);
            out.problems.push(format!("card {cid} into zone {zloc}/{zseq} refused"));
            out.left += 1;
            continue;
        }
        if !order_into_slot(d, p, cloc, *sid, cseq) {
            out.problems.push(format!("pile {cloc} order after the swap refused"));
        }
        out.swapped += 1;
        if std::env::var_os("BOT_REHYDRATE_LOG").is_some() {
            eprintln!("rehydrate: zone {zloc}/{zseq} stand-in {sid} <-> {ccode} ({cid}) from {cloc}/{cseq}");
        }
    }
    out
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

pub const ALLOWED: [&str; 12] = ["mode", "viewer", "items", "init", "cut", "completion", "timeout_s", "label", "debug", "stand_ins", "rehydrate", "core"];

/// ygo-zero: make the caller's completion contain every opponent card the seat has seen.
///
/// Only codes the seat saw count, never the true list: each code an observed item names for the opponent (a
/// `MOVE`/`CHAINING` field) needs one copy, and `known` (the opponent's cards public right now, one entry per
/// card) sets how many copies at least. Repeated messages about one card (hand -> field -> GY) are one copy, not
/// three. Missing copies replace unprotected duplicates, then unprotected cards from the end, so the list keeps its
/// size; no code goes past three copies. A code the card DB lacks is left alone.
fn patch_completion(main: &mut Vec<u32>, extra: &mut Vec<u32>, items: &[ObsItem], opp: u32, known: &[u32]) -> Vec<u32> {
    use bot::belief::replay::util::{jv, V};
    let mut need: BTreeMap<u32, usize> = BTreeMap::new();
    for &c in known {
        *need.entry(c).or_default() += 1;
    }
    for it in items {
        let ObsItem::Msg(m) = it else { continue };
        let v = jv(m);
        let code = v.i("code") as u32;
        if code == 0 {
            continue;
        }
        let con = v.o("con").or_else(|| v.g("from").o("con"));
        if con == Some(opp as i64) {
            need.entry(code).or_insert(1);
        }
    }
    let seen: Vec<u32> = need.keys().copied().collect();
    let protected: std::collections::HashSet<u32> = need.keys().copied().collect();
    for (code, n) in need {
        // (the tracker cannot use a code the DB lacks either; a token is never in a deck)
        match card(code) {
            None => continue,
            Some(c) if c.type_ & ygo_core::constants::TYPE_TOKEN != 0 => continue,
            Some(_) => {}
        }
        let want = n.min(3);
        let have = main.iter().filter(|&&c| c == code).count() + extra.iter().filter(|&&c| c == code).count();
        let missing = want.saturating_sub(have);
        if missing == 0 {
            continue;
        }
        let list: &mut Vec<u32> = if is_extra_deck(card(code).unwrap()) { extra } else { main };
        for _ in 0..missing {
            let dup = list
                .iter()
                .rposition(|c| !protected.contains(c) && list.iter().filter(|x| *x == c).count() > 1);
            let pos = dup.or_else(|| list.iter().rposition(|c| !protected.contains(c)));
            match pos {
                Some(i) => list[i] = code,
                None => list.push(code),
            }
        }
    }
    seen
}

/// The reconstruction and the adopted duel. `Ok((Some(duel), json))` on success (the JSON carries
/// the metadata; lib.rs adds the handle), `Ok((None, json))` when the reconstruction says no.
pub fn world(v: &Value) -> Result<(Option<ygo_core::duel::Duel>, Value), String> {
    if let Some(obj) = v.as_object() {
        for k in obj.keys() {
            if !ALLOWED.contains(&k.as_str()) {
                return Err(format!(
                    "adopt: forbidden field {k:?} reached the reconstruction (allowed: {ALLOWED:?}); pass the viewer's stream and init only, never the record, the seed or deck orders"
                ));
            }
        }
    }
    let viewer = v.get("viewer").and_then(Value::as_u64).ok_or("adopt: no viewer")? as u32;
    if viewer > 1 {
        return Err("adopt: viewer must be 0 or 1".into());
    }
    let world_seq = WORLD_SEQ.fetch_add(1, Ordering::Relaxed);
    // STEER 2 (2026-11-22 02:57): after the consistent reconstruction, give the opponent's
    // never-identified face-down cards real list cards (the future's rollouts see threats); the
    // stand-ins stay where the reconstruction put them while the past is replayed. Off only for
    // the comparison arm (`rehydrate` false).
    let do_rehydrate = v.get("rehydrate").and_then(Value::as_bool).unwrap_or(true);
    let init: InitInfo = serde_json::from_value(v.get("init").cloned().ok_or("adopt: no init")?).map_err(|e| format!("adopt: init: {e}"))?;
    let mut items: Vec<ObsItem> = serde_json::from_value(v.get("items").cloned().ok_or("adopt: no items")?).map_err(|e| format!("adopt: items: {e}"))?;
    if init.player != viewer {
        return Err(format!("adopt: init.player {} != viewer {}", init.player, viewer));
    }
    let cut = v.get("cut").and_then(Value::as_u64).map(|c| c as usize).unwrap_or(items.len());
    if cut > items.len() {
        return Err(format!("adopt: cut {cut} > {} items", items.len()));
    }
    items.truncate(cut);
    let completion: Option<&'static dyn Completion> = match v.get("completion") {
        None | Some(Value::Null) => None,
        Some(c) => {
            let mut main: Vec<u32> = serde_json::from_value(c.get("main").cloned().ok_or("adopt: completion.main")?).map_err(|e| e.to_string())?;
            let mut extra: Vec<u32> = serde_json::from_value(c.get("extra").cloned().unwrap_or_else(|| json!([]))).map_err(|e| e.to_string())?;
            // ygo-zero: the stream may name an opponent card the caller's picked list lacks (a rogue or
            // new deck: D/D/D, Angelechy, a Sky Striker mirror list not in the prior). The viewer saw
            // that code, so it belongs in the completion; without it the world cannot place the card
            // (the flow model's fill pool is the list) and the repair runs out. Patching the list keeps
            // the deck size and never adds a copy the stream did not show.
            let known: Vec<u32> = serde_json::from_value(c.get("known").cloned().unwrap_or_else(|| json!([]))).map_err(|e| format!("adopt: completion.known: {e}"))?;
            let seen = patch_completion(&mut main, &mut extra, &items, 1 - viewer, &known);
            // A card the opponent showed whose script this core was not built with is effect-less in the world:
            // no repair can reproduce its play, so say so now instead of failing the replay after the timeout.
            if let Some(e) = seen.iter().find_map(|&c| crate::missing_script(c)) {
                return Ok((None, json!({"ok": false, "seconds": 0.0, "error": e, "stage": "no_script"})));
            }
            let mut pool: Vec<u32> = main.iter().map(|&c| canon(c)).collect();
            pool.sort_unstable();
            pool.dedup();
            Some(Box::leak(Box::new(FixedCompletion {
                main,
                extra,
                label: "sampled".into(),
                turn: AtomicU64::new(world_seq),
                seed: mix64(world_seq),
                stand_pool: pool,
                list_stand_ins: v.get("stand_ins").and_then(Value::as_str) == Some("list"),
            })))
        }
    };
    let timeout = v.get("timeout_s").and_then(Value::as_f64).unwrap_or(120.0);
    // Which core's messages built the observed items (`std_msgs.rs`): a standard edo9300 stream
    // (a real room, the product's reality) carries two things this core's trailers add, so the
    // comparison tolerates exactly those fields (step.rs `same_observed`). Absent = "rust": exact,
    // as before.
    let std_core = match crate::std_msgs::Core::of_request(v).map_err(|e| format!("adopt: {e}"))? {
        crate::std_msgs::Core::Cpp => true,
        crate::std_msgs::Core::Rust => false,
    };
    let t0 = Instant::now();
    let mut br = BeliefReplay::new(viewer, init.clone(), items, completion);
    br.std_core = std_core;
    br.deadline = Some(t0 + Duration::from_secs_f64(timeout));
    // ygo-zero diagnostics: `BOT_REPLAY_LOG=1` collects the repair trail and returns it with a refusal.
    if std::env::var_os("BOT_REPLAY_LOG").is_some() {
        br.log = Some(Vec::new());
    }
    let outcome = br.build_hypothesis().and_then(|_| br.run());
    let seconds = t0.elapsed().as_secs_f64();
    let rd = match outcome {
        Ok(rd) => rd,
        Err(e) => {
            let log = br.log.take().unwrap_or_default();
            return Ok((None, json!({"ok": false, "seconds": seconds, "error": format!("{e}"), "stage": "replay", "log": log})));
        }
    };
    let Some(h) = br.hypothesis.clone() else {
        return Ok((None, json!({"ok": false, "seconds": seconds, "error": "no hypothesis", "stage": "hypothesis"})));
    };
    let Some(prompt) = br.final_prompt.clone() else {
        return Ok((None, json!({"ok": false, "seconds": seconds, "error": "the reconstruction reached no prompt", "stage": "replay"})));
    };
    // The pending prompt's raw bytes: the last message of the core's buffer, which the replay left
    // unconsumed (the core awaits this response). Its parse must be the prompt the replay stopped at.
    let mut rd = rd;
    let pending: Vec<u8> = {
        let buf = rd.d.ocg_get_message();
        let msgs = split_messages(buf);
        let last = msgs.last().ok_or("adopt: the reconstruction's core has no pending message")?;
        let parsed = parse(last).map_err(|e| format!("adopt: pending message: {}", e.0))?;
        if parsed.name() != prompt.name() || parsed.player() != prompt.player() {
            return Err(format!(
                "adopt: the reconstruction's pending message is {} (player {:?}), its final prompt {} (player {:?})",
                parsed.name(), parsed.player(), prompt.name(), prompt.player()
            ));
        }
        last.to_vec()
    };
    let bot::rduel::RDuel { mut d, .. } = rd;  // the rest (the shuffle plan) is the replay's own state
    // The past is replayed and consistent; only the rollouts from the viewer's decision see this.
    let reh = if do_rehydrate { rehydrate(&mut d, viewer, &br.guessed, world_seq) } else { Rehydrated::default() };
    let out = json!({
        "ok": true,
        "seconds": seconds,
        "viewer": viewer,
        "pending": to_hex(&pending),
        "config": init.config,
        "decks": h.decks.iter().map(|(m, e)| json!([m, e])).collect::<Vec<_>>(),
        "restarts": br.stats.restarts,
        "unknown_atoms": h.unknown_atoms,
        "rehydrate": {
            "on": do_rehydrate,
            "stand_ins": reh.stand_ins,
            "swapped": reh.swapped,
            "left": reh.left,
            "problems": reh.problems,
        },
    });
    Ok((Some(d), out))
}
