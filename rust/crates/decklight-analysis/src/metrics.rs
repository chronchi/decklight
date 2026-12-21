//! T1 game metrics over the decision table (`docs/design/analysis-v1.md` §3 "Game facts (T1)" and
//! "Key-turn criteria"), ported from the audit scripts named there. Every metric reads only the stored table,
//! `count`, `lp`, `end`/`result` and the deck lists, so it works on any record (MyCard, `.yrpX`, engine, seat
//! stream).
//!
//! Each judgment cites decisions by their step id `(turn, seat, k)` (§2). A row with any `valid` false is listed
//! in [`Metrics::invalid_steps`] and excluded from every count: shown, never judged (§5).
//!
//! Seat records (`kind:"seat"`) carry the viewer's rows only. A metric that needs the other seat's decisions
//! returns `{"refused": …, "action": "import the server .yrpX for this game"}` for that seat instead of zeros;
//! metrics built from public counts (`resources`, `kill_turn`) work for both seats.

use std::collections::{BTreeMap, BTreeSet};

use decklight_view::msg::Text;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::record::{Deck, Record, Row, StepId};

const CHAIN: i64 = 0x10;
const IDLE: i64 = 0xB;
const BATTLE: i64 = 0xA;
const HAND: i64 = 0x2;
const INITIAL_LP: i64 = 8000;
const BRICK: i64 = 2;

/// The 8-way window split of §2, in the order every report uses.
pub const WINDOWS: [&str; 8] =
    ["own_main", "battle", "own_chain", "opp_chain", "handtrap", "select", "yesno", "other"];

/// Kinds `t1_plays` counts (turn1_board.py: `PLAYS`).
const PLAY_KINDS: [&str; 3] = ["activate", "summon", "spsummon"];
/// Kinds `cards_used` counts (analysis-v1 §3: activated / summoned / set).
const USED_KINDS: [&str; 5] = ["activate", "summon", "spsummon", "mset", "sset"];

/// A seat record cannot answer for the seat whose stream is missing: refuse with the one action that fixes it.
#[derive(Clone, Debug, Serialize)]
pub struct Refusal {
    pub refused: String,
    pub action: String,
}

impl Refusal {
    fn seat(seat: i64) -> Refusal {
        Refusal {
            refused: format!("seat {seat}'s decisions are not in this seat record"),
            action: "import the server .yrpX for this game".to_string(),
        }
    }

    fn missing(message: &str) -> Refusal {
        Refusal {
            refused: message.to_string(),
            action: "import the server .yrpX for this game".to_string(),
        }
    }
}

/// One seat's value, or the refusal that says what the record is missing.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Seat<T> {
    Value(T),
    Refused(Refusal),
}

fn available(rec: &Record, seat: i64) -> bool {
    rec.kind != "seat" || rec.viewer == Some(seat)
}

fn is_valid(row: &Row) -> bool {
    row.valid.opts && row.valid.board && row.valid.codes
}

fn picked(row: &Row) -> Option<&crate::record::Opt> {
    let i = usize::try_from(row.pick.first()?).ok()?;
    row.opts.get(i)
}

fn picked_kind(row: &Row) -> Option<&str> {
    picked(row).map(|o| o.0.as_str())
}

fn has_kind(row: &Row, kind: &str) -> bool {
    row.opts.iter().any(|o| o.0 == kind)
}

fn has_activate(row: &Row) -> bool {
    has_kind(row, "activate")
}

/// The turn-1 player: the `tp` of the first turn-1 decision (turn1_board.py:8-9, `p = tp of the first turn-1
/// decision`). A seat stream that starts after turn 1 has no answer.
fn turn_player(table: &[Row]) -> Option<i64> {
    table.iter().find(|r| r.turn == 1).map(|r| r.tp)
}

/// The turn-1 player's decision id or the reason it cannot be counted.
fn turn_player_refusal(rec: &Record, tp: Option<i64>) -> Option<Refusal> {
    match tp {
        None => Some(Refusal::missing("no turn-1 decision rows in this record")),
        Some(p) if !available(rec, p) => Some(Refusal::seat(p)),
        Some(_) => None,
    }
}

/// A count with the step ids it counted (`analysis-v1.md` §2: cite every decision by `(turn, seat, k)`).
#[derive(Clone, Debug, Serialize)]
pub struct CountedSteps {
    pub count: i64,
    pub steps: Vec<StepId>,
}

impl CountedSteps {
    fn new(steps: Vec<StepId>) -> CountedSteps {
        CountedSteps { count: steps.len() as i64, steps }
    }
}

// --- termination -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct Termination {
    pub end: Option<crate::record::EndInfo>,
    /// A quit (`no_response` with the loser's LP > 0) is not a won game (§3; A#6).
    pub quit: bool,
    pub quitter: Option<i64>,
}

/// `termination`: `end` as recorded, plus the quit flag (`analysis-v1.md` §3 game facts).
pub fn termination(rec: &Record) -> Termination {
    let loser = rec
        .end
        .as_ref()
        .and_then(|e| e.winner)
        .and_then(|w| (w == 0 || w == 1).then(|| 1 - w));
    let quit = rec.end.as_ref().is_some_and(|e| e.kind == "no_response")
        && loser.is_some_and(|l| rec.end.as_ref().is_some_and(|e| e.lp[l as usize] > 0));
    Termination { end: rec.end.clone(), quit, quitter: quit.then_some(loser).flatten() }
}

// --- t1_length -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct T1Length {
    pub turn_player: Option<i64>,
    /// The turn-1 player's decisions on turn 1, excluding forced (`turn1.py:20-21`, `t1_dump_stats.py:39-44`).
    pub decisions: Seat<CountedSteps>,
    /// Both seats' turn-1 decisions, excluding forced.
    pub by_seat: [Seat<CountedSteps>; 2],
}

/// `t1_length`: decisions of the turn-1 player on turn 1, excluding forced; also both seats'
/// (`analysis-v1.md` §3; `scripts/eval/audit/turn1.py:20-21`, `t1_dump_stats.py:39-44`).
pub fn t1_length(rec: &Record) -> T1Length {
    let tp = turn_player(&rec.table);
    let count = |seat: i64| -> Seat<CountedSteps> {
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let ids = rec
            .table
            .iter()
            .filter(|r| is_valid(r) && r.turn == 1 && r.seat == seat && !r.forced)
            .map(Row::step_id)
            .collect();
        Seat::Value(CountedSteps::new(ids))
    };
    let decisions = match turn_player_refusal(rec, tp) {
        Some(r) => Seat::Refused(r),
        None => count(tp.expect("checked above")),
    };
    T1Length { turn_player: tp, decisions, by_seat: [count(0), count(1)] }
}

// --- t1_plays --------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct PlayRef {
    pub step: StepId,
    pub kind: String,
    pub code: i64,
}

#[derive(Clone, Debug, Serialize)]
pub struct T1PlaysValue {
    pub plays: i64,
    /// `<= 2` plays is a brick (`turn1_board.py:41`, `BRICK = 2`).
    pub bricked: bool,
    pub picks: Vec<PlayRef>,
}

#[derive(Clone, Debug, Serialize)]
pub struct T1Plays {
    pub turn_player: Option<i64>,
    pub plays: Seat<T1PlaysValue>,
}

/// `t1_plays`: the turn-1 player's picks of activate/summon/spsummon on turn 1, `<= 2` = brick
/// (`analysis-v1.md` §3; the internal turn-1 board audit). Forced single-option steps are not picks
/// the player made, so they are excluded as in `t1_length` (the table keeps them flagged; §2).
pub fn t1_plays(rec: &Record) -> T1Plays {
    let tp = turn_player(&rec.table);
    let plays = match turn_player_refusal(rec, tp) {
        Some(r) => Seat::Refused(r),
        None => {
            let p = tp.expect("checked above");
            let picks: Vec<PlayRef> = rec
                .table
                .iter()
                .filter(|r| is_valid(r) && r.turn == 1 && r.seat == p && !r.forced)
                .filter_map(|r| {
                    let o = picked(r)?;
                    PLAY_KINDS.contains(&o.0.as_str()).then(|| PlayRef {
                        step: r.step_id(),
                        kind: o.0.clone(),
                        code: o.1,
                    })
                })
                .collect();
            let plays = picks.len() as i64;
            Seat::Value(T1PlaysValue { plays, bricked: plays <= BRICK, picks })
        }
    };
    T1Plays { turn_player: tp, plays }
}

// --- t2_interaction --------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct T2Value {
    /// Windows (chain prompts) offering at least one activation.
    pub windows: i64,
    /// Windows in which the turn-1 player picked an activation.
    pub used: i64,
    /// `t2_interruptions`: distinct `(code, loc)` activations offered from field/GY/banished.
    pub t2_interruptions: Vec<[i64; 2]>,
    /// `t2_handtraps`: the same from the hand (hand traps).
    pub t2_handtraps: Vec<[i64; 2]>,
    /// `first_window_interruptions`: distinct non-hand activations offered in the first window with one.
    pub first_window_interruptions: i64,
    pub steps: Vec<StepId>,
    pub used_steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct T2Interaction {
    pub turn_player: Option<i64>,
    pub t2: Seat<T2Value>,
}

/// `t2_interaction`: the turn-1 player's opponent-turn-2 windows offering an activation, distinct non-hand /
/// hand activations offered (`t2_interruptions`, `t2_handtraps`), windows used, `first_window_interruptions`
/// (`analysis-v1.md` §3; the internal turn-1 board audit).
pub fn t2_interaction(rec: &Record) -> T2Interaction {
    let tp = turn_player(&rec.table);
    let t2 = match turn_player_refusal(rec, tp) {
        Some(r) => Seat::Refused(r),
        None => {
            let p = tp.expect("checked above");
            let wins: Vec<&Row> = rec
                .table
                .iter()
                .filter(|r| is_valid(r) && r.turn == 2 && r.seat == p && r.msg == CHAIN)
                .collect();
            let mut board = BTreeSet::new();
            let mut hand = BTreeSet::new();
            for r in &wins {
                for o in &r.opts {
                    if o.0 == "activate" && o.2 != HAND {
                        board.insert((o.1, o.2));
                    } else if o.0 == "activate" && o.2 == HAND {
                        hand.insert((o.1, o.2));
                    }
                }
            }
            let offered: Vec<&Row> = wins.iter().copied().filter(|r| has_activate(r)).collect();
            let used: Vec<&Row> = offered.iter().copied().filter(|r| picked_kind(r) == Some("activate")).collect();
            let first_board = offered
                .first()
                .map(|r| {
                    r.opts
                        .iter()
                        .filter(|o| o.0 == "activate" && o.2 != HAND)
                        .map(|o| (o.1, o.2))
                        .collect::<BTreeSet<_>>()
                        .len() as i64
                })
                .unwrap_or(0);
            Seat::Value(T2Value {
                windows: offered.len() as i64,
                used: used.len() as i64,
                t2_interruptions: board.into_iter().map(|(c, l)| [c, l]).collect(),
                t2_handtraps: hand.into_iter().map(|(c, l)| [c, l]).collect(),
                first_window_interruptions: first_board,
                steps: offered.iter().map(|r| r.step_id()).collect(),
                used_steps: used.iter().map(|r| r.step_id()).collect(),
            })
        }
    };
    T2Interaction { turn_player: tp, t2 }
}

// --- interaction -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct WindowCount {
    pub window: String,
    pub offered: i64,
    pub used: i64,
    pub steps: Vec<StepId>,
    pub used_steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct InteractionTurn {
    pub turn: i64,
    pub windows: Vec<WindowCount>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Interaction {
    pub by_seat: [Seat<Vec<InteractionTurn>>; 2],
}

#[derive(Default)]
struct WindowAgg {
    steps: Vec<StepId>,
    used_steps: Vec<StepId>,
}

fn window_rank(w: &str) -> usize {
    WINDOWS.iter().position(|x| *x == w).unwrap_or(WINDOWS.len())
}

/// `interaction`: per seat and turn, the windows offering an activation by `window` and how many were used
/// (`analysis-v1.md` §3; the internal behaviour-metrics audit).
pub fn interaction(rec: &Record) -> Interaction {
    let by_seat = std::array::from_fn(|s| {
        let seat = s as i64;
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let mut agg: BTreeMap<(i64, String), WindowAgg> = BTreeMap::new();
        for r in rec.table.iter().filter(|r| is_valid(r) && r.seat == seat && has_activate(r)) {
            let e = agg.entry((r.turn, r.window.clone())).or_default();
            e.steps.push(r.step_id());
            if picked_kind(r) == Some("activate") {
                e.used_steps.push(r.step_id());
            }
        }
        let mut by_turn: BTreeMap<i64, Vec<WindowCount>> = BTreeMap::new();
        for ((turn, window), e) in agg {
            by_turn.entry(turn).or_default().push(WindowCount {
                window,
                offered: e.steps.len() as i64,
                used: e.used_steps.len() as i64,
                steps: e.steps,
                used_steps: e.used_steps,
            });
        }
        let mut turns: Vec<InteractionTurn> = by_turn
            .into_iter()
            .map(|(turn, mut windows)| {
                windows.sort_by_key(|w| window_rank(&w.window));
                InteractionTurn { turn, windows }
            })
            .collect();
        turns.sort_by_key(|t| t.turn);
        Seat::Value(turns)
    });
    Interaction { by_seat }
}

// --- held_unused -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct HeldValue {
    /// Hand codes offered on the opponent's turn.
    pub held: Vec<i64>,
    /// Those picked from the hand in such a window.
    pub used: Vec<i64>,
    /// `held - used` (`behaviour_metrics.py:73`).
    pub unused: Vec<i64>,
    pub steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct HeldUnused {
    pub by_seat: [Seat<HeldValue>; 2],
}

/// `held_unused`: hand cards offered on the opponent's turn and never activated in the game
/// (`analysis-v1.md` §3; the internal behaviour-metrics audit).
pub fn held_unused(rec: &Record) -> HeldUnused {
    let by_seat = std::array::from_fn(|s| {
        let seat = s as i64;
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let mut held = BTreeSet::new();
        let mut used = BTreeSet::new();
        let mut ids = Vec::new();
        for r in rec.table.iter().filter(|r| is_valid(r) && r.seat == seat && r.tp != seat && r.msg == CHAIN) {
            let hand: BTreeSet<i64> = r
                .opts
                .iter()
                .filter(|o| o.0 == "activate" && o.2 == HAND)
                .map(|o| o.1)
                .collect();
            if hand.is_empty() {
                continue;
            }
            ids.push(r.step_id());
            held.extend(hand);
            if let Some(o) = picked(r)
                && o.0 == "activate"
                && o.2 == HAND
            {
                used.insert(o.1);
            }
        }
        let unused = held.difference(&used).copied().collect();
        Seat::Value(HeldValue {
            held: held.into_iter().collect(),
            used: used.into_iter().collect(),
            unused,
            steps: ids,
        })
    });
    HeldUnused { by_seat }
}

// --- ended_with_plays ------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct EndedWithPlays {
    pub by_seat: [Seat<CountedSteps>; 2],
}

/// `ended_with_plays`: a main phase ended (`to_battle`/`to_end`) while a summon or activation was legal
/// (`analysis-v1.md` §3; the internal behaviour-metrics audit).
pub fn ended_with_plays(rec: &Record) -> EndedWithPlays {
    let by_seat = std::array::from_fn(|s| {
        let seat = s as i64;
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let ids = rec
            .table
            .iter()
            .filter(|r| is_valid(r) && r.seat == seat && r.tp == seat && r.msg == IDLE)
            .filter(|r| matches!(picked_kind(r), Some("to_end" | "to_battle")))
            .filter(|r| PLAY_KINDS.iter().any(|k| has_kind(r, k)))
            .map(Row::step_id)
            .collect();
        Seat::Value(CountedSteps::new(ids))
    });
    EndedWithPlays { by_seat }
}

// --- attack_when_able ------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct AttackValue {
    pub opportunities: i64,
    pub attacks: i64,
    pub steps: Vec<StepId>,
    pub attack_steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AttackWhenAble {
    pub by_seat: [Seat<AttackValue>; 2],
}

/// `attack_when_able`: attacks / battle decisions offering one
/// (`analysis-v1.md` §3; the internal behaviour-metrics and board-use audits).
pub fn attack_when_able(rec: &Record) -> AttackWhenAble {
    let by_seat = std::array::from_fn(|s| {
        let seat = s as i64;
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let mut ids = Vec::new();
        let mut used = Vec::new();
        for r in rec
            .table
            .iter()
            .filter(|r| is_valid(r) && r.seat == seat && r.tp == seat && r.msg == BATTLE && has_kind(r, "attack"))
        {
            ids.push(r.step_id());
            if picked_kind(r) == Some("attack") {
                used.push(r.step_id());
            }
        }
        Seat::Value(AttackValue {
            opportunities: ids.len() as i64,
            attacks: used.len() as i64,
            steps: ids,
            attack_steps: used,
        })
    });
    AttackWhenAble { by_seat }
}

// --- resources -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct TurnResources {
    pub turn: i64,
    pub hand: i64,
    pub field: i64,
    pub hand_plus_field: i64,
    /// Hand + field lost during the turn (`max(0, start - end)`), from the public counts.
    pub spent: i64,
    /// The last decision of the turn whose `count` this is.
    pub step: StepId,
}

#[derive(Clone, Debug, Serialize)]
pub struct Resources {
    /// Public counts: both seats, also in a seat record.
    pub by_seat: [Vec<TurnResources>; 2],
}

fn hand_field(count: &[i64; 7]) -> i64 {
    count[0] + count[5] + count[6]
}

/// `resources`: per seat at each turn end, hand + field count (public) and the cards spent this turn
/// (`analysis-v1.md` §3, "new (counts)"; `count` is `[hand, deck, extra, gy, banished, mzone, szone]`).
pub fn resources(rec: &Record) -> Resources {
    let mut by_turn: BTreeMap<i64, Vec<&Row>> = BTreeMap::new();
    for r in rec.table.iter().filter(|r| is_valid(r)) {
        by_turn.entry(r.turn).or_default().push(r);
    }
    let mut out: [Vec<TurnResources>; 2] = [Vec::new(), Vec::new()];
    for (turn, rows) in by_turn {
        let first = rows.first().expect("a turn has a row");
        let last = rows.last().expect("a turn has a row");
        for (s, list) in out.iter_mut().enumerate() {
            let hand = last.count[s][0];
            let field = last.count[s][5] + last.count[s][6];
            let spent = (hand_field(&first.count[s]) - hand_field(&last.count[s])).max(0);
            list.push(TurnResources { turn, hand, field, hand_plus_field: hand + field, spent, step: last.step_id() });
        }
    }
    Resources { by_seat: out }
}

// --- kill_turn -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct KillTurn {
    /// The turn the game ended (`end.turn`, else `result.turns`).
    pub turn: Option<i64>,
    pub loser: Option<i64>,
    /// Turns in which the loser's LP fell, first step of each.
    pub lp_fell_turns: Vec<i64>,
    pub steps: Vec<StepId>,
}

/// `kill_turn`: the turn the game ended and the turns in which the loser's LP fell
/// (`analysis-v1.md` §3).
pub fn kill_turn(rec: &Record) -> KillTurn {
    let winner = rec
        .end
        .as_ref()
        .and_then(|e| e.winner)
        .or(rec.result.winner);
    let loser = winner.and_then(|w| (w == 0 || w == 1).then(|| 1 - w));
    let turn = rec.end.as_ref().map(|e| e.turn).or(Some(rec.result.turns)).filter(|t| *t > 0);
    let mut lp_fell_turns = Vec::new();
    let mut ids = Vec::new();
    if let Some(l) = loser {
        let mut prev = INITIAL_LP;
        for r in rec.table.iter().filter(|r| is_valid(r)) {
            let now = r.lp[l as usize];
            if now < prev && !lp_fell_turns.contains(&r.turn) {
                lp_fell_turns.push(r.turn);
                ids.push(r.step_id());
            }
            prev = now;
        }
    }
    KillTurn { turn, loser, lp_fell_turns, steps: ids }
}

// --- cards_used ------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct CardUse {
    pub code: i64,
    pub kind: String,
    pub window: String,
    pub steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CardOffer {
    pub code: i64,
    pub kind: String,
    pub window: String,
    pub offered: i64,
    pub steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CardsUsedSeat {
    pub used: Vec<CardUse>,
    pub offered: Vec<CardOffer>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CardsUsed {
    pub by_seat: [Seat<CardsUsedSeat>; 2],
}

/// `cards_used`: per seat, codes activated / summoned / set, with the windows they were offered in
/// (`analysis-v1.md` §3; the internal card-use audit, which offers the `(code, window)` split this
/// keeps, plus the summon/set kinds §3 asks for).
pub fn cards_used(rec: &Record) -> CardsUsed {
    let by_seat = std::array::from_fn(|s| {
        let seat = s as i64;
        if !available(rec, seat) {
            return Seat::Refused(Refusal::seat(seat));
        }
        let mut offered: BTreeMap<(i64, String, String), Vec<StepId>> = BTreeMap::new();
        let mut used: BTreeMap<(i64, String, String), Vec<StepId>> = BTreeMap::new();
        for r in rec.table.iter().filter(|r| is_valid(r) && r.seat == seat) {
            let pick = r.pick.first().and_then(|i| usize::try_from(i).ok());
            // `card_use.py:111-116`: one offer per code per window, not one per option of the same code.
            let codes: BTreeSet<(i64, String)> = r
                .opts
                .iter()
                .filter(|o| USED_KINDS.contains(&o.0.as_str()))
                .map(|o| (o.1, o.0.clone()))
                .collect();
            for (code, kind) in codes {
                offered.entry((code, kind, r.window.clone())).or_default().push(r.step_id());
            }
            if let Some(i) = pick
                && let Some(o) = r.opts.get(i)
                && USED_KINDS.contains(&o.0.as_str())
            {
                used.entry((o.1, o.0.clone(), r.window.clone())).or_default().push(r.step_id());
            }
        }
        let used = used
            .into_iter()
            .map(|((code, kind, window), steps)| CardUse { code, kind, window, steps })
            .collect();
        let offered = offered
            .into_iter()
            .map(|((code, kind, window), steps)| CardOffer {
                code,
                kind,
                window,
                offered: steps.len() as i64,
                steps,
            })
            .collect();
        Seat::Value(CardsUsedSeat { used, offered })
    });
    CardsUsed { by_seat }
}

// --- key_turns -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct KeyHit {
    /// (1) opponent's board fully answered; (2) the last activation was spent early (a later chain window
    /// offered no activation); (3) first own-turn LP loss; (4) a main phase ended with a summon or a hand
    /// activation left; (5) an invalid decision.
    pub criterion: u8,
    pub turn: i64,
    pub steps: Vec<StepId>,
    pub note: String,
    /// `ask.analysis.criterion.{1..5}` and its arguments (i18n Phase 0); `None` for a model-facing
    /// evidence note (the scoring audit), which stays English `detail`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note_msg: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note_args: Option<Map<String, Value>>,
}

impl KeyHit {
    fn new(criterion: u8, turn: i64, steps: Vec<StepId>, note: String, msg: Text) -> KeyHit {
        KeyHit { criterion, turn, steps, note, note_msg: Some(msg.msg), note_args: Some(msg.args) }
    }
}

/// Every `ask.analysis.criterion.*` key this module writes on a hit.
pub const KEYS: &[&str] = &[
    "ask.analysis.criterion.1",
    "ask.analysis.criterion.2",
    "ask.analysis.criterion.3",
    "ask.analysis.criterion.4",
    "ask.analysis.criterion.5",
];

#[derive(Clone, Debug, Serialize)]
pub struct KeyTurnsSeat {
    pub hits: Vec<KeyHit>,
    pub invalid_steps: Vec<StepId>,
}

#[derive(Clone, Debug, Serialize)]
pub struct KeyTurns {
    pub seats: [Seat<KeyTurnsSeat>; 2],
}

/// What `key_turns` is allowed to read: the table and the deck lists, never `end`, `result` or `truth`
/// (`analysis-v1.md` §3 "Key-turn criteria (chosen before the outcome is read; B#3)").
pub struct KeyInput<'a> {
    pub table: &'a [Row],
    pub decks: &'a [Deck],
}

/// The five criteria, for one seat, from the outcome-blind part of a record.
pub fn key_turns_from(input: &KeyInput<'_>, seat: i64) -> KeyTurnsSeat {
    let _ = &input.decks; // part of the allowed input, not of the criteria
    let rows: Vec<&Row> = input.table.iter().filter(|r| r.seat == seat).collect();
    let valid: Vec<&Row> = rows.iter().copied().filter(|r| is_valid(r)).collect();
    let invalid_steps: Vec<StepId> =
        rows.iter().filter(|r| !is_valid(r)).map(|r| r.step_id()).collect();
    let mut hits: Vec<KeyHit> = Vec::new();

    // (1) every activation window on an opponent's turn was used.
    let mut opp_turns: BTreeMap<i64, Vec<&Row>> = BTreeMap::new();
    for r in valid.iter().copied().filter(|r| r.tp != seat) {
        opp_turns.entry(r.turn).or_default().push(r);
    }
    for (turn, rs) in &opp_turns {
        let windows: Vec<&Row> =
            rs.iter().copied().filter(|r| r.msg == CHAIN && has_activate(r)).collect();
        if !windows.is_empty() && windows.iter().all(|r| picked_kind(r) == Some("activate")) {
            hits.push(KeyHit::new(
                1,
                *turn,
                windows.iter().map(|r| r.step_id()).collect(),
                "every activation window on the opponent's turn was used".into(),
                Text::new("ask.analysis.criterion.1"),
            ));
        }
    }

    // (2) spent early: on an opponent's turn the seat's last activation was followed, later in the same
    // turn, by at least one chain window of the seat that offered no activation (it had nothing left while
    // the opponent kept playing). Steps = the activation and those windows (§3, tightened 2026-11-25).
    for (turn, rs) in &opp_turns {
        let Some(last) = rs.iter().rev().find(|r| picked_kind(r) == Some("activate")) else {
            continue;
        };
        let windows: Vec<&Row> = rs
            .iter()
            .copied()
            .filter(|r| r.k > last.k && r.msg == CHAIN && !has_activate(r))
            .collect();
        if windows.is_empty() {
            continue;
        }
        let mut steps = vec![last.step_id()];
        steps.extend(windows.iter().map(|r| r.step_id()));
        hits.push(KeyHit::new(
            2,
            *turn,
            steps,
            "the last activation was followed by a chain window that offered no activation".into(),
            Text::new("ask.analysis.criterion.2"),
        ));
    }

    // (3) the first own-turn LP loss (compare every row, so a drop during the opponent's turn is not
    // charged to the seat's next turn). Steps = the last table row before the drop and the row that shows it
    // (any seat's row, table order), so the first step is the damage step the timeline names.
    let mut prev = INITIAL_LP;
    for r in valid.iter().copied() {
        let now = r.lp[seat as usize];
        if r.tp == seat && now < prev {
            let mut steps = Vec::new();
            if let Some(i) = input.table.iter().position(|x| x.k == r.k)
                && let Some(before) = input.table[..i].iter().rev().find(|x| is_valid(x))
            {
                steps.push(before.step_id());
            }
            steps.push(r.step_id());
            hits.push(KeyHit::new(
                3,
                r.turn,
                steps,
                format!("first own-turn LP loss ({prev} -> {now})"),
                Text::new("ask.analysis.criterion.3").int("prev", prev).int("now", now),
            ));
            break;
        }
        prev = now;
    }

    // (4) plays left: a main phase ended while a summon/spsummon option, or an activate option of a card in
    // the hand, was legal (§3, tightened 2026-11-25: an always-legal field effect is not a play left).
    for r in valid.iter().copied().filter(|r| r.tp == seat && r.msg == IDLE) {
        let hand_activate =
            r.opts.iter().any(|o| o.0 == "activate" && o.2 == HAND);
        if matches!(picked_kind(r), Some("to_end" | "to_battle"))
            && (has_kind(r, "summon") || has_kind(r, "spsummon") || hand_activate)
        {
            hits.push(KeyHit::new(
                4,
                r.turn,
                vec![r.step_id()],
                "the main phase ended while a summon or a hand activation was legal".into(),
                Text::new("ask.analysis.criterion.4"),
            ));
        }
    }

    // (5) decisions with any `valid` false: shown, never judged (§5).
    for r in rows.iter().filter(|r| !is_valid(r)) {
        hits.push(KeyHit::new(
            5,
            r.turn,
            vec![r.step_id()],
            "the decision is shown, not judged".into(),
            Text::new("ask.analysis.criterion.5"),
        ));
    }

    hits.sort_by_key(|h| (h.turn, h.criterion, h.steps.first().map(|s| s.k)));
    KeyTurnsSeat { hits, invalid_steps }
}

/// `key_turns(record, seat)`: criteria (1)-(5) of §3 "Key-turn criteria", chosen before the outcome is read.
pub fn key_turns(rec: &Record, seat: i64) -> Seat<KeyTurnsSeat> {
    if !available(rec, seat) {
        return Seat::Refused(Refusal::seat(seat));
    }
    let input = KeyInput { table: &rec.table, decks: &rec.decks };
    Seat::Value(key_turns_from(&input, seat))
}

/// Both seats' key turns (the shape [`all_metrics`] reports).
pub fn key_turns_all(rec: &Record) -> KeyTurns {
    let input = KeyInput { table: &rec.table, decks: &rec.decks };
    let seats = std::array::from_fn(|s| {
        let s = s as i64;
        if available(rec, s) {
            Seat::Value(key_turns_from(&input, s))
        } else {
            Seat::Refused(Refusal::seat(s))
        }
    });
    KeyTurns { seats }
}

// --- all metrics -----------------------------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct Metrics {
    pub termination: Termination,
    pub t1_length: T1Length,
    pub t1_plays: T1Plays,
    pub t2_interaction: T2Interaction,
    pub interaction: Interaction,
    pub held_unused: HeldUnused,
    pub ended_with_plays: EndedWithPlays,
    pub attack_when_able: AttackWhenAble,
    pub resources: Resources,
    pub kill_turn: KillTurn,
    pub cards_used: CardsUsed,
    pub key_turns: KeyTurns,
    /// Every row with any `valid` false, for both seats (shown, never judged).
    pub invalid_steps: Vec<StepId>,
}

/// Every T1 metric of one record, in the order of `analysis-v1.md` §3.
pub fn all_metrics(rec: &Record) -> Metrics {
    Metrics {
        termination: termination(rec),
        t1_length: t1_length(rec),
        t1_plays: t1_plays(rec),
        t2_interaction: t2_interaction(rec),
        interaction: interaction(rec),
        held_unused: held_unused(rec),
        ended_with_plays: ended_with_plays(rec),
        attack_when_able: attack_when_able(rec),
        resources: resources(rec),
        kill_turn: kill_turn(rec),
        cards_used: cards_used(rec),
        key_turns: key_turns_all(rec),
        invalid_steps: rec.table.iter().filter(|r| !is_valid(r)).map(Row::step_id).collect(),
    }
}

// --- corpus ----------------------------------------------------------------------------------------------------

/// A rate with its Wilson 95% interval; `n < 30` gives `estimate: "no estimate"` and no value (§3, §5).
#[derive(Clone, Debug, Serialize)]
pub struct Rate {
    pub n: usize,
    pub hits: usize,
    pub rate: Option<f64>,
    pub wilson95: Option<[f64; 2]>,
    pub estimate: String,
}

/// A mean with `n`; `n < 30` gives `estimate: "no estimate"` and no value.
#[derive(Clone, Debug, Serialize)]
pub struct Numeric {
    pub n: usize,
    pub mean: Option<f64>,
    pub estimate: String,
}

fn wilson(hits: usize, n: usize) -> Option<[f64; 2]> {
    if n == 0 {
        return None;
    }
    let z = 1.96_f64;
    let n = n as f64;
    let p = hits as f64 / n;
    let denom = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / denom;
    let margin = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / denom;
    Some([(center - margin).max(0.0), (center + margin).min(1.0)])
}

fn rate(hits: usize, n: usize) -> Rate {
    if n < 30 {
        Rate { n, hits, rate: None, wilson95: None, estimate: "no estimate".into() }
    } else {
        let r = hits as f64 / n as f64;
        Rate { n, hits, rate: Some(r), wilson95: wilson(hits, n), estimate: format!("{:.3}", r) }
    }
}

fn numeric(values: impl IntoIterator<Item = f64>) -> Numeric {
    let vals: Vec<f64> = values.into_iter().collect();
    let n = vals.len();
    if n < 30 {
        Numeric { n, mean: None, estimate: "no estimate".into() }
    } else {
        let mean = vals.iter().sum::<f64>() / n as f64;
        Numeric { n, mean: Some(mean), estimate: format!("{mean:.4}") }
    }
}

/// The corpus aggregate of the T1 metrics (§3 scope `c`: n, Wilson CI for rates, `n < 30` → "no estimate").
#[derive(Clone, Debug, Serialize)]
pub struct Corpus {
    pub games: usize,
    /// Seats a seat record could not answer for.
    pub refused_seats: usize,
    pub termination: BTreeMap<String, usize>,
    pub quit: Rate,
    pub t1_length: Numeric,
    pub t1_plays: Numeric,
    pub brick: Rate,
    pub t2_windows: Numeric,
    pub t2_used: Rate,
    /// Offered windows and used windows per `window` value (the same 8-way split).
    pub interaction: BTreeMap<String, Rate>,
    pub held_unused: Numeric,
    pub ended_with_plays: Rate,
    pub attack_when_able: Rate,
    pub resources: Numeric,
    pub kill_turn: Numeric,
    /// Used / offered picks per kind (`activate`, `summon`, `spsummon`, `mset`, `sset`).
    pub cards_used: BTreeMap<String, Rate>,
    /// Key-turn hits per criterion (`c1`..`c5`) over every seat a record can answer for.
    pub key_turns: BTreeMap<String, usize>,
}

/// Aggregate T1 metrics over records. A repeated `game` key is an error: corpus tools count distinct games
/// and exit 3 (§1, §5).
pub fn corpus(records: &[Record]) -> Result<Corpus, String> {
    let mut seen = BTreeSet::new();
    for rec in records {
        if !rec.game.is_empty() && !seen.insert(rec.game.clone()) {
            return Err(format!(
                "game {} appears more than once; corpus tools count distinct games (exit 3)",
                rec.game
            ));
        }
    }
    let mut out = Corpus {
        games: records.len(),
        refused_seats: 0,
        termination: BTreeMap::new(),
        quit: rate(0, 0),
        t1_length: numeric(Vec::new()),
        t1_plays: numeric(Vec::new()),
        brick: rate(0, 0),
        t2_windows: numeric(Vec::new()),
        t2_used: rate(0, 0),
        interaction: BTreeMap::new(),
        held_unused: numeric(Vec::new()),
        ended_with_plays: rate(0, 0),
        attack_when_able: rate(0, 0),
        resources: numeric(Vec::new()),
        kill_turn: numeric(Vec::new()),
        cards_used: BTreeMap::new(),
        key_turns: BTreeMap::new(),
    };
    let (mut quits, mut brix, mut bricks, mut t2w, mut t2n, mut t2used) =
        (0usize, 0usize, 0usize, Vec::<f64>::new(), 0usize, 0usize);
    let (mut idle, mut early, mut atk_live, mut atk) = (0usize, 0usize, 0usize, 0usize);
    let mut t1_lengths = Vec::new();
    let mut t1_play_counts = Vec::new();
    let mut held = Vec::new();
    let mut res = Vec::new();
    let mut kills = Vec::new();
    let mut windows: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut cards: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut key_hits: BTreeMap<String, usize> = BTreeMap::new();
    for rec in records {
        for seat in 0..2i64 {
            if let Seat::Value(v) = key_turns(rec, seat) {
                for h in v.hits {
                    *key_hits.entry(format!("c{}", h.criterion)).or_insert(0) += 1;
                }
            }
        }
        let t = termination(rec);
        *out.termination.entry(t.end.as_ref().map(|e| e.kind.clone()).unwrap_or_else(|| "none".into())).or_insert(0) += 1;
        quits += usize::from(t.quit);

        let tl = t1_length(rec);
        if let Seat::Value(v) = &tl.decisions {
            t1_lengths.push(v.count as f64);
        }
        let tp = t1_plays(rec);
        if let Seat::Value(v) = &tp.plays {
            t1_play_counts.push(v.plays as f64);
            brix += 1;
            bricks += usize::from(v.bricked);
        }
        if let Seat::Value(v) = &t2_interaction(rec).t2 {
            t2w.push(v.windows as f64);
            t2n += v.windows as usize;
            t2used += v.used as usize;
        }
        for seat in 0..2 {
            match &interaction(rec).by_seat[seat] {
                Seat::Value(turns) => {
                    for turn in turns {
                        for w in &turn.windows {
                            let e = windows.entry(w.window.clone()).or_default();
                            e.0 += w.offered as usize;
                            e.1 += w.used as usize;
                        }
                    }
                }
                Seat::Refused(_) => out.refused_seats += 1,
            }
            match &held_unused(rec).by_seat[seat] {
                Seat::Value(v) => held.push(v.unused.len() as f64),
                Seat::Refused(_) => {}
            }
            if let Seat::Value(v) = &ended_with_plays(rec).by_seat[seat] {
                idle += rec
                    .table
                    .iter()
                    .filter(|r| is_valid(r) && r.seat == seat as i64 && r.tp == seat as i64 && r.msg == IDLE)
                    .count();
                early += v.count as usize;
            }
            if let Seat::Value(v) = &attack_when_able(rec).by_seat[seat] {
                atk_live += v.opportunities as usize;
                atk += v.attacks as usize;
            }
            if let Seat::Value(v) = &cards_used(rec).by_seat[seat] {
                for offer in &v.offered {
                    let e = cards.entry(offer.kind.clone()).or_default();
                    e.0 += offer.offered as usize;
                }
                for u in &v.used {
                    cards.entry(u.kind.clone()).or_default().1 += 1;
                }
            }
        }
        let r = resources(rec);
        for list in &r.by_seat {
            for turn in list {
                res.push(turn.hand_plus_field as f64);
            }
        }
        let k = kill_turn(rec);
        if let Some(turn) = k.turn {
            kills.push(turn as f64);
        }
    }
    out.quit = rate(quits, records.len());
    out.t1_length = numeric(t1_lengths);
    out.t1_plays = numeric(t1_play_counts);
    out.brick = rate(bricks, brix);
    out.t2_windows = numeric(t2w);
    out.t2_used = rate(t2used, t2n);
    out.interaction = windows.into_iter().map(|(w, (n, h))| (w, rate(h, n))).collect();
    out.held_unused = numeric(held);
    out.ended_with_plays = rate(early, idle);
    out.attack_when_able = rate(atk, atk_live);
    out.resources = numeric(res);
    out.kill_turn = numeric(kills);
    out.cards_used = cards.into_iter().map(|(k, (n, h))| (k, rate(h, n))).collect();
    out.key_turns = key_hits;
    Ok(out)
}

/// The per-window rates of a requested list of windows. A window with 0 offered rows across the corpus is an
/// error: asking for a window the records never contain cannot be right (§5, exit 3).
pub fn corpus_windows(records: &[Record], wanted: &[&str]) -> Result<BTreeMap<String, Rate>, String> {
    let mut windows: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for rec in records {
        for seat in 0..2 {
            if let Seat::Value(turns) = &interaction(rec).by_seat[seat] {
                for turn in turns {
                    for w in &turn.windows {
                        let e = windows.entry(w.window.clone()).or_default();
                        e.0 += w.offered as usize;
                        e.1 += w.used as usize;
                    }
                }
            }
        }
    }
    let mut out = BTreeMap::new();
    for w in wanted {
        match windows.get(*w) {
            Some((n, h)) if *n > 0 => {
                out.insert((*w).to_string(), rate(*h, *n));
            }
            _ => {
                return Err(format!(
                    "no rows of window {w:?} in {} games; check the window name or the records (exit 3)",
                    records.len()
                ));
            }
        }
    }
    Ok(out)
}
