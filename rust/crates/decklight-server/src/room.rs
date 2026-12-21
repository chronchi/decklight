//! A2b-3c rooms: a person against a person over the EDOPro protocol (spec `docs/ui/mocks/room-ui.md`, ADR 0010 §5).
//!
//! * **Host**: the app runs a `DuelHost` (two remote seats, LAN discovery on) on a free port from 7911, then joins
//!   it itself over 127.0.0.1 like any other client. EDOPro desktop and other decklight apps join the same port.
//! * **Join**: a `RoomSession` connects to `host:port` (our host, EDOPro's LAN host or a Multirole room).
//!
//! Either way the app is an ordinary EDOPro client: a `RoomSession` thread speaks CTOS/STOC on the socket, keeps
//! the lobby state for `room` frames, and during the duel folds every `STOC_GAME_MSG` into a `StreamSource`, from
//! which the usual `state` frames are built (view, prompt, log, cues), as the bot duel builds them from its `Env`.
//! Singleton decisions and quiet chain windows are answered for the user, as in a bot duel with chain "auto".
//! Learning features (hints, win chance, undo, what-if) are off in rooms.

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use decklight_core::constants as C;
use decklight_edopro::host::{DuelHost, HostConfig};
use decklight_edopro::protocol::{
    self, CTOS_CREATE_GAME, CTOS_HAND_RESULT, CTOS_HS_NOTREADY, CTOS_HS_READY, CTOS_HS_START, CTOS_JOIN_GAME,
    CTOS_LEAVE_GAME, CTOS_PLAYER_INFO, CTOS_REMATCH_RESPONSE, CTOS_RESPONSE, CTOS_SURRENDER, CTOS_TIME_CONFIRM,
    CTOS_TP_RESULT, CTOS_UPDATE_DECK, ERR_DECKERROR, ERR_JOINERROR, ERR_SIDEERROR, ERR_VERERROR, FrameReader,
    HostInfo, ProtocolConfig, STOC_CHANGE_SIDE, STOC_CREATE_GAME, STOC_DUEL_END, STOC_DUEL_START, STOC_ERROR_MSG,
    STOC_GAME_MSG, STOC_HAND_RESULT, STOC_HS_PLAYER_CHANGE, STOC_HS_PLAYER_ENTER, STOC_JOIN_GAME, STOC_NEW_REPLAY,
    STOC_REMATCH, STOC_SELECT_HAND, STOC_SELECT_TP, STOC_TIME_LIMIT, STOC_TYPE_CHANGE, STOC_WAITING_SIDE, pack_frame,
    pack_create_game_checked, pack_hand_choice, pack_join_game, pack_player_info, pack_response, pack_time_confirm,
    pack_tp_choice, pack_update_deck,
};
use decklight_view::{DuelStats, English, StreamSource, ViewSource};
use decklight_view::msg::Text;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::decks::DeckSpec;
use crate::i18n;
use crate::journal::{self, HeadInfo, Journal, JournalIssue};
use crate::server::{App, Outgoing};

pub const DEFAULT_PORT: u16 = 7911;
pub const MAX_NAME: usize = 20;
const STOC_CATCH_UP: u8 = 0xf0;

/// A message as the Text object the client renders (`{text, msg, args}`, schema §1.3).
fn text_json(english: &English) -> Value {
    let mut out = match &english.msg {
        Some(text) => text.to_json(),
        None => json!({}),
    };
    out["text"] = json!(english.text);
    out
}

/// A room error frame: the same `{"t":"error","text"}` the play socket uses, plus its `{msg, args}`.
fn error_frame(english: English) -> Value {
    let fields = english.fields();
    let mut frame = json!({"t": "error", "text": english.text});
    if let Some(o) = frame.as_object_mut() {
        o.extend(fields);
    }
    frame
}

/// Where a room's frames go: the current WebSocket (swapped on reconnect, `None` while no page is open).
pub type RoomOut = Arc<Mutex<Option<mpsc::UnboundedSender<Outgoing>>>>;

/// An answer to one of the room's asks (plan §5.4 `AskAnswer`): the three asks a room can make of a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AskAnswer {
    /// The rock-paper-scissors throw (1 scissors / 2 rock / 3 paper).
    Rps(u8),
    /// The turn order: `true` = go first.
    First(bool),
    /// A rematch after a single duel.
    Rematch(bool),
}

/// A deck after a side-deck swap (plan §7.2): the three piles the sheet moves cards between.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SideDeck {
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub side: Vec<u32>,
}

/// Commands from the socket loop to a room's thread (plan §5.4 `Cmd`): the lobby commands the adapter drives
/// (ready, start, the asks, the side deck) plus the duel's own.
pub enum Cmd {
    Ready(bool),
    Start,
    Answer(AskAnswer),
    /// The side deck from the sheet: checked against Multirole's rule before it goes on the wire (§7.2).
    UpdateDeck(SideDeck),
    Choose { prompt: i64, index: i64 },
    Surrender,
    Resync,
    Leave,
    /// R3: replace the gone remote room with a new create of the same rules and lock.
    Recreate,
}

/// The eight assist messages a room refuses while the match has not ended (plan §9).
pub const ASSIST_MSGS: [&str; 8] = ["hint", "undo", "cancel", "whatif", "review", "review_frame", "study", "pass_turn"];

/// What an assist request gets in a room (plan §9, §12): the fair-play refusal while the match is live, and after it
/// ended the two features a saved record still serves, Review answering `review_needs_bot` (a seat record has no
/// local bot game and no `opt` choices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fair {
    /// Not an assist: the message is not a room matter and falls through to its own handler.
    Pass,
    /// `lobby|duel|siding|match_over`: assists are off in every room.
    Refused,
    /// After the end: Review needs the full bot, which a room record does not have.
    NeedsBot,
}

/// The fair-play rule, keyed to the match phase the room thread publishes (plan §9). `ended` is the only phase in
/// which any assist message is allowed through, and then only those that read a saved record.
pub fn fair_play(t: &str, ended: bool) -> Fair {
    if !ASSIST_MSGS.contains(&t) {
        return Fair::Pass;
    }
    if !ended {
        return Fair::Refused;
    }
    match t {
        "review" | "review_frame" | "whatif" => Fair::NeedsBot,
        _ => Fair::Pass,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    /// The app's own local `DuelHost`.
    Host,
    /// A remote room someone else created.
    Guest,
    /// A remote room this app created and owns (Multirole's creator is seat 0 and the host).
    Owner(Box<CreateSpec>),
}

impl Role {
    /// The wire role for the room screen's controls: both the local host and a remote owner get host controls.
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::Host | Role::Owner(_) => "host",
            Role::Guest => "guest",
        }
    }

    /// How the session reached the room; the screen branches on this (R9).
    pub fn origin(&self) -> &'static str {
        match self {
            Role::Host => "local",
            Role::Guest => "joined",
            Role::Owner(_) => "created",
        }
    }

    /// The journal header's role word (R2): an owner is not the local host.
    pub fn journal_role(&self) -> &'static str {
        match self {
            Role::Host => "host",
            Role::Guest => "guest",
            Role::Owner(_) => "owner",
        }
    }

    pub fn create(&self) -> Option<&CreateSpec> {
        match self {
            Role::Owner(create) => Some(create),
            _ => None,
        }
    }

    pub fn is_host_controls(&self) -> bool {
        matches!(self, Role::Host | Role::Owner(_))
    }
}

/// The data a remote owner carries (R3/R8): the validated rules, the exact HostInfo sent, the public notes and the
/// server's display name. Attached to [`Role::Owner`], so a guest or local host can never carry a create.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreateSpec {
    pub rules: decklight_rooms::CreateRules,
    pub info: HostInfo,
    pub notes: String,
    pub server_name: String,
}

impl CreateSpec {
    pub fn new(rules: decklight_rooms::CreateRules, notes: String, server_name: String) -> Self {
        Self { info: create_host_info(&rules), rules, notes, server_name }
    }
}

/// Assemble the requested `HostInfo` from the validated fields (R8 side of the boundary: the pure crate stays free
/// of wire types).
pub fn create_host_info(rules: &decklight_rooms::CreateRules) -> HostInfo {
    let proto = ProtocolConfig::default();
    let v = proto.client_version;
    let sizes = rules.sizes();
    HostInfo {
        lflist: rules.lflist,
        rule: rules.allowed_cards(),
        mode: protocol::MODE_SINGLE,
        duel_rule: 0,
        no_check_deck_content: u8::from(rules.no_check_content),
        no_shuffle_deck: u8::from(rules.no_shuffle),
        start_lp: rules.lp,
        start_hand: rules.hand,
        draw_count: rules.draw,
        time_limit: rules.time_limit,
        duel_flag_high: rules.flags_high(),
        handshake: protocol::SERVER_HANDSHAKE,
        version: protocol::client_version_bytes(v.0, v.1, v.2, v.3),
        team1: 1,
        team2: 1,
        best_of: i32::from(rules.best_of),
        duel_flag_low: rules.flags_low(),
        forbiddentypes: rules.forbidden(),
        extra_rules: 0,
        main_min: sizes.main_min,
        main_max: sizes.main_max,
        extra_min: sizes.extra_min,
        extra_max: sizes.extra_max,
        side_min: sizes.side_min,
        side_max: sizes.side_max,
    }
}

/// What a room session needs: where to connect, as whom, with which deck.
#[derive(Clone, Debug)]
pub struct RoomSpec {
    pub request: Option<Value>,
    pub role: Role,
    pub host: String,
    pub port: u16,
    pub gameid: u32,
    pub password: String,
    pub name: String,
    pub deck: DeckSpec,
    /// The room's display name ("Kai's room" when hosting; the address when joining until the host's name is
    /// known).
    pub room_name: String,
    /// Host role: every address the room can be reached on (`ip:port`).
    pub addresses: Vec<String>,
}

/// The duelist name: trimmed, at most 20 characters (the EDOPro name field), "Duelist" when empty.
pub fn clean_name(name: Option<&str>) -> String {
    let n: String = name.unwrap_or("").trim().chars().filter(|c| !c.is_control()).take(MAX_NAME).collect();
    if n.is_empty() { "Duelist".into() } else { n }
}

/// `host`, `host:port`, `[v6]:port`, each optionally followed by `#<room id>` (a Multirole room).
pub fn parse_address(text: &str) -> Result<(String, u16, u32), English> {
    let bad = || i18n::room_bad_address();
    let text = text.trim();
    let (addr, gameid) = match text.split_once('#') {
        Some((a, id)) => (a, id.trim().parse::<u32>().map_err(|_| bad())?),
        None => (text, 0),
    };
    let addr = addr.trim();
    if addr.is_empty() || addr.contains(char::is_whitespace) || addr.contains('/') {
        return Err(bad());
    }
    let (host, port) = if let Some(rest) = addr.strip_prefix('[') {
        let (h, tail) = rest.split_once(']').ok_or_else(bad)?;
        let port = match tail.strip_prefix(':') {
            Some(p) => p.parse::<u16>().map_err(|_| bad())?,
            None if tail.is_empty() => DEFAULT_PORT,
            None => return Err(bad()),
        };
        (h.to_string(), port)
    } else if addr.matches(':').count() == 1 {
        let (h, p) = addr.split_once(':').unwrap();
        (h.to_string(), p.parse::<u16>().map_err(|_| bad())?)
    } else if addr.contains(':') {
        (addr.to_string(), DEFAULT_PORT) // a bare IPv6 address
    } else {
        (addr.to_string(), DEFAULT_PORT)
    };
    if host.is_empty() || port == 0 {
        return Err(bad());
    }
    Ok((host, port, gameid))
}

// ------------------------------------------------------------------ addresses + scan

/// Every IPv4 address of this device except loopback (Wi-Fi, hotspot, Tailscale, ethernet), Tailscale last.
pub fn local_addresses() -> Vec<Ipv4Addr> {
    let mut out: Vec<Ipv4Addr> = Vec::new();
    unsafe {
        let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut head) == 0 {
            let mut p = head;
            while !p.is_null() {
                let a = (*p).ifa_addr;
                let name = std::ffi::CStr::from_ptr((*p).ifa_name).to_string_lossy();
                // Container bridges are not a way in for a friend.
                let virt = ["docker", "br-", "veth", "virbr", "lxc"].iter().any(|v| name.starts_with(v));
                if !virt && !a.is_null() && (*a).sa_family as i32 == libc::AF_INET {
                    let sin = &*(a as *const libc::sockaddr_in);
                    let ip = Ipv4Addr::from(u32::from_be(sin.sin_addr.s_addr));
                    if !ip.is_loopback() && !ip.is_unspecified() && !out.contains(&ip) {
                        out.push(ip);
                    }
                }
                p = (*p).ifa_next;
            }
            libc::freeifaddrs(head);
        }
    }
    out.sort_by_key(|ip| (is_tailscale(*ip), *ip));
    out
}

pub fn is_tailscale(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 100 && (64..128).contains(&o[1])
}

/// LAN discovery (EDOPro's broadcast), as `rooms` entries.
pub fn scan(timeout: Duration) -> Result<Vec<Value>, String> {
    let found = decklight_edopro::discovery::discover_lan(timeout)?;
    let mut seen = BTreeSet::new();
    let mut rooms = Vec::new();
    for (ip, pkt) in found {
        let address = match ip {
            IpAddr::V4(v4) => format!("{v4}:{}", pkt.port),
            IpAddr::V6(v6) => format!("[{v6}]:{}", pkt.port),
        };
        if !seen.insert(address.clone()) {
            continue;
        }
        let rule = rules_text(&pkt.info);
        let rule_json = text_json(&rule);
        rooms.push(json!({
            "name": if pkt.name.is_empty() { address.clone() } else { pkt.name.clone() },
            "address": address,
            "seats": Value::Null,
            "rule": rule_json,
            "client": Value::Null,
        }));
    }
    Ok(rooms)
}

/// The rule line as English + `{msg, args}` (S27): `region` is an enum token (`ocg|tcg|both`).
fn rules_text(info: &HostInfo) -> English {
    let region = match info.rule {
        0 => "ocg",
        1 => "tcg",
        _ => "both",
    };
    // The mode comes from the duel flags, as the room list and EDOPro's lobby derive it; `duel_rule` is a legacy
    // byte EDOPro no longer fills with the master rule.
    let mode = match decklight_rooms::rule_mode(duel_flags(info), info.forbiddentypes) {
        decklight_rooms::RuleMode::Master(n) => n.to_string(),
        decklight_rooms::RuleMode::Goat => "goat".into(),
        decklight_rooms::RuleMode::Rush => "rush".into(),
        decklight_rooms::RuleMode::Speed => "speed".into(),
        decklight_rooms::RuleMode::Custom => "custom".into(),
    };
    i18n::room_rules(region, info.start_lp, &mode)
}

fn rules_json(info: &HostInfo) -> Value {
    let rule = rules_text(info);
    let pool = match info.rule {
        0 => "ocg",
        1 => "tcg",
        2 => "both",
        3 => "prerelease",
        4 => "any",
        _ => "unknown",
    };
    let mode = match decklight_rooms::rule_mode(duel_flags(info), info.forbiddentypes) {
        decklight_rooms::RuleMode::Master(n) => format!("mr{n}"),
        decklight_rooms::RuleMode::Goat => "goat".into(),
        decklight_rooms::RuleMode::Rush => "rush".into(),
        decklight_rooms::RuleMode::Speed => "speed".into(),
        decklight_rooms::RuleMode::Custom => "custom".into(),
    };
    let mut out = json!({
        "text": rule.text,
        "mode": mode,
        "pool": pool,
        "best_of": info.best_of,
        "start_lp": info.start_lp,
        "start_hand": info.start_hand,
        "draw_count": info.draw_count,
        "duel_rule": info.duel_rule,
        "time_limit": info.time_limit,
        "lflist": info.lflist,
        "no_check": info.no_check_deck_content != 0,
        "no_shuffle": info.no_shuffle_deck != 0,
        "sizes": {
            "main": [info.main_min, info.main_max],
            "extra": [info.extra_min, info.extra_max],
            "side": [info.side_min, info.side_max],
        },
    });
    if let Some(text) = &rule.msg {
        out["msg"] = json!(text.msg);
        out["args"] = Value::Object(text.args.clone());
    }
    out
}

// ------------------------------------------------------------------ hosting

/// The app's own `DuelHost`, serving until `close`.
pub struct HostedRoom {
    pub port: u16,
    pub name: String,
    pub password: String,
    pub addresses: Vec<String>,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl HostedRoom {
    pub fn start(app: &Arc<App>, room_name: &str, password: &str, out: RoomOut) -> Result<HostedRoom, English> {
        if let Err(e) = app.storage.lock().ready(app) { return Err(i18n::room_start_failed(&e)); }
        let mut bound = None;
        for port in DEFAULT_PORT..DEFAULT_PORT + 10 {
            if let Ok(l) = TcpListener::bind(("0.0.0.0", port)) {
                bound = Some((l, port));
                break;
            }
        }
        let (listener, port) = bound.ok_or_else(i18n::room_no_port)?;
        let app2 = app.clone();
        let sink_app = app.clone();
        let cfg = HostConfig {
            bind: "0.0.0.0".into(),
            port,
            name: room_name.to_string(),
            once: false,
            max_duels: 0,
            remote_seats: 2,
            record_root: app.records.root.clone(),
            discovery: true,
            password: password.to_string(),
            // Every finished LAN game is finished through the app's one v2 step: the table is built and the §5
            // gate runs before anything is written. A failure is also the room screen's error, not a log line:
            // the same `{"t":"error","text":...}` frame the play screen gets, with the action.
            record_sink: Some(decklight_edopro::record::RecordSink::new(move |rec, path| {
                match sink_app.save_base(rec, &path) {
                    Ok(p) => Ok(p),
                    Err(e) => {
                        // S38: the same sentence as the play screen's save failure (S14), with its key.
                        if let Some(tx) = out.lock().unwrap().as_ref() {
                            let _ = tx.send(Outgoing::Frame(error_frame(i18n::save_failed(&e))));
                        }
                        Err(e)
                    }
                }
            })),
            // Gates only: the host's packet log (`DECKLIGHT_ROOM_PACKET_LOG=FILE.jsonl.gz`).
            packet_log: std::env::var_os("DECKLIGHT_ROOM_PACKET_LOG").map(PathBuf::from),
            // A room waits for people: the lobby lives until closed, a duel until it ends.
            accept_timeout: Duration::from_secs(12 * 3600),
            duel_timeout: Duration::from_secs(6 * 3600),
            ..HostConfig::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let join = std::thread::Builder::new()
            .name("room-host".into())
            .spawn(move || {
                let mut host = DuelHost::new(app2.engine, &app2.cards, None, cfg, None, String::new());
                if let Err(e) = host.serve_on(listener, stop2) {
                    eprintln!("ALERT room host: {e}");
                }
            })
            .map_err(|e| i18n::room_start_failed(&e.to_string()))?;
        let addresses = local_addresses().iter().map(|ip| format!("{ip}:{port}")).collect();
        Ok(HostedRoom {
            port,
            name: room_name.to_string(),
            password: password.to_string(),
            addresses,
            stop,
            join: Some(join),
        })
    }

    /// Stop accepting and join the host thread (a running lobby/duel ends when our own seat leaves it first).
    pub fn close(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HostedRoom {
    fn drop(&mut self) {
        self.close();
    }
}

// ------------------------------------------------------------------ the match (plan §7)

/// The match's phase, shared between the room thread (writer) and the socket loop (reader) as an `AtomicU8`
/// (plan §9): assists are refused while it is not `Ended`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchPhase {
    Lobby,
    Duel,
    Siding,
    MatchOver,
    Ended,
}

impl MatchPhase {
    pub fn as_str(self) -> &'static str {
        match self {
            MatchPhase::Lobby => "lobby",
            MatchPhase::Duel => "duel",
            MatchPhase::Siding => "siding",
            MatchPhase::MatchOver => "match_over",
            MatchPhase::Ended => "ended",
        }
    }

    fn code(self) -> u8 {
        match self {
            MatchPhase::Lobby => 0,
            MatchPhase::Duel => 1,
            MatchPhase::Siding => 2,
            MatchPhase::MatchOver => 3,
            MatchPhase::Ended => 4,
        }
    }

    pub fn from_code(code: u8) -> MatchPhase {
        match code {
            1 => MatchPhase::Duel,
            2 => MatchPhase::Siding,
            3 => MatchPhase::MatchOver,
            4 => MatchPhase::Ended,
            _ => MatchPhase::Lobby,
        }
    }
}

/// `neededWins` (`Multirole Room/Context.cpp:24`): half the match length, rounded up.
pub fn needed_wins(best_of: u8) -> u8 {
    best_of / 2 + best_of % 2
}

/// A room's `bestOf` (`HostInfo.best_of`, `Room/Context.cpp:24`), normalized: `None`/0/1 is a single duel, which
/// Multirole handles before the match predicate (`Dueling.cpp:608`).
pub fn normalize_best_of(raw: i32) -> u8 {
    if raw <= 1 { 1 } else { raw.min(15) as u8 }
}

/// Multirole pins tiebreaking on (`Room/Context.cpp:74-78` returns `true` unconditionally), so a drawn duel never
/// decides a match even when it is the match's last one: the match lasts until a side reaches the needed wins.
const TIEBREAKING: bool = true;

/// One match in a session (plan §7.1): the length, the wins per side, the duels played and whether the last one's
/// result is already counted. `wins` resets only when a new match starts (after join or after a rematch), never per
/// duel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchState {
    pub best_of: u8,
    /// Wins in stable room order [you, opponent], across changes in duel turn order.
    pub wins: [u8; 2],
    pub duels_started: u8,
    /// Finished duels that reported a result (a win or a draw): Multirole's `duelsHad`.
    pub duels_done: u8,
    pub accounted: bool,
    pub phase: MatchPhase,
}

impl Default for MatchState {
    fn default() -> Self {
        MatchState { best_of: 1, wins: [0, 0], duels_started: 0, duels_done: 0, accounted: false, phase: MatchPhase::Lobby }
    }
}

impl MatchState {
    pub fn needed(&self) -> u8 {
        needed_wins(self.best_of)
    }

    /// Multirole's decided predicate (`Dueling.cpp:596-624`) after one finished duel. Winner is
    /// 0 for you, 1 for the opponent, or 2 for a draw. A single duel always decides its match.
    pub fn decides(&self, winner: u8) -> bool {
        if self.best_of <= 1 {
            return true;
        }
        if winner > 1 {
            return !TIEBREAKING && self.duels_done >= self.best_of;
        }
        self.wins[winner as usize] >= self.needed()
    }

    /// Account one finished duel, once (`MSG_WIN` and `STOC_DUEL_END` both report it). Returns whether the match is
    /// now decided, which the caller turns into `MatchOver` plus the final score. A result nobody reported (no
    /// winner byte) is not invented: it counts as accounted and changes no win.
    pub fn account(&mut self, winner: Option<u8>, viewer: u8) -> bool {
        if self.accounted {
            return self.phase == MatchPhase::MatchOver;
        }
        self.accounted = true;
        let Some(w) = winner.filter(|w| *w <= 2) else { return false };
        self.duels_done = self.duels_done.saturating_add(1);
        // Multirole converts the core seat back to the team before adding a win
        // (Dueling.cpp:494-497, 611-619). Compare with this duel's MSG_START seat.
        let side = if w == 2 { 2 } else { u8::from(w != viewer) };
        if side <= 1 {
            self.wins[side as usize] = self.wins[side as usize].saturating_add(1);
        }
        self.decides(side)
    }

    /// A rematch (`STOC_REMATCH` accepted, `best_of <= 1`) starts a new match: the first duel of the next match is
    /// the only place wins reset.
    pub fn restart(&mut self) {
        self.wins = [0, 0];
        self.duels_started = 0;
        self.duels_done = 0;
        self.accounted = false;
    }
}

/// Main is counted without Skills, and all three piles must retain the registered card multiset.
pub fn side_check(original: &DeckSpec, deck: &DeckSpec) -> Result<(), String> {
    side_check_with_metadata(original, deck, &decklight_rooms::CardMetadata::new())
}

fn side_check_with_metadata(
    original: &DeckSpec,
    deck: &DeckSpec,
    meta: &decklight_rooms::CardMetadata,
) -> Result<(), String> {
    let skills = |deck: &DeckSpec| deck.main.iter().filter(|code| meta.get(code).is_some_and(|m| m.skill)).count();
    let old_skills = skills(original);
    let new_skills = skills(deck);
    if new_skills > old_skills.max(1) {
        return Err(format!("main allows at most {} Skill cards, got {new_skills}", old_skills.max(1)));
    }
    let old_main = original.main.len() - old_skills;
    let new_main = deck.main.len() - new_skills;
    if new_main != old_main {
        return Err(format!("main must stay {old_main} cards excluding Skills, not {new_main}"));
    }
    if deck.extra.len() != original.extra.len() {
        return Err(format!("extra must stay {} cards, not {}", original.extra.len(), deck.extra.len()));
    }
    let mut was: Vec<u32> = original.main.iter().chain(&original.extra).chain(&original.side).copied().collect();
    let mut now: Vec<u32> = deck.main.iter().chain(&deck.extra).chain(&deck.side).copied().collect();
    if was != now {
        was.sort_unstable();
        now.sort_unstable();
        if was != now {
            return Err("the cards must be the same; only swap them between main and side or extra and side".into());
        }
    }
    Ok(())
}

/// The sheet field's sentence for a rejected create value (R1/R11): what is wrong and what to do, keyed per field.
pub(crate) fn create_field_error(invalid: decklight_rooms::CreateInvalid) -> English {
    match invalid.field {
        decklight_rooms::CreateField::Name => i18n::room_create_name(),
        decklight_rooms::CreateField::Password => i18n::room_create_password(),
        decklight_rooms::CreateField::Notes => i18n::room_create_notes(),
        decklight_rooms::CreateField::Lp => i18n::room_create_lp(),
        decklight_rooms::CreateField::Hand => i18n::room_create_hand(),
        decklight_rooms::CreateField::Draw => i18n::room_create_draw(),
        decklight_rooms::CreateField::TimeLimit => i18n::room_create_time(),
        decklight_rooms::CreateField::BestOf => i18n::room_create_best_of(),
        decklight_rooms::CreateField::Mode => i18n::room_create_mode(),
        decklight_rooms::CreateField::Pool => i18n::room_create_pool(),
        decklight_rooms::CreateField::Lflist => i18n::room_create_lflist(),
    }
}

/// The field a create refusal names, as the contract's `field` string.
pub(crate) fn create_error_field(invalid: decklight_rooms::CreateInvalid) -> &'static str {
    invalid.field.as_str()
}

fn duel_flags(info: &HostInfo) -> u64 {
    (u64::from(info.duel_flag_high) << 32) | u64::from(info.duel_flag_low)
}

/// R6: the first setting the server acknowledged differently from the request, as the phrase the error names
/// ("the banlist TCG 2026.10"). `None` means the room runs exactly what the sheet asked for.
pub fn rules_difference(
    requested: &HostInfo,
    acked: &HostInfo,
    known: &decklight_rooms::KnownBanlists,
) -> Option<String> {
    if requested.lflist != acked.lflist {
        if requested.lflist == 0 {
            return Some("no banlist".into());
        }
        let name = known
            .get(requested.lflist)
            .map_or_else(|| format!("{:08x}", requested.lflist), |list| list.name.clone());
        return Some(format!("the banlist {name}"));
    }
    if requested.duel_flag_low != acked.duel_flag_low || requested.duel_flag_high != acked.duel_flag_high {
        return Some("the duel rules".into());
    }
    if requested.forbiddentypes != acked.forbiddentypes {
        return Some("the forbidden card types".into());
    }
    if requested.rule != acked.rule {
        return Some("the card pool".into());
    }
    if requested.best_of != acked.best_of {
        return Some("the match length".into());
    }
    if requested.start_lp != acked.start_lp {
        return Some("the starting life points".into());
    }
    if requested.start_hand != acked.start_hand {
        return Some("the starting hand".into());
    }
    if requested.draw_count != acked.draw_count {
        return Some("the draw count".into());
    }
    if requested.time_limit != acked.time_limit {
        return Some("the time limit".into());
    }
    if [
        (requested.main_min, acked.main_min),
        (requested.main_max, acked.main_max),
        (requested.extra_min, acked.extra_min),
        (requested.extra_max, acked.extra_max),
        (requested.side_min, acked.side_min),
        (requested.side_max, acked.side_max),
    ]
    .iter()
    .any(|(want, got)| want != got)
    {
        return Some("the deck size limits".into());
    }
    if requested.no_check_deck_content != acked.no_check_deck_content {
        return Some("the deck-content check".into());
    }
    if requested.no_shuffle_deck != acked.no_shuffle_deck {
        return Some("the shuffle setting".into());
    }
    None
}

fn acknowledged_deck_check(
    info: &HostInfo,
    deck: &decklight_rooms::Deck,
    meta: &decklight_rooms::CardMetadata,
    known: &decklight_rooms::KnownBanlists,
) -> Result<(), English> {
    if let Some(size) = deck.size_violation([
        (info.main_min, info.main_max), (info.extra_min, info.extra_max), (info.side_min, info.side_max),
    ], meta) {
        return Err(i18n::room_deck_size(&size.section, size.count, size.min, size.max));
    }
    if let Some(problem) = known.problems(info.lflist, info.no_check_deck_content != 0, deck, meta)
        .and_then(|problems| problems.into_iter().next())
    {
        let name = known.get(info.lflist).map_or("N/A", |list| list.name.as_str());
        let code = problem.code;
        return Err(English::new(
            format!("Your deck is illegal on {name}: card {code} breaks the copy limit."),
            Text::new(decklight_rooms::keys::WHY_BANLIST_ILLEGAL)
                .string("list", name).string("code", &code.to_string()),
        ));
    }
    Ok(())
}

// ------------------------------------------------------------------ session

/// The socket side of a running room: its thread owns the connection and sends frames through `RoomOut`.
pub struct RoomSession {
    pub spec: RoomSpec,
    cmd_tx: Sender<Cmd>,
    /// The match phase the room's thread writes and `handle_room` reads (plan §9 `Arc<AtomicU8>`).
    phase: Arc<AtomicU8>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl RoomSession {
    pub fn start(app: Arc<App>, spec: RoomSpec, out: RoomOut) -> Result<RoomSession, English> {
        if let Err(e) = app.storage.lock().ready(&app) { return Err(i18n::room_start_failed(&e)); }
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let phase = Arc::new(AtomicU8::new(MatchPhase::Lobby.code()));
        let spec2 = spec.clone();
        let shared = Arc::clone(&phase);
        let join = std::thread::Builder::new()
            .name("room".into())
            .spawn(move || {
                let mut s = Session::new(&app, spec2, out, cmd_rx, shared);
                s.run();
            })
            .map_err(|e| i18n::room_start_failed(&e.to_string()))?;
        Ok(RoomSession { spec, cmd_tx, phase, join: Some(join) })
    }

    pub fn send(&self, cmd: Cmd) -> Result<(), English> {
        self.cmd_tx.send(cmd).map_err(|_| i18n::room_closed())
    }

    /// The match phase, as the room thread last published it. Without a live thread it is the last value written;
    /// `Ended` is the only phase that lets assists through (plan §9).
    pub fn phase(&self) -> MatchPhase {
        MatchPhase::from_code(self.phase.load(Ordering::SeqCst))
    }

    pub fn finished(&self) -> bool {
        self.join.as_ref().is_none_or(|j| j.is_finished())
    }

    /// Leave (surrender when in a duel) and join the thread.
    pub fn leave(&mut self) {
        let _ = self.cmd_tx.send(Cmd::Leave);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for RoomSession {
    fn drop(&mut self) {
        self.leave();
    }
}

#[derive(Clone, Debug, Default)]
struct SeatInfo {
    name: String,
    ready: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LobbyPhase {
    Connecting,
    Waiting,
    Starting,
}

impl LobbyPhase {
    fn as_str(self) -> &'static str {
        match self {
            LobbyPhase::Connecting => "connecting",
            LobbyPhase::Waiting => "waiting",
            LobbyPhase::Starting => "starting",
        }
    }
}

/// Why the session loop stops.
enum Stop {
    Left,
    Closed(English),
}

/// The siding step between two duels (plan §7.2): what the sheet shows, the deck the server's rule compares against,
/// and whether our deck is already in.
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct JoinOutcome {
    kind: &'static str,
    origin: &'static str,
    phase: &'static str,
    #[serde(rename = "type")]
    error_type: Option<u8>,
    subcode: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<[u8; 4]>,
    terminal: bool,
}

impl JoinOutcome {
    pub(crate) fn new(kind: &'static str, origin: &'static str, phase: &'static str, terminal: bool) -> Self {
        Self { kind, origin, phase, error_type: None, subcode: None, version: None, terminal }
    }

    fn protocol_error(payload: &[u8], phase: &'static str) -> Self {
        let error_type = payload.first().copied();
        let version_error = matches!(error_type, Some(ERR_VERERROR | protocol::ERR_VERERROR2));
        let detail: Option<[u8; 4]> = payload.get(4..8).and_then(|bytes| bytes.try_into().ok());
        let subcode = if version_error { None } else { detail.map(u32::from_le_bytes) };
        let (kind, terminal) = match (error_type, subcode, phase) {
            (Some(ERR_JOINERROR), Some(protocol::JERR_PASSWORD), "join") => ("wrong_password", true),
            (Some(ERR_DECKERROR), _, "ready") => ("deck_refused", false),
            (Some(ERR_DECKERROR), _, _) => ("deck_refused", true),
            (Some(ERR_SIDEERROR), _, "siding") => ("side_refused", false),
            _ if version_error => ("version", true),
            _ => ("refused", true),
        };
        Self { kind, origin: "protocol", phase, error_type, subcode,
            version: if version_error { detail } else { None }, terminal }
    }
}

struct Siding {
    /// The previous game's accepted deck.
    original: DeckSpec,
    /// The editable draft, preserved if a submission is refused.
    deck: DeckSpec,
    pending: Option<DeckSpec>,
    accepted: bool,
    since: Instant,
}

impl Siding {
    fn locked(&self) -> bool {
        self.pending.is_some() || self.accepted
    }

    fn acknowledge(&mut self) -> Option<DeckSpec> {
        let accepted = self.pending.take()?;
        self.deck = accepted.clone();
        self.accepted = true;
        Some(accepted)
    }

    fn reject(&mut self) {
        self.pending = None;
        self.since = Instant::now();
    }
}

fn piles_json(deck: &DeckSpec) -> Value {
    json!({"main": deck.main, "extra": deck.extra, "side": deck.side})
}

fn siding_chooser(result: Option<&Value>, position: Option<u8>) -> Option<&'static str> {
    let result = result?;
    match result["winner"].as_str() {
        Some("you") => Some("opponent"),
        Some("opponent") => Some("you"),
        _ if result["reason"] == "draw" => position.map(|pos| if pos == 0 { "you" } else { "opponent" }),
        _ => None,
    }
}

/// How long the sheet may stay open before the unchanged deck is sent: always legal, never a stalled opponent
/// (plan §7.2, E17).
pub const SIDE_SECONDS: u64 = 120;

struct Session<'a> {
    app: &'a Arc<App>,
    spec: RoomSpec,
    out: RoomOut,
    cmd_rx: Receiver<Cmd>,
    /// The match phase, written here and read by `handle_room` (plan §9).
    shared: Arc<AtomicU8>,
    sock: Option<TcpStream>,
    reader: FrameReader,
    lobby: LobbyPhase,
    /// The match: duels, wins, phase (plan §7.1).
    mat: MatchState,
    /// The registered deck, then the most recent acknowledged siding submission.
    current: DeckSpec,
    accepted_games: Vec<(u8, DeckSpec)>,
    host_info: Option<HostInfo>,
    join_outcome: Option<JoinOutcome>,
    tcp_disconnected: bool,
    end_signalled: bool,
    /// The open siding step (`STOC_CHANGE_SIDE`), `None` in every other phase.
    side: Option<Siding>,
    seats: [Option<SeatInfo>; 2],
    my_pos: Option<u8>,
    /// The `STOC_TYPE_CHANGE` host bit (R4): keeping it is what lets an owner Start.
    host_authority: bool,
    /// An owner's Start is out and its `HS_START` is pending (R4).
    start_pending: Option<Instant>,
    /// Exactly one `HS_START` per Start (R4).
    start_sent: bool,
    /// The remote room is gone and only a new create can bring it back (R3).
    recreate: bool,
    rules: Value,
    error: Option<English>,
    ask: Option<&'static str>,
    hand_result: Option<(u8, u8)>,
    deck_sent: bool,
    ready_sent: bool,
    duel: Option<Duel<'a>>,
    result: Option<Value>,
    replay: Option<Vec<u8>>,
    connected_at: Instant,
    /// The guest match journal (plan §8.1); the host keeps its own packet log for now.
    journal: Option<Journal>,
    /// Duel segments of the journal already derived into records.
    derived_duels: usize,
    session_duels_started: usize,
    journal_failed: bool,
}

/// One duel's stream view and the bookkeeping `state` frames need.
struct Duel<'a> {
    src: StreamSource<'a>,
    seat: i32,
    stats: DuelStats,
    prompt_id: i64,
    decision_seq: i64,
    last_seq: i64,
    cue_sent: usize,
    log_sent: usize,
    dirty: bool,
    wait_since: Option<Instant>,
    last_tick: Instant,
    clock: [Option<u16>; 2],
}

/// The journal is both remote roles' primary artifact (plan §8.1; R2): a public server may send no replay and no
/// `DUEL_END`, and a kill must not lose the match. The local host keeps its packet log instead.
fn open_journal(app: &App, spec: &RoomSpec) -> Option<Journal> {
    if spec.role == Role::Host {
        return None;
    }
    let proto = ProtocolConfig::default();
    let v = proto.client_version;
    let server = format!("{}:{}", spec.host, spec.port);
    let head = HeadInfo {
        role: spec.role.journal_role().to_string(),
        server: server.clone(),
        name: spec.name.clone(),
        // R2: the room id is 0 until STOC_CREATE_GAME assigns one; the join event records it.
        gameid: spec.gameid,
        pro_version: proto.pro_version,
        client_version: [v.0, v.1, v.2, v.3],
        main: spec.deck.main.clone(),
        extra: spec.deck.extra.clone(),
        side: spec.deck.side.clone(),
        deck_name: spec.deck.name.clone(),
        backend: json!({
            "id": "edopro",
            "server": server,
            "as_of": chrono::Utc::now().format("%Y-%m-%d").to_string(),
        }),
        started_at: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
    };
    match Journal::create(&app.records.root, &head) {
        Ok(j) => Some(j),
        Err(e) => {
            eprintln!("ALERT room journal: {e}");
            None
        }
    }
}

impl<'a> Session<'a> {
    fn new(app: &'a Arc<App>, spec: RoomSpec, out: RoomOut, cmd_rx: Receiver<Cmd>, shared: Arc<AtomicU8>) -> Session<'a> {
        let journal = open_journal(app, &spec);
        let current_deck = spec.deck.clone();
        Session {
            app,
            spec,
            out,
            cmd_rx,
            shared,
            sock: None,
            reader: FrameReader::new(),
            lobby: LobbyPhase::Connecting,
            mat: MatchState::default(),
            current: current_deck,
            accepted_games: Vec::new(),
            host_info: None,
            join_outcome: None,
            tcp_disconnected: false,
            end_signalled: false,
            side: None,
            seats: [None, None],
            my_pos: None,
            host_authority: false,
            start_pending: None,
            start_sent: false,
            recreate: false,
            rules: Value::Null,
            error: None,
            ask: None,
            hand_result: None,
            deck_sent: false,
            ready_sent: false,
            duel: None,
            result: None,
            replay: None,
            connected_at: Instant::now(),
            journal,
            derived_duels: 0,
            session_duels_started: 0,
            journal_failed: false,
        }
    }

    fn emit(&self, v: Value) {
        if let Some(tx) = self.out.lock().unwrap().as_ref() {
            let _ = tx.send(Outgoing::Frame(v));
        }
    }

    fn room_frame(&self) -> Value {
        let seats: Vec<Value> = (0..2u8)
            .map(|pos| match &self.seats[pos as usize] {
                Some(s) => {
                    let you = Some(pos) == self.my_pos;
                    json!({
                        "pos": pos,
                        "name": s.name,
                        "client": Value::Null,
                        "deck_name": if you { json!(self.current.name) } else { Value::Null },
                        "ready": s.ready,
                        "host": pos == 0,
                        "you": you,
                    })
                }
                None => Value::Null,
            })
            .collect();
        // S34: a hosted room's name is the catalog sentence `{name}'s room`; a guest's is the address (data). An
        // owner's room is listed remotely by its id; its name is the player's name (R13).
        let hosted = self.spec.role == Role::Host;
        let create = self.spec.role.create();
        let note = match create {
            Some(c) => i18n::room_created_note(&c.server_name),
            None => i18n::room_note_shared(),
        };
        let room_id = create.and_then(|_| (self.spec.gameid > 0).then_some(self.spec.gameid));
        let mut frame = json!({
            "t": "room",
            "role": self.spec.role.as_str(),
            "origin": self.spec.role.origin(),
            "state": self.wire_state(),
            "name": self.spec.room_name,
            "name_msg": if hosted { json!("server.room.host_name") } else { json!("") },
            "name_args": if hosted { json!({"name": self.spec.name}) } else { json!({}) },
            "server": format!("{}:{}", self.spec.host, self.spec.port),
            "server_name": create.map_or(Value::Null, |c| json!(c.server_name)),
            "room_id": room_id.map_or(Value::Null, |id| json!(id)),
            "addresses": self.spec.addresses,
            "password": !self.spec.password.is_empty(),
            "notes": create.map_or(Value::Null, |c| json!(c.notes)),
            "recreate": self.recreate,
            "start_ready": self.start_ready(),
            "starting": self.start_pending.is_some(),
            "rules": self.rules,
            "note": text_json(&note),
            "seats": seats,
            "ask": self.ask,
            "hand_result": self.hand_result.map(|(a, b)| json!([a, b])).unwrap_or(Value::Null),
            // The match's own state (plan §7.1): the score lives here, never in a `state` frame's `result`.
            "match": self.match_json(),
            // The siding sheet's deck, while the step is open (plan §7.2).
            "siding": self.siding_json(),
            "join_outcome": self.join_outcome,
            "disconnect": self.disconnect_json(),
            "result": self.result,
            "clock": self.clock_json(),
            "order": self.order(),
            "error": self.error.as_ref().map(text_json).unwrap_or(Value::Null),
        });
        if let Some(req) = &self.spec.request {
            frame["req"] = req.clone();
        }
        frame
    }

    /// The room frame's `state` word. The match phase owns `dueling|siding|ended`; before the first duel the lobby's
    /// own phases show.
    fn wire_state(&self) -> &'static str {
        match self.mat.phase {
            MatchPhase::Duel => "dueling",
            MatchPhase::Siding => "siding",
            MatchPhase::MatchOver | MatchPhase::Ended => {
                // R6: a remote create the server refused or changed never became a room; the contract's word for
                // that is "closed", not a finished match.
                if self.is_owner() && !self.deck_sent { "closed" } else { "ended" }
            }
            MatchPhase::Lobby => self.lobby.as_str(),
        }
    }

    /// Publish the match phase: the room frame's own field and the atomic `handle_room` reads (plan §9).
    fn set_phase(&mut self, phase: MatchPhase) {
        self.mat.phase = phase;
        self.shared.store(phase.code(), Ordering::SeqCst);
    }

    fn is_owner(&self) -> bool {
        self.spec.role.create().is_some()
    }

    /// R4: seated by Multirole as the creator host (a create id, seat 0, the host bit).
    fn owner_seated(&self) -> bool {
        self.is_owner() && self.spec.gameid > 0 && self.my_pos == Some(0) && self.host_authority
    }

    fn other_seat_ready(&self) -> bool {
        (0..2u8)
            .filter(|p| Some(*p) != self.my_pos)
            .any(|p| self.seats[p as usize].as_ref().is_some_and(|s| s.ready))
    }

    /// The room frame's `start_ready` (R4): an owner may press Start exactly when Multirole has seated it as host,
    /// the deck is in, the other duelist is seated and ready, and no Start is already pending.
    fn start_ready(&self) -> bool {
        self.owner_seated()
            && self.deck_sent
            && self.lobby == LobbyPhase::Waiting
            && self.start_pending.is_none()
            && self.mat.phase == MatchPhase::Lobby
            && self.other_seat_ready()
    }

    /// R4: send the one `HS_START` this Start owns, once our own ready was acknowledged and the guest is ready.
    fn maybe_send_start(&mut self) -> Result<(), English> {
        if self.start_pending.is_none() || self.start_sent {
            return Ok(());
        }
        let own_ready = self.my_pos.is_some_and(|p| self.seats[p as usize].as_ref().is_some_and(|s| s.ready));
        if !own_ready || !self.other_seat_ready() {
            return Ok(());
        }
        self.send(CTOS_HS_START, &[])?;
        self.start_sent = true;
        self.note_event(json!({"ev": "start", "gameid": self.spec.gameid}));
        Ok(())
    }

    /// A Start that cannot complete returns the lobby to Waiting at once (R4), with the reason.
    fn cancel_start(&mut self, why: English) {
        if self.start_pending.take().is_none() {
            return;
        }
        self.start_sent = false;
        self.lobby = LobbyPhase::Waiting;
        self.error = Some(why.clone());
        self.emit(error_frame(why));
        self.send_room();
    }

    /// The 10 s guard on a pending Start (R4): no duel began, so the owner may try again.
    fn tick_start(&mut self) {
        if self.start_pending.is_some_and(|since| since.elapsed() > Duration::from_secs(10)) {
            self.cancel_start(i18n::room_start_timeout());
        }
    }

    /// Our wins and the opponent's, in stable room order.
    fn score(&self) -> (u8, u8) {
        (self.mat.wins[0], self.mat.wins[1])
    }

    fn match_json(&self) -> Value {
        let (you, opponent) = self.score();
        json!({
            "best_of": self.mat.best_of,
            "needed": self.mat.needed(),
            "you": you,
            "opponent": opponent,
            "duel": self.mat.duels_started,
            "duels": self.mat.duels_done,
            "phase": self.mat.phase.as_str(),
        })
    }

    fn disconnect_json(&self) -> Value {
        if self.tcp_disconnected {
            json!({"kind": "seat_cannot_resume", "result": self.duel_result()})
        } else {
            Value::Null
        }
    }

    fn order(&self) -> Option<&'static str> {
        if matches!(self.mat.phase, MatchPhase::Lobby | MatchPhase::Siding) {
            return None;
        }
        self.duel.as_ref().map(|d| if d.seat == 0 { "first" } else { "second" })
    }

    fn clock_json(&self) -> Value {
        let Some(duel) = self.duel.as_ref().filter(|d| {
            self.mat.phase == MatchPhase::Duel && !self.mat.accounted && d.clock.iter().any(Option::is_some)
        }) else { return Value::Null };
        let seat = duel.seat as usize;
        json!({"duel": self.mat.duels_started, "you": duel.clock[seat], "opponent": duel.clock[1 - seat]})
    }

    fn siding_json(&self) -> Value {
        let Some(s) = self.side.as_ref().filter(|_| self.mat.phase == MatchPhase::Siding) else {
            return Value::Null;
        };
        let left = if s.locked() { 0 } else { SIDE_SECONDS.saturating_sub(s.since.elapsed().as_secs()) };
        let previous_result = self.duel_result();
        let games: Vec<_> = self.accepted_games.iter()
            .map(|(game, deck)| json!({"game": game, "deck": piles_json(deck)}))
            .collect();
        json!({
            "after": self.mat.duels_started,
            "deck": piles_json(&s.deck),
            "original": piles_json(&s.original),
            "registered": piles_json(&self.spec.deck),
            "games": games,
            "previous_result": previous_result,
            "chooser": siding_chooser(previous_result.as_ref(), self.my_pos),
            "pending": s.pending.is_some(),
            "accepted": s.accepted,
            "locked": s.locked(),
            "seconds_left": left,
        })
    }

    fn send_room(&self) {
        self.emit(self.room_frame());
    }

    fn send(&mut self, proto: u8, payload: &[u8]) -> Result<(), English> {
        {
            let Some(sock) = self.sock.as_mut() else { return Err(i18n::room_not_connected()) };
            sock.write_all(&pack_frame(proto, payload)).map_err(|e| i18n::room_send_failed(&e.to_string()))?;
        }
        self.note_frame("out", proto, payload);
        Ok(())
    }

    /// Journal one frame and show a journal problem (cap reached, file failed) in the room screen: never a
    /// silent stop (plan §8.4).
    fn note_frame(&mut self, dir: &str, proto: u8, payload: &[u8]) {
        let issue = match self.journal.as_mut() {
            Some(j) => j.frame(dir, proto, payload),
            None => None,
        };
        self.show_journal_issue(issue);
    }

    fn note_event(&mut self, event: Value) {
        let issue = match self.journal.as_mut() {
            Some(j) => j.event(event),
            None => None,
        };
        self.show_journal_issue(issue);
    }

    /// Record the full accepted piles so replay derivation can use the deck in force when the duel starts.
    fn note_deck(&mut self, deck: &DeckSpec) {
        let issue = match self.journal.as_mut() {
            Some(j) => j.deck(&deck.main, &deck.extra, &deck.side),
            None => None,
        };
        self.show_journal_issue(issue);
    }

    fn show_journal_issue(&mut self, issue: Option<JournalIssue>) {
        let Some(issue) = issue else { return };
        let english = match issue {
            JournalIssue::Capped { cap_bytes } => i18n::room_journal_capped(cap_bytes),
            JournalIssue::Failed(detail) => i18n::room_journal_failed(&detail),
        };
        self.journal_failed = true;
        eprintln!("ALERT room journal: {}", english.text);
        self.error = Some(english.clone());
        self.emit(error_frame(english));
        self.send_room();
    }

    /// Derive every duel segment the journal has not produced a record for yet (plan §8.2: the live path runs the
    /// same derivation as the startup rebuild). A duel whose `MSG_WIN` never arrived becomes the incomplete record.
    fn derive_pending(&mut self, incomplete_reason: Option<&str>) {
        let Some(path) = self.journal.as_ref().map(|j| j.path().to_path_buf()) else { return };
        let data = match journal::read_journal(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ALERT room journal: cannot derive records: {e}");
                return;
            }
        };
        let total = data.duels();
        self.derive_through(&data, total, incomplete_reason);
    }

    /// At the next duel's `MSG_START` the previous segment is complete even without a `STOC_DUEL_END` (which a live
    /// Bo3 does not send between duels). The brand-new segment's own start is already in the journal, so derive up
    /// to it, not including it.
    fn derive_before_new_segment(&mut self) {
        let Some(path) = self.journal.as_ref().map(|j| j.path().to_path_buf()) else { return };
        let data = match journal::read_journal(&path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("ALERT room journal: cannot derive records: {e}");
                return;
            }
        };
        let total = data.duels().saturating_sub(1);
        self.derive_through(&data, total, None);
    }

    fn derive_through(&mut self, data: &journal::JournalData, total: usize, incomplete_reason: Option<&str>) {
        if total <= self.derived_duels {
            return;
        }
        let file = self
            .journal
            .as_ref()
            .and_then(|j| j.path().file_name().and_then(|n| n.to_str()).map(str::to_string))
            .unwrap_or_default();
        let mut saved = Vec::new();
        for duel in self.derived_duels..total {
            match self.app.save_journal_duel(data, duel, &file, incomplete_reason) {
                Ok(p) => {
                    match decklight_storage::sha256(&p) {
                        Ok(sha256) => {
                            let id = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".match.json.gz"));
                            self.note_event(json!({"ev": "saved", "duel": duel, "id": id, "sha256": sha256}));
                        }
                        Err(e) => {
                            self.show_journal_issue(Some(JournalIssue::Failed(e.to_string())));
                        }
                    }
                    saved.push(p);
                }
                Err(e) => {
                    eprintln!("ALERT room journal: duel {duel}: cannot save its record: {e}");
                    let text = i18n::room_record_failed(&e);
                    self.error = Some(text.clone());
                    self.emit(error_frame(text));
                }
            }
        }
        self.derived_duels = total;
        if !saved.is_empty() {
            self.send_room();
        }
    }

    fn connect(&mut self) -> Result<(), English> {
        let addrs: Vec<_> = (self.spec.host.as_str(), self.spec.port)
            .to_socket_addrs()
            .map_err(|_| i18n::room_unreachable(&self.spec.host, self.spec.port))?
            .collect();
        let mut last = None;
        for a in addrs {
            match TcpStream::connect_timeout(&a, Duration::from_secs(5)) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    s.set_read_timeout(Some(Duration::from_millis(50))).map_err(|e| i18n::upstream(e.to_string()))?;
                    self.sock = Some(s);
                    self.reader = FrameReader::new();
                    self.connected_at = Instant::now();
                    self.reset_lobby();
                    return self.join_room();
                }
                Err(e) => last = Some(e),
            }
        }
        let _ = last;
        Err(i18n::room_unreachable(&self.spec.host, self.spec.port))
    }

    fn join_room(&mut self) -> Result<(), English> {
        let proto = ProtocolConfig::default();
        let v = proto.client_version;
        self.send(CTOS_PLAYER_INFO, &pack_player_info(&self.spec.name))?;
        if let Some(create) = self.spec.role.create().cloned() {
            // R1: the checked packer never truncates; a value that cannot fit is refused before any socket write
            // by `room_create`, and this guard keeps a programming error loud.
            let payload = pack_create_game_checked(&create.info, &self.spec.name, &self.spec.password, &create.notes)
                .map_err(|e| i18n::room_start_failed(&e))?;
            self.send(CTOS_CREATE_GAME, &payload)
        } else {
            self.send(
                CTOS_JOIN_GAME,
                &pack_join_game(
                    proto.pro_version,
                    self.spec.gameid,
                    protocol::client_version_bytes(v.0, v.1, v.2, v.3),
                    &self.spec.password,
                ),
            )
        }
    }

    fn reset_lobby(&mut self) {
        self.seats = [None, None];
        self.my_pos = None;
        self.host_authority = false;
        self.deck_sent = false;
        self.host_info = None;
        self.join_outcome = None;
        self.ready_sent = false;
        self.start_pending = None;
        self.start_sent = false;
        self.ask = None;
        self.hand_result = None;
        if self.spec.role == Role::Host {
            // Our host runs its lobby once both seats are connected; until a guest comes, show our own seat.
            self.my_pos = Some(0);
            self.seats[0] = Some(SeatInfo { name: self.spec.name.clone(), ready: false });
        }
    }

    fn close_sock(&mut self) {
        if let Some(s) = self.sock.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    fn run(&mut self) {
        loop {
            let stop = self.connect_and_pump();
            match stop {
                Stop::Left => {
                    // Leave/surrender before the server's MSG_WIN: the duel is recorded as incomplete, never lost.
                    self.derive_pending(Some("left"));
                    self.finish_capture();
                    return;
                }
                Stop::Closed(why) => {
                    self.close_sock();
                    self.end_with(why);
                    self.finish_capture();
                    if !self.wait_for_recreate() {
                        return;
                    }
                    self.reset_for_recreate();
                }
            }
        }
    }

    fn connect_and_pump(&mut self) -> Stop {
        self.send_room();
        if let Err(e) = self.connect() {
            self.join_outcome = Some(JoinOutcome::new("connect_failed", "transport", "join", true));
            self.set_phase(MatchPhase::Ended);
            self.error = Some(e);
            return Stop::Closed(English::plain(""));
        }
        self.lobby = LobbyPhase::Waiting;
        self.send_room();
        self.pump()
    }

    /// After the room is over, keep answering `resync` (the result stays on screen) until the user leaves, or
    /// until an owner asks for a fresh room (R3: leave the old socket, clear the id, create again).
    fn wait_for_recreate(&mut self) -> bool {
        let owner = self.is_owner();
        // Taps that arrived while the old socket was closing are not a second create.
        while let Ok(cmd) = self.cmd_rx.try_recv() {
            if matches!(cmd, Cmd::Leave) {
                return false;
            }
        }
        loop {
            match self.cmd_rx.recv() {
                Ok(Cmd::Leave) | Err(_) => return false,
                Ok(Cmd::Resync) => {
                    self.send_room();
                    self.send_state(true, None);
                }
                Ok(Cmd::Recreate) if owner && self.recreate => return true,
                // A second tap while the replacement is connecting lands here and is ignored.
                Ok(Cmd::Recreate) => {}
                Ok(_) => self.emit(error_frame(i18n::room_closed())),
            }
        }
    }

    /// A fresh remote room with the same rules and lock (R3): the old socket and id are gone, so a new
    /// `STOC_CREATE_GAME` is the only way back in.
    fn reset_for_recreate(&mut self) {
        self.spec.gameid = 0;
        self.reader = FrameReader::new();
        self.lobby = LobbyPhase::Connecting;
        self.mat = MatchState::default();
        self.current = self.spec.deck.clone();
        self.accepted_games.clear();
        self.host_info = None;
        self.join_outcome = None;
        self.tcp_disconnected = false;
        self.end_signalled = false;
        self.side = None;
        self.seats = [None, None];
        self.my_pos = None;
        self.host_authority = false;
        self.start_pending = None;
        self.start_sent = false;
        self.recreate = false;
        self.rules = Value::Null;
        self.error = None;
        self.ask = None;
        self.hand_result = None;
        self.deck_sent = false;
        self.ready_sent = false;
        self.duel = None;
        self.result = None;
        self.replay = None;
        self.connected_at = Instant::now();
        self.derived_duels = 0;
        self.session_duels_started = 0;
        self.journal_failed = false;
        self.set_phase(MatchPhase::Lobby);
        let journal = open_journal(self.app, &self.spec);
        self.journal = journal;
    }

    fn end_with(&mut self, why: English) {
        if self.mat.phase == MatchPhase::Lobby && !self.deck_sent
            && !self.join_outcome.as_ref().is_some_and(|outcome| outcome.terminal)
        {
            self.join_outcome = Some(JoinOutcome::new("refused", "local", "join", true));
        }
        if self.tcp_disconnected {
            self.result = self.duel_result().map(|reported| self.result.take().unwrap_or(reported));
        }
        self.set_phase(MatchPhase::Ended);
        self.side = None;
        self.ask = None;
        self.start_pending = None;
        // R3: a remote room is gone once this socket closed; only Create again brings it back.
        self.recreate = self.is_owner();
        if !why.text.is_empty() {
            self.error = Some(why);
        }
        if self.tcp_disconnected {
            self.note_event(json!({"ev": "disconnect", "reason": "tcp_closed", "match": self.match_json()}));
        }
        if self.duel.is_some() {
            self.send_state(false, None);
        }
        self.send_room();
        self.derive_pending(self.duel_result().is_none().then_some("disconnect"));
    }

    fn finish_capture(&mut self) {
        let Some(mut journal) = self.journal.take() else { return; };
        let path = journal.path().to_owned();
        let session = journal.session().to_owned();
        if let Err(e) = journal.finish() {
            self.show_journal_issue(Some(JournalIssue::Failed(e)));
        }
        if journal.capped() || self.journal_failed {
            if let Err(e) = crate::storage::retain(&path, &session, "unclean") {
                self.show_journal_issue(Some(JournalIssue::Failed(e)));
            }
            return;
        }
        let app = Arc::clone(self.app);
        if let Err(e) = handoff_capture(app, journal) {
            self.show_journal_issue(Some(JournalIssue::Failed(e.to_string())));
        }
    }

    fn opponent_name(&self) -> String {
        (0..2u8)
            .filter(|p| Some(*p) != self.my_pos)
            .find_map(|p| self.seats[p as usize].as_ref().map(|s| s.name.clone()))
            .unwrap_or_else(|| "Your opponent".into())
    }

    /// The connection loop: commands, socket frames, the opponent-thinking ticker.
    fn pump(&mut self) -> Stop {
        let mut buf = vec![0u8; 65536];
        loop {
            loop {
                match self.cmd_rx.try_recv() {
                    Ok(cmd) => {
                        if let Some(stop) = self.on_cmd(cmd) {
                            return stop;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.leave_now();
                        return Stop::Left;
                    }
                }
            }
            let read = match self.sock.as_mut() {
                Some(s) => s.read(&mut buf),
                None => return Stop::Closed(English::plain("")),
            };
            match read {
                Ok(0) => {
                    if let Some(stop) = self.on_closed() {
                        return stop;
                    }
                    continue;
                }
                Ok(n) => {
                    let frames = match self.reader.feed(&buf[..n]) {
                        Ok(f) => f,
                        Err(e) => return Stop::Closed(i18n::room_broken_packet(&e.to_string())),
                    };
                    for f in frames {
                        self.note_frame("in", f.proto, &f.payload);
                        if let Some(stop) = self.on_frame(f.proto, &f.payload) {
                            return stop;
                        }
                    }
                    if let Some(stop) = self.settle() {
                        return stop;
                    }
                }
                Err(e) => match e.kind() {
                    std::io::ErrorKind::WouldBlock
                    | std::io::ErrorKind::TimedOut
                    | std::io::ErrorKind::Interrupted => {}
                    _ => {
                        if let Some(stop) = self.on_closed() {
                            return stop;
                        }
                        continue;
                    }
                },
            }
            if matches!(self.spec.role, Role::Guest | Role::Owner(_))
                && !self.deck_sent
                && self.connected_at.elapsed() > Duration::from_secs(10)
            {
                self.join_outcome = Some(JoinOutcome::new("timeout", "transport", "join", true));
                return Stop::Closed(i18n::room_join_timeout());
            }
            self.tick_start();
            if self.mat.phase == MatchPhase::Siding {
                if let Some(stop) = self.tick_siding() {
                    return stop;
                }
            } else {
                self.tick();
            }
        }
    }

    /// The server closed the connection. Our own host drops every seat when a lobby fails (someone left, a wrong
    /// password): the hosting app then rejoins its room. Anything else ends the room.
    fn on_closed(&mut self) -> Option<Stop> {
        self.close_sock();
        if self.mat.phase == MatchPhase::Ended {
            return Some(Stop::Closed(English::plain("")));
        }
        if self.duel.is_some() && !self.end_signalled && self.mat.phase != MatchPhase::Lobby {
            self.tcp_disconnected = true;
            return Some(Stop::Closed(i18n::room_seat_cannot_resume()));
        }
        if self.mat.phase == MatchPhase::MatchOver {
            return Some(Stop::Closed(English::plain("")));
        }
        if self.spec.role == Role::Host && self.mat.phase == MatchPhase::Lobby
            && matches!(self.lobby, LobbyPhase::Waiting | LobbyPhase::Starting)
        {
            self.reset_lobby();
            self.lobby = LobbyPhase::Waiting;
            std::thread::sleep(Duration::from_millis(200));
            if let Err(e) = self.connect() {
                self.join_outcome = Some(JoinOutcome::new("connect_failed", "transport", "join", true));
                return Some(Stop::Closed(e));
            }
            self.send_room();
            return None;
        }
        // R3: a remote room is gone when its socket closes; an owner never reconnects into the old id.
        if self.is_owner() {
            return Some(Stop::Closed(i18n::room_create_closed()));
        }
        if !self.deck_sent {
            self.join_outcome = Some(JoinOutcome::new("closed", "transport", "join", true));
            return Some(Stop::Closed(i18n::room_join_closed()));
        }
        Some(Stop::Closed(i18n::room_closed_by(&self.opponent_name())))
    }

    fn leave_now(&mut self) {
        let live = matches!(self.mat.phase, MatchPhase::Duel | MatchPhase::Siding);
        self.note_event(json!({"ev": "leave", "duel": self.mat.phase == MatchPhase::Duel, "match": self.match_json()}));
        if self.mat.phase == MatchPhase::Duel {
            let _ = self.send(CTOS_SURRENDER, &[]);
        } else {
            let _ = self.send(CTOS_LEAVE_GAME, &[]);
        }
        if live {
            self.set_phase(MatchPhase::Ended);
        }
        self.close_sock();
    }

    fn on_cmd(&mut self, cmd: Cmd) -> Option<Stop> {
        let res: Result<(), English> = match cmd {
            Cmd::Leave => {
                self.leave_now();
                return Some(Stop::Left);
            }
            Cmd::Resync => {
                self.send_room();
                if self.duel.is_some() && matches!(self.mat.phase, MatchPhase::Duel | MatchPhase::Siding | MatchPhase::MatchOver) {
                    self.send_state(true, None);
                }
                Ok(())
            }
            Cmd::Ready(on) => {
                if self.spec.role.is_host_controls() {
                    Err(i18n::room_host_starts())
                } else if !self.deck_sent || self.lobby != LobbyPhase::Waiting {
                    Err(i18n::room_not_lobby())
                } else {
                    self.error = None;
                    self.join_outcome = Some(JoinOutcome::new("seated", "protocol", "join", false));
                    self.send(if on { CTOS_HS_READY } else { CTOS_HS_NOTREADY }, &[])
                }
            }
            Cmd::Start if self.is_owner() => {
                if !self.owner_seated() {
                    Err(i18n::room_create_not_host())
                } else if !self.deck_sent || self.lobby != LobbyPhase::Waiting {
                    Err(i18n::room_not_lobby())
                } else if self.start_pending.is_some() {
                    // A repeated tap is not a second Start (R4).
                    Ok(())
                } else if !self.other_seat_ready() {
                    Err(i18n::room_wait_ready())
                } else {
                    self.error = None;
                    self.start_pending = Some(Instant::now());
                    self.start_sent = false;
                    self.lobby = LobbyPhase::Starting;
                    self.send_room();
                    // The owner's Start is its own Ready, then the START once the server acknowledges it (R4).
                    if !self.ready_sent {
                        self.ready_sent = true;
                        self.send(CTOS_HS_READY, &[]).and_then(|()| self.maybe_send_start())
                    } else {
                        self.maybe_send_start()
                    }
                }
            }
            Cmd::Start => {
                let other_ready = (0..2u8)
                    .filter(|p| Some(*p) != self.my_pos)
                    .any(|p| self.seats[p as usize].as_ref().is_some_and(|s| s.ready));
                if !self.spec.role.is_host_controls() {
                    Err(i18n::room_only_host())
                } else if !self.deck_sent || self.lobby != LobbyPhase::Waiting || !other_ready {
                    Err(i18n::room_wait_ready())
                } else {
                    // Our host starts the duel when every seat is ready: the host's Start is its own ready.
                    self.ready_sent = true;
                    self.error = None;
                    self.lobby = LobbyPhase::Starting;
                    self.send_room();
                    self.send(CTOS_HS_READY, &[])
                }
            }
            // A second tap after the session ended lands in `wait_for_recreate`; while the room is live it is not
            // a request to replace it (R3).
            Cmd::Recreate => Ok(()),
            Cmd::Answer(AskAnswer::Rps(hand)) => {
                if self.ask != Some("rps") {
                    Err(i18n::room_no_rps())
                } else {
                    match pack_hand_choice(hand) {
                        Ok(p) => {
                            self.ask = None;
                            let r = self.send(CTOS_HAND_RESULT, &p);
                            self.send_room();
                            r
                        }
                        Err(_) => Err(i18n::room_bad_hand()),
                    }
                }
            }
            Cmd::Answer(AskAnswer::First(first)) => {
                if self.ask != Some("first") {
                    Err(i18n::room_no_turn_order())
                } else {
                    self.ask = None;
                    let r = self.send(CTOS_TP_RESULT, &pack_tp_choice(first));
                    self.send_room();
                    r
                }
            }
            Cmd::Answer(AskAnswer::Rematch(yes)) => {
                if self.ask != Some("rematch") {
                    Err(i18n::room_no_rematch())
                } else {
                    self.ask = None;
                    let r = self.send(CTOS_REMATCH_RESPONSE, &[yes as u8]);
                    if yes && r.is_ok() { self.note_event(json!({"ev": "match_armed"})); }
                    self.send_room();
                    r
                }
            }
            Cmd::UpdateDeck(deck) => self.send_side(deck),
            Cmd::Surrender => {
                if self.mat.phase != MatchPhase::Duel {
                    Err(i18n::room_no_duel())
                } else {
                    self.send(CTOS_SURRENDER, &[])
                }
            }
            Cmd::Choose { prompt, index } => self.choose(prompt, index),
        };
        if let Err(e) = res {
            if e.text.starts_with("send failed") {
                return self.on_closed();
            }
            self.emit(error_frame(e));
        }
        None
    }

    fn choose(&mut self, prompt: i64, index: i64) -> Result<(), English> {
        let Some(d) = self.duel.as_mut() else { return Err(i18n::room_no_active_duel()) };
        if !d.src.needs_answer() {
            return Err(i18n::room_not_your_turn());
        }
        let cur = d.current_prompt_id();
        if prompt >= 0 && prompt != cur {
            return Ok(()); // a stale click (the bot duel ignores these too)
        }
        let n = d.src.n_opts() as i64;
        if index < 0 || index >= n {
            return Err(i18n::room_bad_option(n));
        }
        let resp = d.src.take(index as usize).map_err(i18n::upstream)?;
        d.decision_seq += 1;
        d.dirty = true;
        if let Some(resp) = resp {
            self.send(CTOS_RESPONSE, &pack_response(&resp))?;
        }
        if let Some(stop) = self.settle() {
            if let Stop::Closed(why) = stop {
                return Err(why);
            }
        }
        Ok(())
    }

    /// Answer what needs no person (a one-option window), then send a state frame if anything changed. Every window
    /// with a choice is the user's, even a quiet chain window: fair play in a room has no auto-pass (plan §9).
    fn settle(&mut self) -> Option<Stop> {
        let mut sends: Vec<Vec<u8>> = Vec::new();
        if let Some(d) = self.duel.as_mut() {
            loop {
                if !d.src.needs_answer() || d.src.n_opts() > 1 {
                    break;
                }
                match d.src.take(0) {
                    Ok(Some(resp)) => sends.push(resp),
                    Ok(None) => {}
                    Err(e) => return Some(Stop::Closed(i18n::room_answer_failed(&e))),
                }
                d.decision_seq += 1;
                d.dirty = true;
            }
        }
        for resp in sends {
            if self.send(CTOS_RESPONSE, &pack_response(&resp)).is_err() {
                return self.on_closed();
            }
        }
        if self.duel.as_ref().is_some_and(|d| d.dirty) {
            self.send_state(false, None);
        }
        None
    }

    /// Once a second while the opponent chooses: the last state with `thinking` (the bot duel's ticker frame).
    fn tick(&mut self) {
        if self.mat.phase != MatchPhase::Duel || self.result.is_some() {
            return;
        }
        let Some(d) = self.duel.as_mut() else { return };
        if d.src.needs_answer() || d.src.done() {
            d.wait_since = None;
            return;
        }
        let since = *d.wait_since.get_or_insert_with(Instant::now);
        if d.last_tick.elapsed() < Duration::from_secs(1) || since.elapsed() < Duration::from_secs(1) {
            return;
        }
        d.last_tick = Instant::now();
        let secs = since.elapsed().as_secs_f64();
        let who = self.opponent_name();
        self.send_state(true, Some(json!({"seconds": (secs * 10.0).round() / 10.0, "who": who})));
    }

    /// The siding step's countdown (plan §7.2, E17): after `SIDE_SECONDS` the unchanged deck goes out, which is always
    /// legal and never leaves the opponent waiting on a sheet nobody is looking at.
    fn tick_siding(&mut self) -> Option<Stop> {
        let s = self.side.as_ref()?;
        if s.locked() || s.since.elapsed() < Duration::from_secs(SIDE_SECONDS) {
            return None;
        }
        let deck = self.current.clone();
        if self.submit_side(deck, false).is_err() {
            return self.on_closed();
        }
        self.note_event(json!({"ev": "timeout", "what": "siding", "duel": self.mat.duels_started, "seconds": SIDE_SECONDS}));
        None
    }

    fn open_siding(&mut self) {
        if self.mat.phase != MatchPhase::Duel {
            return;
        }
        let original = self.current.clone();
        self.side = Some(Siding {
            deck: original.clone(), original, pending: None, accepted: false, since: Instant::now(),
        });
        self.error = None;
        self.set_phase(MatchPhase::Siding);
        self.note_event(json!({
            "ev": "side_change",
            "duel": self.mat.duels_started,
            "best_of": self.mat.best_of,
            "match": self.match_json(),
        }));
        self.send_room();
    }

    fn send_side(&mut self, deck: SideDeck) -> Result<(), English> {
        let Some(s) = self.side.as_ref() else { return Err(i18n::room_not_siding()) };
        if self.mat.phase != MatchPhase::Siding {
            return Err(i18n::room_not_siding());
        }
        if s.locked() {
            return Err(i18n::room_side_locked());
        }
        let next = DeckSpec {
            main: deck.main,
            extra: deck.extra,
            side: deck.side,
            name: self.current.name.clone(),
        };
        let normalized = crate::decks::room_piles(&next, &self.app.cards, self.host_info.as_ref().map_or(0, duel_flags));
        let next = DeckSpec { main: normalized.main, extra: normalized.extra, side: normalized.side, name: next.name };
        let meta = crate::decks::room_card_metadata(self.app, self.spec.deck.main.iter().chain(&next.main).copied());
        if let Err(why) = side_check_with_metadata(&self.spec.deck, &next, &meta) {
            return Err(i18n::room_side_invalid(&why));
        }
        self.submit_side(next, true)
    }

    fn submit_side(&mut self, deck: DeckSpec, update_draft: bool) -> Result<(), English> {
        self.send(CTOS_UPDATE_DECK, &pack_update_deck(&deck.main, &deck.extra, &deck.side))?;
        if let Some(s) = self.side.as_mut() {
            if update_draft {
                s.deck = deck.clone();
            }
            s.pending = Some(deck);
        }
        self.join_outcome = None;
        self.error = None;
        self.send_room();
        Ok(())
    }

    fn send_state(&mut self, peek: bool, thinking: Option<Value>) {
        let opp = self.opponent_name();
        let app = self.app;
        let result = self.result.clone();
        let mat = self.match_json();
        let clock = self.clock_json();
        let disconnect = self.disconnect_json();
        let order = self.order();
        let active = self.mat.phase == MatchPhase::Duel && !self.mat.accounted;
        let Some(d) = self.duel.as_mut() else { return };
        let mut frame = d.state_message(app, peek, result, active);
        frame["clock"] = clock;
        frame["order"] = json!(order);
        frame["disconnect"] = disconnect;
        frame["thinking"] = thinking.unwrap_or(Value::Null);
        frame["room"] = json!({"opponent": opp, "role": self.spec.role.as_str()});
        // The score stays in the match (plan §7.1), beside the duel's own result.
        frame["match"] = mat;
        if !peek {
            d.dirty = false;
            d.wait_since = None;
        }
        self.emit(frame);
    }

    fn on_frame(&mut self, proto: u8, payload: &[u8]) -> Option<Stop> {
        let r: Result<(), English> = match proto {
            STOC_ERROR_MSG => return self.on_error(payload),
            STOC_CREATE_GAME => match protocol::parse_create_game(payload) {
                Ok(id) => {
                    if self.is_owner() {
                        // R2/R3: the assigned id names the room the join event, records and Create again use.
                        self.spec.gameid = id;
                        self.note_event(json!({"ev": "create", "gameid": id}));
                        self.send_room();
                    }
                    Ok(())
                }
                Err(e) => Err(i18n::room_broken_packet(&e)),
            },
            STOC_JOIN_GAME => match protocol::parse_join_game(payload) {
                Ok(info) => {
                    // R6: the server is the authority; if it changed a requested setting, leave and say which.
                    if let Some(create) = self.spec.role.create().cloned() {
                        let known = crate::online::known_banlists(&self.app.root);
                        if let Some(detail) = rules_difference(&create.info, &info, &known) {
                            self.recreate = true;
                            let _ = self.send(CTOS_LEAVE_GAME, &[]);
                            return Some(Stop::Closed(i18n::room_create_rules_changed(&detail)));
                        }
                    }
                    self.rules = rules_json(&info);
                    // The banlist's name for the room screen; an unknown hash stays unnamed (data, not a sentence).
                    if info.lflist != 0
                        && let Some(list) = crate::online::known_banlists(&self.app.root).get(info.lflist)
                    {
                        self.rules["lflist_name"] = json!(list.name);
                    }
                    self.mat.best_of = normalize_best_of(info.best_of);
                    self.host_info = Some(info);
                    self.prepare_join()
                }
                Err(e) => Err(i18n::room_broken_packet(&e)),
            },
            STOC_TYPE_CHANGE => match protocol::parse_type_change(payload) {
                Ok((pos, host)) if pos < 2 => {
                    self.my_pos = Some(pos);
                    self.host_authority = host;
                    let s = self.seats[pos as usize].get_or_insert_with(SeatInfo::default);
                    s.name = self.spec.name.clone();
                    self.note_event(json!({"ev": "seat", "pos": pos, "name": self.spec.name, "you": true, "host": host}));
                    self.prepare_join()
                }
                Ok(_) => return Some(self.stop_for_observer()),
                Err(e) => Err(i18n::room_broken_packet(&e)),
            },
            // Multirole's spectator catch-up marker, including peers that omit the type change.
            STOC_CATCH_UP if !self.deck_sent => return Some(self.stop_for_observer()),
            STOC_HS_PLAYER_ENTER => {
                if let Ok((name, pos)) = protocol::parse_hs_player_enter(payload)
                    && pos < 2
                {
                    self.seats[pos as usize] = Some(SeatInfo { name: name.clone(), ready: false });
                    if self.spec.role == Role::Guest && pos == 0 && Some(pos) != self.my_pos {
                        let host = self.seats[0].as_ref().map(|s| s.name.clone()).unwrap_or_default();
                        self.spec.room_name = i18n::room_host_name(&host).text;
                    }
                    self.note_event(json!({"ev": "seat", "pos": pos, "name": name, "you": false}));
                }
                self.send_room();
                Ok(())
            }
            STOC_HS_PLAYER_CHANGE => {
                if let Ok((pos, state)) = protocol::parse_hs_player_change(payload)
                    && pos < 2
                {
                    match state.as_str() {
                        "ready" | "not ready" => {
                            if let Some(s) = self.seats[pos as usize].as_mut() {
                                s.ready = state == "ready";
                            }
                        }
                        "leave" | "observe" => self.seats[pos as usize] = None,
                        _ => {}
                    }
                    if self.start_pending.is_some() {
                        if Some(pos) == self.my_pos {
                            if state == "ready"
                                && let Err(e) = self.maybe_send_start()
                            {
                                return if e.text.starts_with("send failed") {
                                    self.on_closed()
                                } else {
                                    Some(Stop::Closed(e))
                                };
                            }
                        } else if self.seats[pos as usize].as_ref().is_none_or(|s| !s.ready) {
                            // R4: the guest unreadying or leaving cancels the pending Start at once.
                            self.cancel_start(i18n::room_wait_ready());
                        }
                    }
                }
                self.send_room();
                Ok(())
            }
            STOC_SELECT_HAND => {
                // EDOPro hosts send DUEL_START first, then rock-paper-scissors: the phase is already "dueling".
                self.ask = Some("rps");
                self.note_event(json!({"ev": "rps"}));
                self.send_room();
                Ok(())
            }
            STOC_HAND_RESULT => {
                self.hand_result = protocol::parse_hand_result(payload).ok();
                if let Some((a, b)) = self.hand_result {
                    self.note_event(json!({"ev": "rps_result", "you": a, "opponent": b}));
                }
                self.send_room();
                Ok(())
            }
            STOC_SELECT_TP => {
                self.ask = Some("first");
                self.note_event(json!({"ev": "turn_order"}));
                self.send_room();
                Ok(())
            }
            STOC_DUEL_START if !self.deck_sent => return Some(self.stop_for_observer()),
            STOC_DUEL_START if self.mat.phase == MatchPhase::Siding => {
                self.start_pending = None;
                self.start_sent = false;
                if let Some(deck) = self.side.as_mut().and_then(Siding::acknowledge) {
                    let game = self.mat.duels_started.saturating_add(1);
                    self.current = deck.clone();
                    self.note_deck(&deck);
                    self.accepted_games.push((game, deck));
                    self.send_room();
                }
                Ok(())
            }
            STOC_DUEL_START => {
                self.start_pending = None;
                self.start_sent = false;
                self.lobby = LobbyPhase::Waiting;
                self.hand_result = None;
                self.replay = None;
                self.ask = None;
                self.error = None;
                if self.mat.phase == MatchPhase::MatchOver {
                    self.mat.restart();
                    self.accepted_games.clear();
                    self.duel = None;
                    self.note_event(json!({"ev": "match_armed"}));
                    self.result = None;
                    self.set_phase(MatchPhase::Lobby);
                }
                self.send_room();
                Ok(())
            }
            STOC_TIME_LIMIT => self.on_clock(payload),
            STOC_GAME_MSG if !self.deck_sent || (
                payload.first() == Some(&(C::MSG_START as u8))
                    && payload.get(1).is_some_and(|seat| seat & 0xf0 == 0xf0)
            ) => return Some(self.stop_for_observer()),
            STOC_GAME_MSG => self.on_game_msg(payload),
            STOC_NEW_REPLAY => {
                self.replay = Some(payload.to_vec());
                self.note_event(json!({"ev": "replay", "bytes": payload.len()}));
                Ok(())
            }
            STOC_DUEL_END => {
                self.note_event(json!({"ev": "duel_end", "via": "stoc_duel_end"}));
                self.on_duel_end();
                Ok(())
            }
            STOC_REMATCH => {
                self.end_signalled = true;
                // The `best_of <= 1` branch (`Dueling.cpp:608-609`): the single duel is over, the room offers a
                // rematch. A decided match never waits for this frame (Multirole does not send it there).
                self.account_duel(false);
                if self.mat.phase != MatchPhase::MatchOver {
                    self.close_match();
                }
                self.ask = Some("rematch");
                self.note_event(json!({"ev": "rematch_ask", "match": self.match_json()}));
                self.send_room();
                Ok(())
            }
            STOC_CHANGE_SIDE | STOC_WAITING_SIDE => {
                self.open_siding();
                Ok(())
            }
            _ => Ok(()),
        };
        match r {
            Ok(()) => None,
            Err(e) if e.text.starts_with("send failed") => self.on_closed(),
            Err(e) => Some(Stop::Closed(e)),
        }
    }

    fn stop_for_observer(&mut self) -> Stop {
        self.join_outcome = Some(JoinOutcome::new("no_player_seat", "protocol", "join", true));
        Stop::Closed(i18n::room_no_player_seat())
    }

    fn prepare_join(&mut self) -> Result<(), English> {
        let (Some(info), Some(_)) = (&self.host_info, self.my_pos) else { return Ok(()) };
        if self.deck_sent {
            return Ok(());
        }
        let deck = crate::decks::room_piles(&self.spec.deck, &self.app.cards, duel_flags(info));
        let meta = crate::decks::room_card_metadata(self.app, deck.codes());
        let result = acknowledged_deck_check(info, &deck, &meta, &crate::online::known_banlists(&self.app.root));
        if let Err(e) = result {
            self.join_outcome = Some(JoinOutcome::new("deck_refused", "local", "join", true));
            return Err(e);
        }
        self.send(CTOS_UPDATE_DECK, &pack_update_deck(&deck.main, &deck.extra, &deck.side))?;
        if self.spec.deck.main != deck.main || self.spec.deck.extra != deck.extra || self.spec.deck.side != deck.side {
            self.spec.deck.main = deck.main;
            self.spec.deck.extra = deck.extra;
            self.spec.deck.side = deck.side;
            self.note_deck(&self.spec.deck.clone());
        }
        self.current = self.spec.deck.clone();
        self.deck_sent = true;
        self.join_outcome = Some(JoinOutcome::new("seated", "protocol", "join", false));
        self.note_event(json!({
            "ev": "join", "gameid": self.spec.gameid, "room": self.spec.room_name,
            "rules": self.rules, "match": self.match_json(),
        }));
        self.send_room();
        Ok(())
    }

    fn on_clock(&mut self, payload: &[u8]) -> Result<(), English> {
        let Ok((player @ 0..=1, seconds)) = protocol::parse_time_limit(payload) else { return Ok(()) };
        let Some(duel) = self.duel.as_mut().filter(|_| self.mat.phase == MatchPhase::Duel && !self.mat.accounted)
            else { return Ok(()) };
        duel.clock[player as usize] = Some(seconds);
        duel.dirty = true;
        if duel.seat == i32::from(player) {
            self.send(CTOS_TIME_CONFIRM, &pack_time_confirm())?;
        }
        self.send_room();
        Ok(())
    }

    fn on_error(&mut self, payload: &[u8]) -> Option<Stop> {
        if self.start_pending.take().is_some() {
            // R4: any server error aborts the pending Start; the lobby waits again.
            self.start_sent = false;
            self.lobby = LobbyPhase::Waiting;
        }
        let phase = if !self.deck_sent {
            "join"
        } else {
            match self.mat.phase {
                MatchPhase::Lobby if payload.first() == Some(&ERR_DECKERROR) => "ready",
                MatchPhase::Lobby => "lobby",
                MatchPhase::Siding => "siding",
                _ => "duel",
            }
        };
        let outcome = JoinOutcome::protocol_error(payload, phase);
        if outcome.kind == "side_refused" {
            let Some(side) = self.side.as_mut().filter(|side| side.pending.is_some()) else { return None };
            side.reject();
        }
        if outcome.kind == "deck_refused" && !outcome.terminal {
            if let Some(seat) = self.my_pos.and_then(|pos| self.seats[pos as usize].as_mut()) {
                seat.ready = false;
            }
            self.lobby = LobbyPhase::Waiting;
            self.ready_sent = false;
        }
        let text = if outcome.kind == "side_refused" { i18n::room_side_refused() } else { friendly_error(payload) };
        self.note_event(json!({"ev": "error", "type": outcome.error_type, "subcode": outcome.subcode, "text": text.text}));
        let terminal = outcome.terminal;
        self.join_outcome = Some(outcome);
        if terminal {
            Some(Stop::Closed(text))
        } else {
            self.error = Some(text);
            self.send_room();
            None
        }
    }

    fn on_game_msg(&mut self, payload: &[u8]) -> Result<(), English> {
        let Some(&t) = payload.first() else { return Ok(()) };
        let t = t as u32;
        if t == C::MSG_START {
            let Some(seat @ 0..=1) = payload.get(1).map(|byte| byte & 0x0f) else {
                return Err(i18n::room_msgs_disagree());
            };
            if self.side.as_ref().is_some_and(|s| !s.accepted) {
                return Err(i18n::room_msgs_disagree());
            }
            let seat = u32::from(seat);
            // A live Bo3 sends no DUEL_END between duels; the next MSG_START is the previous segment's end.
            self.derive_before_new_segment();
            self.end_signalled = false;
            if self.accepted_games.is_empty() {
                self.accepted_games.push((1, self.current.clone()));
            }
            // The duel is drawn from the deck the server accepts, not the one the session joined with (§7.3).
            let d = &self.current;
            let src = StreamSource::new(&d.main, &d.extra, &self.app.cards, seat, self.app.engine);
            let lp0 = if payload.len() >= 6 {
                u32::from_le_bytes([payload[2], payload[3], payload[4], payload[5]]) as i64
            } else {
                8000
            };
            self.duel = Some(Duel::new(src, seat as i32, lp0));
            self.mat.duels_started = self.mat.duels_started.saturating_add(1);
            self.session_duels_started += 1;
            self.mat.accounted = false;
            self.start_pending = None;
            self.start_sent = false;
            self.lobby = LobbyPhase::Waiting;
            self.side = None;
            self.ask = None;
            self.set_phase(MatchPhase::Duel);
            self.note_event(json!({"ev": "duel_start", "seat": seat, "lp": lp0, "duel": self.mat.duels_started.saturating_sub(1)}));
            self.result = None;
            // The duel is on: the room screen says so (and drops the last board) while the first state frame follows.
            self.send_room();
        }
        let Some(d) = self.duel.as_mut() else { return Ok(()) };
        if t == C::MSG_RETRY {
            eprintln!("ALERT room: MSG_RETRY: our response disagrees with the server");
            return Err(i18n::room_msgs_disagree());
        }
        d.src.feed(payload).map_err(i18n::upstream)?;
        if d.src.is_select_for_me(payload) {
            d.decision_seq += 1;
        }
        d.dirty = true;
        if t == C::MSG_WIN {
            // The duel is decided the moment its result arrives, not at the next `STOC_DUEL_END` (which a live Bo3
            // sends only at the match's end, plan §7.1/A2-2).
            let disconnected = payload.get(2) == Some(&protocol::WIN_REASON_CONNECTION_LOST);
            self.account_duel(disconnected);
            self.send_room();
        }
        Ok(())
    }

    /// This duel's outcome from `MSG_WIN` alone: `None` when the room reported no winner byte.
    fn duel_result(&self) -> Option<Value> {
        let d = self.duel.as_ref()?;
        let winner = d.src.winner()?;
        // MSG_WIN's reason byte: 0 is a surrender (EDOPro `WIN_REASON_SURRENDER`).
        let reason = match d
            .src
            .trace_msgs()
            .iter()
            .rev()
            .find(|m| m.first().map(|&b| b as u32) == Some(C::MSG_WIN))
            .and_then(|m| m.get(2))
            .copied()
        {
            Some(0) => "surrender",
            Some(protocol::WIN_REASON_CONNECTION_LOST) => "disconnect",
            _ => "win",
        };
        let mut result = match winner {
            0 | 1 => json!({"winner": if winner == d.seat { "you" } else { "opponent" }, "reason": reason}),
            _ => json!({"winner": Value::Null, "reason": "draw"}),
        };
        if reason == "disconnect" && winner == d.seat {
            let lost = i18n::room_connection_lost(&self.opponent_name());
            result["text"] = json!(lost.text);
            result = decklight_view::msg::attach(result, &lost);
        }
        Some(result)
    }

    /// Account the finished duel once, and on the deciding one show the final score (plan §7.1).
    fn account_duel(&mut self, disconnected: bool) {
        let Some(duel) = self.duel.as_ref() else { return };
        if self.mat.accounted {
            if disconnected {
                // A disconnect during siding ends the match with the current score.
                self.close_match();
            }
            return;
        }
        let winner = duel.src.winner().filter(|w| (0..=2).contains(w)).map(|w| w as u8);
        // Multirole closes the match on a connection loss at any score (Dueling.cpp:637-646).
        let by_score = self.mat.account(winner, duel.seat as u8) && !disconnected;
        let decided = by_score || disconnected;
        if by_score && let Some(duel) = self.session_duels_started.checked_sub(1) {
            self.note_event(json!({"ev": "match_over", "cause": "score", "duel": duel}));
        }
        if decided {
            self.result = self.final_result();
            self.set_phase(MatchPhase::MatchOver);
        }
        self.note_event(json!({"ev": "match_score", "winner": winner, "decided": decided, "match": self.match_json()}));
    }

    /// The match's final result from the wins: the deciding duel's outcome, or the score's own winner when the last
    /// duel was a draw (plan §7.1: the final score, never "Connection lost").
    fn final_result(&self) -> Option<Value> {
        let duel = self.duel_result()?;
        if duel["winner"].is_string() {
            return Some(duel);
        }
        let (you, opponent) = self.score();
        Some(match you.cmp(&opponent) {
            std::cmp::Ordering::Greater => json!({"winner": "you", "reason": "win"}),
            std::cmp::Ordering::Less => json!({"winner": "opponent", "reason": "win"}),
            std::cmp::Ordering::Equal => json!({"winner": Value::Null, "reason": "draw"}),
        })
    }

    /// The match's end without a deciding duel (a `STOC_DUEL_END` on a live match, or an old room's rematch ask): the
    /// score stands and no winner is invented beyond it.
    fn close_match(&mut self) {
        if matches!(self.mat.phase, MatchPhase::MatchOver | MatchPhase::Ended) {
            return;
        }
        self.set_phase(MatchPhase::MatchOver);
        if self.result.is_none() {
            self.result = self.final_result();
        }
    }

    fn on_duel_end(&mut self) {
        self.end_signalled = true;
        self.account_duel(false);
        // Multirole sends `STOC_DUEL_END` only at the match's end (`Dueling.cpp:596-638`), decided or closed: the
        // score stays and the game-over box is reachable here (plan §7.1, B2).
        self.close_match();
        if let Some(data) = self.replay.take() {
            let dir: PathBuf = self.app.records.root.join("rooms");
            let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
            if std::fs::create_dir_all(&dir).is_ok() {
                let path = dir.join(format!("{stamp}-{}.yrpx", self.spec.role.as_str()));
                if let Err(e) = std::fs::write(&path, &data) {
                    eprintln!("ALERT room: cannot save the replay: {e}");
                }
            }
        }
        if self.duel.is_some() {
            self.send_state(false, None);
        }
        self.note_event(json!({"ev": "duel_result", "result": self.result, "match": self.match_json()}));
        self.send_room();
        self.derive_pending(None);
    }
}

impl<'a> Duel<'a> {
    fn new(src: StreamSource<'a>, seat: i32, lp0: i64) -> Duel<'a> {
        Duel {
            src,
            seat,
            stats: DuelStats::new(seat, lp0),
            prompt_id: 0,
            decision_seq: 0,
            last_seq: -1,
            cue_sent: 0,
            log_sent: 0,
            dirty: true,
            wait_since: None,
            last_tick: Instant::now(),
            clock: [None; 2],
        }
    }

    fn current_prompt_id(&mut self) -> i64 {
        if self.decision_seq != self.last_seq {
            self.last_seq = self.decision_seq;
            self.prompt_id += 1;
        }
        self.prompt_id
    }

    fn state_message(&mut self, app: &App, peek: bool, result: Option<Value>, active: bool) -> Value {
        let view = app.ctx.build_view(&self.src, self.seat, false);
        let mut prompt = Value::Null;
        if active && self.src.needs_answer() && result.is_none() {
            let pid = self.current_prompt_id();
            if let Some(p) = app.ctx.build_prompt(&self.src, self.seat, pid) {
                prompt = p;
            }
        }
        let log = app.ctx.build_events(&self.src, self.seat, if peek { 0 } else { self.log_sent });
        let cues: Vec<Value> = if peek {
            Vec::new()
        } else {
            let (c, next) = decklight_view::build_cues(&self.src, &app.ctx, self.seat, self.cue_sent, false);
            self.cue_sent = next;
            c
        };
        self.stats.feed_cues(&cues);
        self.stats.note_view(Some(&view));
        if !peek {
            self.log_sent = self.src.history_rows().len();
        }
        json!({
            "t": "state",
            "view": view,
            "prompt": prompt,
            "log": log,
            "cues": cues,
            "stats": self.stats.stats_message(false),
            "winchance": Value::Null,
            "thinking": Value::Null,
            "result": result,
            "practice": false,
            "can_undo": false,
            "what_if": Value::Null,
            "puzzle": Value::Null,
            "model_label": "",
        })
    }
}

/// `STOC_ERROR_MSG` as the plain sentence the room screen shows (spec P3).
pub fn friendly_error(payload: &[u8]) -> English {
    let etype = payload.first().copied().unwrap_or(0);
    let subcode = payload.get(4..8).and_then(|bytes| bytes.try_into().ok()).map(u32::from_le_bytes);
    match etype {
        ERR_JOINERROR => match subcode {
            Some(protocol::JERR_PASSWORD) => i18n::room_err_password(),
            _ => i18n::room_err_refused(),
        },
        ERR_DECKERROR => {
            let text = protocol::parse_error_msg(payload);
            i18n::room_deck_refused(text.trim_start_matches("deck error: "))
        }
        ERR_VERERROR | protocol::ERR_VERERROR2 => {
            let room = payload.get(4..8).map(|v| format!("{}.{}", v[0], v[1])).unwrap_or_else(|| "?".into());
            let v = ProtocolConfig::default().client_version;
            i18n::room_version_mismatch(&room, &format!("{}.{}", v.0, v.1))
        }
        _ => i18n::room_err_refused(),
    }
}

pub(crate) fn handoff_capture(app: Arc<App>, journal: Journal) -> std::io::Result<()> {
    let path = journal.path().to_owned();
    let session = journal.session().to_owned();
    // Moving the closed journal keeps its live guard held until verification completes.
    let launched = crate::storage::fault("verification_handoff", &path).and_then(|()| {
        std::thread::Builder::new().name("journal-verify".into()).spawn(move || {
            if let Err(e) = crate::storage::settle_closed(&app, journal.path(), journal.session()) {
                eprintln!("ALERT room journal: {e}");
            }
        })
    });
    if let Err(e) = launched {
        if let Err(retain) = crate::storage::retain(&path, &session, "verification_failed") {
            eprintln!("ALERT room journal: {retain}");
        }
        return Err(e);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn storage_slim_requires_score_and_saves() {
        use crate::journal::slim::{CleanSettlement, require_live_eligibility};
        use decklight_storage::journal::RecordPin;
        let start = json!({"dir": "in", "proto": STOC_GAME_MSG, "hex": format!("{:02x}00", C::MSG_START)});
        let score = |duel| json!({"ev":"match_over", "cause":"score", "duel":duel});
        let pin = |duel| RecordPin {
            id: format!("00000000-0000-7000-8000-{duel:012}"), sha256: "a".repeat(64), duel, messages: 2,
        };
        let pins = [pin(0), pin(1)];
        let receipt = |duel: usize| json!({"ev":"saved", "duel":duel, "id":pins[duel].id, "sha256":pins[duel].sha256});
        let name = "room.journal.jsonl.gz";
        let mut data = journal::JournalData { head: json!({}), abrupt: false, lines: vec![
            start.clone(), score(0), receipt(0), json!({"ev":"match_armed"}),
            start.clone(), score(1), receipt(1), json!({"ev":"disconnect"}),
        ] };
        let clean = || Some(CleanSettlement { journal: name, records: &pins });
        assert!(require_live_eligibility(&data, name, clean()).is_ok());
        data.lines.push(json!({"ev":"match_armed"}));
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "armed but never started");
        data.lines.pop();
        data.abrupt = true;
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "finish failed");
        data.abrupt = false;
        data.lines.push(json!({"ev":"journal_capped"}));
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "capture stopped at its cap");
        data.lines.pop();
        assert!(require_live_eligibility(&data, name, None).is_err(), "handoff never settled");
        data.lines[5]["cause"] = json!("disconnect");
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "disconnect is not a score decision");
        data.lines[5] = score(1);
        data.lines[6]["sha256"] = json!("b".repeat(64));
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "save receipts bind the file digest");
        data.lines.remove(6);
        assert!(require_live_eligibility(&data, name, clean()).is_err(), "save failed");
    }


    use super::*;

    #[test]
    fn addresses_parse() {
        assert_eq!(parse_address("192.0.2.20").unwrap(), ("192.0.2.20".into(), 7911, 0));
        assert_eq!(parse_address(" kai-phone:7912 ").unwrap(), ("kai-phone".into(), 7912, 0));
        assert_eq!(parse_address("[fe80::1]:7911").unwrap(), ("fe80::1".into(), 7911, 0));
        assert_eq!(parse_address("fe80::1").unwrap(), ("fe80::1".into(), 7911, 0));
        assert_eq!(parse_address("mr.example:7922#4242").unwrap(), ("mr.example".into(), 7922, 4242));
        for bad in ["", "a b", "host:", "host:99999", "host:x", "http://x", "h#x", "[::1"] {
            assert!(parse_address(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn names_are_cleaned() {
        assert_eq!(clean_name(None), "Duelist");
        assert_eq!(clean_name(Some("   ")), "Duelist");
        assert_eq!(clean_name(Some(" Kai\n")), "Kai");
        assert_eq!(clean_name(Some(&"x".repeat(40))).chars().count(), MAX_NAME);
    }

    fn scripted_session(app: &Arc<App>) -> Session<'_> {
        let spec = RoomSpec {
            request: Some(json!(17)), role: Role::Host, host: "test.invalid".into(), port: DEFAULT_PORT,
            gameid: 0, password: String::new(), name: "You".into(), deck: DeckSpec {
                main: vec![2295440, 89631139], extra: vec![], side: vec![46986414], name: "Registered".into(),
            },
            room_name: "Scripted test".into(), addresses: Vec::new(),
        };
        let (_tx, rx) = std::sync::mpsc::channel();
        Session::new(app, spec, Arc::new(Mutex::new(None)), rx, Arc::new(AtomicU8::new(0)))
    }

    fn start_payload(seat: u8) -> Vec<u8> {
        let mut payload = vec![C::MSG_START as u8, seat];
        payload.extend(8000u32.to_le_bytes());
        payload.extend(8000u32.to_le_bytes());
        for count in [2u16, 0, 2, 0] {
            payload.extend(count.to_le_bytes());
        }
        payload
    }

    #[test]
    fn scripted_join_refusals_keep_protocol_details_and_ready_lobby() {
        let app = crate::server::ux5_test_app();
        let mut session = scripted_session(app);
        let password = protocol::pack_join_error(1);
        assert!(session.on_frame(STOC_ERROR_MSG, &password).is_some());
        assert_eq!(session.room_frame()["join_outcome"], json!({
            "kind":"wrong_password","origin":"protocol","phase":"join","type":1,"subcode":1,"terminal":true
        }));
        assert!(session.on_frame(STOC_ERROR_MSG, &protocol::pack_join_error(9)).is_some());
        assert_eq!(session.room_frame()["join_outcome"]["kind"], "refused");
        assert!(session.on_frame(STOC_ERROR_MSG, &[ERR_JOINERROR, 0, 0, 0, 1]).is_some());
        assert!(session.room_frame()["join_outcome"]["subcode"].is_null());
        assert!(session.on_frame(STOC_ERROR_MSG, &[5, 0, 0, 0, 41, 1, 11, 0]).is_some());
        assert_eq!(session.room_frame()["join_outcome"]["version"], json!([41, 1, 11, 0]));
        assert!(session.on_frame(STOC_TYPE_CHANGE, &[7]).is_some());
        assert_eq!(session.room_frame()["join_outcome"]["kind"], "no_player_seat");
        assert!(session.on_frame(STOC_CATCH_UP, &[1]).is_some());
        assert!(session.duel.is_none());

        session.deck_sent = true;
        session.my_pos = Some(1);
        session.lobby = LobbyPhase::Waiting;
        let error = protocol::pack_deck_error(protocol::DERR_LFLIST, 0, 0, 0, 2295440);
        assert!(session.on_frame(STOC_ERROR_MSG, &error).is_none());
        let frame = session.room_frame();
        assert_eq!(frame["req"], 17);
        assert_eq!(frame["state"], "waiting");
        assert_eq!(frame["join_outcome"]["phase"], "ready");
        assert_eq!(frame["join_outcome"]["subcode"], protocol::DERR_LFLIST);
        assert_eq!(frame["join_outcome"]["terminal"], false);
    }

    #[test]
    fn acknowledged_rules_use_skill_adjusted_size_and_optional_content_check() {
        use decklight_rooms::{CardMeta, CardMetadata, Deck, KnownBanlists};
        let list = KnownBanlists::from_lflist_text("!Test
1 0
").unwrap();
        let mut info = HostInfo {
            lflist: list.lists()[0].hash, main_min: 1, main_max: 1, ..HostInfo::default()
        };
        let deck = Deck { main: vec![1, 2], ..Deck::default() };
        let meta = CardMetadata::from([(2, CardMeta { skill: true, ..CardMeta::default() })]);
        let check = |info: &HostInfo| acknowledged_deck_check(info, &deck, &meta, &list);
        assert_eq!(check(&info).unwrap_err().msg.unwrap().msg, decklight_rooms::keys::WHY_BANLIST_ILLEGAL);
        info.no_check_deck_content = 1;
        assert!(check(&info).is_ok());
        info.main_min = 2;
        assert_eq!(check(&info).unwrap_err().msg.unwrap().msg, "server.room.deck_size");
        info.main_min = 1;
        info.no_check_deck_content = 0;
        info.lflist = 88;
        assert!(check(&info).is_ok());
    }

    #[test]
    fn scripted_tcp_close_retains_only_received_results_and_expires_clock() {
        let app = crate::server::ux5_test_app();
        for received_win in [false, true] {
            let mut session = scripted_session(app);
            session.deck_sent = true;
            session.lobby = LobbyPhase::Starting;
            assert!(session.on_frame(STOC_GAME_MSG, &start_payload(1)).is_none());
            assert!(session.on_frame(STOC_TIME_LIMIT, &[0, 0, 48, 0]).is_none());
            assert_eq!(session.room_frame()["clock"], json!({"duel": 1, "you": null, "opponent": 48}));
            if received_win {
                assert!(session.on_frame(STOC_GAME_MSG, &[C::MSG_WIN as u8, 1, 0]).is_none());
            }
            let Some(Stop::Closed(reason)) = session.on_closed() else { panic!("TCP close must end the room") };
            session.end_with(reason);
            let frame = session.room_frame();
            assert_eq!(frame["state"], "ended");
            assert_eq!(frame["disconnect"]["kind"], "seat_cannot_resume");
            assert!(frame["clock"].is_null());
            assert_eq!(frame["disconnect"]["result"]["winner"].as_str(), received_win.then_some("you"));
        }
    }

    #[test]
    fn scripted_siding_keeps_refused_draft_and_commits_each_ack_once() {
        let app = crate::server::ux5_test_app();
        let mut session = scripted_session(app);
        session.deck_sent = true;
        session.my_pos = Some(0);
        session.mat.best_of = 3;
        assert!(session.on_frame(STOC_GAME_MSG, &start_payload(1)).is_none());
        assert!(session.on_frame(STOC_TIME_LIMIT, &[0, 0, 48, 0]).is_none());
        assert!(session.on_frame(STOC_GAME_MSG, &[C::MSG_WIN as u8, 0, 0]).is_none());
        assert!(session.on_frame(STOC_CHANGE_SIDE, &[]).is_none());
        assert_eq!(session.room_frame()["siding"]["chooser"], "you");
        assert_eq!(session.room_frame()["siding"]["after"], 1);
        assert!(session.room_frame()["order"].is_null());

        let registered = session.current.clone();
        let mut draft = registered.clone();
        std::mem::swap(&mut draft.main[0], &mut draft.side[0]);
        let side = session.side.as_mut().unwrap();
        side.deck = draft.clone();
        side.pending = Some(draft.clone());
        assert!(session.on_frame(STOC_ERROR_MSG, &[ERR_SIDEERROR, 0, 0, 0, 0, 0, 0, 0]).is_none());
        let frame = session.room_frame();
        assert_eq!(frame["siding"]["deck"], piles_json(&draft));
        assert_eq!(frame["siding"]["pending"], false);
        assert_eq!(session.current.main, registered.main);
        assert_eq!(session.accepted_games.len(), 1);

        session.side.as_mut().unwrap().pending = Some(draft.clone());
        assert!(session.on_frame(STOC_DUEL_START, &[]).is_none());
        assert!(session.on_frame(STOC_DUEL_START, &[]).is_none());
        assert_eq!(session.accepted_games.len(), 2);
        assert_eq!(session.current.main, draft.main);
        assert_eq!(session.room_frame()["siding"]["games"][1]["deck"], piles_json(&draft));
        assert!(session.on_frame(STOC_SELECT_TP, &[]).is_none());
        assert!(session.on_frame(STOC_DUEL_START, &[]).is_none());
        assert_eq!(session.room_frame()["ask"], "first");
        assert!(session.on_frame(STOC_GAME_MSG, &start_payload(0)).is_none());
        assert_eq!(session.room_frame()["order"], "first");
        assert!(session.room_frame()["clock"].is_null());

        assert!(session.on_frame(STOC_GAME_MSG, &[C::MSG_WIN as u8, 2, 0]).is_none());
        assert!(session.on_frame(STOC_CHANGE_SIDE, &[]).is_none());
        let frame = session.room_frame();
        assert_eq!(frame["siding"]["after"], 2);
        assert_eq!(frame["siding"]["registered"], piles_json(&registered));
        assert_eq!(frame["siding"]["deck"], piles_json(&draft));
        assert_eq!(frame["siding"]["chooser"], "you");
        assert_eq!(siding_chooser(Some(&json!({"winner":null,"reason":"draw"})), Some(1)), Some("opponent"));
    }

    #[test]
    fn join_errors_are_sentences() {
        assert_eq!(friendly_error(&protocol::pack_join_error(1)).text, "Wrong password");
        assert_eq!(friendly_error(&protocol::pack_join_error(9)).text, "The room refused to let you join");
        let deck = protocol::pack_deck_error(protocol::DERR_UNKNOWNCARD, 0, 0, 0, 1234);
        assert!(friendly_error(&deck).text.starts_with("Your deck was refused: "), "{}", friendly_error(&deck).text);
        let ver = [ERR_VERERROR, 0, 0, 0, 41, 1, 11, 0];
        assert!(friendly_error(&ver).text.contains("room 41.1"), "{}", friendly_error(&ver).text);
    }

    /// Multirole's decided predicate (`Dueling.cpp:596-624`) over the shapes a match can take. `winner` is `MSG_WIN`'s
    /// byte (0/1 a seat in our view, 2 a draw); `wins` is what the previous duels left.
    #[test]
    fn the_match_is_decided_like_multiroles_own_predicate() {
        let played = |best_of: u8, wins: [u8; 2], duels_done: u8| MatchState {
            best_of,
            wins,
            duels_started: duels_done,
            duels_done,
            accounted: false,
            phase: MatchPhase::Lobby,
        };
        // Bo1: the duel always decides the match, win or draw (`Dueling.cpp:608-609`).
        for winner in [0u8, 1, 2] {
            assert!(played(1, [0, 0], 0).decides(winner), "Bo1 winner {winner}");
        }
        // Bo3, 2-0: the second win decides it.
        assert!(!played(3, [1, 0], 1).decides(0));
        assert!(played(3, [2, 0], 2).decides(0));
        // Bo3, 2-1: the third duel's win decides it.
        assert!(!played(3, [1, 1], 2).decides(1));
        assert!(played(3, [2, 1], 3).decides(0));
        assert!(played(3, [1, 2], 3).decides(1));
        // Bo5: three wins.
        assert_eq!(needed_wins(5), 3);
        assert!(!played(5, [2, 1], 3).decides(0));
        assert!(played(5, [3, 1], 4).decides(0));
        // A draw never decides a match: Multirole pins tiebreaking on (`Context.cpp:74-78`), so a drawn final duel
        // sends the room back to siding, never to a close.
        assert!(!played(3, [1, 1], 3).decides(2), "a draw at 1-1 in Bo3 is not a decided match");
        assert!(!played(3, [0, 0], 3).decides(2), "a draw at 0-0 in Bo3 is not a decided match");
        // An unreadable result decides nothing and invents no win; the duel is accounted either way.
        let mut m = played(3, [1, 1], 2);
        assert!(!m.account(None, 0));
        assert!(m.accounted);
        assert_eq!(m.wins, [1, 1]);
        assert_eq!(m.duels_done, 2, "no result byte, no counted duel");
        // The second win at 2-0 in Bo3 decides it (`Dueling.cpp:614-616`: wins[w] += 1, then wins[w] >= neededWins).
        // The same duel reported twice (`MSG_WIN` then `STOC_DUEL_END`) is one win; the session flips the phase on
        // the deciding report, so the second report is a no-op that stays decided.
        let mut m = played(3, [1, 0], 1);
        assert!(m.account(Some(1), 1));
        m.phase = MatchPhase::MatchOver;
        assert!(m.account(Some(1), 1));
        assert_eq!(m.wins, [2, 0], "one win per duel");
        assert!(m.decides(0));
        // A rematch resets the wins; the first duel of the new match is the only place that happens.
        m.restart();
        assert_eq!((m.wins, m.duels_done, m.accounted), ([0, 0], 0, false));
    }

    /// The `MSG_WIN` accounting of a whole Bo3, one duel at a time: the deciding win is the match's end.
    #[test]
    fn a_bo3_accounts_each_duel_and_ends_on_the_deciding_one() {
        let mut m = MatchState { best_of: normalize_best_of(3), ..MatchState::default() };
        assert_eq!(normalize_best_of(0), 1, "a room with no best-of is a single duel");
        assert_eq!(normalize_best_of(-1), 1);
        assert_eq!(normalize_best_of(1), 1);
        assert_eq!(normalize_best_of(99), 15, "an absurd best-of is bounded");
        assert_eq!(m.best_of, 3);
        // Duel 1, we win.
        m.accounted = false;
        assert!(!m.account(Some(0), 0));
        assert_eq!((m.wins, m.duels_done), ([1, 0], 1));
        // Duel 2, the opponent wins.
        m.accounted = false;
        assert!(!m.account(Some(0), 1));
        assert_eq!((m.wins, m.duels_done), ([1, 1], 2));
        // Duel 3, we win: 2-1 decides the match.
        m.accounted = false;
        assert!(m.account(Some(1), 1));
        assert_eq!(m.wins, [2, 1]);
        assert_eq!(m.needed(), 2);
    }

    /// Multirole's side-deck rule (`Sidedecking.cpp:85-112`) as the sheet applies it before sending.
    #[test]
    fn a_side_deck_keeps_the_counts_and_the_cards() {
        let deck = |main: &[u32], extra: &[u32], side: &[u32]| DeckSpec {
            main: main.to_vec(),
            extra: extra.to_vec(),
            side: side.to_vec(),
            name: "Blue-Eyes".into(),
        };
        let original = deck(&[1, 2, 3, 4], &[9, 10], &[5, 6]);
        // The unchanged deck is legal ("Keep deck").
        assert!(side_check(&original, &original).is_ok());
        // One main card swapped with one side card: same counts, same cards.
        assert!(side_check(&original, &deck(&[1, 2, 3, 5], &[9, 10], &[4, 6])).is_ok());
        // Extra <-> side, the other legal pair.
        assert!(side_check(&original, &deck(&[1, 2, 3, 4], &[9, 5], &[10, 6])).is_ok());
        // Two swaps at once.
        assert!(side_check(&original, &deck(&[6, 2, 3, 5], &[9, 10], &[4, 1])).is_ok());
        // A changed main count is refused, naming it.
        let why = side_check(&original, &deck(&[1, 2, 3], &[9, 10], &[5, 6])).unwrap_err();
        assert!(why.starts_with("main must stay 4 cards"), "{why}");
        // A changed extra count is refused.
        let why = side_check(&original, &deck(&[1, 2, 3, 4], &[9], &[5, 6])).unwrap_err();
        assert!(why.starts_with("extra must stay 2 cards"), "{why}");
        // A code that moved between our main and extra slices is the same combined list on the wire:
        // `pack_update_deck` sends main+extra as one list (`protocol.rs:461`) and Multirole re-splits it by card
        // type (`Context.cpp:167-222`), so both counts and the map still match: the rule accepts it.
        assert!(side_check(&original, &deck(&[1, 2, 3, 9], &[4, 10], &[5, 6])).is_ok());
        // A card that appeared, or disappeared, breaks it too.
        assert!(side_check(&original, &deck(&[1, 2, 3, 7], &[9, 10], &[5, 6])).is_err());
        assert!(side_check(&original, &deck(&[1, 2, 3, 5], &[9, 10], &[4, 7])).is_err());
        // Duplicate codes are a multiset over main+extra+side (`Deck.cpp:40-52`), not a set: moving a copy of 1 from
        // the side into main and a 3 out is a legal swap, even though main now holds three copies of 1.
        let dups = deck(&[1, 1, 3, 4], &[], &[1, 1]);
        assert!(side_check(&dups, &deck(&[1, 1, 1, 4], &[], &[1, 3])).is_ok());
        assert!(side_check(&dups, &deck(&[1, 1, 1, 1], &[], &[3, 4])).is_ok());
        // A copy that exists in no deck breaks the map: the totals no longer match.
        assert!(side_check(&dups, &deck(&[1, 1, 1, 1], &[], &[1, 1])).is_err(), "six copies of 1, the original held four");
    }

    /// Fair play (plan §9) keyed to the shared phase, over all eight assist messages.
    #[test]
    fn assists_are_refused_until_the_match_ends() {
        for t in ASSIST_MSGS {
            assert_eq!(fair_play(t, false), Fair::Refused, "{t} while the match runs");
        }
        // After the match: Review needs the full bot a seat record cannot load; Ask and Study read saved data.
        for t in ["review", "review_frame", "whatif"] {
            assert_eq!(fair_play(t, true), Fair::NeedsBot, "{t} after the end");
        }
        for t in ["hint", "undo", "cancel", "study", "pass_turn"] {
            assert_eq!(fair_play(t, true), Fair::Pass, "{t} after the end falls through");
        }
        // Non-assists are never a room matter: `ask` runs before the room handler, `choose` is the duel's own.
        for t in ["ask", "choose", "resync", "room_side", "room_leave"] {
            assert_eq!(fair_play(t, false), Fair::Pass, "{t}");
            assert_eq!(fair_play(t, true), Fair::Pass, "{t}");
        }
        assert_eq!(ASSIST_MSGS.len(), 8, "the plan lists eight assist messages");
    }

    /// The match the room frame and the state frame carry (plan §7.1): the score, the duel number and the phase.
    #[test]
    fn the_match_phase_and_its_codes_round_trip() {
        for phase in [MatchPhase::Lobby, MatchPhase::Duel, MatchPhase::Siding, MatchPhase::MatchOver, MatchPhase::Ended] {
            assert_eq!(MatchPhase::from_code(phase.code()), phase);
        }
        assert_eq!(MatchPhase::from_code(200), MatchPhase::Lobby, "an unknown code is the lobby, never a live match");
        assert_eq!(
            [MatchPhase::Lobby, MatchPhase::Duel, MatchPhase::Siding, MatchPhase::MatchOver, MatchPhase::Ended]
                .map(MatchPhase::as_str),
            ["lobby", "duel", "siding", "match_over", "ended"]
        );
    }

    /// The phase the socket loop reads comes from the room thread's `AtomicU8`, and an unknown value fails safe: the
    /// lobby, which refuses assists (plan §9). One phase is enough to prove the plumbing (`handle_room` compares it
    /// with `Ended`).
    #[test]
    fn the_shared_phase_reads_back_and_an_unknown_value_refuses() {
        let session = |phase: MatchPhase| {
            let (tx, _rx) = std::sync::mpsc::channel::<Cmd>();
            RoomSession {
                spec: RoomSpec {
                    role: Role::Guest,
                    host: "127.0.0.1".into(),
                    port: DEFAULT_PORT,
                    gameid: 0,
                    password: String::new(),
                    name: "You".into(),
                    deck: DeckSpec { main: vec![1], extra: vec![], side: vec![], name: "Blue-Eyes".into() },
                    room_name: "127.0.0.1:7911".into(),
                    addresses: Vec::new(),
                    request: None,
                },
                cmd_tx: tx,
                phase: Arc::new(AtomicU8::new(phase.code())),
                join: None,
            }
        };
        for phase in [MatchPhase::Lobby, MatchPhase::Duel, MatchPhase::Siding, MatchPhase::MatchOver, MatchPhase::Ended] {
            assert_eq!(session(phase).phase(), phase);
            // Only Ended lets an assist through; every other phase refuses Review too (the fair-play sentence).
            assert_eq!(fair_play("review", session(phase).phase() == MatchPhase::Ended) == Fair::NeedsBot, phase == MatchPhase::Ended);
        }
        let mut s = session(MatchPhase::Ended);
        Arc::get_mut(&mut s.phase).unwrap().store(200, Ordering::SeqCst);
        assert_eq!(s.phase(), MatchPhase::Lobby, "an unknown code is the lobby, never a finished match");
        assert_eq!(fair_play("study", s.phase() == MatchPhase::Ended), Fair::Refused);
    }

    #[test]
    fn owner_start_needs_the_host_bit_and_a_ready_guest() {
        let app = crate::server::ux5_test_app();
        let (_tx, rx) = std::sync::mpsc::channel();
        let spec = owner_spec(1, CreateSpec::new(owner_rules(), String::new(), "Test server".into()));
        let mut session = Session::new(app, spec, Arc::new(Mutex::new(None)), rx, Arc::new(AtomicU8::new(0)));
        session.spec.gameid = 99;
        session.my_pos = Some(0);
        session.host_authority = true;
        session.deck_sent = true;
        session.lobby = LobbyPhase::Waiting;
        assert!(!session.start_ready(), "no guest yet");
        session.seats[1] = Some(SeatInfo { name: "Guest".into(), ready: true });
        assert!(session.start_ready());
        // R4: without the host bit the owner has no authority and Start does nothing.
        session.host_authority = false;
        assert!(!session.start_ready());
        assert!(session.on_cmd(Cmd::Start).is_none());
        assert!(session.start_pending.is_none(), "no START without the host bit");
        session.host_authority = true;
        assert!(session.start_ready());
    }

    #[test]
    fn tailscale_range() {
        assert!(is_tailscale(Ipv4Addr::new(100, 101, 2, 3)));
        assert!(!is_tailscale(Ipv4Addr::new(100, 1, 2, 3)));
        assert!(!is_tailscale(Ipv4Addr::new(192, 168, 1, 2)));
    }

    // ------------------------------------------------------------ create room (R1-R6, R8)

    use std::collections::VecDeque;

    /// A fake Multirole peer: the frames it has read but not yet handed out, plus its socket.
    struct Peer {
        sock: TcpStream,
        reader: FrameReader,
        pending: VecDeque<protocol::Frame>,
    }

    impl Peer {
        fn new(sock: TcpStream) -> Peer {
            sock.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            Peer { sock, reader: FrameReader::new(), pending: VecDeque::new() }
        }

        fn next(&mut self) -> protocol::Frame {
            if let Some(frame) = self.pending.pop_front() {
                return frame;
            }
            loop {
                let mut buf = [0u8; 65536];
                let n = self.sock.read(&mut buf).expect("fake room read");
                assert!(n > 0, "fake room: the client closed early");
                let frames = self.reader.feed(&buf[..n]).unwrap();
                if !frames.is_empty() {
                    self.pending.extend(frames);
                    return self.pending.pop_front().unwrap();
                }
            }
        }

        /// No frame within `ms`: used for "exactly one START" and "no CREATE for Local".
        fn quiet(&mut self, ms: u64) -> bool {
            if !self.pending.is_empty() {
                return false;
            }
            self.sock.set_read_timeout(Some(Duration::from_millis(ms))).unwrap();
            let mut buf = [0u8; 4096];
            let quiet = match self.sock.read(&mut buf) {
                Ok(0) => true,
                Ok(n) => {
                    self.pending.extend(self.reader.feed(&buf[..n]).unwrap());
                    self.pending.is_empty()
                }
                Err(_) => true,
            };
            self.sock.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            quiet
        }

        fn send(&mut self, proto: u8, payload: &[u8]) {
            self.sock.write_all(&pack_frame(proto, payload)).unwrap();
        }
    }

    fn collect_frames(mut rx: mpsc::UnboundedReceiver<Outgoing>) -> Arc<Mutex<Vec<Value>>> {
        let frames = Arc::new(Mutex::new(Vec::new()));
        let out = Arc::clone(&frames);
        std::thread::spawn(move || {
            while let Some(Outgoing::Frame(frame)) = rx.blocking_recv() {
                out.lock().unwrap().push(frame);
            }
        });
        frames
    }

    /// The session has processed the guest's ready (the fake's frames arrive on another thread): Start before that is
    /// refused with "wait until the other player is ready", a race in the test, not the app.
    fn guest_ready(frames: &Arc<Mutex<Vec<Value>>>) {
        wait_for(Duration::from_secs(10), || {
            frames.lock().unwrap().iter().rev().find(|f| f["t"] == "room" && f["seats"][1]["ready"] == true).cloned()
        });
    }

    fn wait_for<T>(timeout: Duration, mut found: impl FnMut() -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            if let Some(value) = found() {
                return value;
            }
            assert!(start.elapsed() < timeout, "frame did not arrive in time");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The sessions' test deck is two cards, so the size check is off (EDOPro's 0-999); the default 40-60 sizes are
    /// covered by `decklight-rooms/tests/create.rs`.
    fn owner_rules() -> decklight_rooms::CreateRules {
        decklight_rooms::validate_create(&json!({
            "mode": "mr5", "best_of": 1, "lflist": 0, "pool": "tcg", "tcg_rulings": true,
            "no_shuffle": false, "no_check_content": false, "no_check_size": true,
            "lp": 8000, "hand": 5, "draw": 1, "time_limit": 180
        }))
        .unwrap()
    }

    fn room_deck() -> DeckSpec {
        DeckSpec {
            main: vec![2295440, 89631139],
            extra: vec![],
            side: vec![46986414],
            name: "Registered".into(),
        }
    }

    fn owner_spec(port: u16, create: CreateSpec) -> RoomSpec {
        RoomSpec {
            request: Some(json!(31)),
            role: Role::Owner(Box::new(create)),
            host: "127.0.0.1".into(),
            port,
            gameid: 0,
            password: "pw-1".into(),
            name: "Kai".into(),
            deck: room_deck(),
            room_name: "Kai".into(),
            addresses: Vec::new(),
        }
    }

    #[test]
    fn create_host_info_sets_every_wire_field_explicitly() {
        let rules = owner_rules();
        let info = create_host_info(&rules);
        assert_eq!((info.mode, info.duel_rule, info.extra_rules), (0, 0, 0));
        assert_eq!((info.team1, info.team2, info.best_of), (1, 1, 1));
        assert_eq!(info.handshake, protocol::SERVER_HANDSHAKE);
        assert_eq!(info.duel_flag_low, rules.flags_low());
        assert_eq!(info.duel_flag_high, rules.flags_high());
        assert_eq!(info.forbiddentypes, rules.forbidden());
        assert_eq!((info.main_min, info.main_max, info.extra_max, info.side_max), (0, 999, 999, 999));
        assert_eq!(HostInfo::unpack(&info.pack()).unwrap(), info);
    }

    #[test]
    fn rules_difference_names_the_first_changed_setting() {
        let known = decklight_rooms::KnownBanlists::from_lflist_text("!TCG 2026.10\n1 0\n").unwrap();
        let mut requested = create_host_info(&owner_rules());
        requested.lflist = known.lists()[0].hash;
        assert_eq!(rules_difference(&requested, &requested, &known), None);
        let mut acked = requested.clone();
        acked.lflist = 0;
        assert_eq!(
            rules_difference(&requested, &acked, &known).as_deref(),
            Some("the banlist TCG 2026.10")
        );
        let changes: [(&str, fn(&mut HostInfo)); 9] = [
            ("the duel rules", |h| h.duel_flag_low ^= 0x8000),
            ("the card pool", |h| h.rule = 0),
            ("the match length", |h| h.best_of = 3),
            ("the starting life points", |h| h.start_lp = 4000),
            ("the starting hand", |h| h.start_hand = 6),
            ("the draw count", |h| h.draw_count = 2),
            ("the time limit", |h| h.time_limit = 60),
            ("the deck size limits", |h| h.side_max = 16),
            ("the deck-content check", |h| h.no_check_deck_content = 1),
        ];
        for (phrase, change) in changes {
            let mut acked = requested.clone();
            change(&mut acked);
            assert_eq!(rules_difference(&requested, &acked, &known).as_deref(), Some(phrase));
        }
    }

    #[test]
    fn owner_creates_sends_exact_bytes_starts_once_and_rematches_in_the_same_room() {
        let app = crate::server::ux5_test_app();
        let create = CreateSpec::new(owner_rules(), "public notes".into(), "Test server".into());
        let requested = create.info.clone();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let frames = collect_frames(out_rx);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let spec = owner_spec(port, create);
        let session = std::thread::spawn(move || {
            Session::new(app, spec, Arc::new(Mutex::new(Some(out_tx))), cmd_rx, Arc::new(AtomicU8::new(0))).run();
        });
        let (step_tx, step_rx) = std::sync::mpsc::channel::<&'static str>();
        let server = std::thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut peer = Peer::new(sock);
            let info = peer.next();
            assert_eq!(info.proto, CTOS_PLAYER_INFO);
            assert_eq!(protocol::decode_name(&info.payload), "Kai");
            let create = peer.next();
            assert_eq!(create.proto, CTOS_CREATE_GAME);
            // R1: the exact 348-byte body with fields at their wire offsets.
            assert_eq!(create.payload.len(), 348);
            let name_at = decklight_edopro::protocol::HOSTINFO_SIZE;
            let pass_at = name_at + 40;
            let notes_at = name_at + 80;
            let utf16 = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
            assert_eq!(&create.payload[name_at..name_at + 6], utf16("Kai").as_slice());
            assert_eq!(&create.payload[name_at + 6..name_at + 8], &[0, 0], "name terminator");
            assert_eq!(&create.payload[pass_at..pass_at + 8], utf16("pw-1").as_slice());
            assert_eq!(&create.payload[pass_at + 8..pass_at + 10], &[0, 0], "password terminator");
            assert_eq!(&create.payload[notes_at..notes_at + 12], b"public notes");
            assert_eq!(create.payload[notes_at + 12], 0, "notes terminator");
            peer.send(STOC_CREATE_GAME, &4242u32.to_le_bytes());
            peer.send(STOC_JOIN_GAME, &requested.pack());
            peer.send(STOC_TYPE_CHANGE, &[0x10]);
            assert_eq!(peer.next().proto, CTOS_UPDATE_DECK);
            peer.send(STOC_HS_PLAYER_ENTER, &protocol::pack_hs_player_enter("Guest", 1));
            peer.send(STOC_HS_PLAYER_CHANGE, &[0x19]); // guest ready
            step_tx.send("start").unwrap();
            assert_eq!(peer.next().proto, CTOS_HS_READY, "the owner's Start is its own Ready");
            // R4: the guest unreadies while the Start is pending: no START goes out.
            peer.send(STOC_HS_PLAYER_CHANGE, &[0x1A]); // guest not ready
            assert!(peer.quiet(300), "an unready guest must cancel the Start");
            peer.send(STOC_HS_PLAYER_CHANGE, &[0x19]);
            peer.send(STOC_HS_PLAYER_CHANGE, &[0x09]); // owner's ready acknowledged
            assert!(peer.quiet(200), "no START before the owner's second Start");
            step_tx.send("again").unwrap();
            assert_eq!(peer.next().proto, CTOS_HS_START);
            assert!(peer.quiet(300), "exactly one START per Start");
            // A Bo1 offers a rematch on the same socket and id (R3).
            peer.send(STOC_DUEL_START, &[]);
            peer.send(STOC_GAME_MSG, &start_payload(0));
            peer.send(STOC_GAME_MSG, &[C::MSG_WIN as u8, 0, 0]);
            peer.send(STOC_REMATCH, &[]);
            let answer = peer.next();
            assert_eq!(answer.proto, CTOS_REMATCH_RESPONSE);
            assert_eq!(answer.payload, vec![1]);
            peer.send(STOC_DUEL_START, &[]);
            drop(peer);
        });
        assert_eq!(step_rx.recv_timeout(Duration::from_secs(10)).unwrap(), "start");
        guest_ready(&frames);
        cmd_tx.send(Cmd::Start).unwrap();
        assert_eq!(step_rx.recv_timeout(Duration::from_secs(10)).unwrap(), "again");
        // The owner's own ready is acknowledged and the guest is ready again: Start is enabled.
        wait_for(Duration::from_secs(10), || frames.lock().unwrap().iter().rev().find(|f| f["start_ready"] == true).cloned());
        cmd_tx.send(Cmd::Start).unwrap();
        wait_for(Duration::from_secs(10), || {
            frames.lock().unwrap().iter().rev().find(|f| f["ask"] == "rematch").cloned()
        });
        cmd_tx.send(Cmd::Answer(AskAnswer::Rematch(true))).unwrap();
        server.join().unwrap();
        // Owner frames carry the remote facts and the assigned id (R2/R3/R9).
        let snapshot = frames.lock().unwrap().clone();
        let room = snapshot.iter().rev().find(|f| f["t"] == "room").expect("a room frame").clone();
        assert_eq!(room["role"], "host");
        assert_eq!(room["origin"], "created");
        assert_eq!(room["room_id"], 4242);
        assert_eq!(room["notes"], "public notes");
        assert_eq!(room["password"], true);
        assert_eq!(room["server_name"], "Test server");
        assert_eq!(room["addresses"], json!([]));
        assert_eq!(room["req"], 31);
        assert!(snapshot.iter().any(|f| f["start_ready"] == true), "Start became enabled");
        assert!(snapshot.iter().any(|f| f["starting"] == true), "the pending Start is visible");
        cmd_tx.send(Cmd::Leave).unwrap();
        session.join().unwrap();
    }

    #[test]
    fn owner_journal_records_the_create_and_keeps_the_password_out() {
        let app = crate::server::ux5_test_app();
        let create = CreateSpec::new(owner_rules(), "notes".into(), "Test server".into());
        let info = create.info.clone();
        let mut spec = owner_spec(7911, create);
        spec.password = "s3cret".into();
        let mut journal = open_journal(app, &spec).expect("the owner gets a journal");
        let path = journal.path().to_path_buf();
        assert_eq!(journal.session().split('-').nth(2), Some("owner"), "the journal names the role");
        let payload = pack_create_game_checked(&info, "Kai", "s3cret", "notes").unwrap();
        journal.frame("out", CTOS_CREATE_GAME, &payload);
        journal.event(json!({"ev": "join", "gameid": 4242, "room": "Kai"}));
        journal.finish().unwrap();
        let data = journal::read_journal(&path).unwrap();
        assert_eq!(data.head["role"], "owner");
        assert_eq!(data.head["gameid"], json!(0), "the head opens before the create acknowledgement");
        assert!(data.lines.iter().any(|l| l["ev"] == "join" && l["gameid"] == 4242));
        let text = serde_json::to_string(&data.lines).unwrap();
        assert!(!text.contains(&decklight_edopro::log::hex(b"s3cret")), "the password never reaches the capture");
    }

    #[test]
    fn owner_closes_with_the_changed_setting_named() {
        let app = crate::server::ux5_test_app();
        let known = crate::online::known_banlists(&app.root);
        let mut rules = owner_rules();
        rules.lflist = known.by_id("tcg").expect("the shipped TCG list").hash;
        let create = CreateSpec::new(rules, "notes".into(), "Test server".into());
        let mut acked = create.info.clone();
        acked.lflist = 0; // what Multirole does for an unknown hash (R6)
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let frames = collect_frames(out_rx);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let spec = owner_spec(port, create);
        let session = std::thread::spawn(move || {
            Session::new(app, spec, Arc::new(Mutex::new(Some(out_tx))), cmd_rx, Arc::new(AtomicU8::new(0))).run();
        });
        let server = std::thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut peer = Peer::new(sock);
            assert_eq!(peer.next().proto, CTOS_PLAYER_INFO);
            assert_eq!(peer.next().proto, CTOS_CREATE_GAME);
            peer.send(STOC_CREATE_GAME, &7u32.to_le_bytes());
            peer.send(STOC_JOIN_GAME, &acked.pack());
            // R6: leave the room, then the session closes with the setting named.
            assert_eq!(peer.next().proto, CTOS_LEAVE_GAME);
        });
        let error = wait_for(Duration::from_secs(10), || {
            frames.lock().unwrap().iter().rev().find(|f| f["error"]["msg"] == "server.room.create.rules_changed").cloned()
        });
        assert_eq!(error["error"]["args"]["detail"], format!("the banlist {}", known.by_id("tcg").unwrap().name));
        assert_eq!(error["state"], "closed");
        assert_eq!(error["recreate"], true);
        server.join().unwrap();
        cmd_tx.send(Cmd::Leave).unwrap();
        session.join().unwrap();
    }

    #[test]
    fn local_host_start_sends_ready_only_and_never_creates() {
        let app = crate::server::ux5_test_app();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let frames = collect_frames(out_rx);
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let spec = RoomSpec {
            request: None,
            role: Role::Host,
            host: "127.0.0.1".into(),
            port,
            gameid: 0,
            password: String::new(),
            name: "You".into(),
            deck: room_deck(),
            room_name: "You's room".into(),
            addresses: vec!["192.0.2.5:7911".into()],
        };
        let session = std::thread::spawn(move || {
            Session::new(app, spec, Arc::new(Mutex::new(Some(out_tx))), cmd_rx, Arc::new(AtomicU8::new(0))).run();
        });
        let (step_tx, step_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut peer = Peer::new(sock);
            assert_eq!(peer.next().proto, CTOS_PLAYER_INFO);
            let join = peer.next();
            assert_eq!(join.proto, CTOS_JOIN_GAME, "a local host joins its own listener");
            let info = create_host_info(&owner_rules());
            peer.send(STOC_JOIN_GAME, &info.pack());
            peer.send(STOC_TYPE_CHANGE, &[0x10]);
            assert_eq!(peer.next().proto, CTOS_UPDATE_DECK);
            peer.send(STOC_HS_PLAYER_ENTER, &protocol::pack_hs_player_enter("Guest", 1));
            peer.send(STOC_HS_PLAYER_CHANGE, &[0x19]);
            step_tx.send(()).unwrap();
            assert_eq!(peer.next().proto, CTOS_HS_READY);
            assert!(peer.quiet(300), "the local host's Start is READY only, never HS_START");
            drop(peer);
        });
        step_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        guest_ready(&frames);
        cmd_tx.send(Cmd::Start).unwrap();
        server.join().unwrap();
        let snapshot = frames.lock().unwrap().clone();
        let room = snapshot.iter().rev().find(|f| f["t"] == "room").expect("a room frame").clone();
        assert_eq!(room["role"], "host");
        assert_eq!(room["origin"], "local");
        assert_eq!(room["addresses"], json!(["192.0.2.5:7911"]));
        assert_eq!(room["start_ready"], false, "start_ready is an owner field");
        assert!(snapshot.iter().all(|f| f.get("room_id").is_none_or(Value::is_null)));
        cmd_tx.send(Cmd::Leave).unwrap();
        session.join().unwrap();
    }
}
