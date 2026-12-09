//! EDOPro network client: join (or create) a room and play one seat from the received stream.
//!
//! A port of `src/decklight/edopro/client.py` (`ClientSession`, `DecisionOnlyView`). There is no local duel: every
//! select message the server sends becomes an A2b-1 `Decision` built from those raw bytes, the agent picks an
//! option, and the completed core response goes back as `CTOS_RESPONSE`. The client keeps the `.yrpX` the server
//! sends at the end (`STOC_NEW_REPLAY`) and imports it with A2b-1 `to_record` (`source: "yrpx"`).
//!
//! Exit codes mirror `scripts/app/edopro_join.py`: 0 duel finished, 2 bad args/server-side error, 3 view/server
//! disagreement (`MSG_RETRY`), 4 timeout or disconnect before the duel ended.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use decklight_cards::CardData;
use decklight_core::constants as C;
use decklight_core::messages as M;
use decklight_view::StreamObs;
use serde_json::{Value, json};
use ygoenv_sys::{Decision, Engine};

use crate::agent::{Agent, StreamAgent};
use crate::log::PacketLog;
use crate::protocol::{
    self, CTOS_CREATE_GAME, CTOS_HAND_RESULT, CTOS_HS_READY, CTOS_HS_START, CTOS_JOIN_GAME,
    CTOS_PLAYER_INFO, CTOS_REMATCH_RESPONSE, CTOS_RESPONSE, CTOS_TIME_CONFIRM, CTOS_TP_RESULT,
    CTOS_UPDATE_DECK, Frame, FrameReader, HostInfo, ProtocolConfig, STOC_CHANGE_SIDE, STOC_CHAT,
    STOC_CREATE_GAME, STOC_DUEL_END, STOC_DUEL_START, STOC_ERROR_MSG, STOC_GAME_MSG, STOC_HAND_RESULT,
    STOC_HS_PLAYER_CHANGE, STOC_HS_PLAYER_ENTER, STOC_HS_WATCH_CHANGE, STOC_JOIN_GAME, STOC_NEW_REPLAY,
    STOC_REMATCH, STOC_REPLAY, STOC_SELECT_HAND, STOC_SELECT_TP, STOC_TIME_LIMIT, STOC_TP_RESULT,
    STOC_TYPE_CHANGE, STOC_WAITING_REMATCH, pack_create_game, pack_frame, pack_hand_choice,
    pack_join_game, pack_player_info, pack_response, pack_time_confirm, pack_tp_choice,
    pack_update_deck, parse_create_game, parse_error_msg, parse_hand_result, parse_hs_player_change,
    parse_hs_player_enter, parse_join_game, parse_time_limit, parse_type_change,
};
use crate::record;
use crate::yrp;

pub const OK: i32 = 0;
pub const BAD_ARGS: i32 = 2;
pub const RETRY: i32 = 3;
pub const TIMEOUT: i32 = 4;

pub const DEFAULT_RECORD_DIR: &str = "data/cache/edopro_client";

#[derive(Clone, Debug, Default)]
pub struct DuelRecord {
    pub server: String,
    pub seat: Option<u8>,
    pub rps: Option<u8>,
    pub going_first: Option<bool>,
    pub n_responses: usize,
    pub retries: usize,
    pub winner: Option<(u8, u8)>,
    pub duel_end: bool,
    pub packets: BTreeMap<String, u64>,
    /// `"chain:<code>"` / `"summon:<code>"` counts, both players.
    pub events: BTreeMap<String, u64>,
    pub alerts: Vec<String>,
    pub exit_code: i32,
    pub server_version: Option<[u8; 4]>,
    pub room_id: Option<u32>,
    pub hand_result: Option<(u8, u8)>,
    /// Turn number (`MSG_NEW_TURN` count) and the finish reason of the last duel.
    pub turns: i32,
    pub win_reason: Option<u8>,
    /// One entry per duel of the session (`{"seat", "winner", "reason", "turns"}`), as the Python client's
    /// record and the audit scripts read it.
    pub games: Vec<Value>,
    /// Chat lines (`STOC_CHAT`), as the Python client keeps them. The bot never writes one.
    pub chat: Vec<Value>,
    /// File name of the session's frame log (`<record>.stream.jsonl.gz`).
    pub stream: Option<String>,
}

impl DuelRecord {
    fn count(&mut self, key: String) {
        *self.packets.entry(key).or_insert(0) += 1;
    }

    pub fn to_json(&self) -> Value {
        let winner = self.winner.map(|(a, b)| json!([a, b])).unwrap_or(Value::Null);
        let hand = self.hand_result.map(|(a, b)| json!([a, b])).unwrap_or(Value::Null);
        let mut v = json!({
            "server": self.server,
            "seat": self.seat,
            "rps": self.rps,
            "going_first": self.going_first,
            "n_responses": self.n_responses,
            "retries": self.retries,
            "winner": winner,
            "duel_end": self.duel_end,
            "packets": self.packets,
            "events": self.events,
            "alerts": self.alerts,
            "exit_code": self.exit_code,
            "turns": self.turns,
            "games": self.games,
            "chat": self.chat,
        });
        if let Some(s) = &self.stream {
            v["stream"] = json!(s);
        }
        if let Some(r) = self.win_reason {
            v["win_reason"] = json!(r);
        }
        if let Some(ver) = self.server_version {
            v["server_version"] = json!(ver.to_vec());
        }
        if let Some(id) = self.room_id {
            v["room_id"] = json!(id);
        }
        if self.hand_result.is_some() {
            v["hand_result"] = hand;
        }
        v
    }
}

/// The seat's view of the duel: the raw decision view (option counts only) or the full stream view.
enum DuelView<'e> {
    Raw(View<'e>),
    Stream(StreamObs<'e>),
}

impl<'e> DuelView<'e> {
    fn feed(&mut self, payload: &[u8]) -> Result<(), String> {
        match self {
            DuelView::Raw(v) => v.feed(payload),
            DuelView::Stream(v) => v.feed(payload),
        }
    }

    fn needs_answer(&self) -> bool {
        match self {
            DuelView::Raw(v) => v.needs_answer(),
            DuelView::Stream(v) => v.needs_answer(),
        }
    }

    fn n_opts(&self) -> usize {
        match self {
            DuelView::Raw(v) => v.n_opts(),
            DuelView::Stream(v) => v.n_opts(),
        }
    }

    fn take(&mut self, index: usize) -> Result<Option<Vec<u8>>, String> {
        match self {
            DuelView::Raw(v) => v.take(index),
            DuelView::Stream(v) => v.take(index),
        }
    }

    fn take_auto(&mut self) -> Option<Vec<u8>> {
        match self {
            DuelView::Raw(v) => v.take_auto(),
            DuelView::Stream(v) => v.take_auto(),
        }
    }

    fn winner(&self) -> Option<i32> {
        match self {
            DuelView::Raw(v) => v.winner.map(|(w, _)| w as i32),
            DuelView::Stream(v) => v.winner(),
        }
    }

    fn stream(&self) -> Option<&StreamObs<'e>> {
        match self {
            DuelView::Stream(v) => Some(v),
            DuelView::Raw(_) => None,
        }
    }
}

/// `DecisionOnlyView`: answers selects from the raw stream; no board.
struct View<'e> {
    #[allow(dead_code)]
    seat: u8,
    engine: &'e Engine,
    cards: &'e BTreeMap<u32, CardData>,
    pool: BTreeSet<u32>,
    dec: Option<Decision>,
    auto: VecDeque<Vec<u8>>,
    winner: Option<(u8, u8)>,
}

impl<'e> View<'e> {
    fn new(seat: u8, deck: &[u32], engine: &'e Engine, cards: &'e BTreeMap<u32, CardData>) -> View<'e> {
        View {
            seat,
            engine,
            cards,
            pool: deck.iter().copied().collect(),
            dec: None,
            auto: VecDeque::new(),
            winner: None,
        }
    }

    fn feed(&mut self, payload: &[u8]) -> Result<(), String> {
        if payload.is_empty() {
            return Ok(());
        }
        let t = payload[0] as u32;
        if t == C::MSG_WIN {
            self.winner = if payload.len() >= 3 { Some((payload[1], payload[2])) } else { None };
            return Ok(());
        }
        if t == C::MSG_RETRY {
            return Ok(());
        }
        // The client pool: our deck plus every card code seen on the wire (`DecisionOnlyView`).
        let end = payload.len().saturating_sub(3);
        for i in 0..end {
            let code = u32::from_le_bytes([payload[i], payload[i + 1], payload[i + 2], payload[i + 3]]);
            if self.cards.contains_key(&code) {
                self.pool.insert(code);
            }
        }
        if !M::is_select_type(t) {
            return Ok(());
        }
        let pool: Vec<u32> = self.pool.iter().copied().collect();
        let mut dec = Decision::new(self.engine, payload, &pool)?;
        if dec.options().len() <= 1 {
            // Singleton: answered internally without involving the agent or the record.
            for _ in 0..128 {
                match dec.choose(0) {
                    Ok(Some(resp)) => {
                        self.auto.push_back(resp);
                        return Ok(());
                    }
                    Ok(None) => {}
                    Err(e) => return Err(e),
                }
            }
            return Err(format!("singleton decision never completes: message {t:#x}"));
        }
        if self.dec.is_some() {
            return Err("new select arrived while one is still pending".into());
        }
        self.dec = Some(dec);
        Ok(())
    }

    fn needs_answer(&self) -> bool {
        self.dec.is_some()
    }

    fn n_opts(&self) -> usize {
        self.dec.as_ref().map(|d| d.options().len()).unwrap_or(0)
    }

    fn take(&mut self, index: usize) -> Result<Option<Vec<u8>>, String> {
        let Some(dec) = self.dec.as_mut() else { return Ok(None) };
        let resp = dec.choose(index as i32)?;
        if resp.is_some() {
            self.dec = None;
        }
        Ok(resp)
    }

    fn take_auto(&mut self) -> Option<Vec<u8>> {
        self.auto.pop_front()
    }
}

#[derive(Clone, Debug)]
pub struct ClientConfig {
    pub host: String,
    pub port: u16,
    pub name: String,
    pub password: String,
    pub gameid: u32,
    /// Forced RPS throw (WindBot `Hand=`); 0 = the agent decides.
    pub hand: u8,
    pub timeout: Duration,
    /// Silence allowed in the lobby before leaving (an idle room host); `None` = `timeout`.
    pub lobby_timeout: Option<Duration>,
    /// Opponent to act: wait for their reported game clock + 30 s, at most this many seconds
    /// (a room's clock is ~3 min; the bot's search must never lose on time).
    pub clock_cap: Option<f64>,
    pub record_dir: PathBuf,
    /// Write `<record>.stream.jsonl.gz` (the Python client's frame log: the header plus `{t, dir, proto, hex}`),
    /// which the audit scripts read.
    pub stream_record: bool,
    pub create: Option<HostInfo>,
    pub room_notes: String,
    pub packet_log: Option<PathBuf>,
    pub proto: ProtocolConfig,
    /// The app's completion step for an imported `.yrpX` (see `record::RecordSink`): the client builds only the
    /// base v2 record. Without a sink the base record is written and marked incomplete.
    pub record_sink: Option<crate::record::RecordSink>,
}

impl Default for ClientConfig {
    fn default() -> Self {
        ClientConfig {
            host: "127.0.0.1".into(),
            port: 7911,
            name: "decklight".into(),
            password: String::new(),
            gameid: 0,
            hand: 0,
            timeout: Duration::from_secs(30),
            lobby_timeout: None,
            clock_cap: None,
            record_dir: PathBuf::from(DEFAULT_RECORD_DIR),
            stream_record: false,
            create: None,
            room_notes: String::new(),
            packet_log: None,
            proto: ProtocolConfig::default(),
            record_sink: None,
        }
    }
}

/// The two ways a session is driven: the raw decision view (a bot that only needs option counts) or the full
/// stream view (a product seat: its observation, history and hand memory from the packets alone).
enum SeatAgent {
    Raw(Box<dyn Agent>),
    Stream(Box<dyn StreamAgent>),
}

impl SeatAgent {
    fn rps(&mut self) -> u8 {
        match self {
            SeatAgent::Raw(a) => a.rps(),
            // A stream seat's RPS is the fixed `--hand`; without one, throw scissors (a legal throw).
            SeatAgent::Stream(_) => 1,
        }
    }

    fn go_first(&mut self) -> bool {
        match self {
            SeatAgent::Raw(a) => a.go_first(),
            SeatAgent::Stream(_) => true,
        }
    }

    /// The seat's own clock (`STOC_TIME_LIMIT`): a stream seat budgets its search by it.
    fn clock(&mut self, secs_left: u16) -> Result<(), String> {
        match self {
            SeatAgent::Raw(_) => Ok(()),
            SeatAgent::Stream(a) => a.clock(secs_left),
        }
    }
}

pub struct ClientSession<'e> {
    engine: &'e Engine,
    cards: &'e BTreeMap<u32, CardData>,
    cfg: ClientConfig,
    main: Vec<u32>,
    extra: Vec<u32>,
    side: Vec<u32>,
    agent: SeatAgent,
    sock: Option<TcpStream>,
    reader: FrameReader,
    log: PacketLog,
    pub record: DuelRecord,
    ties: usize,
    lobby_seat: Option<u8>,
    replay: Option<Vec<u8>>,
    view: Option<DuelView<'e>>,
    /// Every frame both ways, in order: (seconds since connect, "in"/"out", proto, payload).
    frames: Vec<(f64, &'static str, u8, Vec<u8>)>,
    t0: Instant,
}

impl<'e> ClientSession<'e> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        engine: &'e Engine,
        cards: &'e BTreeMap<u32, CardData>,
        cfg: ClientConfig,
        main: Vec<u32>,
        extra: Vec<u32>,
        side: Vec<u32>,
        agent: Box<dyn Agent>,
    ) -> ClientSession<'e> {
        Self::build(engine, cards, cfg, main, extra, side, SeatAgent::Raw(agent))
    }

    /// The same session with a stream seat (`agent::StreamAgent`): the product seat of a joined room, which
    /// sees its duel only through `decklight_view::StreamObs`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_stream(
        engine: &'e Engine,
        cards: &'e BTreeMap<u32, CardData>,
        cfg: ClientConfig,
        main: Vec<u32>,
        extra: Vec<u32>,
        side: Vec<u32>,
        agent: Box<dyn StreamAgent>,
    ) -> ClientSession<'e> {
        Self::build(engine, cards, cfg, main, extra, side, SeatAgent::Stream(agent))
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        engine: &'e Engine,
        cards: &'e BTreeMap<u32, CardData>,
        cfg: ClientConfig,
        main: Vec<u32>,
        extra: Vec<u32>,
        side: Vec<u32>,
        agent: SeatAgent,
    ) -> ClientSession<'e> {
        let log = match &cfg.packet_log {
            Some(p) => match PacketLog::open(p) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("ALERT edopro_client: cannot open packet log: {e}");
                    PacketLog::disabled()
                }
            },
            None => PacketLog::disabled(),
        };
        ClientSession {
            engine,
            cards,
            cfg: cfg.clone(),
            main,
            extra,
            side,
            agent,
            sock: None,
            reader: FrameReader::new(),
            log,
            record: DuelRecord { server: format!("{}:{}", cfg.host, cfg.port), exit_code: TIMEOUT, ..Default::default() },
            ties: 0,
            lobby_seat: None,
            replay: None,
            view: None,
            frames: Vec::new(),
            t0: Instant::now(),
        }
    }

    fn alert(&mut self, text: &str) {
        let line = format!("ALERT edopro_client: {text}");
        eprintln!("{line}");
        self.record.alerts.push(line);
    }

    fn connect(&mut self) -> Result<(), String> {
        let deadline = Instant::now() + self.cfg.timeout.min(Duration::from_secs(10));
        loop {
            match TcpStream::connect((self.cfg.host.as_str(), self.cfg.port)) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    s.set_read_timeout(Some(self.cfg.timeout)).map_err(|e| e.to_string())?;
                    self.sock = Some(s);
                    return Ok(());
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        return Err(e.to_string());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }

    fn send(&mut self, proto: u8, payload: &[u8]) -> Result<(), String> {
        let Some(sock) = self.sock.as_mut() else { return Err("not connected".into()) };
        sock.write_all(&pack_frame(proto, payload)).map_err(|e| e.to_string())?;
        self.log.log("s", proto, payload);
        if self.cfg.stream_record {
            self.frames.push((self.t0.elapsed().as_secs_f64(), "out", proto, payload.to_vec()));
        }
        self.record.count(format!("C{proto:#x}"));
        Ok(())
    }

    /// Next frames: `Ok(None)` on timeout, `Ok(Some(vec![]))` on a clean close.
    fn wait(&mut self) -> Result<Option<Vec<Frame>>, String> {
        let Some(sock) = self.sock.as_mut() else { return Ok(Some(Vec::new())) };
        let mut buf = [0u8; 65536];
        match sock.read(&mut buf) {
            Ok(0) => Ok(Some(Vec::new())),
            Ok(n) => {
                let frames = self.reader.feed(&buf[..n])?;
                for f in &frames {
                    self.log.log("r", f.proto, &f.payload);
                    if self.cfg.stream_record {
                        self.frames.push((self.t0.elapsed().as_secs_f64(), "in", f.proto, f.payload.clone()));
                    }
                }
                Ok(Some(frames))
            }
            Err(e) => match e.kind() {
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => Ok(None),
                _ => Ok(Some(Vec::new())),
            },
        }
    }

    fn close(&mut self) {
        if let Some(s) = self.sock.take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    pub fn run(&mut self) -> i32 {
        if let Err(e) = self.connect() {
            let text = format!("connect to {}:{} failed: {e}", self.cfg.host, self.cfg.port);
            self.alert(&text);
            return self.finish(TIMEOUT);
        }
        if let Err(e) = self.send(CTOS_PLAYER_INFO, &pack_player_info(&self.cfg.name)) {
            self.alert(&format!("send player info failed: {e}"));
            return self.finish(TIMEOUT);
        }
        let join = match &self.cfg.create {
            Some(info) => {
                self.send(CTOS_CREATE_GAME, &pack_create_game(info, &self.cfg.name, &self.cfg.password, &self.cfg.room_notes))
            }
            None => self.send(
                CTOS_JOIN_GAME,
                &pack_join_game(
                    self.cfg.proto.pro_version,
                    self.cfg.gameid,
                    protocol::client_version_bytes(
                        self.cfg.proto.client_version.0,
                        self.cfg.proto.client_version.1,
                        self.cfg.proto.client_version.2,
                        self.cfg.proto.client_version.3,
                    ),
                    &self.cfg.password,
                ),
            ),
        };
        if let Err(e) = join {
            self.alert(&format!("send join failed: {e}"));
            return self.finish(TIMEOUT);
        }
        let code = match self.lobby() {
            Ok(pending) => self.duel_result(pending),
            Err(code) => code,
        };
        self.finish(code)
    }

    fn finish(&mut self, code: i32) -> i32 {
        let mut code = code;
        self.record.exit_code = code;
        self.close();
        let stamp = now_stamp();
        let safe: String = self
            .cfg
            .name
            .chars()
            .map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .take(32)
            .collect();
        let base = format!("{stamp}-{safe}-{}", self.cfg.port);
        if let Some(data) = self.replay.take() {
            let _ = std::fs::create_dir_all(&self.cfg.record_dir);
            let rp = self.cfg.record_dir.join(format!("{base}.yrpx"));
            if let Err(e) = std::fs::write(&rp, &data) {
                self.alert(&format!("cannot write replay: {e}"));
            } else {
                let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let rid = record::uuid7(now_secs() * 1000);
                match yrp::import_yrpx(
                    &data,
                    self.engine,
                    &root,
                    None,
                    "decklight-edopro-client",
                    None,
                    Some(rid),
                ) {
                    Ok(rec) => {
                        let mp = self.cfg.record_dir.join(format!("{base}.match.json.gz"));
                        let saved = match &self.cfg.record_sink {
                            Some(sink) => (sink.0)(rec, mp.clone()),
                            None => {
                                eprintln!(
                                    "ALERT edopro_client: no record sink: {} is a base record without the v2 decision table",
                                    mp.display()
                                );
                                record::save_gz(&rec, &mp).map(|()| mp)
                            }
                        };
                        if let Err(e) = saved {
                            // A record that fails the v2 gate is not written; say why and leave non-zero so a
                            // caller's log cannot claim the game was saved (AGENTS: fail fast and loud).
                            self.alert(&format!(
                                "cannot write imported record: {e}; the game is not saved, fix the field named \
                                 above and re-import it"
                            ));
                            code = 2;
                        }
                    }
                    Err(problems) => self.alert(&format!("cannot import the replay: {}", problems.join("; "))),
                }
            }
        }
        if let Err(e) = std::fs::create_dir_all(&self.cfg.record_dir) {
            eprintln!("ALERT edopro_client: cannot write record: {e}");
            return code;
        }
        if self.cfg.stream_record && !self.frames.is_empty() {
            match self.write_stream_log(&base) {
                Ok(name) => self.record.stream = Some(name),
                Err(e) => self.alert(&format!("cannot write the stream log: {e}")),
            }
        }
        self.record.exit_code = code;
        let path = self.cfg.record_dir.join(format!("{base}.json"));
        let text = serde_json::to_string_pretty(&self.record.to_json()).unwrap_or_else(|_| "{}".into());
        if let Err(e) = std::fs::write(&path, format!("{text}\n")) {
            eprintln!("ALERT edopro_client: cannot write record: {e}");
        }
        let _ = self.log.finish();
        code
    }

    /// `<record>.stream.jsonl.gz`: the Python client's frame log (`src/decklight/edopro/client.py`
    /// `_save_stream`), so the audit scripts read a Rust game unchanged.
    fn write_stream_log(&self, base: &str) -> Result<String, String> {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;
        let name = format!("{base}.stream.jsonl.gz");
        let path = self.cfg.record_dir.join(&name);
        let f = std::fs::File::create(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut gz = GzEncoder::new(std::io::BufWriter::new(f), Compression::new(6));
        let head = json!({
            "server": self.record.server, "name": self.cfg.name, "main": self.main, "extra": self.extra,
            "side": self.side, "pro_version": self.cfg.proto.pro_version,
            "client_version": [
                self.cfg.proto.client_version.0, self.cfg.proto.client_version.1,
                self.cfg.proto.client_version.2, self.cfg.proto.client_version.3,
            ],
        });
        writeln!(gz, "{head}").map_err(|e| e.to_string())?;
        for (t, dir, proto, payload) in &self.frames {
            let line = json!({"t": (t * 1000.0).round() / 1000.0, "dir": dir, "proto": proto, "hex": crate::log::hex(payload)});
            writeln!(gz, "{line}").map_err(|e| e.to_string())?;
        }
        gz.finish().map_err(|e| e.to_string())?;
        Ok(name)
    }

    // --- lobby ---

    fn maybe_start(&mut self, is_host: bool, ready_sent: bool, others_ready: &BTreeSet<u8>, start_sent: &mut bool) -> Result<(), String> {
        if self.cfg.create.is_some() && is_host && ready_sent && !others_ready.is_empty() && !*start_sent {
            self.send(CTOS_HS_START, &[])?;
            *start_sent = true;
        }
        Ok(())
    }

    /// Lobby until `STOC_DUEL_START`: `Ok(frames after DUEL_START)` = go to the duel, `Err(code)` = exit.
    fn lobby(&mut self) -> Result<Vec<Frame>, i32> {
        if let (Some(sock), Some(t)) = (self.sock.as_ref(), self.cfg.lobby_timeout) {
            let _ = sock.set_read_timeout(Some(t));
        }
        let mut deck_sent = false;
        let mut pending_ready = false;
        let mut seat: Option<u8> = None;
        let mut is_host = false;
        let mut ready_sent = false;
        let mut others_ready: BTreeSet<u8> = BTreeSet::new();
        let mut start_sent = false;
        loop {
            let frames = match self.wait() {
                Ok(Some(frames)) => frames,
                Ok(None) => {
                    self.alert("lobby timed out waiting for the server");
                    return Err(TIMEOUT);
                }
                Err(e) => {
                    self.alert(&format!("lobby read failed: {e}"));
                    return Err(TIMEOUT);
                }
            };
            if frames.is_empty() {
                self.alert("server closed the connection in the lobby");
                return Err(TIMEOUT);
            }
            for (idx, f) in frames.iter().enumerate() {
                self.record.count(format!("{:#x}", f.proto));
                match f.proto {
                    STOC_ERROR_MSG => {
                        let text = parse_error_msg(&f.payload);
                        self.alert(&format!("server rejected us: {text}"));
                        return Err(BAD_ARGS);
                    }
                    STOC_JOIN_GAME => {
                        let info = match parse_join_game(&f.payload) {
                            Ok(i) => i,
                            Err(e) => {
                                self.alert(&format!("bad STOC_JOIN_GAME: {e}"));
                                return Err(BAD_ARGS);
                            }
                        };
                        self.record.server_version = Some(info.version);
                        if let SeatAgent::Stream(a) = &mut self.agent {
                            if let Err(e) = a.room(&info) {
                                self.alert(&e);
                                return Err(BAD_ARGS);
                            }
                        }
                        if let Err(e) = self.send(
                            CTOS_UPDATE_DECK,
                            &pack_update_deck(&self.main, &self.extra, &self.side),
                        ) {
                            self.alert(&e);
                            return Err(TIMEOUT);
                        }
                        deck_sent = true;
                        if pending_ready {
                            if let Err(e) = self.send(CTOS_HS_READY, &[]) {
                                self.alert(&e);
                                return Err(TIMEOUT);
                            }
                            pending_ready = false;
                            ready_sent = true;
                            if let Err(e) = self.maybe_start(is_host, ready_sent, &others_ready, &mut start_sent) {
                                self.alert(&e);
                                return Err(TIMEOUT);
                            }
                        }
                    }
                    STOC_TYPE_CHANGE => {
                        match parse_type_change(&f.payload) {
                            Ok((s, h)) => {
                                seat = Some(s);
                                is_host = h;
                                self.record.seat = Some(s);
                            }
                            Err(e) => {
                                self.alert(&format!("bad STOC_TYPE_CHANGE: {e}"));
                                return Err(BAD_ARGS);
                            }
                        }
                        if deck_sent {
                            if let Err(e) = self.send(CTOS_HS_READY, &[]) {
                                self.alert(&e);
                                return Err(TIMEOUT);
                            }
                            ready_sent = true;
                            if let Err(e) = self.maybe_start(is_host, ready_sent, &others_ready, &mut start_sent) {
                                self.alert(&e);
                                return Err(TIMEOUT);
                            }
                        } else {
                            pending_ready = true;
                        }
                    }
                    STOC_CREATE_GAME => match parse_create_game(&f.payload) {
                        Ok(id) => {
                            self.record.room_id = Some(id);
                        }
                        Err(e) => {
                            self.alert(&format!("bad STOC_CREATE_GAME: {e}"));
                            return Err(BAD_ARGS);
                        }
                    },
                    STOC_HS_PLAYER_ENTER => {
                        let _ = parse_hs_player_enter(&f.payload);
                    }
                    STOC_HS_PLAYER_CHANGE => {
                        let Ok((pos, state)) = parse_hs_player_change(&f.payload) else { continue };
                        if Some(pos) != seat {
                            if state == "ready" {
                                others_ready.insert(pos);
                            } else {
                                others_ready.remove(&pos);
                            }
                            if let Err(e) = self.maybe_start(is_host, ready_sent, &others_ready, &mut start_sent) {
                                self.alert(&e);
                                return Err(TIMEOUT);
                            }
                        }
                    }
                    STOC_SELECT_HAND => {
                        let mut rps = if self.cfg.hand != 0 { self.cfg.hand } else { self.agent.rps() };
                        if !(1..=3).contains(&rps) {
                            self.alert(&format!("illegal RPS throw {rps}, sending 1"));
                            rps = 1;
                        }
                        self.record.rps = Some(rps);
                        if let Err(e) = self.send(CTOS_HAND_RESULT, &[rps]) {
                            self.alert(&e);
                            return Err(TIMEOUT);
                        }
                    }
                    STOC_HAND_RESULT => {
                        if self.note_hand_result(&f.payload) {
                            self.alert("50 consecutive RPS ties (both sides use the same seed?)");
                            return Err(RETRY);
                        }
                    }
                    STOC_SELECT_TP => {
                        let first = self.agent.go_first();
                        self.record.going_first = Some(first);
                        if let Err(e) = self.send(CTOS_TP_RESULT, &pack_tp_choice(first)) {
                            self.alert(&e);
                            return Err(TIMEOUT);
                        }
                    }
                    STOC_TP_RESULT => {}
                    STOC_DUEL_START => {
                        self.record.seat = seat;
                        self.lobby_seat = seat;
                        if let Some(sock) = self.sock.as_ref() {
                            let _ = sock.set_read_timeout(Some(self.cfg.timeout));
                        }
                        // Hand the frames after DUEL_START to the duel loop.
                        return Ok(frames[idx + 1..].to_vec());
                    }
                    STOC_DUEL_END => {
                        self.record.duel_end = true;
                        return Err(OK);
                    }
                    STOC_REPLAY | STOC_CHAT | STOC_HS_WATCH_CHANGE => {}
                    _ => {}
                }
            }
        }
    }

    fn note_hand_result(&mut self, payload: &[u8]) -> bool {
        let Ok((ours, theirs)) = parse_hand_result(payload) else { return false };
        self.record.hand_result = Some((ours, theirs));
        if ours == theirs {
            self.ties += 1;
            return self.ties >= 50;
        }
        self.ties = 0;
        false
    }

    // --- duel ---

    /// The duel is over (STOC_DUEL_END, or the room closed after MSG_WIN): record the winner and close the stream
    /// seat's game (`StreamAgent::end`), on either path.
    fn finish_duel(&mut self) -> i32 {
        if let Some(w) = self.view.as_ref().and_then(|v| v.winner()) {
            self.record.winner = Some((w as u8, self.record.win_reason.unwrap_or(0)));
        }
        if self.record.winner.is_some() && self.record.games.is_empty() {
            self.record.games.push(json!({
                "seat": self.record.seat,
                "winner": self.record.winner,
                "reason": self.record.win_reason,
                "turns": self.record.turns,
            }));
        }
        if let SeatAgent::Stream(a) = &mut self.agent {
            let w = self.record.winner.map(|(w, _)| w as i32);
            if let Err(e) = a.end(w, self.record.win_reason) {
                self.alert(&e);
                return TIMEOUT;
            }
        }
        OK
    }

    fn duel_result(&mut self, pending: Vec<Frame>) -> i32 {
        let mut queue: VecDeque<Frame> = pending.into();
        loop {
            let frames: Vec<Frame> = if let Some(f) = queue.pop_front() {
                vec![f]
            } else {
                match self.wait() {
                    Ok(None) => {
                        self.alert("timed out waiting for the server mid-duel");
                        return TIMEOUT;
                    }
                    Ok(Some(frames)) => {
                        if frames.is_empty() {
                            // A room may close right after MSG_WIN without STOC_DUEL_END (the Python client
                            // treats a known winner as a finished duel too).
                            if self.record.duel_end || self.view.as_ref().and_then(|v| v.winner()).is_some() {
                                return self.finish_duel();
                            }
                            self.alert("server closed the connection mid-duel");
                            return TIMEOUT;
                        }
                        frames
                    }
                    Err(e) => {
                        self.alert(&format!("duel read failed: {e}"));
                        return TIMEOUT;
                    }
                }
            };
            for f in frames {
                self.record.count(format!("{:#x}", f.proto));
                match f.proto {
                    STOC_ERROR_MSG => {
                        let text = parse_error_msg(&f.payload);
                        self.alert(&format!("server error mid-duel: {text}"));
                        return BAD_ARGS;
                    }
                    STOC_NEW_REPLAY => {
                        self.replay = Some(f.payload);
                    }
                    STOC_GAME_MSG => {
                        if f.payload.is_empty() {
                            continue;
                        }
                        let t = f.payload[0] as u32;
                        if t == C::MSG_START {
                            let seat = if f.payload.len() >= 2 { f.payload[1] & 0xF } else { self.record.seat.unwrap_or(0) };
                            self.record.seat = Some(seat);
                            let full: Vec<u32> = self.main.iter().chain(&self.extra).chain(&self.side).copied().collect();
                            self.view = Some(match self.agent {
                                SeatAgent::Raw(_) => DuelView::Raw(View::new(seat, &full, self.engine, self.cards)),
                                // The stream view learns the duel's own counts from MSG_START itself.
                                SeatAgent::Stream(_) => {
                                    let mut v =
                                        StreamObs::new(&self.main, &self.extra, self.cards, seat as u32, self.engine);
                                    if let Err(e) = v.feed(&f.payload) {
                                        self.alert(&e);
                                        return TIMEOUT;
                                    }
                                    DuelView::Stream(v)
                                }
                            });
                            if let SeatAgent::Stream(a) = &mut self.agent {
                                if let Err(e) = a.begin(seat, &self.main, &self.extra, &f.payload) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                            }
                            continue;
                        }
                        if t == C::MSG_RETRY {
                            self.record.retries += 1;
                            self.alert("MSG_RETRY: our response disagrees with the server");
                            return RETRY;
                        }
                        if self.view.is_none() {
                            continue;
                        }
                        if t == C::MSG_NEW_TURN {
                            self.record.turns += 1;
                        } else if t == C::MSG_WIN && f.payload.len() >= 3 {
                            self.record.win_reason = Some(f.payload[2]);
                        }
                        self.note_event(t, &f.payload);
                        if let SeatAgent::Stream(a) = &mut self.agent {
                            if let Err(e) = a.msg(&f.payload) {
                                self.alert(&e);
                                return TIMEOUT;
                            }
                        }
                        if let Err(e) = self.view.as_mut().unwrap().feed(&f.payload) {
                            self.alert(&format!("cannot build a decision: {e}"));
                            return TIMEOUT;
                        }
                        if let Err(e) = self.agent_fed(&f.payload) {
                            self.alert(&e);
                            return TIMEOUT;
                        }
                        loop {
                            let auto = self.view.as_mut().unwrap().take_auto();
                            if let Some(auto) = auto {
                                if let Err(e) = self.send(CTOS_RESPONSE, &pack_response(&auto)) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                                self.record.n_responses += 1;
                                if let Err(e) = self.agent_sent(&auto) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                                continue;
                            }
                            if !self.view.as_ref().unwrap().needs_answer() {
                                break;
                            }
                            // A stream seat answers from its own observation; a raw seat only needs the count.
                            let index = match &mut self.agent {
                                SeatAgent::Stream(a) => {
                                    let v = self.view.as_ref().unwrap();
                                    let n = v.n_opts();
                                    let Some(sv) = v.stream() else {
                                        self.alert("stream agent without a stream view");
                                        return TIMEOUT;
                                    };
                                    let i = match a.decide(sv) {
                                        Ok(i) => i,
                                        Err(e) => {
                                            self.alert(&e);
                                            return TIMEOUT;
                                        }
                                    };
                                    if i >= n {
                                        self.alert(&format!("the seat answered option {i} of {n}"));
                                        return TIMEOUT;
                                    }
                                    i
                                }
                                SeatAgent::Raw(a) => a.act(self.view.as_ref().unwrap().n_opts()),
                            };
                            let n = self.view.as_ref().unwrap().n_opts();
                            let resp = match self.view.as_mut().unwrap().take(index) {
                                Ok(r) => r,
                                Err(e) => {
                                    self.alert(&format!("decision choose failed: {e}"));
                                    return TIMEOUT;
                                }
                            };
                            if let SeatAgent::Stream(a) = &mut self.agent {
                                let v = self.view.as_ref().unwrap().stream();
                                let r = match v {
                                    Some(v) => a.chose(v, index, resp.as_deref()),
                                    None => Ok(()),
                                };
                                if let Err(e) = r {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                            }
                            let _ = n;
                            if let Some(resp) = resp {
                                if let Err(e) = self.send(CTOS_RESPONSE, &pack_response(&resp)) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                                self.record.n_responses += 1;
                                if let Err(e) = self.agent_sent(&resp) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                            }
                        }
                        if let Some(w) = self.view.as_ref().and_then(|v| v.winner()) {
                            self.record.winner = Some((w as u8, self.record.win_reason.unwrap_or(0)));
                        }
                    }
                    STOC_REMATCH => {
                        if let Err(e) = self.send(CTOS_REMATCH_RESPONSE, &[0]) {
                            self.alert(&e);
                            return TIMEOUT;
                        }
                    }
                    STOC_SELECT_HAND => {
                        let mut rps = if self.cfg.hand != 0 { self.cfg.hand } else { self.agent.rps() };
                        if !(1..=3).contains(&rps) {
                            rps = 1;
                        }
                        self.record.rps = Some(rps);
                        if let Err(e) = self.send(CTOS_HAND_RESULT, &pack_hand_choice(rps).unwrap_or_default()) {
                            self.alert(&e);
                            return TIMEOUT;
                        }
                    }
                    STOC_SELECT_TP => {
                        let first = self.agent.go_first();
                        self.record.going_first = Some(first);
                        if let Err(e) = self.send(CTOS_TP_RESULT, &pack_tp_choice(first)) {
                            self.alert(&e);
                            return TIMEOUT;
                        }
                    }
                    STOC_HAND_RESULT => {
                        if self.note_hand_result(&f.payload) {
                            self.alert("50 consecutive RPS ties (both sides use the same seed?)");
                            return RETRY;
                        }
                    }
                    STOC_TIME_LIMIT => match parse_time_limit(&f.payload) {
                        Ok((player, secs)) => {
                            if self.record.seat == Some(player) {
                                if let Err(e) = self.agent.clock(secs) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                                if let Err(e) = self.send(CTOS_TIME_CONFIRM, &pack_time_confirm()) {
                                    self.alert(&e);
                                    return TIMEOUT;
                                }
                            } else if let (Some(cap), Some(sock)) = (self.cfg.clock_cap, self.sock.as_ref()) {
                                // The server reports the opponent's clock only now and then, so their last
                                // reported clock holds until the next report (Python `ClientSession._duel`).
                                let want = self.cfg.timeout.as_secs_f64().max((secs as f64 + 30.0).min(cap));
                                let _ = sock.set_read_timeout(Some(Duration::from_secs_f64(want)));
                            }
                        }
                        Err(_) => continue,
                    },
                    STOC_CHANGE_SIDE => {
                        if let Err(e) =
                            self.send(CTOS_UPDATE_DECK, &pack_update_deck(&self.main, &self.extra, &self.side))
                        {
                            self.alert(&e);
                            return TIMEOUT;
                        }
                    }
                    STOC_DUEL_END => {
                        self.record.duel_end = true;
                        return self.finish_duel();
                    }
                    STOC_CHAT => {
                        // Counted and kept (the bot never writes one); the audit reports the count.
                        self.record.chat.push(json!({"hex": crate::log::hex(&f.payload)}));
                    }
                    STOC_TP_RESULT
                    | STOC_REPLAY
                    | STOC_HS_PLAYER_ENTER
                    | STOC_HS_PLAYER_CHANGE
                    | STOC_HS_WATCH_CHANGE
                    | STOC_CREATE_GAME
                    | STOC_JOIN_GAME
                    | STOC_TYPE_CHANGE
                    | STOC_DUEL_START
                    | STOC_WAITING_REMATCH => {}
                    _ => {}
                }
            }
        }
    }

    /// A stream seat saw the message folded in (`StreamAgent::fed`); a raw seat has no such hook.
    fn agent_fed(&mut self, payload: &[u8]) -> Result<(), String> {
        if let SeatAgent::Stream(a) = &mut self.agent {
            let v = match self.view.as_ref().and_then(|v| v.stream()) {
                Some(v) => v,
                None => return Ok(()),
            };
            a.fed(payload, v)?;
        }
        Ok(())
    }

    /// A response went out (`StreamAgent::sent`).
    fn agent_sent(&mut self, response: &[u8]) -> Result<(), String> {
        if let SeatAgent::Stream(a) = &mut self.agent {
            a.sent(response)?;
        }
        Ok(())
    }

    fn note_event(&mut self, t: u32, payload: &[u8]) {
        let kind = match t {
            C::MSG_CHAINING => "chain",
            C::MSG_SUMMONING | C::MSG_SPSUMMONING | C::MSG_FLIPSUMMONING => "summon",
            _ => return,
        };
        if payload.len() < 5 {
            return;
        }
        let code = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
        *self.record.events.entry(format!("{kind}:{code}")).or_insert(0) += 1;
    }
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn now_stamp() -> String {
    // Unix seconds + pid: unique per process and monotone enough to sort; the Python client's local-time stamp
    // is not part of any wire or record contract.
    format!("{}-{}", now_secs(), std::process::id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_json_shape() {
        let mut r = DuelRecord::default();
        r.seat = Some(1);
        r.winner = Some((0, 5));
        r.count("C0x1".into());
        let v = r.to_json();
        assert_eq!(v["winner"], json!([0, 5]));
        assert_eq!(v["packets"]["C0x1"], 1);
    }
}
