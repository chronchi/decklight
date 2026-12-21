//! The guest match journal and the one derivation from it to `kind:"seat"` match records (plan
//! `docs/plans/2026-12-11-online-rooms.md` §8.1-§8.3).
//!
//! A guest room session writes `records/journals/<session>.journal.jsonl.gz`: one gzip member, one JSON object per
//! line — a head line (server, protocol, our name, the full deck code lists, versions), then one `{t, dir, proto,
//! hex}` line per EDOPro frame and one `{t, ev, …}` line per journal event (join, seat, duel boundaries, side deck,
//! deck versions, errors, disconnect, cap). The writer is `GzEncoder` directly over the `File` (never under a
//! `BufWriter`) and flushes after every line, so a `SIGKILL` keeps every complete line written before it; a reader
//! keeps every complete line it decodes and reports the missing footer as "ended abruptly", never as an error.
//!
//! The journal never carries the room password: `CTOS_JOIN_GAME` payload bytes `8..48` (and `CTOS_CREATE_GAME`'s
//! password field) are zeroed before the frame is written and the line names the cut field.
//!
//! [`derive_duel`] is the only writer of room-match records: the live path calls it when a duel segment ends and
//! Storage calls it again at startup for unsettled full journals. The record it
//! builds is a `kind:"seat"`, `source:"stream"` v2 record; `complete_v2` (dispatching on `kind`) fills its table.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use decklight_cards::CardData;
use decklight_core::constants as C;
use decklight_edopro::log::{hex, redacted_hex};
use decklight_edopro::protocol::{CTOS_RESPONSE, STOC_GAME_MSG};
use decklight_view::StreamSource;
use flate2::Compression;
use flate2::write::GzEncoder;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use ygoenv_sys::Engine;

use crate::server::App;

#[path = "journal_slim.rs"]
pub mod slim;

/// The per-session compressed cap (plan §8.4: 64 MB, from the measured tail of a long Bo3).
pub const DEFAULT_CAP: u64 = 64 * 1024 * 1024;

/// The journals this process is still writing. A rebuild never derives a live journal: its current duel is not
/// finished, and deriving it early would save a partial record for a match in progress.
static LIVE_JOURNALS: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

pub(crate) fn is_live(path: &Path) -> bool {
    LIVE_JOURNALS.lock().unwrap_or_else(|e| e.into_inner()).contains(path)
}

/// What the caller tells the journal about the session it is opening.
pub struct HeadInfo {
    pub role: String,
    /// `host:port` as dialled (the journal's own fact, not a display name).
    pub server: String,
    pub name: String,
    /// The EDOPro room id we were given (0 when joining by address without `#id`).
    pub gameid: u32,
    pub pro_version: u16,
    pub client_version: [u8; 4],
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub side: Vec<u32>,
    /// The deck's display name (empty when unknown); the Games list reads it from the record.
    pub deck_name: String,
    /// `{id, server, as_of}` (ADR 0013's per-backend tag); copied into every derived record.
    pub backend: Value,
    /// ISO 8601 UTC, the record's `created` and the id's timestamp.
    pub started_at: String,
}

/// A journal problem the room screen must show (never a silent stop).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JournalIssue {
    /// The session cap was reached: one `journal_capped` line was written and frames stop.
    Capped { cap_bytes: u64 },
    /// The file could not be written any more; journaling stopped.
    Failed(String),
}

/// The append-only writer of one session. Dropping it (normal end) finishes the gzip member; a killed process
/// leaves the last synced-flushed line readable and no footer.
pub struct Journal {
    path: PathBuf,
    session: String,
    started: Instant,
    enc: Option<GzEncoder<File>>,
    cap: u64,
    bytes: u64,
    deck_version: u32,
    capped: bool,
}

impl Journal {
    /// `records/journals/<session>.journal.jsonl.gz` next to the saved games, with the default cap.
    pub fn create(records_root: &Path, head: &HeadInfo) -> Result<Journal, String> {
        Journal::create_with_cap(records_root, head, DEFAULT_CAP)
    }

    /// [`Journal::create`] with an explicit cap (tests lower it; the app never does).
    pub fn create_with_cap(records_root: &Path, head: &HeadInfo, cap: u64) -> Result<Journal, String> {
        let dir = decklight_storage::policy::subdir(records_root, "journals").map_err(|e| e.to_string())?;
        decklight_storage::policy::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S").to_string();
        let session = format!("{stamp}-{}-{}", head.role, crate::record::random_hex(4));
        let path = dir.join(format!("{session}.journal.jsonl.gz"));
        // Register before the file exists: a concurrent rebuild then either sees no file or sees it alive.
        LIVE_JOURNALS.lock().unwrap_or_else(|e| e.into_inner()).insert(path.clone());
        let file = match fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(f) => f,
            Err(e) => {
                LIVE_JOURNALS.lock().unwrap_or_else(|e| e.into_inner()).remove(&path);
                return Err(format!("{}: {e}", path.display()));
            }
        };
        let mut journal = Journal {
            path,
            session,
            started: Instant::now(),
            enc: Some(GzEncoder::new(file, Compression::new(6))),
            cap,
            bytes: 0,
            deck_version: 1,
            capped: false,
        };
        let head_line = json!({
            "v": 1,
            "session": journal.session,
            "kind": "edopro",
            "backend": head.backend,
            "role": head.role,
            "server": head.server,
            "gameid": head.gameid,
            "protocol": {"pro_version": head.pro_version, "client_version": head.client_version},
            "name": head.name,
            "decks": [{"v": 0, "main": head.main, "extra": head.extra, "side": head.side, "name": head.deck_name}],
            "started_at": head.started_at,
        });
        if let Some(issue) = journal.write_line(&head_line) {
            let err = match issue {
                JournalIssue::Failed(e) => e,
                JournalIssue::Capped { .. } => "the journal head alone reached the cap".into(),
            };
            LIVE_JOURNALS.lock().unwrap_or_else(|e| e.into_inner()).remove(&journal.path);
            return Err(err);
        }
        crate::storage::fault("capture_sync", &dir).map_err(|e| e.to_string())?;
        let synced = journal.enc.as_mut().ok_or("journal failed during initial write")?.get_ref().sync_all()
            .and_then(|()| decklight_storage::policy::sync_dir(&dir));
        synced.map_err(|e| format!("{}: {e}", journal.path.display()))?;
        Ok(journal)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    pub fn capped(&self) -> bool {
        self.capped
    }

    /// Seconds since the session opened, rounded to milliseconds exactly as the client's `.stream.jsonl.gz`.
    fn t(&self) -> f64 {
        (self.started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0
    }

    /// One frame line, with the room password cut out (plan §8.1). Returns a [`JournalIssue`] when the cap is
    /// reached (the `journal_capped` line has then been written) or the file fails.
    pub fn frame(&mut self, dir: &str, proto: u8, payload: &[u8]) -> Option<JournalIssue> {
        if self.capped || self.enc.is_none() {
            return None;
        }
        let (hex, redacted) = redacted_hex(proto, payload);
        let mut line = json!({"t": self.t(), "dir": dir, "proto": proto, "hex": hex});
        if !redacted.is_empty() {
            line["redacted"] = json!(redacted);
        }
        self.write_line(&line)
    }

    /// One event line; `ev` must be set by the caller (plan §8.1 lists the kinds).
    pub fn event(&mut self, mut event: Value) -> Option<JournalIssue> {
        if self.capped || self.enc.is_none() {
            return None;
        }
        event["t"] = json!(self.t());
        self.write_line(&event)
    }

    /// A full deck version in force (plan A2-8: the full code lists, never a reference to the deck store). The
    /// head carries version 0; the first change is 1.
    pub fn deck(&mut self, main: &[u32], extra: &[u32], side: &[u32]) -> Option<JournalIssue> {
        let v = self.deck_version;
        self.deck_version += 1;
        self.event(json!({"ev": "deck", "v": v, "main": main, "extra": extra, "side": side}))
    }

    fn write_line(&mut self, line: &Value) -> Option<JournalIssue> {
        let Some(enc) = self.enc.as_mut() else { return None };
        let written = serde_json::to_writer(&mut *enc, line)
            .map_err(|e| e.to_string())
            .and_then(|()| enc.write_all(b"\n").map_err(|e| e.to_string()))
            .and_then(|()| enc.flush().map_err(|e| e.to_string()));
        if let Err(e) = written {
            // Stop writing; the caller shows the problem. Nothing is silently dropped from an earlier line: every
            // one was flushed before this failure.
            self.enc = None;
            return Some(JournalIssue::Failed(e));
        }
        self.bytes = self
            .enc
            .as_ref()
            .and_then(|e| e.get_ref().metadata().ok())
            .map(|m| m.len())
            .unwrap_or(self.bytes);
        if self.bytes >= self.cap && !self.capped {
            return Some(self.cap_now());
        }
        None
    }

    /// One final `journal_capped` line, then a clean gzip footer; later frames are refused (never truncated
    /// silently, plan §8.4 / A2-5 / B2-5).
    fn cap_now(&mut self) -> JournalIssue {
        self.capped = true;
        let line = json!({
            "t": self.t(),
            "ev": "journal_capped",
            "cap_bytes": self.cap,
            "bytes": self.bytes,
        });
        if let Some(enc) = self.enc.as_mut() {
            if let Err(e) = serde_json::to_writer(&mut *enc, &line).map_err(std::io::Error::from)
                .and_then(|()| enc.write_all(b"\n")).and_then(|()| enc.flush())
            {
                return JournalIssue::Failed(e.to_string());
            }
        }
        if let Err(e) = self.finish() { return JournalIssue::Failed(e); }
        JournalIssue::Capped { cap_bytes: self.cap }
    }

    /// Write the gzip footer (a normal end). Idempotent.
    pub fn finish(&mut self) -> Result<(), String> {
        if let Some(mut enc) = self.enc.take() {
            crate::storage::fault("capture_finish", &self.path).map_err(|e| e.to_string())?;
            enc.flush().and_then(|()| enc.finish()).and_then(|file| file.sync_all())
                .map_err(|e| format!("{}: {e}", self.path.display()))?;
        }
        Ok(())
    }
}

impl Drop for Journal {
    fn drop(&mut self) {
        if let Err(e) = self.finish() { eprintln!("ALERT journal finish: {e}"); }
        LIVE_JOURNALS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.path);
    }
}

/// One decoded journal: the head and every complete line after it. `abrupt` is true when the gzip member has no
/// readable end (a kill, a live read while the writer is still open): the complete lines before it are all kept.
pub struct JournalData {
    pub head: Value,
    pub lines: Vec<Value>,
    pub abrupt: bool,
}

impl JournalData {
    /// The number of duel segments (each starts at a `MSG_START` in the received game messages).
    pub fn duels(&self) -> usize {
        self.lines.iter().filter(|l| is_start(l)).count()
    }

    pub fn started_at(&self) -> &str {
        self.head.get("started_at").and_then(Value::as_str).unwrap_or("")
    }

    pub fn backend(&self) -> Value {
        self.head.get("backend").cloned().unwrap_or(Value::Null)
    }

    fn protocol(&self) -> String {
        let v = &self.head["protocol"]["client_version"];
        let parts: Vec<String> = (0..4).map(|i| v.get(i).and_then(Value::as_u64).unwrap_or(0).to_string()).collect();
        parts.join(".")
    }
}

/// The facts a derivation needs besides the journal itself.
pub struct DeriveCtx<'a> {
    pub cards: &'a BTreeMap<u32, CardData>,
    pub engine: &'a Engine,
    pub app: String,
    pub cards_info: Value,
    pub journal_file: String,
    /// Why an unfinished duel stopped; `None` uses the journal's own "ended abruptly".
    pub incomplete_reason: Option<String>,
}

pub(super) fn is_start(line: &Value) -> bool {
    line.get("dir").and_then(Value::as_str) == Some("in")
        && line.get("proto").and_then(Value::as_u64) == Some(STOC_GAME_MSG as u64)
        && line.get("hex").and_then(Value::as_str).and_then(decode_hex).and_then(|p| p.first().copied())
            == Some(C::MSG_START as u8)
}

fn decode_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for pair in b.chunks(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push((hi * 16 + lo) as u8);
    }
    Some(out)
}

/// Read a journal file, keeping every complete JSON line that decodes (plan §8.1: a killed process's journal is
/// read to its last complete line; the missing footer is not an error).
pub fn read_journal(path: &Path) -> Result<JournalData, String> {
    let size = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
    if size > DEFAULT_CAP + 1024 * 1024 { return Err(format!("{} exceeds the journal size limit", path.display())); }
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut text = Vec::new();
    let mut abrupt = false;
    {
        let mut dec = flate2::read::GzDecoder::new(bytes.as_slice());
        let mut buf = [0u8; 64 * 1024];
        loop {
            match dec.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if text.len() + n > 512 * 1024 * 1024 {
                        return Err(format!("{} exceeds the decompressed journal size limit", path.display()));
                    }
                    text.extend_from_slice(&buf[..n]);
                }
                Err(_) => {
                    // A truncated member (a kill, or a live read): keep what decoded.
                    abrupt = true;
                    break;
                }
            }
        }
    }
    // Belt and braces on "ended abruptly": a gzip member ends with CRC32 + ISIZE, and the reader above may stop
    // at a clean deflate block boundary without reporting the missing trailer. ISIZE is the uncompressed length
    // modulo 2^32, so a finished member always matches and a truncated one practically never does.
    if !abrupt {
        let isize = bytes
            .get(bytes.len().saturating_sub(4)..)
            .filter(|_| bytes.len() >= 8)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64)
            .unwrap_or(u64::MAX);
        if isize != (text.len() as u64) & 0xFFFF_FFFF {
            abrupt = true;
        }
    }
    let mut lines: Vec<Value> = Vec::new();
    for raw in text.split(|b| *b == b'\n') {
        if raw.is_empty() {
            continue;
        }
        match serde_json::from_slice::<Value>(raw) {
            Ok(v) if v.is_object() => lines.push(v),
            Ok(_) => abrupt = true,
            Err(_) => abrupt = true,
        }
    }
    if lines.is_empty() {
        return Err(format!("{}: no journal head", path.display()));
    }
    let head = lines.remove(0);
    if head.get("v").and_then(Value::as_u64) != Some(1) {
        return Err(format!("{}: not a v1 match journal (head {head})", path.display()));
    }
    Ok(JournalData { head, lines, abrupt })
}

/// The deck version in force at a line index: the last full `deck` event before it, else the head's version 0.
fn deck_in_force(data: &JournalData, before: usize) -> (u32, Vec<u32>, Vec<u32>, Vec<u32>) {
    for line in data.lines[..before].iter().rev() {
        if line.get("ev").and_then(Value::as_str) == Some("deck") {
            let codes = |k: &str| {
                line.get(k).and_then(Value::as_array).map(|a| {
                    a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect::<Vec<u32>>()
                })
            };
            let v = line.get("v").and_then(Value::as_u64).unwrap_or(0) as u32;
            return (v, codes("main").unwrap_or_default(), codes("extra").unwrap_or_default(), codes("side").unwrap_or_default());
        }
    }
    let d = &data.head["decks"][0];
    let codes = |k: &str| {
        d.get(k).and_then(Value::as_array).map(|a| {
            a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect::<Vec<u32>>()
        }).unwrap_or_default()
    };
    (d.get("v").and_then(Value::as_u64).unwrap_or(0) as u32, codes("main"), codes("extra"), codes("side"))
}

/// `uuid7_at_with` (plan §8.2): an RFC 9562 UUIDv7 whose 10 random bytes are the first 10 of the segment hash, so
/// the same journal and duel always derive the same record id.
fn uuid7_at_with(ms: u64, rand: &[u8]) -> String {
    let mut b = [0u8; 16];
    b[..6].copy_from_slice(&ms.to_be_bytes()[2..]);
    for (i, slot) in b[6..].iter_mut().enumerate() {
        *slot = rand.get(i).copied().unwrap_or(0);
    }
    b[6] = 0x70 | (b[6] & 0x0F);
    b[8] = 0x80 | (b[8] & 0x3F);
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

/// The canonical segment bytes the `game` key covers: every message (tag `m`) and every response (tag `r`) of the
/// duel, length-prefixed. Deterministic, distinct per duel of a match (plan §8.2, A2-16).
fn segment_hash(messages: &[Vec<u8>], responses: &[Vec<u8>]) -> [u8; 32] {
    let mut h = Sha256::new();
    for (tag, list) in [(b'm', messages), (b'r', responses)] {
        h.update([tag]);
        h.update((list.len() as u32).to_le_bytes());
        for item in list {
            h.update((item.len() as u32).to_le_bytes());
            h.update(item);
        }
    }
    let out = h.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&out);
    bytes
}

fn sha256_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct Segment {
    start_line: usize,
    messages: Vec<Vec<u8>>,
    responses: Vec<Vec<u8>>,
}

fn segments(data: &JournalData) -> Vec<Segment> {
    let mut games: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut responses: Vec<(usize, Vec<u8>)> = Vec::new();
    for (i, line) in data.lines.iter().enumerate() {
        let Some(dir) = line.get("dir").and_then(Value::as_str) else { continue };
        let Some(proto) = line.get("proto").and_then(Value::as_u64) else { continue };
        let Some(payload) = line.get("hex").and_then(Value::as_str).and_then(decode_hex) else { continue };
        if dir == "in" && proto as u8 == STOC_GAME_MSG {
            games.push((i, payload));
        } else if dir == "out" && proto as u8 == CTOS_RESPONSE {
            responses.push((i, payload));
        }
    }
    let starts: Vec<usize> =
        games.iter().enumerate().filter(|(_, (_, p))| p.first() == Some(&(C::MSG_START as u8))).map(|(i, _)| i).collect();
    starts.iter().enumerate().map(|(duel, &first)| {
        let end = starts.get(duel + 1).copied().unwrap_or(games.len());
        let seg = &games[first..end];
        let start_line = seg[0].0;
        let end_line = games.get(end).map(|g| g.0).unwrap_or(usize::MAX);
        let messages = seg.iter().map(|(_, p)| p.clone()).collect();
        let responses = responses.iter().filter(|(i, _)| *i > start_line && *i < end_line)
            .map(|(_, p)| p.clone()).collect();
        Segment { start_line, messages, responses }
    }).collect()
}

fn record_id(data: &JournalData, hash: &[u8; 32]) -> String {
    let ms = chrono::DateTime::parse_from_rfc3339(data.started_at())
        .map(|time| time.timestamp_millis().max(0) as u64)
        .unwrap_or(0);
    uuid7_at_with(ms, hash)
}

pub(crate) fn expected_ids(data: &JournalData) -> Vec<String> {
    segments(data).iter().map(|segment| record_id(data, &segment_hash(&segment.messages, &segment.responses))).collect()
}

/// One journal duel as a `kind:"seat"` v2 record (the plan's one derivation, §8.2). `complete_v2` still has to
/// fill `table` and run the gate; this function never writes anything.
pub fn derive_duel(data: &JournalData, duel: usize, ctx: &DeriveCtx) -> Result<Value, String> {
    let mut segments = segments(data);
    if duel >= segments.len() {
        return Err(format!("duel {duel}: the journal has {} duel(s)", segments.len()));
    }
    let Segment { start_line, messages, responses: outs } = segments.swap_remove(duel);
    let viewer = (messages[0].get(1).copied().unwrap_or(0) & 0xF) as i64;
    let (deck_v, main, extra, side) = deck_in_force(data, start_line);

    // The final LP, turn and winner byte, from the same messages `table_from_seat` replays.
    let mut src = StreamSource::new(&main, &extra, ctx.cards, viewer as u32, ctx.engine);
    for m in &messages {
        src.feed(m).map_err(|e| format!("duel {duel}: message replay: {e}"))?;
    }
    let lp = [src.state.lp[0], src.state.lp[1]];
    let turn = src.state.turn as i64;
    // `winner` is MSG_WIN's byte: 0/1 a seat, 2 a draw. A draw is a finished duel (winner null), while no
    // MSG_WIN at all is the incomplete case (plan §8.2, A2-1).
    let finished = src.winner().is_some();
    let winner = src.winner().filter(|w| (0..=1).contains(w));
    let surrendered = messages
        .iter()
        .find(|m| m.first().map(|&b| b as u32) == Some(C::MSG_WIN))
        .is_some_and(|m| m.get(2) == Some(&0));

    let kind = if !finished {
        "incomplete"
    } else if surrendered {
        "surrender"
    } else if winner.is_some_and(|w| lp[1 - w as usize] <= 0) {
        "lp0"
    } else {
        "win_msg"
    };

    let hash = segment_hash(&messages, &outs);
    let started_at = data.started_at().to_string();
    let id = record_id(data, &hash);
    let protocol = data.protocol();
    let seats: Vec<Value> = (0..2i64)
        .map(|p| {
            if p == viewer {
                json!({"type": "human", "client": "decklight"})
            } else {
                json!({"type": "remote", "client": "unknown"})
            }
        })
        .collect();

    let mut deck = json!({
        "main": main,
        "extra": extra,
        "side": side,
        "hash": decklight_record::deck_hash(&main, &extra),
    });
    if let Some(name) = data.head["decks"][0].get("name").and_then(Value::as_str).filter(|n| !n.is_empty()) {
        deck["name"] = json!(name);
    }
    let mut end = json!({
        "kind": kind,
        "winner": winner,
        "lp": [lp[0], lp[1]],
        "turn": turn,
    });
    let mut rec = json!({
        "format": decklight_analysis::record::FORMAT,
        "id": id,
        "created": started_at,
        "app": ctx.app,
        "source": "stream",
        "engine": {"core": "unknown", "protocol": protocol},
        "importer": {"name": "decklight-journal", "version": "1"},
        "cards": ctx.cards_info,
        "kind": "seat",
        "game": sha256_hex(&hash),
        "decks": [deck],
        "seats": seats,
        "mode": "online",
        "viewer": viewer,
        "messages": messages.iter().map(|m| hex(m)).collect::<Vec<String>>(),
        "responses": outs.iter().map(|r| json!({"seat": viewer, "r": hex(r), "opt": Value::Null})).collect::<Vec<Value>>(),
        "result": {"winner": winner, "turns": turn},
        "codes": {"remapped": 0, "unknown": []},
        "table": [],
        "deck_version": deck_v,
        "journal": {"file": ctx.journal_file, "duel": duel},
        "backend": data.backend(),
    });
    if !finished {
        let reason = ctx
            .incomplete_reason
            .clone()
            .unwrap_or_else(|| "the journal ends before the duel ended".to_string());
        end["reason"] = json!(reason);
        rec["incomplete"] = json!({"reason": reason, "last_turn": turn, "last_event": last_event(data)});
    }
    rec["end"] = end;
    Ok(rec)
}

/// The last thing the journal recorded before it stopped, for an incomplete record's `incomplete.last_event`.
fn last_event(data: &JournalData) -> String {
    for line in data.lines.iter().rev() {
        if let Some(ev) = line.get("ev").and_then(Value::as_str) {
            return ev.to_string();
        }
        if let Some(proto) = line.get("proto").and_then(Value::as_u64) {
            return format!("frame {proto:#x}");
        }
    }
    "head".to_string()
}

impl App {
    /// The derivation context of this app: its cards, engine and the pack it rendered with.
    pub(crate) fn journal_ctx(&self, journal_file: &str, incomplete_reason: Option<&str>) -> DeriveCtx<'_> {
        DeriveCtx {
            cards: &self.cards,
            engine: self.engine,
            app: self.records.app.clone(),
            cards_info: self.records.cards.clone(),
            journal_file: journal_file.to_string(),
            incomplete_reason: incomplete_reason.map(str::to_string),
        }
    }

    /// Derive one duel of a journal and write it through `save_base` (the one completion path, so the index and
    /// Watch/Ask see it). Deterministic: the same journal and duel always name the same file.
    pub fn save_journal_duel(
        &self,
        data: &JournalData,
        duel: usize,
        journal_file: &str,
        incomplete_reason: Option<&str>,
    ) -> Result<PathBuf, String> {
        let ctx = self.journal_ctx(journal_file, incomplete_reason);
        let rec = derive_duel(data, duel, &ctx)?;
        let id = rec.get("id").and_then(Value::as_str).ok_or("the derived record has no id")?.to_string();
        let path = self.records.root.join(format!("{id}.match.json.gz"));
        self.save_base(rec, &path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    use decklight_analysis::complete_v2;
    use decklight_analysis::table::Ctx;
    use decklight_edopro::protocol::{CTOS_JOIN_GAME, pack_join_game};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..").canonicalize().unwrap()
    }

    fn scratch(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("decklight-journal-{}-{tag}-{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn head() -> HeadInfo {
        HeadInfo {
            role: "guest".into(),
            server: "127.0.0.1:7911".into(),
            name: "tester".into(),
            gameid: 7,
            pro_version: 0x1354,
            client_version: [41, 0, 11, 0],
            main: vec![89631139, 38517737],
            extra: vec![82301904],
            side: vec![23434538],
            deck_name: "Blue-Eyes".into(),
            backend: json!({"id": "edopro", "server": "127.0.0.1:7911", "as_of": "2026-12-11"}),
            started_at: "2026-12-11T10:15:00Z".into(),
        }
    }

    fn indexed(root: &Path, id: &str) -> bool {
        rusqlite::Connection::open_with_flags(root.join("index.sqlite"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
            .and_then(|db| db.query_row("SELECT 1 FROM matches WHERE id = ?1", [id], |_| Ok(()))).is_ok()
    }

    fn gunzip(path: &Path) -> Vec<u8> {
        let mut out = Vec::new();
        let _ = flate2::read::GzDecoder::new(File::open(path).unwrap()).read_to_end(&mut out);
        out
    }

    #[test]
    fn round_trip_head_frames_and_events() {
        let dir = scratch("roundtrip");
        let path;
        {
            let mut j = Journal::create(&dir, &head()).unwrap();
            path = j.path().to_path_buf();
            assert!(j.frame("out", CTOS_JOIN_GAME, &pack_join_game(0x1354, 9, [41, 0, 11, 0], "pw")).is_none());
            assert!(j.frame("in", STOC_GAME_MSG, &[C::MSG_START as u8, 0, 0x40, 0x1f, 0, 0]).is_none());
            assert!(j.event(json!({"ev": "duel_start", "seat": 0})).is_none());
            assert!(j.deck(&[1, 2], &[3], &[4]).is_none());
            j.finish().unwrap();
        }
        let data = read_journal(&path).unwrap();
        assert!(!data.abrupt, "a finished journal decodes to its end");
        assert_eq!(data.head["v"], 1);
        assert!(data.head["session"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(data.head["decks"][0]["v"], 0);
        assert_eq!(data.head["decks"][0]["main"], json!([89631139, 38517737]));
        assert_eq!(data.lines.len(), 4);
        assert_eq!(data.lines[0]["dir"], "out");
        assert_eq!(data.lines[1]["proto"], STOC_GAME_MSG);
        assert_eq!(data.lines[2]["ev"], "duel_start");
        assert_eq!(data.lines[3]["ev"], "deck");
        assert_eq!(data.lines[3]["v"], 1);
        assert_eq!(data.duels(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_password_never_reaches_the_journal() {
        let dir = scratch("redact");
        let path;
        let password = "hunter2-secret";
        {
            let mut j = Journal::create(&dir, &head()).unwrap();
            path = j.path().to_path_buf();
            let join = pack_join_game(0x1354, 9, [41, 0, 11, 0], password);
            j.frame("out", CTOS_JOIN_GAME, &join);
            j.finish().unwrap();
        }
        let text = String::from_utf8(gunzip(&path)).unwrap();
        assert!(!text.contains(password), "the password string is in the journal");
        let utf16 = hex(&decklight_edopro::protocol::encode_name(password, 20));
        assert!(!text.contains(&utf16), "the password's UTF-16 hex is in the journal");
        assert!(!text.contains(&hex(password.as_bytes())), "the password's UTF-8 hex is in the journal");
        let line: Value = serde_json::from_str(text.lines().nth(1).unwrap()).unwrap();
        assert_eq!(line["redacted"], json!(["password"]));
        assert_eq!(line["hex"].as_str().unwrap().len(), 52 * 2, "the frame keeps its length");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_kill_keeps_every_complete_line() {
        let dir = scratch("kill");
        let path;
        {
            let mut j = Journal::create(&dir, &head()).unwrap();
            path = j.path().to_path_buf();
            for _ in 0..4 {
                j.frame("in", STOC_GAME_MSG, &[C::MSG_START as u8, 0, 0, 0, 0, 0]);
            }
            // No `finish`, no Drop: what a SIGKILL leaves (each line was flushed).
            std::mem::forget(j.enc.take().unwrap());
        }
        let data = read_journal(&path).unwrap();
        assert!(data.abrupt, "a journal without its footer reads as abruptly ended");
        assert_eq!(data.lines.len(), 4, "the last flushed line is the last decodable line");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_cap_writes_one_final_event_and_stops() {
        let dir = scratch("cap");
        let path;
        {
            let mut j = Journal::create_with_cap(&dir, &head(), 512).unwrap();
            path = j.path().to_path_buf();
            let mut issue = None;
            for _ in 0..100 {
                if let Some(i) = j.frame("in", STOC_GAME_MSG, &[0xAA; 64]) {
                    issue = Some(i);
                    break;
                }
            }
            assert!(matches!(issue, Some(JournalIssue::Capped { .. })), "the cap is reported, not silent");
            assert!(j.capped());
            assert!(j.frame("in", STOC_GAME_MSG, &[0xBB; 64]).is_none(), "frames stop after the cap");
            assert!(j.event(json!({"ev": "duel_end"})).is_none(), "events stop after the cap");
        }
        let data = read_journal(&path).unwrap();
        assert_eq!(data.lines.last().unwrap()["ev"], "journal_capped");
        let capped_at = data.lines.len();
        drop(data);
        assert_eq!(read_journal(&path).unwrap().lines.len(), capped_at, "nothing is appended after the cap line");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The repo's recorded two-seat Multirole capture is a real seat stream: build a journal from its frames.
    fn fixture_journal(dir: &Path, keep_frames: Option<usize>) -> PathBuf {
        let src = repo_root().join("tests/fixtures/backend/native/edopro/seat0.stream.jsonl.gz");
        let mut text = String::new();
        flate2::read::GzDecoder::new(File::open(&src).unwrap()).read_to_string(&mut text).unwrap();
        let mut lines = text.lines();
        let head_line: Value = serde_json::from_str(lines.next().unwrap()).unwrap();
        let codes = |k: &str| {
            head_line
                .get(k)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as u32)).collect::<Vec<u32>>())
                .unwrap_or_default()
        };
        let mut h = head();
        h.server = head_line["server"].as_str().unwrap_or("127.0.0.1:7911").to_string();
        h.name = head_line["name"].as_str().unwrap_or("capture").to_string();
        h.pro_version = head_line["pro_version"].as_u64().unwrap_or(0x1354) as u16;
        if let Some(v) = head_line.get("client_version").and_then(Value::as_array) {
            for (i, b) in v.iter().take(4).enumerate() {
                h.client_version[i] = b.as_u64().unwrap_or(0) as u8;
            }
        }
        h.main = codes("main");
        h.extra = codes("extra");
        h.side = codes("side");
        h.deck_name.clear(); // the capture names no deck
        let mut j = Journal::create(dir, &h).unwrap();
        let path = j.path().to_path_buf();
        for (i, line) in lines.enumerate() {
            if keep_frames.is_some_and(|n| i >= n) {
                break;
            }
            let line: Value = serde_json::from_str(line).unwrap();
            let (Some(dir), Some(proto), Some(hexed)) = (
                line.get("dir").and_then(Value::as_str),
                line.get("proto").and_then(Value::as_u64),
                line.get("hex").and_then(Value::as_str),
            ) else {
                continue;
            };
            j.frame(dir, proto as u8, &decode_hex(hexed).unwrap());
        }
        j.finish().unwrap();
        path
    }

    /// Loaded once: the card store and engine the derivation replays with.
    fn ctx() -> &'static Ctx {
        static CTX: OnceLock<Ctx> = OnceLock::new();
        CTX.get_or_init(|| Ctx::load(&repo_root()).expect("the repo's cards and scripts load"))
    }

    fn derive_ctx<'a>(ctx: &'a Ctx, file: &str) -> DeriveCtx<'a> {
        DeriveCtx {
            cards: &ctx.cards,
            engine: &ctx.engine,
            app: "decklight-server/test".into(),
            cards_info: json!({"pack": "test", "sha256": "0".repeat(64)}),
            journal_file: file.into(),
            incomplete_reason: None,
        }
    }

    #[test]
    fn a_complete_duel_derives_a_record_that_passes_the_gate() {
        let dir = scratch("complete");
        let path = fixture_journal(&dir, None);
        let data = read_journal(&path).unwrap();
        assert_eq!(data.duels(), 1);
        let c = ctx();
        let mut rec = derive_duel(&data, 0, &derive_ctx(c, "fixture")).unwrap();
        complete_v2(&mut rec, c).expect("the complete duel passes complete_v2");
        assert_eq!(rec["kind"], "seat");
        assert_eq!(rec["source"], "stream");
        assert_eq!(rec["viewer"], 0);
        assert!(matches!(rec["result"]["winner"].as_i64(), Some(0 | 1)));
        assert!(decklight_analysis::validate::validate(&rec).is_ok(), "{}", rec["end"]);
        assert_eq!(rec["end"]["winner"], rec["result"]["winner"]);
        assert_eq!(rec["end"]["turn"], rec["result"]["turns"]);
        assert!(rec["table"].as_array().is_some_and(|t| !t.is_empty()));
        assert!(rec["messages"].as_array().is_some_and(|m| m.len() > 1000));
        assert!(rec["journal"]["file"].is_string());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_interrupted_duel_derives_an_incomplete_record_that_passes_the_gate() {
        let dir = scratch("incomplete");
        let path = fixture_journal(&dir, Some(3000));
        let data = read_journal(&path).unwrap();
        assert_eq!(data.duels(), 1);
        let c = ctx();
        let mut rec = derive_duel(&data, 0, &derive_ctx(c, "fixture")).unwrap();
        complete_v2(&mut rec, c).expect("the truncated duel passes complete_v2");
        assert_eq!(rec["end"]["kind"], "incomplete");
        assert!(rec["end"]["winner"].is_null());
        assert!(rec["result"]["winner"].is_null());
        assert_eq!(rec["end"]["turn"], rec["result"]["turns"]);
        assert!(rec["end"]["lp"].as_array().is_some_and(|a| a.len() == 2));
        assert!(rec["incomplete"]["reason"].is_string());
        assert_eq!(rec["incomplete"]["last_turn"], rec["result"]["turns"]);
        decklight_analysis::validate::validate(&rec).expect("incomplete is a v2 end kind");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_derivations_of_one_duel_are_byte_identical() {
        let dir = scratch("identical");
        let path = fixture_journal(&dir, None);
        let data = read_journal(&path).unwrap();
        let c = ctx();
        // The rebuild's own storage path: derive, `complete_v2`, `RecordEnv::save` (the same call `App::save_base`
        // makes), twice. Its own records dir keeps `install_id`/`index.sqlite` inside the test scratch; the app's
        // `Journal::create` creates the records root, so the test creates it too before the first save.
        let records = dir.join("records");
        fs::create_dir_all(&records).unwrap();
        let env = decklight_record::RecordEnv::new(&repo_root(), &records);
        let write = |name: &str| {
            let mut rec = derive_duel(&data, 0, &derive_ctx(c, "fixture")).unwrap();
            complete_v2(&mut rec, c).unwrap();
            let out = records.join(name);
            env.save(&rec, &out).unwrap();
            assert!(indexed(&records, rec["id"].as_str().unwrap()), "the rebuild indexes its record");
            fs::read(&out).unwrap()
        };
        let a = write("a.match.json.gz");
        let b = write("b.match.json.gz");
        assert_eq!(a, b, "the same journal duel derives the same file bytes");
        let id_a = decklight_record::load_gz(&records.join("a.match.json.gz")).unwrap()["id"].clone();
        let id_b = decklight_record::load_gz(&records.join("b.match.json.gz")).unwrap()["id"].clone();
        assert_eq!(id_a, id_b);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_index_lookup_says_no_before_the_first_save() {
        let dir = scratch("index");
        assert!(!indexed(&dir, "00000000-0000-7000-8000-000000000000"));
        let con = rusqlite::Connection::open(dir.join("index.sqlite")).unwrap();
        con.execute_batch(
            "CREATE TABLE matches (id TEXT PRIMARY KEY); INSERT INTO matches (id) VALUES ('abc');",
        )
        .unwrap();
        drop(con);
        assert!(indexed(&dir, "abc"));
        assert!(!indexed(&dir, "def"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn storage_settled_journal_recovery() {
        crate::storage::tests::recovery_cases();
    }

    #[test]
    #[ignore = "requires the private live4 capture staged on vast"]
    fn storage_live4_exact_reconstruction() {
        slim::gate::run(&repo_root());
    }

    #[test]
    fn a_uuid7_keeps_the_timestamp_and_the_hashes_bytes() {
        let rand = [0xAB; 10];
        let a = uuid7_at_with(1_700_000_000_000, &rand);
        let b = uuid7_at_with(1_700_000_000_000, &rand);
        assert_eq!(a, b);
        assert_eq!(a.len(), 36);
        assert_eq!(&a[14..15], "7");
        assert!(["8", "9", "a", "b"].contains(&&a[19..20]));
        assert_ne!(a, uuid7_at_with(1_700_000_000_001, &rand));
    }
}
