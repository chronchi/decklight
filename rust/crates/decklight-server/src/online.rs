//! Online servers (`docs/plans/2026-12-11-online-rooms.md` §6.1, §6.2): the shipped EDOPro list, the user's custom
//! entries, and the `/api/getrooms` fetch.
//!
//! The shipped list is `config/app/online_servers.json`, a copy of ProjectIgnis/Distribution's `config/configs.json`
//! `servers[]` (the header names the source and the 2026-12-11 fetch date). The embedded copy is the fallback when a
//! packaged app is missing the file; a broken file is an error, never a silent empty list.
//!
//! Custom entries live in the app's data dir (`runs/app/online/servers.json`) and use the same shape as the Ask
//! settings store: pretty JSON written whole through a `.tmp` file and renamed, a missing file is the empty list, a
//! broken one is an error that names the file and the action. They are the only entries `online_server_remove`
//! accepts; the shipped list cannot be edited from the app.
//!
//! The fetch is the one network call: it runs on a named background thread (the caller never blocks the socket loop),
//! bounds connect/read to 10 s both ways, caps the body at 3 MB, and maps every failure to an `online.err.*` [`Msg`]
//! that says what the user can do. Room parsing, rule words and joinability stay in `decklight-rooms` (W1).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use decklight_rooms::{
    joinability_with_metadata, parse_getrooms, parse_lflist, to_summary, Capabilities, KnownBanlists, Msg, ParsedRooms,
    SHIPPED_LISTS,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// The shipped list, compiled in so a packaged app without `config/app/online_servers.json` still lists servers.
pub const VENDORED: &str = include_str!("../../../../config/app/online_servers.json");
/// Connect and read timeout, both set: `ureq`'s connect default is 30 s and `.timeout()` does not override it.
pub const ROOM_LIST_TIMEOUT: Duration = Duration::from_secs(10);
/// The fetch layer's body cap; `decklight_rooms::MAX_BODY_BYTES` is the parser's backstop at the same number.
pub const MAX_BODY_BYTES: usize = 3 * 1024 * 1024;
/// Enough for a person's own servers; past this the list becomes a directory nobody maintains.
pub const MAX_CUSTOM: usize = 50;

/// A server entry's protocol family. `Manual` has no room list and is joined by address from the Local tab.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Edopro,
    Manual,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Edopro => "edopro",
            Self::Manual => "manual",
        }
    }
}

/// One list entry. The shipped file and the custom file share this shape; `custom` says which store owns it.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct Server {
    pub id: String,
    pub name: String,
    #[serde(default = "default_kind")]
    pub kind: Kind,
    #[serde(default)]
    pub address: String,
    #[serde(default = "default_duel_port")]
    pub duelport: u16,
    #[serde(default)]
    pub roomaddress: String,
    #[serde(default = "default_list_port")]
    pub roomlistport: u16,
    #[serde(default = "default_protocol")]
    pub roomlistprotocol: String,
    #[serde(default)]
    pub custom: bool,
}

fn default_kind() -> Kind {
    Kind::Edopro
}

fn default_duel_port() -> u16 {
    7911
}

fn default_list_port() -> u16 {
    7922
}

fn default_protocol() -> String {
    "http".into()
}

impl Server {
    /// The row `online_servers` sends (`docs/briefs/or-contract.md` plus the join base the web needs to build
    /// `address:duelport#roomid`; the contract's `{id, name, kind, custom}` fields are all here).
    pub fn row(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "kind": self.kind.as_str(),
            "custom": self.custom,
            "address": self.address,
            "duelport": self.duelport,
        })
    }

    /// `{protocol}://{roomaddress}:{port}/api/getrooms`, with IPv6 literals bracketed.
    pub fn room_list_url(&self) -> String {
        let host = self.roomaddress.trim();
        let host = if host.contains(':') && !host.starts_with('[') {
            format!("[{host}]")
        } else {
            host.to_string()
        };
        format!(
            "{}://{}:{}/api/getrooms",
            self.roomlistprotocol, host, self.roomlistport
        )
    }
}

#[derive(Deserialize)]
struct VendoredFile {
    #[serde(default)]
    source: String,
    #[serde(default)]
    fetched: String,
    servers: Vec<Server>,
}

#[derive(Default, Deserialize, Serialize)]
struct CustomFile {
    #[serde(default)]
    servers: Vec<Server>,
}

/// The app's custom-server file (`runs/app/online`, beside `runs/app/ask`'s settings store).
pub fn custom_path(root: &Path) -> PathBuf {
    root.join("runs/app/online/servers.json")
}

/// Parse the shipped list; the header is the provenance the packaged file must keep.
fn parse_vendored(text: &str) -> Result<VendoredFile, Msg> {
    let file = serde_json::from_str::<VendoredFile>(text)
        .map_err(|_| Msg::key("online.err.list_broken"))?;
    if file.source.is_empty() || file.fetched.is_empty() {
        return Err(Msg::key("online.err.list_broken"));
    }
    Ok(file)
}

/// The shipped entries. A missing packaged file uses the embedded copy; a malformed one is `online.err.list_broken`.
fn vendored(root: &Path) -> Result<Vec<Server>, Msg> {
    let path = root.join("config/app/online_servers.json");
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_vendored(&text).map(|v| v.servers),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            parse_vendored(VENDORED).map(|v| v.servers)
        }
        Err(e) => {
            eprintln!("decklight: online servers: cannot read {}: {e}", path.display());
            Err(Msg::key("online.err.list_broken"))
        }
    }
}

/// The user's custom entries; a missing file is the empty list and a broken one is an error, never a reset.
fn load_custom(root: &Path) -> Result<Vec<Server>, Msg> {
    let path = custom_path(root);
    match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str::<CustomFile>(&text)
            .map(|f| f.servers)
            .map_err(|_| Msg::key("online.err.custom_broken")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => {
            eprintln!("decklight: online servers: cannot read {}: {e}", path.display());
            Err(Msg::key("online.err.custom_broken"))
        }
    }
}

fn save_custom(root: &Path, servers: &[Server]) -> Result<(), Msg> {
    let path = custom_path(root);
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| save_error(&path, &e))?;
    let tmp = path.with_extension("json.tmp");
    let body = serde_json::to_vec_pretty(&CustomFile {
        servers: servers.to_vec(),
    })
    .map_err(|e| save_error(&path, &e))?;
    std::fs::write(&tmp, body)
        .and_then(|_| std::fs::rename(&tmp, &path))
        .map_err(|e| save_error(&path, &e))
}

fn save_error(path: &Path, e: &impl std::fmt::Display) -> Msg {
    eprintln!("decklight: online servers: {}: {e}", path.display());
    let detail = e.to_string();
    Msg::with_args("online.err.save", [("detail", detail.as_str())])
}

/// The shipped list followed by the custom entries, plus the custom-store error when it could not be read (the
/// shipped entries are still served, so one broken custom file does not hide every server).
pub fn list_all(root: &Path) -> (Vec<Server>, Option<Msg>) {
    let mut all = match vendored(root) {
        Ok(list) => list,
        Err(e) => return (Vec::new(), Some(e)),
    };
    match load_custom(root) {
        Ok(custom) => all.extend(custom),
        Err(e) => return (all, Some(e)),
    }
    (all, None)
}

/// The strict list: any store failure is the error (used by add/remove, which must not write over a broken file).
pub fn servers(root: &Path) -> Result<Vec<Server>, Msg> {
    let mut all = vendored(root)?;
    all.extend(load_custom(root)?);
    Ok(all)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// The `online_servers` reply. `error` is absent from the contract's minimal shape and null on success; the client
/// shows it when a file is broken instead of pretending no server is configured.
pub fn servers_reply(root: &Path) -> Value {
    let (list, error) = list_all(root);
    json!({
        "type": "online_servers",
        "servers": list.iter().map(Server::row).collect::<Vec<_>>(),
        "error": error,
    })
}

/// The standard error frame with an `online.*` message (the app's `{t:"error", text, msg, args}` shape).
pub fn error_frame(msg: Msg) -> Value {
    let key = msg.msg;
    json!({"t": "error", "text": key.clone(), "msg": key, "args": msg.args})
}

/// Add one custom entry and reply with the new list. Only the fields the sheet asks for are accepted; unknown
/// fields are ignored, and every mistake names what to fix.
pub fn add_reply(root: &Path, msg: &Value) -> Vec<Value> {
    match add(root, msg) {
        Ok(_) => vec![servers_reply(root)],
        Err(e) => vec![error_frame(e)],
    }
}

pub fn add(root: &Path, msg: &Value) -> Result<Server, Msg> {
    let entry = checked_entry(msg)?;
    let mut custom = load_custom(root)?;
    if custom.len() >= MAX_CUSTOM {
        let n = MAX_CUSTOM.to_string();
        return Err(Msg::with_args("online.err.too_many", [("n", n.as_str())]));
    }
    let (all, _) = list_all(root);
    let duplicate = all.iter().any(|s| {
        s.address.eq_ignore_ascii_case(&entry.address) && s.duelport == entry.duelport
    });
    if duplicate {
        return Err(Msg::key("online.err.duplicate"));
    }
    let mut entry = entry;
    entry.id = new_id();
    entry.custom = true;
    custom.push(entry.clone());
    save_custom(root, &custom)?;
    Ok(entry)
}

pub fn remove_reply(root: &Path, msg: &Value) -> Vec<Value> {
    match remove(root, msg.get("id").and_then(Value::as_str).unwrap_or("")) {
        Ok(()) => vec![servers_reply(root)],
        Err(e) => vec![error_frame(e)],
    }
}

pub fn remove(root: &Path, id: &str) -> Result<(), Msg> {
    if id.is_empty() {
        return Err(Msg::key("online.err.no_server"));
    }
    if vendored(root)?.iter().any(|s| s.id == id) {
        return Err(Msg::key("online.err.custom_only"));
    }
    let mut custom = load_custom(root)?;
    let before = custom.len();
    custom.retain(|s| s.id != id);
    if custom.len() == before {
        return Err(Msg::key("online.err.no_server"));
    }
    save_custom(root, &custom)
}

/// The `online_server_add` request: name, address, duel port, and (for a listed server) the room-list fields.
fn checked_entry(msg: &Value) -> Result<Server, Msg> {
    let text = |key: &str| msg.get(key).and_then(Value::as_str).unwrap_or("").trim().to_string();
    let name = text("name");
    if name.is_empty() {
        return Err(Msg::key("online.err.no_name"));
    }
    if name.chars().count() > 60 {
        return Err(Msg::key("online.err.no_name"));
    }
    let address = text("address");
    if address.is_empty() || address.chars().count() > 255 || address.contains(char::is_whitespace) {
        return Err(Msg::key("online.err.no_address"));
    }
    let kind = match msg.get("kind").and_then(Value::as_str) {
        None | Some("edopro") => Kind::Edopro,
        Some("manual") => Kind::Manual,
        Some(other) => {
            return Err(Msg::with_args("online.err.bad_kind", [("kind", other)]));
        }
    };
    let duelport = port(msg, "duelport", 7911)?;
    if kind == Kind::Manual {
        return Ok(Server {
            id: String::new(),
            name,
            kind,
            address,
            duelport,
            roomaddress: String::new(),
            roomlistport: 0,
            roomlistprotocol: String::new(),
            custom: true,
        });
    }
    let roomaddress = match text("roomaddress") {
        s if s.is_empty() => address.clone(),
        s => s,
    };
    if roomaddress.contains(char::is_whitespace) {
        return Err(Msg::key("online.err.no_address"));
    }
    let roomlistport = port(msg, "roomlistport", 7922)?;
    let roomlistprotocol = match text("roomlistprotocol").to_ascii_lowercase().as_str() {
        "" | "http" => "http".to_string(),
        "https" => "https".to_string(),
        _ => return Err(Msg::key("online.err.bad_protocol")),
    };
    Ok(Server {
        id: String::new(),
        name,
        kind,
        address,
        duelport,
        roomaddress,
        roomlistport,
        roomlistprotocol,
        custom: true,
    })
}

fn port(msg: &Value, key: &str, default: u16) -> Result<u16, Msg> {
    let bad = || Msg::with_args("online.err.bad_port", [("field", key)]);
    let value = match msg.get(key) {
        None | Some(Value::Null) => return Ok(default),
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok(),
        _ => return Err(bad()),
    };
    match value {
        Some(v) if (1..=65535).contains(&v) => Ok(v as u16),
        _ => Err(bad()),
    }
}

fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("custom-{nanos:016x}")
}

/// Why a room list could not be fetched. Every variant has its own `online.err.*` message; no catch-all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchError {
    Timeout,
    Unreachable,
    Http(u16),
    TooLarge,
    BadJson(String),
    Network(String),
}

impl FetchError {
    pub fn msg(&self) -> Msg {
        match self {
            Self::Timeout => Msg::key("online.err.timeout"),
            Self::Unreachable => Msg::key("online.err.unreachable"),
            Self::Http(code) => {
                let status = code.to_string();
                Msg::with_args("online.err.http", [("status", status.as_str())])
            }
            Self::TooLarge => Msg::key("online.err.too_large"),
            Self::BadJson(_) => Msg::key("online.err.bad_json"),
            Self::Network(_) => Msg::key("online.err.network"),
        }
    }

    /// The frame's `error_kind` (docs/briefs/ux6-contract.md): only `timeout`/`connect` may be titled
    /// "did not answer"; an unreadable body is `bad_body`.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Unreachable | Self::Network(_) => "connect",
            Self::Http(_) => "http",
            Self::TooLarge => "too_large",
            Self::BadJson(_) => "bad_body",
        }
    }
}

/// The `online_rooms` reply for one server. Runs on the caller's thread, which the dispatch moves to a named
/// background thread; a manual server has no list, and every failure is a `Msg` in the reply's `error` field.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct DeckSelection {
    pub id: String,
    pub rev: u64,
}

pub(crate) fn selected_deck(app: &crate::server::App, selected: &DeckSelection) -> Result<crate::decks::DeckSpec, decklight_view::English> {
    let id = selected.id.strip_prefix("user:").filter(|id| !id.is_empty())
        .ok_or_else(crate::i18n::online_deck_selection)?;
    let record = app.user_decks.get(id).map_err(crate::i18n::upstream)?;
    if record.meta.rev != selected.rev {
        return Err(crate::i18n::stale_deck(record.meta.rev as i64, record.meta.state.as_str()));
    }
    let mut deck = crate::decks::DeckSpec::from(record.deck);
    deck.name = record.meta.name;
    Ok(deck)
}

pub(crate) fn rooms_reply(app: &crate::server::App, server_id: &str, msg: &Value) -> Value {
    let requested = msg.get("deck").cloned().unwrap_or(Value::Null);
    let deck = if requested.is_null() {
        Ok(None)
    } else {
        serde_json::from_value::<DeckSelection>(requested.clone())
            .map_err(|_| crate::i18n::online_deck_selection())
            .and_then(|selected| selected_deck(app, &selected).map(Some))
    };
    let mut frame = match deck {
        Ok(deck) => rooms_for_server(app, server_id, deck.as_ref()),
        Err(error) => rooms_frame(server_id, 0, 0, 0, Some(("deck", crate::server::text_json(&error))), Vec::new()),
    };
    frame["deck"] = requested;
    if let Some(req) = msg.get("req") {
        frame["req"] = req.clone();
    }
    frame
}

fn rooms_for_server(app: &crate::server::App, server_id: &str, deck: Option<&crate::decks::DeckSpec>) -> Value {
    let root = &app.root;
    let (list, _) = list_all(root);
    let Some(server) = list.iter().find(|s| s.id == server_id) else {
        return rooms_frame(server_id, 0, 0, 0, Some(("no_server", json!(Msg::key("online.err.no_server")))), Vec::new());
    };
    if server.kind == Kind::Manual || server.roomaddress.is_empty() || server.roomlistport == 0 {
        return rooms_frame(server_id, 0, 0, 0, Some(("no_list", json!(Msg::key("online.err.no_list")))), Vec::new());
    }
    match fetch_rooms(server, ROOM_LIST_TIMEOUT) {
        Ok(parsed) => {
            // One line per skipped room: its list index, the field path and the error category. Never the
            // room's strings (docs/briefs/ux6-contract.md, review F4).
            for skip in &parsed.skipped {
                eprintln!(
                    "decklight: online rooms from {}: skipped room at list index {} (field {}, {})",
                    server.name, skip.index, skip.field, skip.category
                );
            }
            if parsed.all_unreadable() {
                return rooms_frame(
                    server_id,
                    0,
                    0,
                    parsed.unreadable(),
                    Some(("all_unreadable", json!(Msg::key("online.err.bad_json")))),
                    Vec::new(),
                );
            }
            let known = known_banlists(root);
            let meta = deck.map(|d| crate::decks::room_card_metadata(app, d.main.iter().chain(&d.extra).chain(&d.side).copied())).unwrap_or_default();
            let rows = parsed
                .rooms
                .iter()
                .map(|room| {
                    let piles = deck.map(|d| crate::decks::room_piles(d, &app.cards, room.duel_flag));
                    let join = joinability_with_metadata(room, &Capabilities::default(), &known, piles.as_ref(), &meta);
                    to_summary(room, join)
                })
                .collect::<Vec<_>>();
            let total = rows.len() as u32;
            rooms_frame(server_id, now_ms(), total, parsed.unreadable(), None, rows)
        }
        Err(e) => {
            eprintln!(
                "decklight: online rooms from {} ({}): {e:?}",
                server.name, server.room_list_url()
            );
            rooms_frame(server_id, 0, 0, 0, Some((e.kind(), json!(e.msg()))), Vec::new())
        }
    }
}

fn rooms_frame(
    server: &str,
    fetched_at_ms: u64,
    total: u32,
    unreadable: usize,
    error: Option<(&'static str, Value)>,
    rooms: Vec<decklight_rooms::Room>,
) -> Value {
    let (error_kind, error) = match error {
        Some((kind, value)) => (Some(kind), value),
        None => (None, Value::Null),
    };
    json!({
        "type": "online_rooms",
        "server": server,
        "fetched_at_ms": fetched_at_ms,
        "total": total,
        "unreadable": unreadable,
        "error": error,
        "error_kind": error_kind,
        "rooms": rooms,
    })
}

/// The room list of one server, blocking for at most `timeout` (connect and read) on the calling thread.
pub fn fetch_rooms(server: &Server, timeout: Duration) -> Result<ParsedRooms, FetchError> {
    fetch_url(&server.room_list_url(), timeout)
}

/// Fetch and parse one `/api/getrooms` body. A body over [`MAX_BODY_BYTES`] is rejected before parsing; an empty
/// body is Multirole's "no rooms yet" and is an empty list, not a parse error.
pub fn fetch_url(url: &str, timeout: Duration) -> Result<ParsedRooms, FetchError> {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(timeout)
        .timeout(timeout)
        .user_agent(concat!("decklight/", env!("CARGO_PKG_VERSION")))
        .build();
    let response = match agent.get(url).call() {
        Ok(r) => r,
        Err(ureq::Error::Status(code, _)) => return Err(FetchError::Http(code)),
        Err(ureq::Error::Transport(t)) => return Err(classify_transport(t)),
    };
    let mut body = Vec::new();
    response
        .into_reader()
        .take((MAX_BODY_BYTES + 1) as u64)
        .read_to_end(&mut body)
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => FetchError::Timeout,
            _ => FetchError::Network(e.to_string()),
        })?;
    if body.len() > MAX_BODY_BYTES {
        return Err(FetchError::TooLarge);
    }
    if body.is_empty() {
        return Ok(ParsedRooms::default());
    }
    parse_getrooms(&body).map_err(|e| FetchError::BadJson(e.reason))
}

fn classify_transport(t: ureq::Transport) -> FetchError {
    let io_kind = std::error::Error::source(&t)
        .and_then(|s| s.downcast_ref::<std::io::Error>())
        .map(|e| e.kind());
    match (t.kind(), io_kind) {
        (_, Some(std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock)) => {
            FetchError::Timeout
        }
        (ureq::ErrorKind::Dns | ureq::ErrorKind::ConnectionFailed, _) => FetchError::Unreachable,
        (
            _,
            Some(
                std::io::ErrorKind::ConnectionRefused
                | std::io::ErrorKind::ConnectionAborted
                | std::io::ErrorKind::ConnectionReset,
            ),
        ) => FetchError::Unreachable,
        _ => FetchError::Network(t.message().unwrap_or("network error").to_string()),
    }
}

/// The one server entry with this id, from the same list the room browser shows.
pub(crate) fn server_by_id(root: &Path, id: &str) -> Option<Server> {
    list_all(root).0.into_iter().find(|s| s.id == id)
}

/// `room_create_check` (R7): the banlists, the default list and the same fit verdict a room row carries, computed
/// by building the room the sheet is about to create and running the list's own `joinability_with_metadata`.
pub(crate) fn create_check_reply(app: &crate::server::App, msg: &Value) -> Value {
    let server_id = msg.get("server").and_then(Value::as_str).unwrap_or("");
    let known = known_banlists(&app.root);
    let default_hash = known.by_id("tcg").map_or(0, |list| list.hash);
    let lists: Vec<Value> = known
        .lists()
        .iter()
        .filter(|list| list.id.is_some())
        .map(|list| json!({"hash": list.hash, "name": list.name}))
        .collect();
    let mut errors = serde_json::Map::new();
    if server_by_id(&app.root, server_id).is_none() {
        errors.insert("server".into(), crate::server::text_json(&crate::i18n::room_create_server()));
    }
    let rules = match decklight_rooms::validate_create(msg.get("rules").unwrap_or(&Value::Null)) {
        Ok(rules) => Some(rules),
        Err(e) => {
            errors.insert(
                crate::room::create_error_field(e).into(),
                crate::server::text_json(&crate::room::create_field_error(e)),
            );
            None
        }
    };
    let deck = match msg.get("deck") {
        None | Some(Value::Null) => Ok(None),
        Some(selected) => serde_json::from_value::<DeckSelection>(selected.clone())
            .map_err(|_| crate::i18n::online_deck_selection())
            .and_then(|selected| selected_deck(app, &selected).map(Some)),
    };
    let deck = match deck {
        Ok(deck) => deck,
        Err(error) => {
            errors.insert("deck".into(), crate::server::text_json(&error));
            None
        }
    };
    let (fit, join) = match &rules {
        Some(rules) => {
            let room = rules.preview(0, "", false);
            let meta = deck.as_ref().map_or_else(Default::default, |deck| {
                crate::decks::room_card_metadata(
                    app,
                    deck.main.iter().chain(&deck.extra).chain(&deck.side).copied(),
                )
            });
            let piles = deck.as_ref().map(|deck| crate::decks::room_piles(deck, &app.cards, rules.flags()));
            let join = joinability_with_metadata(&room, &Capabilities::default(), &known, piles.as_ref(), &meta);
            let summary = to_summary(&room, join);
            (json!(summary.fit), json!(summary.join))
        }
        None => (Value::Null, Value::Null),
    };
    let mut frame = json!({
        "type": "room_create_check",
        "server": server_id,
        "lists": lists,
        "default_hash": default_hash,
        "fit": fit,
        "join": join,
        "errors": Value::Object(errors),
    });
    if let Some(req) = msg.get("req") {
        frame["req"] = req.clone();
    }
    frame
}

/// The banlists the app ships (`config/app/lflists/*.conf`, EDOPro's lflist format). No file means an empty
/// table: an unknown non-zero hash is then joinable with the "this app does not have that list" chip (§6.4).
pub(crate) fn known_banlists(root: &Path) -> KnownBanlists {
    let dir = root.join("config/app/lflists");
    let mut lists = Vec::new();
    let Ok(read) = std::fs::read_dir(&dir) else {
        return KnownBanlists::default();
    };
    for entry in read.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("conf") {
            continue;
        }
        match std::fs::read_to_string(&path) {
            Ok(text) => match parse_lflist(&text) {
                Ok(mut parsed) => {
                    if let Some((id, _)) = SHIPPED_LISTS.iter().find(|(_, file)| path.file_name().is_some_and(|name| name == *file))
                        && let Some(first) = parsed.first_mut()
                    {
                        first.id = Some(id);
                    }
                    lists.append(&mut parsed);
                }
                Err(e) => eprintln!(
                    "decklight: online servers: banlist {}: {e}",
                    path.display()
                ),
            },
            Err(e) => eprintln!(
                "decklight: online servers: banlist {}: {e}",
                path.display()
            ),
        }
    }
    KnownBanlists::new(lists)
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "decklight-online-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn custom(name: &str, address: &str, port: u16) -> Value {
        json!({
            "name": name,
            "address": address,
            "duelport": port,
            "roomaddress": address,
            "roomlistport": 7922,
            "roomlistprotocol": "http",
        })
    }

    #[test]
    fn online_list_checks_revision_and_echoes_request_even_on_failure() {
        let app = crate::server::ux5_test_app();
        let record = app.user_decks.store.create("Online test", &decklight_deck::Deck::default(), None, None).unwrap();
        let selection = json!({"id": format!("user:{}", record.id), "rev": record.meta.rev});
        let req = json!({"deck": selection, "req": 25});
        let frame = rooms_reply(app, "missing-test-server", &req);
        assert_eq!(frame["error"]["msg"], "online.err.no_server");
        assert_eq!(frame["error_kind"], "no_server");
        assert_eq!(frame["unreadable"], 0);
        assert_eq!(frame["req"], 25);
        assert_eq!(frame["deck"], selection);

        let mut stale = req;
        stale["deck"]["rev"] = json!(record.meta.rev + 1);
        let frame = rooms_reply(app, "missing-test-server", &stale);
        assert_eq!(frame["error"]["msg"], "server.err.stale_deck");
        assert_eq!(frame["error_kind"], "deck");
        assert_eq!(frame["deck"], stale["deck"]);
        assert_eq!(frame["req"], 25);
    }

    #[test]
    fn the_shipped_list_is_the_distribution_copy() {
        let file = parse_vendored(VENDORED).unwrap();
        assert!(file.source.contains("ProjectIgnis/Distribution"));
        assert_eq!(file.fetched, "2026-12-11");
        assert_eq!(file.servers.len(), 5);
        assert!(file.servers.iter().all(|s| s.kind == Kind::Edopro && !s.custom));
        let eu = file
            .servers
            .iter()
            .find(|s| s.id == "edopro-eu-competitive")
            .unwrap();
        assert_eq!(eu.address, "eu.projectignis.org");
        assert_eq!((eu.duelport, eu.roomlistport), (7911, 7922));
        assert_eq!(eu.room_list_url(), "http://eu.projectignis.org:7922/api/getrooms");
        let asia = file.servers.iter().find(|s| s.id == "edopro-asia").unwrap();
        assert_eq!(asia.roomlistprotocol, "https");
        assert_eq!(asia.duelport, 44444);
        assert_eq!(asia.roomlistport, 443);
    }

    #[test]
    fn custom_servers_merge_after_the_shipped_list_and_only_they_can_be_removed() {
        let root = temp_root("merge");
        let added = add(&root, &custom("Home", "127.0.0.1", 7911)).unwrap();
        assert!(added.custom);
        assert!(added.id.starts_with("custom-"));
        let all = servers(&root).unwrap();
        assert_eq!(all.len(), 6);
        assert_eq!(all.last().unwrap().id, added.id);
        assert_eq!(all.last().unwrap().kind, Kind::Edopro);
        // A manual entry has no list fields; the online tab says so instead of fetching. It needs its own endpoint:
        // the duplicate rule is address+duelport over every kind (`add_names_what_to_fix_and_refuses_a_duplicate`).
        let manual = add(&root, &json!({"name": "LAN", "kind": "manual", "address": "127.0.0.1", "duelport": 7912})).unwrap();
        assert_eq!(manual.kind, Kind::Manual);
        assert!(manual.roomaddress.is_empty());
        assert!(remove(&root, "edopro-eu-casual").is_err());
        remove(&root, &added.id).unwrap();
        remove(&root, &manual.id).unwrap();
        assert_eq!(servers(&root).unwrap().len(), 5);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn add_names_what_to_fix_and_refuses_a_duplicate() {
        let root = temp_root("add");
        assert_eq!(add(&root, &json!({})).unwrap_err().msg, "online.err.no_name");
        assert_eq!(
            add(&root, &json!({"name": "x", "address": "127.0.0.1", "duelport": 0}))
                .unwrap_err()
                .msg,
            "online.err.bad_port"
        );
        add(&root, &custom("Home", "127.0.0.1", 7911)).unwrap();
        assert_eq!(
            add(&root, &custom("Again", "127.0.0.1", 7911)).unwrap_err().msg,
            "online.err.duplicate"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A one-connection HTTP stub. `body` is the whole response; `read_first` waits for the request line first.
    fn stub(body: Vec<u8>, read_first: bool) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            if read_first {
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
            }
            let _ = stream.write_all(&body);
            let _ = stream.flush();
        });
        (format!("http://{addr}/api/getrooms"), handle)
    }

    fn http_response(status: &str, body: &[u8]) -> Vec<u8> {
        let mut out = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        out.extend_from_slice(body);
        out
    }

    const ONE_ROOM: &str = r#"{"rooms":[{"roomid":7,"roomname":"","roomnotes":"","needpass":false,"istart":"waiting","roommode":0,"team1":1,"team2":1,"best_of":1,"duel_flag":190464,"forbidden_types":0,"extra_rules":0,"start_lp":8000,"start_hand":5,"draw_count":1,"time_limit":0,"rule":0,"no_check":false,"no_shuffle":false,"banlist_hash":0,"main_min":40,"main_max":60,"extra_min":0,"extra_max":15,"side_min":0,"side_max":15,"users":[{"pos":0,"name":"host"}]}]}"#;

    #[test]
    fn fetches_and_parses_a_room_list() {
        let (url, handle) = stub(http_response("200 OK", ONE_ROOM.as_bytes()), true);
        let parsed = fetch_url(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(parsed.listed, 1);
        assert!(parsed.skipped.is_empty());
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.rooms[0].roomid, 7);
        handle.join().unwrap();
    }

    #[test]
    fn an_empty_body_is_no_rooms_yet_not_an_error() {
        let (url, handle) = stub(http_response("200 OK", b""), true);
        let parsed = fetch_url(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(parsed.listed, 0);
        assert!(parsed.rooms.is_empty());
        assert!(parsed.skipped.is_empty());
        handle.join().unwrap();
    }

    fn room_with(roomid: &str) -> String {
        // strip_* removes the frame once; trim_*_matches would also eat the users array's closing `]}`.
        ONE_ROOM
            .strip_prefix(r#"{"rooms":["#)
            .and_then(|s| s.strip_suffix(r#"]}"#))
            .expect("ONE_ROOM is one room in a rooms array")
            .replace(r#""roomid":7"#, &format!(r#""roomid":{roomid}"#))
    }

    #[test]
    fn one_unreadable_room_does_not_hide_the_good_ones() {
        let body = format!(
            r#"{{"rooms":[{},{},{}]}}"#,
            room_with("1"),
            room_with(r#""bad""#),
            room_with("3")
        );
        let (url, handle) = stub(http_response("200 OK", body.as_bytes()), true);
        let parsed = fetch_url(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(parsed.listed, 3);
        assert_eq!(parsed.unreadable(), 1);
        assert_eq!(parsed.skipped[0].index, 1);
        assert_eq!(parsed.skipped[0].field, "roomid");
        assert_eq!(parsed.rooms.iter().map(|r| r.roomid).collect::<Vec<_>>(), [1, 3]);
        handle.join().unwrap();
    }

    #[test]
    fn a_lone_surrogate_and_invalid_utf8_survive_the_fetch() {
        let body = ONE_ROOM
            .replace(r#""roomnotes":"""#, r#""roomnotes":"cut \ud83d""#);
        let (url, handle) = stub(http_response("200 OK", body.as_bytes()), true);
        let parsed = fetch_url(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.rooms[0].roomnotes, "cut \u{FFFD}");
        handle.join().unwrap();

        let mut bytes = ONE_ROOM.as_bytes().to_vec();
        let needle = br#""roomnotes":"""#;
        let inside = bytes
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
            + needle.len()
            - 1;
        bytes.splice(inside..inside, [0x80u8, 0xFF]);
        let (url, handle) = stub(http_response("200 OK", &bytes), true);
        let parsed = fetch_url(&url, Duration::from_secs(5)).unwrap();
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.rooms[0].roomnotes, "\u{FFFD}\u{FFFD}");
        handle.join().unwrap();
    }

    #[test]
    fn a_non_200_is_its_own_error() {
        let (url, handle) = stub(http_response("503 Service Unavailable", b""), true);
        assert_eq!(fetch_url(&url, Duration::from_secs(5)).unwrap_err(), FetchError::Http(503));
        let msg = FetchError::Http(503).msg();
        assert_eq!(msg.msg, "online.err.http");
        assert_eq!(msg.args["status"].as_str(), Some("503"));
        assert_eq!(FetchError::Http(503).kind(), "http");
        handle.join().unwrap();
    }

    #[test]
    fn an_oversized_body_is_rejected_before_parsing() {
        let body = vec![b' '; MAX_BODY_BYTES + 1];
        let (url, handle) = stub(http_response("200 OK", &body), true);
        assert_eq!(
            fetch_url(&url, Duration::from_secs(10)).unwrap_err(),
            FetchError::TooLarge
        );
        assert_eq!(FetchError::TooLarge.kind(), "too_large");
        handle.join().unwrap();
    }

    #[test]
    fn malformed_json_is_its_own_error() {
        let (url, handle) = stub(http_response("200 OK", b"not json"), true);
        match fetch_url(&url, Duration::from_secs(5)).unwrap_err() {
            FetchError::BadJson(_) => {}
            other => panic!("want BadJson, got {other:?}"),
        }
        assert_eq!(FetchError::BadJson(String::new()).msg().msg, "online.err.bad_json");
        assert_eq!(FetchError::BadJson(String::new()).kind(), "bad_body");
        handle.join().unwrap();
    }

    /// The frame contract (docs/briefs/ux6-contract.md): counts always present, a failure carries its class.
    #[test]
    fn the_frame_carries_total_unreadable_and_error_kind() {
        let frame = rooms_frame("srv", 5, 3, 2, None, Vec::new());
        assert_eq!(frame["type"], "online_rooms");
        assert_eq!(frame["total"], 3);
        assert_eq!(frame["unreadable"], 2);
        assert!(frame["error"].is_null());
        assert!(frame["error_kind"].is_null());

        let frame = rooms_frame(
            "srv",
            0,
            0,
            7,
            Some(("all_unreadable", json!(Msg::key("online.err.bad_json")))),
            Vec::new(),
        );
        assert_eq!(frame["total"], 0);
        assert_eq!(frame["unreadable"], 7);
        assert_eq!(frame["error_kind"], "all_unreadable");
        assert_eq!(frame["error"]["msg"], "online.err.bad_json");
    }

    #[test]
    fn fetch_error_kinds_are_the_contract_classes() {
        for (error, kind) in [
            (FetchError::Timeout, "timeout"),
            (FetchError::Unreachable, "connect"),
            (FetchError::Network("reset".into()), "connect"),
            (FetchError::Http(404), "http"),
            (FetchError::TooLarge, "too_large"),
            (FetchError::BadJson("bad".into()), "bad_body"),
        ] {
            assert_eq!(error.kind(), kind, "{error:?}");
        }
    }

    #[test]
    fn a_server_that_never_answers_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (ready_tx, ready_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            ready_tx.send(()).unwrap();
            thread::sleep(Duration::from_millis(1500));
        });
        let url = format!("http://{addr}/api/getrooms");
        // The client gives up while the stub is still silent; the source must be the timeout, not a parse error.
        let start = std::time::Instant::now();
        let result = fetch_url(&url, Duration::from_millis(200));
        ready_rx.recv().unwrap();
        assert_eq!(result.unwrap_err(), FetchError::Timeout);
        assert!(start.elapsed() < Duration::from_millis(1200));
        handle.join().unwrap();
        assert_eq!(FetchError::Timeout.msg().msg, "online.err.timeout");
    }
}
