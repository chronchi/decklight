//! The shared saved-deck store: `decks/user/{id}.ydk` + `index.json`, engine-free.
//!
//! This is the one place the Decks editor, the server's match resolution, Ask's saved bases and
//! (later) the offline `decklight` CLI read and write saved decks.  The on-disk layout is the same
//! one that existed before this module: `<dir>/{id}.ydk` for the list, `<dir>/index.json` for the
//! metadata, `<dir>/.trash/` for deleted files.  No existing id, name or path changes.
//!
//! Guarantees:
//!
//! - Every operation holds one process-wide mutex per directory plus an exclusive OS lock on
//!   `<dir>/.lock`, so the server's connection tasks, Ask's worker thread and another process (the
//!   CLI) never interleave a read-modify-write.  Reads take the lock too; they are milliseconds.
//! - A mutation writes a complete [`Journal`] (the full new `.ydk` bytes and index entry, or the
//!   delete target) with a durable temp+rename *before* touching either file.  The commit point is
//!   the `index.json` rename.  A read or write that finds a journal replays it under the lock, so a
//!   crash at any boundary finishes one logical mutation instead of leaving a half state.  There is
//!   no "adopt by hash mismatch" path: the intent says exactly what to do.
//! - Every record carries a monotonic integer `rev` (`0` for records last written before this
//!   change), and every mutation is a compare-and-swap on it.  A stale caller gets
//!   [`StoreError::Stale`] with the current record and never overwrites the winner.
//! - An update or delete of a missing id is [`StoreError::NotFound`]; only [`DeckStore::create`]
//!   creates ids, so a stale id can never resurrect a deck.
//! - Every mutation remembers the operation id the caller supplied (if any) with the request's
//!   fingerprint and the revision it produced, newest [`OP_HISTORY`] per deck.  The first entry (the
//!   create) is never evicted, so a retried create returns the same deck after later edits, and a
//!   retried update replays instead of applying its edit twice; [`DeckStore::applied`] is the
//!   lookup.  Reusing an id for a different request is [`StoreError::OpConflict`].
//! - `state` (`draft` | `ready`) is the user's workflow intent and is stored.  It is never a
//!   legality claim: the caller injects the structural check for a Ready transition, and it runs
//!   under the same lock on the bytes being committed.  Banlist legality is never asserted here.
//! - The exact `.ydk` bytes read from disk stay available on [`Record::text`] for Ask's existing
//!   source/list hashes; a record just written carries the canonical `to_ydk` bytes that were
//!   committed.
//!
//! Existing entries (no `rev`/`state`) read as `rev = 0`, `state = ready`, and are not rewritten
//! until their first mutation.  Unindexed `.ydk` files open by id, and are listed as Ready with
//! `rev = 0`.  A missing `index.json` is an empty store; a malformed index, an unreadable indexed
//! file, a malformed journal or a non-deck `.ydk` name is an explicit [`StoreError`].
//!
//! Deliberately not here: card names, aliases, banlists, the network, or the duel engine.  The
//! caller supplies the structural check; this crate only owns the files, the lock, the revision and
//! the state.  New provenance metadata can be added to [`EntryMeta`] as a defaulted field later
//! without changing the layout.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{Deck, parse_ydk, to_ydk};

/// The largest deck the store accepts, matching the server's old handler check.
pub const MAX_CARDS: usize = 200;

const INDEX_FILE: &str = "index.json";
const JOURNAL_FILE: &str = ".journal.json";
const LOCK_FILE: &str = ".lock";

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

fn nonce() -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let n = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
    format!("{}-{}-{}", std::process::id(), t.as_nanos(), n)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn digest(value: &Value) -> String {
    let mut h = Sha256::new();
    h.update(serde_json::to_vec(value).unwrap_or_default());
    hex(&h.finalize())
}

fn random_hex(n: usize) -> String {
    let mut h = Sha256::new();
    h.update(nonce().as_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update(NEXT_TEMP.fetch_add(1, Ordering::SeqCst).to_le_bytes());
    hex(&h.finalize())[..n * 2].to_string()
}

fn now_iso() -> String {
    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string()
}

fn system_time_iso(t: std::time::SystemTime) -> String {
    let dt: chrono::DateTime<chrono::Local> = t.into();
    dt.format("%Y-%m-%dT%H:%M:%S").to_string()
}

/// A deck id: no separators, so an id can never become a path, and never empty.
pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out.truncate(24);
    while out.ends_with('-') {
        out.pop();
    }
    if out.is_empty() { "deck".to_string() } else { out }
}

fn clean_name(name: &str) -> String {
    let name: String = name.trim().chars().take(60).collect();
    let name = name.trim();
    if name.is_empty() { "Untitled deck".to_string() } else { name.to_string() }
}

/// Python `_pretty_deck_name` (web/server.py), shared with the lobby's catalogue naming: drop
/// `-metaN`; a stem with capitals is CamelCase ("SnakeEyeAlter", "Branded60"), so split it at
/// lower→upper and before a trailing number; then `.replace("-", " ").title()`.
pub fn pretty_deck_name(stem: &str) -> String {
    let base = if let Some(i) = stem.rfind("-meta") {
        let tail = &stem[i + 5..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) { &stem[..i] } else { stem }
    } else {
        stem
    };
    let base = if base.chars().any(|c| c.is_uppercase()) { split_camel(base) } else { base.to_string() };
    py_title(&base.replace('-', " "))
}

fn split_camel(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let digits_from = chars.iter().rposition(|c| !c.is_ascii_digit()).map_or(0, |i| i + 1);
    let mut out = String::with_capacity(s.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        if i > 0 {
            let prev = chars[i - 1];
            let camel = prev.is_lowercase() && c.is_uppercase();
            let number = i == digits_from && digits_from < chars.len() && prev.is_alphabetic();
            if camel || number {
                out.push(' ');
            }
        }
        out.push(c);
    }
    out
}

fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut cap = true;
    for c in s.chars() {
        if c.is_alphabetic() {
            if cap {
                out.extend(c.to_uppercase());
            } else {
                out.extend(c.to_lowercase());
            }
            cap = false;
        } else {
            out.push(c);
            cap = true;
        }
    }
    out
}

/// The workflow state of a saved deck.  It is stored, unlike structural legality.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    #[default]
    Draft,
    Ready,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Draft => "draft",
            State::Ready => "ready",
        }
    }

    pub fn parse(text: &str) -> Option<State> {
        match text {
            "draft" => Some(State::Draft),
            "ready" => Some(State::Ready),
            _ => None,
        }
    }
}

/// Old entries had no state; every deck that existed before this change was playable, so they read
/// as Ready (the plan's rule for old entries and shipped starters).
fn legacy_state() -> State {
    State::Ready
}

/// One applied operation, remembered on the deck it touched so a genuine retry replays.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OpRecord {
    pub id: String,
    pub fingerprint: String,
    pub rev: u64,
}

/// How many operations one deck remembers for retries.  The first entry (the create, for a deck
/// created through this store) is never evicted, so a retried create returns the same deck even
/// after many later edits; retried updates are remembered for the newest [`OP_HISTORY`] operations.
pub const OP_HISTORY: usize = 32;

/// Append `record` to the deck's operation history, keeping the first entry forever.
fn remember(meta: &mut EntryMeta, record: OpRecord) {
    // A record written before the history existed keeps its latest operation in `op`; carry it in
    // so a retry of that operation still replays.
    if meta.ops.is_empty()
        && let Some(previous) = &meta.op
    {
        meta.ops.push(previous.clone());
    }
    meta.op = Some(record.clone());
    meta.ops.push(record);
    if meta.ops.len() > OP_HISTORY {
        // Index 0 is the create (or the first remembered operation): never evict it.
        meta.ops.remove(1);
    }
}

/// The operation `op` in a record's history, if this deck applied it.
fn remembered<'a>(meta: &'a EntryMeta, op: &str) -> Option<&'a OpRecord> {
    meta.op
        .iter()
        .chain(meta.ops.iter())
        .find(|record| record.id == op)
}

/// An operation the store already applied, as found by its id: the deck it touched, the recorded
/// request fingerprint and revision, and the deck as it stands now (which may be newer).
#[derive(Clone, Debug)]
pub struct AppliedOp {
    pub deck: String,
    pub op: OpRecord,
    pub record: Record,
}

/// Typed provenance for a deck imported from a live tournament list.  Only the fields the
/// provider actually returned are filled; the card list is never taken from here (it is the
/// committed `.ydk`), and `list_sha256` is the hash of that verified list.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct DeckSource {
    /// `live` for a tournament list; a later source keeps its own word.
    pub kind: String,
    /// The provider whose id, page and list this is (`ygoprodeck`).
    pub provider: String,
    /// The provider's stable record id, e.g. `ygoprodeck:746747`.
    pub id: String,
    /// The provider's public page for that id.
    pub url: String,
    /// The verified digest of the imported Main/Extra/Side multiset.
    pub list_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetched_at: Option<String>,
}

/// The `index.json` entry.  Every field added after the original format is defaulted, so old
/// entries load, and unknown future fields can be added the same way.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EntryMeta {
    #[serde(default = "default_banlist_id")]
    pub banlist_id: String,
    pub name: String,
    #[serde(default)]
    pub updated: String,
    #[serde(default)]
    pub cover: Option<u32>,
    #[serde(default)]
    pub rev: u64,
    #[serde(default = "legacy_state")]
    pub state: State,
    /// The latest applied operation (kept for records written before [`EntryMeta::ops`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<OpRecord>,
    /// The newest applied operations, oldest first, so a genuine retry replays even after later
    /// edits; never empty on a record this version has written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ops: Vec<OpRecord>,
    /// Where this deck came from when it was an import, kept as typed provenance rather than an
    /// arbitrary provider payload.  Records written before imports existed simply have none.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<DeckSource>,
}

fn default_banlist_id() -> String {
    "tcg".into()
}

impl Default for EntryMeta {
    fn default() -> Self {
        EntryMeta {
            name: String::new(),
            updated: String::new(),
            cover: None,
            rev: 0,
            state: State::Ready,
            banlist_id: default_banlist_id(),
            op: None,
            ops: Vec::new(),
            sources: Vec::new(),
        }
    }
}

/// A saved deck as read or written: metadata, the parsed list and the exact `.ydk` text.
#[derive(Clone, Debug)]
pub struct Record {
    pub id: String,
    pub meta: EntryMeta,
    pub deck: Deck,
    /// The exact bytes this record was read from (or committed to) disk.
    pub text: String,
}

/// How an update treats the cover: keep the stored one, clear it, or set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cover {
    Keep,
    Clear,
    Set(u32),
}

/// A store failure with an actionable message.  `Display` is what the server puts in its error
/// frames.
#[derive(Clone, Debug)]
pub enum StoreError {
    NotFound { key: String },
    Ambiguous { name: String, ids: Vec<String> },
    /// The record moved; the current record is included so the caller can show it.
    Stale { expected: u64, current: Box<Record> },
    /// A Ready transition's structural check failed; nothing was applied.
    Refused { problems: Vec<String> },
    /// A malformed index/journal or an unreadable referenced file: loud, never silently dropped.
    Corrupt { path: PathBuf, message: String },
    Io(String),
    TooLarge { cards: usize },
    /// The same operation id was seen with a different request.
    OpConflict { op: String },
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::NotFound { key } => write!(f, "unknown deck '{key}'"),
            StoreError::Ambiguous { name, ids } => write!(
                f,
                "several saved decks are named '{name}' ({}); use the id from the deck list",
                ids.join(", ")
            ),
            StoreError::Stale { expected, current } => write!(
                f,
                "stale deck revision {expected}: the deck '{}' is now revision {}",
                current.meta.name, current.meta.rev
            ),
            StoreError::Refused { problems } => {
                write!(f, "the deck cannot be marked ready: {}", problems.join("; "))
            }
            StoreError::Corrupt { path, message } => {
                write!(f, "deck store {}: {message}", path.display())
            }
            StoreError::Io(message) => f.write_str(message),
            StoreError::TooLarge { cards } => {
                write!(f, "a deck cannot hold more than {MAX_CARDS} cards (got {cards})")
            }
            StoreError::OpConflict { op } => {
                write!(f, "operation {op} was already used with a different request")
            }
        }
    }
}

impl std::error::Error for StoreError {}

/// A complete write intent.  Written durably before either file is replaced; replayed under the
/// lock by the next read or write if a crash left it behind.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Journal {
    Save { id: String, entry: EntryMeta, content: String },
    Delete { id: String, trash: String },
}

fn io_error(path: &Path, e: impl std::fmt::Display) -> StoreError {
    StoreError::Io(format!("{}: {e}", path.display()))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), StoreError> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| io_error(dir, e))?;
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let tmp = dir.join(format!(".{name}.tmp-{}", nonce()));
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)
            .map_err(|e| io_error(&tmp, e))?;
        file.write_all(bytes).map_err(|e| io_error(&tmp, e))?;
        file.sync_all().map_err(|e| io_error(&tmp, e))?;
        drop(file);
        std::fs::rename(&tmp, path).map_err(|e| io_error(path, e))?;
        // Best effort: some filesystems refuse to open a directory for sync; the file sync above
        // already makes the bytes durable before the rename is visible.
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn lock_registry() -> &'static Mutex<BTreeMap<PathBuf, &'static Mutex<()>>> {
    static REGISTRY: Mutex<BTreeMap<PathBuf, &'static Mutex<()>>> = Mutex::new(BTreeMap::new());
    &REGISTRY
}

/// One process-wide mutex per store directory plus the exclusive file lock.  Dropping releases the
/// OS lock before the in-process mutex.
struct Held {
    file: File,
    _guard: MutexGuard<'static, ()>,
}

impl Drop for Held {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// The saved-deck store rooted at one `decks/user` directory.
#[derive(Clone, Debug)]
pub struct DeckStore {
    dir: PathBuf,
}

impl DeckStore {
    /// No I/O: lock acquisition, journal recovery and directory creation happen on first use.
    pub fn at(dir: &Path) -> DeckStore {
        DeckStore { dir: dir.to_path_buf() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn index_path(&self) -> PathBuf {
        self.dir.join(INDEX_FILE)
    }

    fn journal_path(&self) -> PathBuf {
        self.dir.join(JOURNAL_FILE)
    }

    fn content_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.ydk"))
    }

    fn acquire(&self) -> Result<Held, StoreError> {
        std::fs::create_dir_all(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        let local: &'static Mutex<()> = {
            let mut reg = lock_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.entry(self.dir.clone())
                .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
        };
        let guard = local.lock().unwrap_or_else(|e| e.into_inner());
        let path = self.dir.join(LOCK_FILE);
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| io_error(&path, e))?;
        file.lock().map_err(|e| io_error(&path, e))?;
        Ok(Held { file, _guard: guard })
    }

    fn load_index(&self) -> Result<BTreeMap<String, EntryMeta>, StoreError> {
        let path = self.index_path();
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| StoreError::Corrupt {
                path: path.clone(),
                message: format!(
                    "index.json is not valid JSON ({e}); restore it from .trash or fix the file"
                ),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(StoreError::Corrupt { path, message: format!("cannot read index.json: {e}") }),
        }
    }

    fn save_index(&self, index: &BTreeMap<String, EntryMeta>) -> Result<(), StoreError> {
        let text = serde_json::to_vec_pretty(index).map_err(|e| StoreError::Io(e.to_string()))?;
        write_atomic(&self.index_path(), &text)
    }

    fn write_journal(&self, journal: &Journal) -> Result<(), StoreError> {
        let text = serde_json::to_vec(journal).map_err(|e| StoreError::Io(e.to_string()))?;
        write_atomic(&self.journal_path(), &text)
    }

    fn clear_journal(&self) -> Result<(), StoreError> {
        match std::fs::remove_file(self.journal_path()) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(io_error(&self.journal_path(), e)),
        }
    }

    fn apply_save(
        &self,
        index: &mut BTreeMap<String, EntryMeta>,
        id: &str,
        entry: &EntryMeta,
        content: &str,
    ) -> Result<(), StoreError> {
        write_atomic(&self.content_path(id), content.as_bytes())?;
        index.insert(id.to_string(), entry.clone());
        self.save_index(index)
    }

    fn apply_delete(
        &self,
        index: &mut BTreeMap<String, EntryMeta>,
        id: &str,
        trash: &Path,
    ) -> Result<(), StoreError> {
        let source = self.content_path(id);
        if source.is_file() {
            if let Some(parent) = trash.parent() {
                std::fs::create_dir_all(parent).map_err(|e| io_error(parent, e))?;
            }
            std::fs::rename(&source, trash).map_err(|e| io_error(&source, e))?;
        } else if !trash.is_file() {
            return Err(StoreError::Corrupt {
                path: source,
                message: "the deck file and its journaled trash copy are both missing".to_string(),
            });
        }
        index.remove(id);
        self.save_index(index)
    }

    fn recover(&self, index: &mut BTreeMap<String, EntryMeta>) -> Result<(), StoreError> {
        let path = self.journal_path();
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(StoreError::Corrupt { path, message: format!("cannot read the journal: {e}") }),
        };
        let journal: Journal = serde_json::from_str(&text).map_err(|e| StoreError::Corrupt {
            path: path.clone(),
            message: format!("the write journal is not valid JSON ({e}); the last write may be incomplete"),
        })?;
        let id = match &journal {
            Journal::Save { id, .. } | Journal::Delete { id, .. } => id,
        };
        if !valid_id(id) {
            return Err(StoreError::Corrupt {
                path,
                message: format!("the write journal names an invalid deck id {id:?}"),
            });
        }
        match &journal {
            Journal::Save { id, entry, content } => self.apply_save(index, id, entry, content)?,
            Journal::Delete { id, trash } => self.apply_delete(index, id, Path::new(trash))?,
        }
        self.clear_journal()
    }

    fn recovered_index(&self) -> Result<BTreeMap<String, EntryMeta>, StoreError> {
        let mut index = self.load_index()?;
        self.recover(&mut index)?;
        Ok(index)
    }

    fn read_record(&self, id: &str, meta: EntryMeta) -> Result<Record, StoreError> {
        let path = self.content_path(id);
        let text = std::fs::read_to_string(&path).map_err(|e| StoreError::Corrupt {
            path: path.clone(),
            message: format!("cannot read the deck file: {e}"),
        })?;
        let deck = parse_ydk(&text).deck;
        Ok(Record { id: id.to_string(), meta, deck, text })
    }

    fn unindexed_meta(&self, id: &str) -> EntryMeta {
        let path = self.content_path(id);
        let updated = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .map(system_time_iso)
            .unwrap_or_default();
        EntryMeta {
            name: pretty_deck_name(id),
            updated,
            cover: None,
            rev: 0,
            state: State::Ready,
            banlist_id: default_banlist_id(),
            op: None,
            ops: Vec::new(),
            sources: Vec::new(),
        }
    }

    /// A record by id, indexed or not.  `None` when there is no such id.
    fn lookup_id(
        &self,
        index: &BTreeMap<String, EntryMeta>,
        id: &str,
    ) -> Result<Option<Record>, StoreError> {
        if !valid_id(id) {
            return Ok(None);
        }
        if self.content_path(id).is_file() {
            let meta = index.get(id).cloned().unwrap_or_else(|| self.unindexed_meta(id));
            return self.read_record(id, meta).map(Some);
        }
        if index.contains_key(id) {
            let path = self.content_path(id);
            return Err(StoreError::Corrupt {
                path: path.clone(),
                message: format!(
                    "index.json lists deck {id:?} but {} does not exist; restore it from .trash",
                    path.display()
                ),
            });
        }
        Ok(None)
    }

    fn list_with(&self, index: &BTreeMap<String, EntryMeta>) -> Result<Vec<Record>, StoreError> {
        let mut out = Vec::new();
        for (id, meta) in index {
            if !valid_id(id) {
                return Err(StoreError::Corrupt {
                    path: self.index_path(),
                    message: format!("index.json has a key that is not a deck id: {id:?}"),
                });
            }
            let path = self.content_path(id);
            if !path.is_file() {
                return Err(StoreError::Corrupt {
                    path: path.clone(),
                    message: format!(
                        "index.json lists deck {id:?} but {} does not exist; restore it from .trash",
                        path.display()
                    ),
                });
            }
            out.push(self.read_record(id, meta.clone())?);
        }
        let read_dir = std::fs::read_dir(&self.dir).map_err(|e| io_error(&self.dir, e))?;
        let mut extra: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("ydk"))
            .collect();
        extra.sort();
        for path in extra {
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if index.contains_key(stem) {
                continue;
            }
            if !valid_id(stem) {
                return Err(StoreError::Corrupt {
                    path: path.clone(),
                    message: "the file name is not a deck id; rename the file to a plain id".to_string(),
                });
            }
            let meta = self.unindexed_meta(stem);
            out.push(self.read_record(stem, meta)?);
        }
        out.sort_by(|a, b| {
            b.meta
                .updated
                .cmp(&a.meta.updated)
                .then_with(|| a.meta.name.cmp(&b.meta.name))
                .then_with(|| a.id.cmp(&b.id))
        });
        Ok(out)
    }

    /// Every saved deck, newest first.  A missing index is fine; a malformed index or an unreadable
    /// indexed file is an error, never a silent drop.
    pub fn list(&self) -> Result<Vec<Record>, StoreError> {
        let _held = self.acquire()?;
        let index = self.recovered_index()?;
        self.list_with(&index)
    }

    /// A deck by id, indexed or unindexed.  A listed `.ydk` without an index entry opens by id.
    pub fn get(&self, id: &str) -> Result<Record, StoreError> {
        let _held = self.acquire()?;
        let index = self.recovered_index()?;
        self.lookup_id(&index, id)?.ok_or_else(|| StoreError::NotFound { key: id.to_string() })
    }

    /// The plan's one resolver: id first (indexed or not), then a unique case-insensitive name.
    pub fn resolve(&self, key: &str) -> Result<Record, StoreError> {
        let key = key.trim();
        if key.is_empty() {
            return Err(StoreError::NotFound { key: key.to_string() });
        }
        let _held = self.acquire()?;
        let index = self.recovered_index()?;
        if let Some(record) = self.lookup_id(&index, key)? {
            return Ok(record);
        }
        let all = self.list_with(&index)?;
        let found: Vec<&Record> = all
            .iter()
            .filter(|r| r.meta.name.trim().eq_ignore_ascii_case(key))
            .collect();
        match found[..] {
            [record] => Ok(record.clone()),
            [] => Err(StoreError::NotFound { key: key.to_string() }),
            _ => {
                let mut ids: Vec<String> = found.iter().map(|r| r.id.clone()).collect();
                ids.sort();
                Err(StoreError::Ambiguous { name: key.to_string(), ids })
            }
        }
    }

    fn check_size(deck: &Deck) -> Result<(), StoreError> {
        if deck.total() > MAX_CARDS {
            return Err(StoreError::TooLarge { cards: deck.total() });
        }
        Ok(())
    }

    fn find_op(
        &self,
        index: &BTreeMap<String, EntryMeta>,
        op: &str,
        fingerprint: &str,
    ) -> Result<Option<Record>, StoreError> {
        for (id, meta) in index {
            let Some(stored) = remembered(meta, op) else { continue };
            if stored.fingerprint != fingerprint {
                return Err(StoreError::OpConflict { op: op.to_string() });
            }
            return self.lookup_id(index, id);
        }
        Ok(None)
    }

    /// The operation `op`, if this store already applied it.  A retry uses this instead of
    /// re-applying: the returned record is the deck as it stands now, which may be newer than the
    /// revision the operation produced.
    pub fn applied(&self, op: &str) -> Result<Option<AppliedOp>, StoreError> {
        let _held = self.acquire()?;
        let index = self.recovered_index()?;
        for (id, meta) in &index {
            let Some(stored) = remembered(meta, op) else { continue };
            let Some(record) = self.lookup_id(&index, id)? else { continue };
            return Ok(Some(AppliedOp { deck: id.clone(), op: stored.clone(), record }));
        }
        Ok(None)
    }

    fn new_id(&self, name: &str, index: &BTreeMap<String, EntryMeta>) -> String {
        let base = slug(name);
        loop {
            let id = format!("{base}-{}", random_hex(3));
            if !index.contains_key(&id) && !self.content_path(&id).exists() {
                return id;
            }
        }
    }

    /// Create a new Draft.  `op` makes a retried create return the same deck.
    pub fn create(
        &self,
        name: &str,
        deck: &Deck,
        cover: Option<u32>,
        op: Option<&str>,
    ) -> Result<Record, StoreError> {
        self.create_in(name, deck, cover, State::Draft, op)
    }

    /// Create a deck in an explicit initial state.  Shipped starters use this to be Ready; every
    /// user-visible create (New deck, import, Ask save) goes through [`DeckStore::create`].
    pub fn create_in(
        &self,
        name: &str,
        deck: &Deck,
        cover: Option<u32>,
        state: State,
        op: Option<&str>,
    ) -> Result<Record, StoreError> {
        self.create_with_sources(name, deck, cover, state, &[], op)
    }

    /// Create a deck with typed import provenance.  The source list is part of the operation
    /// fingerprint, so a retried live import replays the same record; an ordinary create supplies
    /// no sources and keeps the old behaviour.
    pub fn create_with_sources(
        &self,
        name: &str,
        deck: &Deck,
        cover: Option<u32>,
        state: State,
        sources: &[DeckSource],
        op: Option<&str>,
    ) -> Result<Record, StoreError> {
        self.create_record(name, deck, cover, state, sources, op, None)
    }

    pub fn create_with_banlist(
        &self,
        name: &str,
        deck: &Deck,
        cover: Option<u32>,
        banlist_id: &str,
    ) -> Result<Record, StoreError> {
        self.create_record(name, deck, cover, State::Draft, &[], None, Some(banlist_id))
    }

    #[allow(clippy::too_many_arguments)]
    fn create_record(
        &self,
        name: &str,
        deck: &Deck,
        cover: Option<u32>,
        state: State,
        sources: &[DeckSource],
        op: Option<&str>,
        banlist_id: Option<&str>,
    ) -> Result<Record, StoreError> {
        let _held = self.acquire()?;
        let mut index = self.recovered_index()?;
        Self::check_size(deck)?;
        let name = clean_name(name);
        let cover = cover.filter(|c| deck.main.contains(c) || deck.extra.contains(c));
        let fingerprint = digest(&json!({
            "kind": "create",
            "name": name,
            "main": &deck.main,
            "extra": &deck.extra,
            "side": &deck.side,
            "cover": cover,
            "state": state,
            "sources": sources,
        }));
        if let Some(op) = op
            && let Some(record) = self.find_op(&index, op, &fingerprint)?
        {
            return Ok(record);
        }
        let id = self.new_id(&name, &index);
        let mut meta = EntryMeta {
            name,
            updated: now_iso(),
            cover,
            rev: 1,
            state,
            op: None,
            ops: Vec::new(),
            sources: sources.to_vec(),
            banlist_id: banlist_id.map(str::to_string).unwrap_or_else(default_banlist_id),
        };
        if let Some(op) = op {
            remember(&mut meta, OpRecord { id: op.to_string(), fingerprint, rev: 1 });
        }
        let content = to_ydk(deck);
        let journal = Journal::Save { id: id.clone(), entry: meta.clone(), content: content.clone() };
        self.write_journal(&journal)?;
        self.apply_save(&mut index, &id, &meta, &content)?;
        self.clear_journal()?;
        Ok(Record { id, meta, deck: deck.clone(), text: content })
    }

    /// Update an existing deck with compare-and-swap.  `name` is kept when `None`; `cover` decides
    /// the cover explicitly.  A Ready deck stays Ready when the injected structural check still
    /// passes and drops to Draft when it does not, so an autosave of incomplete work is accepted.
    /// The fingerprint recorded with `op` covers the mutation (name, list, cover), not the base
    /// revision: a retried mutation replays even when the deck has moved on since.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &self,
        id: &str,
        base_rev: u64,
        name: Option<&str>,
        deck: &Deck,
        cover: Cover,
        op: Option<&str>,
        check: &dyn Fn(&Deck) -> Result<(), Vec<String>>,
    ) -> Result<Record, StoreError> {
        self.update_with_banlist(id, base_rev, name, deck, cover, op, check, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update_with_banlist(
        &self,
        id: &str,
        base_rev: u64,
        name: Option<&str>,
        deck: &Deck,
        cover: Cover,
        op: Option<&str>,
        check: &dyn Fn(&Deck) -> Result<(), Vec<String>>,
        banlist_id: Option<&str>,
    ) -> Result<Record, StoreError> {
        let _held = self.acquire()?;
        let mut index = self.recovered_index()?;
        Self::check_size(deck)?;
        let current = self
            .lookup_id(&index, id)?
            .ok_or_else(|| StoreError::NotFound { key: id.to_string() })?;
        let mut change = json!({
            "kind": "update",
            "id": id,
            "name": name,
            "main": &deck.main,
            "extra": &deck.extra,
            "side": &deck.side,
            "cover": match cover { Cover::Keep => json!("keep"), Cover::Clear => json!("clear"), Cover::Set(c) => json!(c) },
        });
        if let Some(banlist_id) = banlist_id {
            change["banlist_id"] = json!(banlist_id);
        }
        let fingerprint = digest(&change);
        if let Some(op) = op
            && let Some(prev) = remembered(&current.meta, op)
        {
            if prev.fingerprint == fingerprint {
                return Ok(current);
            }
            return Err(StoreError::OpConflict { op: op.to_string() });
        }
        if current.meta.rev != base_rev {
            return Err(StoreError::Stale { expected: base_rev, current: Box::new(current) });
        }
        let name = name.map(clean_name).unwrap_or_else(|| current.meta.name.clone());
        let cover = match cover {
            Cover::Keep => current.meta.cover,
            Cover::Clear => None,
            Cover::Set(c) => Some(c),
        };
        let cover = cover.filter(|c| deck.main.contains(c) || deck.extra.contains(c));
        let state = if current.meta.state == State::Ready && check(deck).is_err() {
            State::Draft
        } else {
            current.meta.state
        };
        let rev = current.meta.rev + 1;
        let mut meta = EntryMeta {
            name,
            updated: now_iso(),
            cover,
            rev,
            state,
            op: current.meta.op.clone(),
            ops: current.meta.ops.clone(),
            sources: current.meta.sources.clone(),
            banlist_id: banlist_id.map(str::to_string).unwrap_or_else(|| current.meta.banlist_id.clone()),
        };
        if let Some(op) = op {
            remember(&mut meta, OpRecord { id: op.to_string(), fingerprint, rev });
        }
        let content = to_ydk(deck);
        let journal = Journal::Save { id: id.to_string(), entry: meta.clone(), content: content.clone() };
        self.write_journal(&journal)?;
        self.apply_save(&mut index, id, &meta, &content)?;
        self.clear_journal()?;
        Ok(Record { id: id.to_string(), meta, deck: deck.clone(), text: content })
    }

    /// Mark a deck Draft or Ready.  Ready runs the injected structural check under the lock and
    /// refuses with [`StoreError::Refused`] when it fails; the same state with the same revision is
    /// a no-op success, so a repeated transition is deterministic.
    pub fn set_state(
        &self,
        id: &str,
        base_rev: u64,
        state: State,
        op: Option<&str>,
        check: &dyn Fn(&Deck) -> Result<(), Vec<String>>,
    ) -> Result<Record, StoreError> {
        let _held = self.acquire()?;
        let mut index = self.recovered_index()?;
        let current = self
            .lookup_id(&index, id)?
            .ok_or_else(|| StoreError::NotFound { key: id.to_string() })?;
        let fingerprint = digest(&json!({
            "kind": "state",
            "id": id,
            "state": state,
        }));
        if let Some(op) = op
            && let Some(prev) = remembered(&current.meta, op)
        {
            if prev.fingerprint == fingerprint {
                return Ok(current);
            }
            return Err(StoreError::OpConflict { op: op.to_string() });
        }
        if current.meta.rev != base_rev {
            return Err(StoreError::Stale { expected: base_rev, current: Box::new(current) });
        }
        if current.meta.state == state {
            return Ok(current);
        }
        if state == State::Ready {
            check(&current.deck).map_err(|problems| StoreError::Refused { problems })?;
        }
        let rev = current.meta.rev + 1;
        let mut meta = EntryMeta {
            name: current.meta.name.clone(),
            updated: now_iso(),
            cover: current.meta.cover,
            rev,
            state,
            op: current.meta.op.clone(),
            ops: current.meta.ops.clone(),
            sources: current.meta.sources.clone(),
            banlist_id: current.meta.banlist_id.clone(),
        };
        if let Some(op) = op {
            remember(&mut meta, OpRecord { id: op.to_string(), fingerprint, rev });
        }
        // The list did not change: commit the exact bytes that were already there, never a
        // re-serialisation that could alter Ask's source hash.
        let journal =
            Journal::Save { id: id.to_string(), entry: meta.clone(), content: current.text.clone() };
        self.write_journal(&journal)?;
        self.apply_save(&mut index, id, &meta, &current.text)?;
        self.clear_journal()?;
        Ok(Record { id: id.to_string(), meta, deck: current.deck, text: current.text })
    }

    /// Delete with compare-and-swap.  The file moves to `.trash/`; an interrupted delete is finished
    /// by the journal.
    pub fn delete(&self, id: &str, base_rev: u64) -> Result<(), StoreError> {
        let _held = self.acquire()?;
        let mut index = self.recovered_index()?;
        let current = self
            .lookup_id(&index, id)?
            .ok_or_else(|| StoreError::NotFound { key: id.to_string() })?;
        if current.meta.rev != base_rev {
            return Err(StoreError::Stale { expected: base_rev, current: Box::new(current) });
        }
        let trash = self
            .dir
            .join(".trash")
            .join(format!("{id}.{}.ydk", chrono::Local::now().format("%Y%m%d%H%M%S")));
        let journal = Journal::Delete { id: id.to_string(), trash: trash.to_string_lossy().into_owned() };
        self.write_journal(&journal)?;
        self.apply_delete(&mut index, id, &trash)?;
        self.clear_journal()
    }

    /// The exact `.ydk` text a record carries; never a second file read.
    pub fn text<'a>(&self, record: &'a Record) -> &'a str {
        &record.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    fn temp_root(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dl-deckstore-{tag}-{}-{}",
            std::process::id(),
            random_hex(4)
        ))
    }

    fn deck(main: Vec<u32>, extra: Vec<u32>, side: Vec<u32>) -> Deck {
        Deck { main, extra, side }
    }

    fn valid(_: &Deck) -> Result<(), Vec<String>> {
        Ok(())
    }

    fn invalid(_: &Deck) -> Result<(), Vec<String>> {
        Err(vec!["Main 1/40 · 39 more".to_string()])
    }

    fn store(tag: &str) -> (PathBuf, DeckStore) {
        let root = temp_root(tag);
        let dir = root.join("decks/user");
        std::fs::create_dir_all(&dir).unwrap();
        let store = DeckStore::at(&dir);
        (root, store)
    }

    #[test]
    fn legacy_entries_read_ready_and_loose_ydk_bytes_survive() {
        let (root, store) = store("legacy");
        // An index written by the old code: no rev/state/copies fields.
        std::fs::write(
            store.index_path(),
            r#"{"old-deck":{"name":"Old Deck","updated":"2026-01-02T03:04:05","cover":2}}"#,
        )
        .unwrap();
        // A loose file: comments, a junk line, a zero, and non-canonical order.
        let loose = "#name My Loose Deck\n#main\n002\nabc\n1\n2\n#extra\n#extra\n10\n!side\n0\n20\n";
        std::fs::write(store.content_path("old-deck"), loose).unwrap();
        let record = store.get("old-deck").unwrap();
        assert_eq!(record.meta.state, State::Ready);
        assert_eq!(record.meta.rev, 0);
        assert_eq!(record.deck, deck(vec![2, 1, 2], vec![10], vec![20]));
        assert_eq!(record.text, loose, "Ask's source hash needs the exact bytes");

        // A .ydk with no index entry opens by id and is listed as Ready at rev 0.
        std::fs::write(store.content_path("blue-eyes"), "#main\n89631139\n").unwrap();
        let loose_record = store.get("blue-eyes").unwrap();
        assert_eq!(loose_record.meta.name, "Blue Eyes");
        assert_eq!(loose_record.meta.state, State::Ready);
        assert_eq!(loose_record.meta.rev, 0);
        let all = store.list().unwrap();
        assert_eq!(all.len(), 2);

        // Reading a legacy store rewrites nothing.
        let before = std::fs::read(store.index_path()).unwrap();
        let _ = store.list().unwrap();
        assert_eq!(std::fs::read(store.index_path()).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn banlist_selection_is_revisioned_and_survives_other_edits() {
        let (root, store) = store("banlist-selection");
        let cards = deck(vec![7], vec![], vec![]);
        let created = store.create("Deck", &cards, None, None).unwrap();
        assert_eq!(created.meta.banlist_id, "tcg");
        let id = &created.id;
        let picked = store.update_with_banlist(
            id, created.meta.rev, None, &cards, Cover::Keep, Some("pick-goat"), &valid, Some("goat"),
        ).unwrap();
        assert_eq!(picked.meta.rev, created.meta.rev + 1);
        assert_eq!(picked.meta.banlist_id, "goat");
        assert!(matches!(
            store.update_with_banlist(id, created.meta.rev, None, &cards, Cover::Keep, None, &valid, Some("ocg")),
            Err(StoreError::Stale { .. })
        ));
        assert!(matches!(
            store.update_with_banlist(id, created.meta.rev, None, &cards, Cover::Keep, Some("pick-goat"), &valid, Some("ocg")),
            Err(StoreError::OpConflict { .. })
        ));
        let edited = store.update(id, picked.meta.rev, Some("Renamed"), &cards, Cover::Keep, None, &valid).unwrap();
        store.set_state(id, edited.meta.rev, State::Ready, None, &valid).unwrap();
        assert_eq!(DeckStore::at(store.dir()).get(id).unwrap().meta.banlist_id, "goat");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_index_is_an_empty_store() {
        let (root, store) = store("missing-index");
        assert!(store.list().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn malformed_index_is_loud_in_list_and_get() {
        let (root, store) = store("bad-index");
        std::fs::write(store.index_path(), r#"{"truncated"#).unwrap();
        let err = store.list().unwrap_err();
        assert!(matches!(err, StoreError::Corrupt { .. }), "{err}");
        assert!(err.to_string().contains("index.json"), "{err}");
        assert!(store.get("anything").is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unreadable_referenced_records_are_loud_in_list_and_get() {
        let (root, store) = store("unreadable");
        let created = store.create("Vanishing", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        std::fs::remove_file(store.content_path(&created.id)).unwrap();
        let err = store.list().unwrap_err();
        assert!(matches!(err, StoreError::Corrupt { .. }), "{err}");
        assert!(err.to_string().contains(&created.id), "{err}");
        assert!(matches!(store.get(&created.id), Err(StoreError::Corrupt { .. })));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn create_keeps_a_stable_id_and_unknown_updates_do_not_resurrect() {
        let (root, store) = store("ids");
        let first = store.create("My Deck", &deck(vec![1, 2, 3], vec![], vec![]), None, None).unwrap();
        assert!(first.id.starts_with("my-deck-"));
        assert_eq!(first.meta.state, State::Draft);
        assert_eq!(first.meta.rev, 1);

        let updated = store
            .update(
                &first.id,
                1,
                Some("Renamed"),
                &deck(vec![1, 2, 3, 4], vec![], vec![]),
                Cover::Keep,
                None,
                &valid,
            )
            .unwrap();
        assert_eq!(updated.id, first.id);
        assert_eq!(updated.meta.name, "Renamed");
        assert_eq!(updated.meta.rev, 2);

        let unknown = "no-such-deck-ab12";
        assert!(matches!(
            store.update(unknown, 1, None, &deck(vec![1], vec![], vec![]), Cover::Keep, None, &valid),
            Err(StoreError::NotFound { .. })
        ));
        assert!(matches!(store.delete(unknown, 1), Err(StoreError::NotFound { .. })));
        assert!(!store.content_path(unknown).exists(), "no file was created");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn stale_cas_returns_the_current_record_and_leaves_bytes_alone() {
        let (root, store) = store("stale");
        let created = store.create("Deck", &deck(vec![1, 2], vec![], vec![]), None, None).unwrap();
        let path = store.content_path(&created.id);
        let winner = store
            .update(&created.id, 1, None, &deck(vec![1, 2, 3], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();

        let err = store
            .update(&created.id, 1, None, &deck(vec![9, 9], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap_err();
        match err {
            StoreError::Stale { expected, current } => {
                assert_eq!(expected, 1);
                assert_eq!(current.meta.rev, winner.meta.rev);
                assert_eq!(current.deck, winner.deck);
            }
            other => panic!("wanted Stale, got {other:?}"),
        }
        assert_eq!(std::fs::read(&path).unwrap(), bytes, "the loser wrote nothing");

        // A stale state transition and a stale delete behave the same.
        assert!(matches!(
            store.set_state(&created.id, 1, State::Ready, None, &valid),
            Err(StoreError::Stale { .. })
        ));
        assert!(matches!(store.delete(&created.id, 1), Err(StoreError::Stale { .. })));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn retried_operations_replay_and_reused_keys_reject() {
        let (root, store) = store("ops");
        let list = deck(vec![1, 2], vec![], vec![]);
        let first = store.create("Toon", &list, None, Some("op-create-1")).unwrap();
        let again = store.create("Toon", &list, None, Some("op-create-1")).unwrap();
        assert_eq!(again.id, first.id, "a retried create returns the same deck");
        assert_eq!(again.meta.rev, first.meta.rev);
        assert_eq!(store.list().unwrap().len(), 1);

        let conflict = store.create("Toon", &deck(vec![1, 2, 3], vec![], vec![]), None, Some("op-create-1"));
        assert!(matches!(conflict, Err(StoreError::OpConflict { .. })));

        // Update replay with the same operation id and the same request returns the winner.
        let updated = store
            .update(&first.id, 1, Some("Toon"), &deck(vec![1, 2, 3], vec![], vec![]), Cover::Keep, Some("op-update-1"), &valid)
            .unwrap();
        let replay = store
            .update(&first.id, 1, Some("Toon"), &deck(vec![1, 2, 3], vec![], vec![]), Cover::Keep, Some("op-update-1"), &valid)
            .unwrap();
        assert_eq!(replay.meta.rev, updated.meta.rev);
        assert_eq!(store.list().unwrap().len(), 1);
        let changed = store
            .update(&first.id, updated.meta.rev, Some("Other"), &deck(vec![1, 2, 3], vec![], vec![]), Cover::Keep, Some("op-update-1"), &valid);
        assert!(matches!(changed, Err(StoreError::OpConflict { .. })));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interrupted_save_is_finished_on_next_read() {
        let (root, store) = store("recover-save");
        let created = store.create("Deck", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        let next = EntryMeta {
            name: "Recovered".to_string(),
            banlist_id: default_banlist_id(),
            updated: "2030-01-01T00:00:00".to_string(),
            cover: None,
            rev: 2,
            state: State::Draft,
            op: None,
            ops: Vec::new(),
            sources: Vec::new(),
        };
        let content = to_ydk(&deck(vec![7, 8], vec![], vec![]));
        store
            .write_journal(&Journal::Save {
                id: created.id.clone(),
                entry: next.clone(),
                content: content.clone(),
            })
            .unwrap();
        // Boundary 1: only the intent exists.
        let recovered = store.get(&created.id).unwrap();
        assert_eq!(recovered.meta.rev, 2);
        assert_eq!(recovered.deck, deck(vec![7, 8], vec![], vec![]));
        assert!(!store.journal_path().exists());

        // Boundary 2: intent + the new .ydk, no index write.
        let next = EntryMeta { rev: 3, updated: "2030-01-02T00:00:00".to_string(), ..next };
        let content = to_ydk(&deck(vec![9], vec![], vec![]));
        store
            .write_journal(&Journal::Save {
                id: created.id.clone(),
                entry: next.clone(),
                content: content.clone(),
            })
            .unwrap();
        std::fs::write(store.content_path(&created.id), &content).unwrap();
        let recovered = store.get(&created.id).unwrap();
        assert_eq!(recovered.meta.rev, 3);
        assert_eq!(recovered.deck, deck(vec![9], vec![], vec![]));

        // Boundary 3: everything written, the journal was not removed.
        let next = EntryMeta { rev: 4, updated: "2030-01-03T00:00:00".to_string(), ..next };
        let content = to_ydk(&deck(vec![10], vec![], vec![]));
        store
            .write_journal(&Journal::Save {
                id: created.id.clone(),
                entry: next.clone(),
                content: content.clone(),
            })
            .unwrap();
        std::fs::write(store.content_path(&created.id), &content).unwrap();
        let mut index: BTreeMap<String, EntryMeta> =
            serde_json::from_slice(&std::fs::read(store.index_path()).unwrap()).unwrap();
        index.insert(created.id.clone(), next.clone());
        store.save_index(&index).unwrap();
        assert_eq!(store.get(&created.id).unwrap().meta.rev, 4);
        assert!(!store.journal_path().exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn interrupted_delete_is_finished_on_next_read() {
        let (root, store) = store("recover-delete");
        let created = store.create("Gone", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        let trash = store.dir().join(".trash").join("gone.1.ydk");
        store
            .write_journal(&Journal::Delete {
                id: created.id.clone(),
                trash: trash.to_string_lossy().into_owned(),
            })
            .unwrap();
        // Boundary: the file moved to trash, the index still lists it.
        std::fs::create_dir_all(trash.parent().unwrap()).unwrap();
        std::fs::rename(store.content_path(&created.id), &trash).unwrap();
        assert!(store.list().unwrap().is_empty());
        assert!(trash.is_file(), "the trash copy survives");
        assert!(!store.journal_path().exists());

        // A delete whose index commit landed but whose journal was not removed.
        let created = store.create("Gone too", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        let trash = store.dir().join(".trash").join("gone-too.2.ydk");
        store
            .write_journal(&Journal::Delete {
                id: created.id.clone(),
                trash: trash.to_string_lossy().into_owned(),
            })
            .unwrap();
        std::fs::create_dir_all(trash.parent().unwrap()).unwrap();
        std::fs::rename(store.content_path(&created.id), &trash).unwrap();
        let mut index: BTreeMap<String, EntryMeta> =
            serde_json::from_slice(&std::fs::read(store.index_path()).unwrap()).unwrap();
        index.remove(&created.id);
        store.save_index(&index).unwrap();
        assert!(store.list().unwrap().is_empty());
        assert!(!store.journal_path().exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cover_is_preserved_on_partial_edits_and_dropped_with_its_card() {
        let (root, store) = store("cover");
        let created = store.create("Cover", &deck(vec![1, 2], vec![9], vec![]), Some(2), None).unwrap();
        assert_eq!(created.meta.cover, Some(2));

        let kept = store
            .update(&created.id, 1, None, &deck(vec![1, 2, 3], vec![9], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        assert_eq!(kept.meta.cover, Some(2), "an omitted cover is kept");
        assert_eq!(kept.meta.name, "Cover", "an omitted name is kept");

        let removed = store
            .update(&created.id, 2, None, &deck(vec![1, 3], vec![9], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        assert_eq!(removed.meta.cover, None, "the cover card left the deck");
        assert_eq!(kept.meta.name, removed.meta.name);

        let set = store
            .update(&created.id, 3, None, &deck(vec![1, 3], vec![9], vec![]), Cover::Set(9), None, &valid)
            .unwrap();
        assert_eq!(set.meta.cover, Some(9));
        let cleared = store
            .update(&created.id, 4, None, &deck(vec![1, 3], vec![9], vec![]), Cover::Clear, None, &valid)
            .unwrap();
        assert_eq!(cleared.meta.cover, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ready_transition_checks_and_updates_demote_on_failure() {
        let (root, store) = store("ready");
        let created = store.create("Ready?", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        assert_eq!(created.meta.state, State::Draft);

        // A failed Ready check refuses and writes nothing.
        let err = store.set_state(&created.id, 1, State::Ready, None, &invalid).unwrap_err();
        assert!(matches!(err, StoreError::Refused { .. }));
        assert_eq!(store.get(&created.id).unwrap().meta.state, State::Draft);
        assert_eq!(store.get(&created.id).unwrap().meta.rev, 1);

        let ready = store.set_state(&created.id, 1, State::Ready, None, &valid).unwrap();
        assert_eq!(ready.meta.state, State::Ready);
        assert_eq!(ready.meta.rev, 2);
        let noop = store.set_state(&created.id, 2, State::Ready, None, &valid).unwrap();
        assert_eq!(noop.meta.rev, 2, "the same state at the same revision is a no-op");

        // A Ready deck keeps Ready on an edit that passes and drops to Draft on one that fails.
        let still = store
            .update(&created.id, 2, None, &deck(vec![1, 2], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        assert_eq!(still.meta.state, State::Ready);
        let demoted = store
            .update(&created.id, 3, None, &deck(vec![1], vec![], vec![]), Cover::Keep, None, &invalid)
            .unwrap();
        assert_eq!(demoted.meta.state, State::Draft);
        assert_eq!(demoted.meta.rev, 4);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn two_writers_do_not_lose_entries_and_cas_has_one_winner() {
        let (root, store) = store("writers");
        let first = store.create("Shared", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        let store = Arc::new(store);
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for t in 0..8 {
            let store = store.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..10 {
                    let d = deck(vec![t * 100 + i + 1], vec![], vec![]);
                    store.create(&format!("Deck {t}-{i}"), &d, None, None).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let all = store.list().unwrap();
        assert_eq!(all.len(), 81, "80 created plus the first deck");
        let index: BTreeMap<String, EntryMeta> =
            serde_json::from_slice(&std::fs::read(store.index_path()).unwrap()).unwrap();
        assert_eq!(index.len(), 81);

        // Two writers with the same base revision: exactly one wins, the loser gets Stale.
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for t in 0..2 {
            let store = store.clone();
            let barrier = barrier.clone();
            let id = first.id.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                store.update(&id, 1, None, &deck(vec![t + 50], vec![], vec![]), Cover::Keep, None, &valid)
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let ok = results.iter().filter(|r| r.is_ok()).count();
        let stale = results.iter().filter(|r| matches!(r, Err(StoreError::Stale { .. }))).count();
        assert_eq!((ok, stale), (1, 1), "{results:?}");
        let winner = store.get(&first.id).unwrap();
        assert_eq!(winner.meta.rev, 2);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn two_store_instances_on_one_directory_serialize_by_the_os_lock() {
        // A different textual path (`/x` vs `/x/.`) reaches the same directory but not the same
        // in-process mutex key, so this writes through the OS `.lock` file like a second process.
        let (root, store) = store("instances");
        let other = DeckStore::at(&store.dir().join("."));
        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for (n, s) in [(0u32, store.clone()), (1, other)] {
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for i in 0..10 {
                    s.create(&format!("Writer {n}-{i}"), &deck(vec![n * 100 + i + 1], vec![], vec![]), None, None)
                        .unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(store.list().unwrap().len(), 20);
        let index: BTreeMap<String, EntryMeta> =
            serde_json::from_slice(&std::fs::read(store.index_path()).unwrap()).unwrap();
        assert_eq!(index.len(), 20);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn size_cap_and_unique_name_resolution() {
        let (root, store) = store("cap");
        let big = Deck { main: (1..=201).collect(), extra: vec![], side: vec![] };
        assert!(matches!(store.create("Big", &big, None, None), Err(StoreError::TooLarge { .. })));

        let a = store.create("Same", &deck(vec![1], vec![], vec![]), None, None).unwrap();
        let b = store.create("Same", &deck(vec![2], vec![], vec![]), None, None).unwrap();
        assert_ne!(a.id, b.id);
        assert!(matches!(store.resolve("same"), Err(StoreError::Ambiguous { .. })));
        assert_eq!(store.resolve(&a.id).unwrap().id, a.id);
        assert!(store.resolve("  Same  ").unwrap_err().to_string().contains("several"));
        let c = store.create("Unique Name", &deck(vec![3], vec![], vec![]), None, None).unwrap();
        assert_eq!(store.resolve("unique name").unwrap().id, c.id);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_retried_create_returns_the_same_deck_after_later_edits() {
        let (root, store) = store("op-create-history");
        let list = deck(vec![1, 2], vec![], vec![]);
        let first = store.create("Toon", &list, None, Some("ask-op-create")).unwrap();
        // Later edits by the editor or another turn: the create's operation must stay remembered.
        store
            .update(&first.id, 1, Some("Toon table"), &deck(vec![1, 2, 3], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        store
            .update(&first.id, 2, None, &deck(vec![1], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        let again = store.create("Toon", &list, None, Some("ask-op-create")).unwrap();
        assert_eq!(again.id, first.id, "the retried create returns the original id");
        assert_eq!(again.meta.rev, 3, "the retry reads the deck as it is now");
        assert_eq!(store.list().unwrap().len(), 1, "a retried create makes no second deck");

        let applied = store.applied("ask-op-create").unwrap().expect("the operation is remembered");
        assert_eq!(applied.deck, first.id);
        assert_eq!(applied.op.rev, 1, "the revision this operation produced");
        assert_eq!(applied.record.meta.rev, 3, "and the record as it stands now");
        assert!(store.applied("no-such-op").unwrap().is_none());

        // The same operation id with a different request is still a loud conflict.
        assert!(matches!(
            store.create("Toon", &deck(vec![9], vec![], vec![]), None, Some("ask-op-create")),
            Err(StoreError::OpConflict { .. })
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_retried_update_is_not_applied_twice_after_a_later_edit() {
        let (root, store) = store("op-update-history");
        let first = store.create("Deck", &deck(vec![1], vec![], vec![]), None, Some("ask-op-create")).unwrap();
        let a = deck(vec![1, 2], vec![], vec![]);
        let b = deck(vec![1, 2, 3], vec![], vec![]);
        let applied = store
            .update(&first.id, 1, Some("Deck"), &a, Cover::Keep, Some("ask-op-update"), &valid)
            .unwrap();
        assert_eq!(applied.meta.rev, 2);
        // A later edit by another writer (the editor, or a later turn) moves the deck on.
        let later = store.update(&first.id, 2, None, &b, Cover::Keep, None, &valid).unwrap();
        assert_eq!(later.meta.rev, 3);
        let bytes = std::fs::read(store.content_path(&first.id)).unwrap();

        // A retry of the same send (same request, old base revision) replays instead of applying
        // the edit a second time.
        let retry = store
            .update(&first.id, 2, Some("Deck"), &a, Cover::Keep, Some("ask-op-update"), &valid)
            .unwrap();
        assert_eq!(retry.meta.rev, 3, "the retry wrote nothing");
        assert_eq!(retry.deck, b, "the current list, not a second application of the edit");
        assert_eq!(std::fs::read(store.content_path(&first.id)).unwrap(), bytes);

        let found = store.applied("ask-op-update").unwrap().unwrap();
        assert_eq!(found.op.rev, 2);
        assert_eq!(found.record.meta.rev, 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_create_operation_survives_a_long_edit_history() {
        let (root, store) = store("op-history-cap");
        let list = deck(vec![1], vec![], vec![]);
        let created = store.create("Long", &list, None, Some("ask-op-create")).unwrap();
        let mut rev = 1;
        for i in 0..(OP_HISTORY + 4) {
            let op = format!("ask-op-{i}");
            let next = store
                .update(&created.id, rev, None, &deck(vec![1, 2 + i as u32], vec![], vec![]), Cover::Keep, Some(&op), &valid)
                .unwrap();
            rev = next.meta.rev;
        }
        let index: BTreeMap<String, EntryMeta> =
            serde_json::from_slice(&std::fs::read(store.index_path()).unwrap()).unwrap();
        let entry = &index[&created.id];
        assert_eq!(entry.ops.len(), OP_HISTORY, "the history is bounded");
        assert_eq!(entry.ops[0].id, "ask-op-create", "the create is never evicted");
        let again = store.create("Long", &list, None, Some("ask-op-create")).unwrap();
        assert_eq!(again.id, created.id);
        assert_eq!(store.list().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn live_sources_round_trip_and_survive_edits() {
        let (root, store) = store("sources");
        let source = DeckSource {
            kind: "live".to_string(),
            provider: "ygoprodeck".to_string(),
            id: "ygoprodeck:746747".to_string(),
            url: "https://ygoprodeck.com/deck/toon-746747".to_string(),
            list_sha256: "a".repeat(64),
            event: Some("Rende WCQ".to_string()),
            event_date: Some("2026-11-01".to_string()),
            placement: Some("Winner".to_string()),
            format: Some("tcg".to_string()),
            fetched_at: Some("2026-11-28T12:00:00Z".to_string()),
        };
        let created = store
            .create_with_sources(
                "Toon",
                &deck(vec![1], vec![], vec![]),
                None,
                State::Draft,
                std::slice::from_ref(&source),
                Some("live-import-1"),
            )
            .unwrap();
        assert_eq!(created.meta.sources, vec![source.clone()]);

        // A new store instance reads the same typed provenance from index.json.
        let reopened = DeckStore::at(store.dir());
        let read = reopened.get(&created.id).unwrap();
        assert_eq!(read.meta.sources, vec![source.clone()]);

        // A later edit preserves the import source.
        let edited = reopened
            .update(&created.id, read.meta.rev, Some("Toon"), &deck(vec![1, 2], vec![], vec![]), Cover::Keep, None, &valid)
            .unwrap();
        assert_eq!(edited.meta.sources, vec![source.clone()]);

        // Replaying the same live import returns the same record; the source is in its fingerprint.
        let again = reopened
            .create_with_sources(
                "Toon",
                &deck(vec![1], vec![], vec![]),
                None,
                State::Draft,
                std::slice::from_ref(&source),
                Some("live-import-1"),
            )
            .unwrap();
        assert_eq!(again.id, created.id);
        assert_eq!(reopened.list().unwrap().len(), 1);

        // Old records simply have no source; a different live list under the same operation id is a conflict.
        let legacy = EntryMeta::default();
        assert!(legacy.sources.is_empty());
        let mut other = source.clone();
        other.list_sha256 = "b".repeat(64);
        assert!(matches!(
            reopened.create_with_sources(
                "Toon",
                &deck(vec![1], vec![], vec![]),
                None,
                State::Draft,
                &[other],
                Some("live-import-1"),
            ),
            Err(StoreError::OpConflict { .. })
        ));
        let _ = std::fs::remove_dir_all(&root);
    }
}
