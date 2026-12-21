//! The server owns the records root for its lifetime. Mutations and reviewed consequences share one guard.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use decklight_storage::policy::*;
use decklight_storage::{journal as format, sha256};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::ask::Fail;
use crate::journal::{self, derive_duel, read_journal, slim};
use crate::record::random_hex;
use crate::server::App;
use decklight_view::msg::{English, Text};

const DEFAULT_REVIEW_BYTES: usize = 4 * 1024 * 1024;
const REVIEW_ITEM_OVERHEAD: usize = 256;
const MIB: u64 = 1024 * 1024;

type Outcome<T> = Result<T, String>;

#[derive(Clone, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    stars: BTreeSet<String>,
    limit_mib: Option<u64>,
    suspended: bool,
    deleting: bool,
    last_report: Option<Value>,
}

impl Settings {
    fn limit(&self) -> Option<u64> {
        if self.suspended { None } else { self.limit_mib.and_then(|limit| limit.checked_mul(MIB)) }
    }
}

pub struct Owner {
    _lock: File,
    inner: Mutex<State>,
    delete_confirm: Mutex<()>,
}

pub(crate) struct State {
    root: PathBuf,
    settings: Settings,
    settings_available: bool,
    generation: u64,
    policy: u64,
    notices: Vec<Value>,
    blocked_logs: BTreeSet<String>,
    index_dirty: bool,
    previews: Reviews<Preview>,
    reports: Reviews<(Action, Value)>,
}

fn notice(key: &'static str) -> Value {
    Fail::from(crate::i18n::storage_text(key)).json()
}

fn expired() -> Fail {
    crate::i18n::storage_text("server.storage.expired").into()
}

fn too_large() -> Fail {
    crate::i18n::storage_text("server.storage.select_fewer").into()
}

fn temp(root: &Path) -> PathBuf {
    root.join(format!(".storage-{}.tmp", random_hex(12)))
}

fn stringify<T>(result: io::Result<T>) -> Outcome<T> {
    result.map_err(|e| e.to_string())
}

impl Owner {
    pub(crate) fn open(requested: &Path) -> Outcome<(Self, PathBuf)> {
        let (root, lock) = decklight_record::lock_root(requested)?;
        let primary = read_settings(&root.join("state.json"));
        let backup = read_settings(&root.join("state.json.bak"));
        let settings_available = primary.is_ok() && backup.is_ok();
        let primary = primary.ok().flatten();
        let backup = backup.ok().flatten();
        let interrupted = primary.as_ref().is_some_and(|s| s.deleting) || backup.as_ref().is_some_and(|s| s.deleting);
        let mut notices = Vec::new();
        let from_backup = primary.is_none() && backup.is_some();
        let mut settings = primary.or_else(|| backup.clone()).unwrap_or_else(|| {
            if settings_available { notices.push(notice("server.storage.reset")); }
            Settings::default()
        });
        if from_backup && settings_available {
            notices.push(notice("server.storage.backup"));
        }
        if !settings_available {
            notices.push(notice("server.storage.state_unavailable"));
        }
        settings.suspended |= from_backup || !settings_available;
        if interrupted {
            notices.push(notice("server.storage.interrupted"));
            settings.deleting = false;
            if settings_available {
                write_settings(&root, "state.json", &settings)?;
                if let Some(mut previous) = backup.filter(|s| s.deleting) {
                    previous.deleting = false;
                    write_settings(&root, "state.json.bak", &previous)?;
                }
            }
        } else if from_backup && settings_available {
            write_settings(&root, "state.json", &settings)?;
        }
        let allowance = review_allowance();
        Ok((Self {
            _lock: lock,
            delete_confirm: Mutex::new(()),
            inner: Mutex::new(State {
                root: root.clone(), settings, settings_available, generation: 0, policy: 0,
                notices, blocked_logs: BTreeSet::new(), index_dirty: true,
                previews: Reviews::new(allowance), reports: Reviews::new(allowance.saturating_mul(2).saturating_add(4096)),
            }),
        }, root))
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|err| err.into_inner())
    }
}

fn review_allowance() -> usize {
    #[cfg(test)]
    if let Some(value) = TEST_REVIEW_BYTES.with(|cell| cell.get()) { return value; }
    DEFAULT_REVIEW_BYTES
}

#[cfg(test)]
thread_local! {
    static STORAGE_FAULTS: std::cell::RefCell<BTreeSet<(&'static str, PathBuf)>> = const {
        std::cell::RefCell::new(BTreeSet::new())
    };
}

pub(crate) fn fault(operation: &'static str, path: &Path) -> io::Result<()> {
    #[cfg(test)]
    if STORAGE_FAULTS.with(|faults| faults.borrow().iter().any(|(op, target)| *op == operation && target == path)) {
        return Err(io::Error::other(format!("injected {operation} failure")));
    }
    let _ = (operation, path);
    Ok(())
}

#[cfg(test)]
thread_local! { static TEST_REVIEW_BYTES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) }; }

fn read_settings(path: &Path) -> io::Result<Option<Settings>> {
    let Some(meta) = regular(path)? else { return Ok(None); };
    if meta.len() > 16 * MIB { return Ok(None); }
    let bytes = fs::read(path)?;
    Ok(serde_json::from_slice::<Settings>(&bytes).ok().filter(|s|
        s.limit_mib.is_none_or(|n| n > 0 && n <= u64::MAX / MIB)))
}

fn write_settings(root: &Path, name: &str, next: &Settings) -> Outcome<()> {
    stringify(write_json(&root.join(name), &temp(root), next))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Kind { Games, Logs, Trash, Lan, Analysis, Art, Models }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action { Delete, Rebuild, Restore, Cap }

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct LogPin {
    file: FilePin,
    marker: Option<FilePin>,
    slim: bool,
    live: bool,
    links: Vec<String>,
    protected: bool,
}

#[derive(Serialize)]
struct Item {
    id: String,
    kind: Kind,
    bytes: u64,
    when: Option<i64>,
    starred: bool,
    protected: bool,
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    log: Option<String>,
    #[serde(skip)]
    duel: Option<usize>,
    #[serde(skip)]
    path: PathBuf,
}

#[derive(Serialize)]
struct Reviewed {
    item: Item,
    pin: FilePin,
    log: Option<LogPin>,
    review: Option<FilePin>,
    expected: Option<Value>,
}

struct Preview {
    action: Action,
    kind: Kind,
    binding: Option<Binding>,
    limit: Option<u64>,
    items: Vec<Reviewed>,
    manifest: Option<Arc<crate::storage_assets::Manifest>>,
    notices: Vec<Value>,
    protected_bytes: u64,
    protected_count: usize,
    projected_usage: Option<u64>,
}

#[derive(Default, Serialize)]
struct Report {
    removed: Vec<String>,
    restored: Vec<String>,
    rebuilt: Vec<String>,
    reclaimed_bytes: u64,
    usage_bytes: u64,
    over_limit_bytes: u64,
    full_logs: u64,
    full_log_bytes: u64,
    kept: usize,
    skipped: Vec<Value>,
    moves: Vec<Value>,
    journal_removals: Vec<String>,
    notice: Option<Value>,
}

impl Report {
    fn skip(&mut self, id: &str, key: &'static str) {
        self.skipped.push(json!({"id": id, "reason": notice(key)}));
    }

    fn error(&mut self, id: &str, error: impl std::fmt::Display) {
        let detail: String = error.to_string().chars().take(160).collect();
        self.skipped.push(json!({"id": id, "error": detail}));
    }
}

struct Log {
    pin: LogPin,
    path: PathBuf,
    ids: Vec<String>,
    settled: bool,
    reason: Option<&'static str>,
    when: Option<i64>,
}

struct Snapshot {
    games: Vec<Item>,
    logs: BTreeMap<String, Log>,
    evidence: TrashEvidence,
    budget: u64,
    budget_unknown: bool,
    full_count: u64,
    full_bytes: u64,
}

pub(crate) fn load_owned(path: &Path, id: &str) -> Outcome<Option<Value>> {
    let Some(_) = stringify(regular(path))? else { return Ok(None); };
    let record = decklight_record::load_record(path)?;
    if record["id"].as_str() != Some(id) {
        return Err(format!("{} contains a different saved game ID", path.display()));
    }
    Ok(Some(record))
}

fn date(value: &Value) -> Option<i64> {
    chrono::DateTime::parse_from_rfc3339(value.as_str()?).ok().map(|date| date.timestamp_millis())
}

pub(crate) fn cutoff(value: &Value) -> Option<i64> {
    use chrono::TimeZone;
    value.as_i64().or_else(|| date(value)).or_else(|| {
        let day = chrono::NaiveDate::parse_from_str(value.as_str()?, "%Y-%m-%d").ok()?;
        chrono::Local.from_local_datetime(&day.and_hms_opt(0, 0, 0)?).earliest().map(|time| time.timestamp_millis())
    })
}

pub(crate) fn hosted(record: &Value) -> bool {
    record["mode"] == "lan" && record["seats"].as_array().is_some_and(|seats|
        seats.len() == 2 && seats.iter().all(|seat| seat["type"] == "remote"))
}

fn log_id(record: &Value) -> Option<&str> {
    record["journal"]["file"].as_str()?.strip_suffix(LOG_SUFFIX).filter(|id| valid_id(id))
}

fn proven(record: &Value, expected: &Value) -> bool {
    record["kind"] == "seat" && record["id"] == expected["id"]
        && record["journal"] == expected["journal"] && record["messages"] == expected["messages"]
}

fn record_item(id: String, path: PathBuf, kind: Kind, starred: bool) -> Outcome<Item> {
    let bytes = stringify(regular(&path))?.ok_or("saved game disappeared")?.len();
    let record = load_owned(&path, &id)?.ok_or("saved game disappeared")?;
    Ok(Item {
        id, kind, bytes, when: date(&record["created"]), starred, protected: false, reason: None,
        log: log_id(&record).map(str::to_owned), duel: record["journal"]["duel"].as_u64().map(|duel| duel as usize), path,
    })
}

impl State {
    fn persist(&mut self, next: Settings, rotate: bool) -> Outcome<()> {
        if !self.settings_available { return Err("Storage settings are unavailable. Try again after checking file access.".into()); }
        let result = (|| {
            if rotate && let Some(current) = stringify(read_settings(&self.root.join("state.json")))? && !current.deleting {
                write_settings(&self.root, "state.json.bak", &current)?;
            }
            write_settings(&self.root, "state.json", &next)
        })();
        if let Err(e) = result {
            self.settings_available = false;
            self.settings.suspended = true;
            return Err(e);
        }
        self.settings = next;
        Ok(())
    }

    fn begin_delete(&mut self) -> Outcome<()> {
        let mut next = self.settings.clone();
        next.deleting = true;
        self.persist(next, true)
    }

    fn finish_delete(&mut self, report: Value) -> Outcome<()> {
        let mut next = self.settings.clone();
        next.deleting = false;
        next.last_report = Some(report);
        self.persist(next, false)
    }

    fn changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.previews.retain(|item| item.binding.is_none());
    }

    pub(crate) fn ready(&mut self, app: &App) -> Outcome<()> {
        if self.index_dirty {
            stringify(fault("index", &self.root))?;
            app.records.reconcile_index()?;
            self.index_dirty = false;
        }
        Ok(())
    }

    fn journals(&self) -> Outcome<PathBuf> { stringify(subdir(&self.root, "journals")) }

    fn marker_path(path: &Path, session: &str) -> PathBuf { path.with_file_name(format!("{session}.settled")) }

    fn write_marker(&self, path: &Path, session: &str, why: Settlement, ids: Vec<String>) -> Outcome<()> {
        let marker = stringify(Marker::new(session, why, ids))?;
        let marker_path = Self::marker_path(path, session);
        stringify(fault("marker_publish", &marker_path))?;
        stringify(marker.publish(&marker_path, &temp(path.parent().unwrap())))
    }

    fn inspect(&self, session: &str, path: &Path, active: &[Item]) -> Outcome<Log> {
        let live = journal::is_live(path);
        let file = if live {
            let bytes = stringify(regular(path))?.ok_or("match log disappeared")?.len();
            FilePin { bytes, sha256: String::new() }
        } else { stringify(FilePin::read(path))?.ok_or("match log disappeared")? };
        let marker_path = Self::marker_path(path, session);
        let marker_pin = stringify(FilePin::read(&marker_path))?;
        let marker = stringify(Marker::read(&marker_path, session))?;
        let linked: Vec<_> = active.iter().filter(|g| g.log.as_deref() == Some(session)).collect();
        let mut pin = LogPin {
            file, marker: marker_pin, slim: false, live, links: linked.iter().map(|g| g.id.clone()).collect(),
            protected: live || linked.iter().any(|g| g.starred) || self.blocked_logs.contains(session),
        };
        let mut reason = None;
        let (ids, date, settled) = if live {
            (Vec::new(), None, false)
        } else if let Some(slim) = stringify(format::inspect_slim(path))? {
            pin.slim = true;
            if slim.head["session"].as_str() != Some(session) { return Err("slim match log session disagrees with its name".into()); }
            let ids: Vec<_> = slim.records.iter().map(|(id, _)| id.clone()).collect();
            let settled = if let Some(marker) = marker {
                if marker.ids != ids { return Err("settled IDs disagree with slim references".into()); }
                true
            } else {
                false
            };
            if ids.iter().all(|id| !pin.links.contains(id)) { reason = Some("orphan"); }
            (ids, self.log_date(&slim.head), settled)
        } else {
            let data = read_journal(path)?;
            if data.head["session"].as_str() != Some(session) { return Err("full match log session disagrees with its name".into()); }
            let ids = journal::expected_ids(&data);
            let settled = if let Some(marker) = marker {
                if marker.ids != ids { return Err("settled IDs disagree with full match log".into()); }
                true
            } else { false };
            let reason_path = path.with_file_name(format!("{session}.retention"));
            reason = match fs::read_to_string(reason_path).as_deref() {
                Ok("unclean") => Some("unclean"),
                Ok("verification_failed") => Some("verification_failed"),
                Ok("missing_receipts") => Some("missing_receipts"),
                _ => Some("full_unknown"),
            };
            (ids, self.log_date(&data.head), settled)
        };
        if !live {
            let expected = ids.iter().enumerate().map(|(duel, id)| (id.as_str(), duel)).collect::<BTreeMap<_, _>>();
            for game in active {
                let claims_journal = game.log.as_deref() == Some(session);
                let ordinal = expected.get(game.id.as_str()).copied();
                if (claims_journal || ordinal.is_some()) && (!claims_journal || ordinal != game.duel || ordinal.is_none()) {
                    pin.protected = true;
                }
            }
        }
        pin.protected |= !settled;
        Ok(Log { pin, path: path.to_owned(), ids, settled, reason, when: date })
    }

    fn log_date(&self, head: &Value) -> Option<i64> { date(&head["started_at"]) }

    fn snapshot(&self, _app: &App) -> Outcome<Snapshot> {
        let mut games = Vec::new();
        for (id, path) in stringify(entries(&self.root, RECORD_SUFFIX))? {
            let starred = self.settings.stars.contains(&id);
            games.push(record_item(id, path, Kind::Games, starred)?);
        }
        let mut logs = BTreeMap::new();
        let mut evidence = TrashEvidence::default();
        let mut budget = games.iter().map(|g| g.bytes).sum::<u64>();
        let mut full_count = 0;
        let mut full_bytes = 0;
        let mut budget_unknown = false;
        for (session, path) in stringify(entries(&self.journals()?, LOG_SUFFIX))? {
            match self.inspect(&session, &path, &games) {
                Ok(log) => {
                    if !log.settled || self.blocked_logs.contains(&session) {
                        if log.pin.live { evidence.unknown = true; }
                        evidence.disputed.extend(log.ids.iter().cloned());
                    }
                    if log.pin.slim {
                        if !log.pin.links.is_empty() { budget += log.pin.file.bytes; }
                    } else {
                        full_count += 1;
                        full_bytes += log.pin.file.bytes;
                    }
                    logs.insert(session, log);
                }
                Err(e) => {
                    evidence.unknown = true;
                    eprintln!("ALERT storage: {}: {e}", path.display());
                    let links = games.iter().filter(|g| g.log.as_deref() == Some(&session))
                        .map(|g| g.id.clone()).collect::<Vec<_>>();
                    budget_unknown |= !links.is_empty();
                    let bytes = regular(&path).ok().flatten().map_or(0, |meta| meta.len());
                    logs.insert(session, Log {
                        pin: LogPin { file: FilePin { bytes, sha256: String::new() }, marker: None, slim: false,
                            live: false, links, protected: true },
                        path, ids: Vec::new(), settled: false, reason: Some("check_failed"), when: None,
                    });
                }
            }
        }
        for game in &mut games {
            game.protected = evidence.disputed.contains(&game.id);
            if let Some(session) = game.log.as_deref() {
                game.protected |= logs.get(session).map_or_else(
                    || self.blocked_logs.contains(session) || evidence.unknown,
                    |log| log.pin.live || !log.settled || self.blocked_logs.contains(session)
                        || game.duel.and_then(|duel| log.ids.get(duel)) != Some(&game.id),
                );
            }
            if game.protected { game.reason = Some("recovery"); }
        }
        Ok(Snapshot { games, logs, evidence, budget, budget_unknown, full_count, full_bytes })
    }

    pub(crate) fn save(&mut self, app: &App, record: &Value, path: &Path, ordinary: bool) -> Outcome<()> {
        let id = record["id"].as_str().ok_or("saved game has no ID")?;
        if stringify(record_path(&self.root, id))? != path { return Err("saved game path is outside the records root".into()); }
        if stringify(regular(path))?.is_some() { return Err(format!("saved game {id} already exists")); }
        self.index_dirty = true;
        let saved = stringify(fault("save", path)).and_then(|()| app.records.save(record, path));
        if saved.is_ok() { self.index_dirty = false; }
        if stringify(regular(path))?.is_some() {
            self.changed();
        }
        self.ready(app)?;
        saved?;
        if ordinary && let Some(limit) = self.settings.limit() {
            if let Err(e) = self.enforce(app, limit) { eprintln!("ALERT storage cap: {e}"); }
        }
        Ok(())
    }

    pub(crate) fn starred(&self, id: &str) -> bool { self.settings.stars.contains(id) }
    pub(crate) fn generation(&self) -> u64 { self.generation }
}

fn expected(app: &App, path: &Path, data: &journal::JournalData) -> Outcome<Vec<Value>> {
    let name = path.file_name().and_then(|name| name.to_str()).ok_or("no journal basename")?;
    let context = app.journal_ctx(name, None);
    (0..data.duels()).map(|duel| derive_duel(data, duel, &context)).collect()
}

fn existing(app: &App, record: &Value) -> Outcome<bool> {
    let id = record["id"].as_str().ok_or("derived record has no ID")?;
    let trash = stringify(subdir(&app.records.root, "trash"))?;
    let mut found = false;
    for dir in [&app.records.root, &trash] {
        let path = stringify(record_path(dir, id))?;
        if let Some(actual) = load_owned(&path, id)? {
            if found || !proven(&actual, record) {
                return Err(format!("saved game {id} has ambiguous or different match log provenance"));
            }
            found = true;
        }
    }
    Ok(found)
}

fn enumerate_trash(root: &Path) -> Outcome<()> {
    let dir = stringify(subdir(root, "trash"))?;
    stringify(fault("trash_list", &dir))?;
    for (_, path) in stringify(entries(&dir, RECORD_SUFFIX))? { stringify(regular(&path))?; }
    Ok(())
}

fn check_message(id: &str, error: &str) -> English {
    English::new(format!("Could not check match log {id}: {error}. It stays and is checked again at next start."),
        Text::new("server.storage.check_log").string("name", id).string("error", error))
}

fn count_message(key: &'static str, n: usize, sentence: String) -> English {
    English::new(sentence, Text::new(key).int("n", n as i64))
}

fn recovered(n: usize) -> English {
    count_message("server.storage.recovered", n, format!("Recovered {n} games from match logs"))
}

fn lan_found(n: usize) -> English {
    count_message("server.storage.lan_found", n, format!("{n} LAN games found that are not in your list"))
}

fn cap_stopped(n: usize) -> English {
    count_message("server.storage.cap_stopped", n, format!("Stopped: storage is already within your limit. {n} games kept."))
}

fn report_check(state: &mut State, id: &str, error: &str) {
    let message = check_message(id, error);
    eprintln!("ALERT storage: {}", message.text);
    state.notices.push(Fail::from(message).json());
    state.blocked_logs.insert(id.to_owned());
}

pub(crate) fn startup(app: &App) -> Outcome<()> {
    let mut state = app.storage.lock();
    if let Err(e) = upgrade_lan(app, &mut state).and_then(|()| state.ready(app)) {
        let logs = stringify(entries(&state.journals()?, LOG_SUFFIX))?;
        for (id, _) in logs { report_check(&mut state, &id, &e); }
        eprintln!("ALERT storage: startup reconciliation: {e}");
        state.index_dirty = true;
        return Ok(());
    }
    let mut rebuilt = Vec::new();
    let trash_status = enumerate_trash(&state.root);
    for (session, path) in stringify(entries(&state.journals()?, LOG_SUFFIX))? {
        let result = recover_one(app, &mut state, &session, &path, &trash_status, &mut rebuilt);
        if let Err(e) = result { report_check(&mut state, &session, &e); }
    }
    if !rebuilt.is_empty() {
        let n = rebuilt.len();
        let mut message = Fail::from(recovered(n)).json();
        message["ids"] = json!(rebuilt);
        state.notices.push(message);
    }
    state.ready(app)
}

fn recover_one(app: &App, state: &mut State, session: &str, path: &Path, trash_status: &Outcome<()>, rebuilt: &mut Vec<String>) -> Outcome<()> {
    stringify(regular(path))?.ok_or("match log disappeared")?;
    let marker_path = State::marker_path(path, session);
    stringify(fault("marker_read", &marker_path))?;
    let marker = stringify(Marker::read(&marker_path, session))?;
    let directory = path.parent().unwrap();
    if let Some(slim) = stringify(format::inspect_slim(path))? {
        if slim.head["session"].as_str() != Some(session) { return Err("slim match log session disagrees with its name".into()); }
        let ids: Vec<_> = slim.records.iter().map(|(id, _)| id.clone()).collect();
        if let Some(marker) = marker.as_ref() && marker.ids != ids {
            return Err("settled IDs disagree with slim references".into());
        }
        if marker.as_ref().is_some_and(|m| m.reason == Settlement::Clean) && slim.receipts.len() != ids.len() {
            return Err("clean slim match log has incomplete save receipts".into());
        }
        trash_status.as_ref().map_err(Clone::clone)?;
        let trash = stringify(subdir(&state.root, "trash"))?;
        for (duel, (id, count)) in slim.records.iter().enumerate() {
            let mut found = false;
            for dir in [&state.root, &trash] {
                let payload = stringify(record_path(dir, id))?;
                if let Some(record) = load_owned(&payload, id)? {
                    if found || log_id(&record) != Some(session) || record["journal"]["duel"].as_u64() != Some(duel as u64)
                        || record["messages"].as_array().map(Vec::len) != Some(*count)
                    { return Err(format!("saved game {id} has ambiguous or different slim provenance")); }
                    if let Some(digest) = slim.receipts.get(id) && stringify(sha256(&payload))? != *digest {
                        return Err(format!("saved game {id} has changed since its save receipt"));
                    }
                    found = true;
                }
            }
            if !found && marker.is_none() { return Err(format!("saved game {id} payload is unavailable")); }
        }
        stringify(fault("journal_sync", directory).and_then(|()| sync_dir(directory)))?;
        if marker.is_none() {
            state.write_marker(path, session, Settlement::Recovered, ids)?;
        }
        return Ok(());
    }
    let data = read_journal(path)?;
    if data.head["session"].as_str() != Some(session) { return Err("full match log session disagrees with its name".into()); }
    let ids = journal::expected_ids(&data);
    if let Some(marker) = marker {
        if marker.ids != ids { return Err("settled IDs disagree with full match log".into()); }
        if marker.reason == Settlement::Clean || !data.abrupt {
            let size = stringify(io::copy(&mut stringify(decklight_storage::ClosedGzip::open(path))?, &mut io::sink()))?;
            if size == 0 || data.abrupt { return Err("settled match log has an invalid gzip or incomplete rows".into()); }
        }
        trash_status.as_ref().map_err(Clone::clone)?;
        let trash = stringify(subdir(&state.root, "trash"))?;
        let name = path.file_name().and_then(|name| name.to_str()).ok_or("no journal basename")?;
        let context = app.journal_ctx(name, None);
        for (duel, id) in ids.iter().enumerate() {
            let active = stringify(record_path(&state.root, id))?;
            let trashed = stringify(record_path(&trash, id))?;
            if stringify(regular(&active))?.is_some() || stringify(regular(&trashed))?.is_some() {
                existing(app, &derive_duel(&data, duel, &context)?)?;
            }
        }
        return stringify(fault("journal_sync", directory).and_then(|()| sync_dir(directory)));
    }
    trash_status.as_ref().map_err(Clone::clone)?;
    if ids.is_empty() { return Err("match log contains no recoverable duels".into()); }
    // Inspect all expected locations, even if a duel cannot be replayed. Recover other verified absences.
    let name = path.file_name().and_then(|name| name.to_str()).ok_or("no journal basename")?;
    let context = app.journal_ctx(name, None);
    let mut issues = Vec::new();
    let mut missing = Vec::new();
    for duel in 0..ids.len() {
        match derive_duel(&data, duel, &context).and_then(|record| existing(app, &record).map(|ok| (!ok).then_some(record))) {
            Ok(Some(record)) => missing.push(record),
            Ok(None) => {}
            Err(error) => issues.push(error),
        }
    }
    for mut record in missing {
        let id = record["id"].as_str().unwrap().to_owned();
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx())?;
        let path = stringify(record_path(&state.root, &id))?;
        forget_review(app, &path, &id)?;
        state.save(app, &record, &path, false)?;
        rebuilt.push(id);
    }
    if !issues.is_empty() { return Err(issues.join(". ")); }
    stringify(fault("journal_sync", directory).and_then(|()| sync_dir(directory)))?;
    state.write_marker(path, session, Settlement::Recovered, ids)
}

fn forget_review(app: &App, path: &Path, id: &str) -> Outcome<()> {
    let review = crate::server::review_cache_path(path);
    if stringify(regular(&review))?.is_some() { stringify(durable_unlink(&review))?; }
    crate::ask::games::invalidate(app, id);
    Ok(())
}

pub(crate) fn settle_closed(app: &App, path: &Path, session: &str) -> Outcome<()> {
    let mut state = app.storage.lock();
    let data = read_journal(path)?;
    let name = path.file_name().and_then(|name| name.to_str()).ok_or("no journal basename")?;
    let mut pins = Vec::new();
    for (duel, record) in expected(app, path, &data)?.iter().enumerate() {
        let id = record["id"].as_str().unwrap();
        let location = stringify(record_path(&state.root, id))?;
        let Some(saved) = load_owned(&location, id)? else { return retain(path, session, "missing_receipts"); };
        if !proven(&saved, record) { return retain(path, session, "missing_receipts"); }
        pins.push(format::RecordPin {
            id: id.to_owned(), duel, sha256: stringify(sha256(&location))?,
            messages: saved["messages"].as_array().map_or(0, Vec::len),
        });
    }
    if let Err(reason) = slim::require_live_eligibility(&data, name, Some(slim::CleanSettlement { journal: name, records: &pins })) {
        let reason_key = if reason.contains("receipt") { "missing_receipts" } else { "unclean" };
        return retain(path, session, reason_key);
    }
    state.write_marker(path, session, Settlement::Clean, pins.iter().map(|p| p.id.clone()).collect())?;
    let scratch = path.with_file_name(format!(".verify-{}", random_hex(10)));
    let verification = slim::verify(path, &state.root, &pins, app.analysis_ctx(), &app.journal_ctx(name, None), &scratch);
    let result = match verification {
        Ok(verified) => {
            let candidate = scratch.join("slim.journal.jsonl.gz");
            match durable_rename(&candidate, path).and_then(|()| fault("slim_publish_sync", path)) {
                Ok(()) => {
                    println!("PROGRESS storage slim {session}: {} -> {} bytes", verified.full_bytes, verified.slim_bytes);
                    Ok(())
                }
                Err(e) => {
                    state.blocked_logs.insert(session.to_owned());
                    report_check(&mut state, session, &e.to_string());
                    state.notices.push(notice("server.storage.slim_sync"));
                    Err(crate::i18n::storage_text("server.storage.slim_sync").text)
                }
            }
        }
        Err(e) => {
            eprintln!("ALERT storage: match log {session} verification failed: {e}");
            retain(path, session, "verification_failed")
        }
    };
    if scratch.exists() && let Err(e) = fs::remove_dir_all(&scratch) {
        eprintln!("ALERT storage: cannot remove {}: {e}", scratch.display());
    }
    result
}

pub(crate) fn retain(path: &Path, session: &str, reason: &str) -> Outcome<()> {
    use std::io::Write;
    let tmp = temp(path.parent().unwrap());
    let mut file = stringify(fs::OpenOptions::new().create_new(true).write(true).open(&tmp))?;
    stringify(file.write_all(reason.as_bytes()))?;
    stringify(durable_rename(&tmp, &path.with_file_name(format!("{session}.retention"))))
}

fn upgrade_lan(app: &App, state: &mut State) -> Outcome<()> {
    let rooms = stringify(subdir(&state.root, "rooms"))?;
    let files = stringify(entries(&rooms, RECORD_SUFFIX))?;
    if files.is_empty() { return Ok(()); }
    let db = state.root.join("index.sqlite");
    let mut report = Report::default();
    if stringify(regular(&db))?.is_some() {
        use rusqlite::{OpenFlags, OptionalExtension};
        let db = rusqlite::Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| e.to_string())?;
        let table: bool = db.query_row("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='matches')", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;
        if table {
            let mut query = db.prepare("SELECT path FROM matches WHERE id = ?1").map_err(|e| e.to_string())?;
            for (id, path) in &files {
                let hint: Option<String> = query.query_row([id], |row| row.get(0)).optional().map_err(|e| e.to_string())?;
                if hint.as_deref().is_some_and(|hint| {
                    let hint = Path::new(hint);
                    hint.file_name() == path.file_name()
                        && hint.parent().and_then(Path::file_name).is_some_and(|name| name == "rooms")
                }) && load_owned(path, id).is_ok_and(|rec| rec.is_some_and(|rec| hosted(&rec))) {
                    state.move_lan(id, path, None, &mut report);
                }
            }
        }
    }
    if !report.moves.is_empty() || !report.skipped.is_empty() {
        state.notices.push(json!({"lan_upgrade": report}));
    }
    let n = stringify(entries(&rooms, RECORD_SUFFIX))?.len();
    if n > 0 {
        state.notices.push(Fail::from(lan_found(n)).json());
    }
    state.ready(app)
}

impl State {
    fn move_lan(&mut self, id: &str, from: &Path, binding: Option<&Reviewed>, report: &mut Report) {
        let result = (|| -> Outcome<()> {
            let to = stringify(record_path(&self.root, id))?;
            let from_review = crate::server::review_cache_path(from);
            let to_review = crate::server::review_cache_path(&to);
            let review_pin = stringify(FilePin::read(&from_review))?;
            if binding.is_some_and(|item| item.review != review_pin) { return Err("LAN review changed".into()); }
            if stringify(regular(&to))?.is_some() { return Err("a game with this ID already exists".into()); }
            let review_conflict = stringify(regular(&to_review))?.is_some();
            if binding.is_some() && review_pin.is_some() && review_conflict {
                report.moves.push(json!({"id": id, "record": "kept", "review": "conflict", "location": from, "review_location": from_review}));
                return Ok(());
            }
            let moved = durable_rename(from, &to);
            if !from.exists() && to.exists() {
                self.changed();
                self.index_dirty = true;
            }
            if let Err(e) = moved {
                report.moves.push(json!({"id": id, "record": "failed", "review": "kept",
                    "location": if to.exists() { &to } else { from }, "review_location": from_review, "error": e.to_string()}));
                return Ok(());
            }
            report.restored.push(id.to_owned());
            let (review, location, error) = if review_pin.is_none() { ("absent", from_review, None) }
                else if review_conflict { ("conflict", from_review, None) }
                else { match fault("review_move", &from_review).and_then(|()| durable_rename(&from_review, &to_review)) {
                    Ok(()) => ("moved", to_review, None),
                    Err(e) => ("failed", if to_review.exists() { to_review } else { from_review }, Some(e.to_string())),
                }};
            report.moves.push(json!({"id": id, "record": "moved", "review": review, "location": to, "review_location": location, "error": error}));
            Ok(())
        })();
        if let Err(e) = result { report.error(id, e); }
    }
}

impl Snapshot {
    fn cap_plan(&self, limit: u64, trash: &[Item]) -> Outcome<Vec<Candidate>> {
        self.measured_budget()?;
        let logs = self.logs.iter().filter(|(_, log)| log.pin.slim)
            .map(|(id, log)| (id.clone(), BudgetLog {
                bytes: log.pin.file.bytes, removable: !log.pin.protected && !self.blocked_evidence(log, trash),
            })).collect::<BTreeMap<_, _>>();
        Ok(cap_candidates(self.games.iter().map(|g| Candidate {
            id: g.id.clone(), when: g.when, bytes: g.bytes, starred: g.starred,
            protected: g.protected, log: g.log.clone(),
        }), &logs, limit))
    }

    fn measured_budget(&self) -> Outcome<u64> {
        if self.budget_unknown { Err("Some match logs could not be checked. Storage usage could not be measured.".into()) }
        else { Ok(self.budget) }
    }

    fn blocked_evidence(&self, log: &Log, trash: &[Item]) -> bool {
        trash.iter().any(|game| {
            log.ids.contains(&game.id)
                && (!log.settled || game.protected || game.log.as_deref() != log.path.file_name().and_then(|name| name.to_str()).and_then(|name| name.strip_suffix(LOG_SUFFIX)))
        })
    }
}

fn suffix_kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Games | Kind::Trash | Kind::Lan => RECORD_SUFFIX,
        Kind::Logs => LOG_SUFFIX,
        Kind::Analysis => ".review.json",
        Kind::Art | Kind::Models => "",
    }
}

fn parse_kind(value: &Value) -> Result<Kind, Fail> {
    match value.as_str().unwrap_or("games") {
        "games" => Ok(Kind::Games),
        "logs" => Ok(Kind::Logs),
        "trash" => Ok(Kind::Trash),
        "lan" => Ok(Kind::Lan),
        "analysis" => Ok(Kind::Analysis),
        "art" => Ok(Kind::Art),
        "models" => Ok(Kind::Models),
        _ => Err(Fail::from("Unknown storage item kind.")),
    }
}

impl State {
    fn items(&self, kind: Kind, snapshot: &Snapshot) -> Outcome<Vec<Item>> {
        let dir = match kind {
            Kind::Games => return Ok(snapshot.games.iter().map(clone_item).collect()),
            Kind::Logs => return Ok(snapshot.logs.iter().map(|(id, log)| Item {
                id: id.clone(), path: log.path.clone(), kind, bytes: log.pin.file.bytes, when: log.when,
                starred: false, protected: log.pin.protected, reason: log.reason, log: None, duel: None,
            }).collect()),
            Kind::Trash => stringify(subdir(&self.root, "trash"))?,
            Kind::Lan => stringify(subdir(&self.root, "rooms"))?,
            Kind::Analysis => self.root.clone(),
            Kind::Art | Kind::Models => return Ok(Vec::new()),
        };
        let dirs = if kind == Kind::Analysis {
            vec![(dir, ""), (stringify(subdir(&self.root, "rooms"))?, "rooms/"),
                (stringify(subdir(&self.root, "samples"))?, "samples/")]
        } else { vec![(dir, "")] };
        let mut items = Vec::new();
        for (directory, prefix) in dirs {
            for (id, path) in stringify(entries(&directory, suffix_kind(kind)))? {
                if kind == Kind::Analysis {
                    let meta = stringify(regular(&path))?.ok_or("review disappeared")?;
                    let when = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .and_then(|d| i64::try_from(d.as_millis()).ok());
                    items.push(Item { id: format!("{prefix}{id}"), kind, when, bytes: meta.len(), starred: false,
                        protected: false, reason: None, log: None, duel: None, path });
                    continue;
                }
                let mut item = match record_item(id.clone(), path.clone(), kind, false) {
                    Ok(item) => item,
                    Err(e) if matches!(kind, Kind::Trash | Kind::Lan) => {
                        eprintln!("ALERT storage: {e}");
                        Item { id, kind, when: None, bytes: stringify(regular(&path))?.map_or(0, |m| m.len()), starred: false,
                            protected: true, reason: Some("unverified_record"), log: None, duel: None, path }
                    }
                    Err(e) => return Err(e),
                };
                if kind == Kind::Trash {
                    let verified = !item.protected && snapshot.logs.iter().all(|(id, log)| {
                        log.ids.iter().position(|expected| expected == &item.id).is_none_or(|duel|
                            item.log.as_deref() == Some(id.as_str()) && item.duel == Some(duel))
                    });
                    if !snapshot.evidence.eligible(&item.id, verified) {
                    item.protected = true;
                    item.reason = Some("disputed_trash");
                    }
                }
                items.push(item);
            }
        }
        Ok(items)
    }

    fn review_item(&self, item: Item, snapshot: &Snapshot) -> Outcome<Reviewed> {
        let pin = stringify(FilePin::read(&item.path))?.ok_or("reviewed file disappeared")?;
        let log = if item.kind == Kind::Logs {
            snapshot.logs.get(&item.id)
        } else { item.log.as_ref().and_then(|id| snapshot.logs.get(id)) }.map(|log| log.pin.clone());
        let review = if item.kind == Kind::Lan {
            stringify(FilePin::read(&crate::server::review_cache_path(&item.path)))?
        } else { None };
        Ok(Reviewed { item, pin, review, log, expected: None })
    }

    fn measure_report(&self, app: &App, report: &mut Report) -> Outcome<()> {
        let snapshot = self.snapshot(app)?;
        report.usage_bytes = snapshot.measured_budget()?;
        report.over_limit_bytes = self.settings.limit().map_or(0, |limit| snapshot.budget.saturating_sub(limit));
        report.full_logs = snapshot.full_count;
        report.full_log_bytes = snapshot.full_bytes;
        Ok(())
    }

    fn preview(&mut self, app: &App, action: Action, args: &Value) -> Result<Value, Fail> {
        let kind = match action {
            Action::Delete => parse_kind(&args["kind"])?,
            Action::Cap => Kind::Games,
            Action::Restore => Kind::Lan,
            Action::Rebuild => Kind::Logs,
        };
        let allowance = self.previews.allowance();
        let mut size = 128usize;
        let binding = Some(Binding::new(self.generation, (action == Action::Cap).then_some(self.policy)));
        let mut preview = Preview { action, kind, binding,
            limit: None, items: Vec::new(), manifest: None, notices: Vec::new(),
            protected_bytes: 0, protected_count: 0, projected_usage: None };
        let ids = requested_ids(args, allowance)?;
        let filtered = if action == Action::Delete && kind == Kind::Games && args["filter"].is_string() {
            let selected = crate::ask::games::bounded_ids(app, args, allowance / REVIEW_ITEM_OVERHEAD + 1)?;
            // Each reviewed game stores the ID and its path. Refuse a filter
            // that cannot fit before opening and hashing records.
            let mut minimum = size;
            for id in &selected {
                minimum = minimum.saturating_add(REVIEW_ITEM_OVERHEAD + id.len() * 2);
                if minimum > allowance { return Err(too_large()); }
            }
            Some(selected)
        } else { None };
        let snapshot = self.snapshot(app)?;
        let trash = if matches!(action, Action::Cap) || kind == Kind::Logs {
            self.items(Kind::Trash, &snapshot)?
        } else { Vec::new() };
        let full_logs = snapshot.full_count;
        if action == Action::Cap && full_logs != 0 {
            preview.notices.push(Fail::from(full_kept(full_logs, snapshot.full_bytes)).json());
        }
        let mut projected_usage = snapshot.budget;
        let protected_logs = snapshot.logs.values().filter(|log| log.pin.live
            || log.pin.links.iter().any(|id| self.settings.stars.contains(id))).collect::<Vec<_>>();
        if !protected_logs.is_empty() && matches!(action, Action::Cap | Action::Delete) {
            preview.notices.push(Fail::from(logs_protected(protected_logs.len() as u64,
                protected_logs.iter().map(|log| log.pin.file.bytes).sum())).json());
        }
        if matches!(action, Action::Delete | Action::Restore) && kind != Kind::Trash
            && ids.is_empty() && args["before"].is_null() && !(kind == Kind::Games && args["filter"].is_string())
        { return Err("Select at least one storage item.".into()); }
        let before = cutoff(&args["before"]);
        if !args["before"].is_null() && before.is_none() { return Err("Choose a valid cutoff date.".into()); }
        let mut add = |entry: Reviewed| -> Result<(), Fail> {
            size = size.saturating_add(serde_json::to_vec(&entry).map_err(|e| e.to_string())?.len())
                .saturating_add(entry.item.path.as_os_str().len() + REVIEW_ITEM_OVERHEAD);
            if size > allowance { return Err(too_large()); }
            preview.items.push(entry);
            Ok(())
        };
        match action {
            Action::Cap => {
                if !args["limit_mib"].is_null() {
                    preview.limit = Some(args["limit_mib"].as_u64().filter(|&n| n > 0 && n <= u64::MAX / MIB)
                        .ok_or("Choose a positive size limit in MiB.")?);
                }
                if let Some(limit) = preview.limit {
                    let by_id = snapshot.games.iter().map(|g| (g.id.as_str(), g)).collect::<BTreeMap<_, _>>();
                    for game in snapshot.cap_plan(limit * MIB, &trash)? {
                        add(self.review_item(clone_item(by_id[game.id.as_str()]), &snapshot)?)?;
                    }
                }
            }
            Action::Rebuild => {
                for item in self.items(kind, &snapshot)? {
                    if !selected(&item, &ids, before, true) { continue; }
                    let log = &snapshot.logs[&item.id];
                    if log.pin.slim || log.pin.live || self.blocked_logs.contains(&item.id) { continue; }
                    let data = read_journal(&item.path)?;
                    for mut record in expected(app, &item.path, &data)? {
                        if existing(app, &record)? { continue; }
                        decklight_analysis::complete_v2(&mut record, app.analysis_ctx())?;
                        let bytes = size_of_record(&record)?;
                        projected_usage = projected_usage.saturating_add(bytes);
                        let id = record["id"].as_str().unwrap().to_owned();
                        let mut candidate = self.review_item(clone_item(&item), &snapshot)?;
                        candidate.item.id = id;
                        candidate.item.bytes = bytes;
                        candidate.expected = Some(json!({"id": record["id"], "duel": record["journal"]["duel"]}));
                        add(candidate)?;
                    }
                }
            }
            Action::Delete | Action::Restore => {
                for mut item in self.items(kind, &snapshot)? {
                    if !selected(&item, &ids, before, kind == Kind::Trash || filtered.is_some()) { continue; }
                    if filtered.as_ref().is_some_and(|ids| !ids.contains(&item.id)) { continue; }
                    if kind == Kind::Logs && snapshot.blocked_evidence(&snapshot.logs[&item.id], &trash) { item.protected = true; }
                    if item.protected || item.starred {
                        preview.protected_count += 1;
                        preview.protected_bytes += item.bytes;
                        continue;
                    }
                    if action == Action::Restore { projected_usage = projected_usage.saturating_add(item.bytes); }
                    add(self.review_item(item, &snapshot)?)?;
                }
            }
        }
        if matches!(action, Action::Restore | Action::Rebuild) && !snapshot.budget_unknown {
            preview.projected_usage = Some(projected_usage);
            if let Some(limit) = self.settings.limit() && projected_usage > limit {
                preview.notices.push(Fail::from(over_limit(projected_usage - limit)).json());
            }
        }
        let id = random_hex(16);
        let response = preview.summary(&id);
        self.previews.insert(id, size, preview, false).map_err(|failure| match failure {
            ReviewError::Oversized => too_large(),
            ReviewError::Full => Fail::from(crate::i18n::storage_text("server.storage.too_many")),
        })?;
        Ok(response)
    }

    fn remove_log(&mut self, id: &str, path: &Path, bytes: u64, report: &mut Report) -> Outcome<()> {
        if let Err(e) = fault("unlink", path).and_then(|()| durable_unlink(path)) {
            if !path.exists() { self.blocked_logs.insert(id.to_owned()); }
            return Err(e.to_string());
        }
        report.reclaimed_bytes += bytes;
        report.journal_removals.push(id.to_owned());
        let marker = Self::marker_path(path, id);
        let retention = path.with_file_name(format!("{id}.retention"));
        for leftover in [marker, retention] {
            if let Some(meta) = stringify(regular(&leftover))? {
                stringify(fault("unlink", &leftover).and_then(|()| durable_unlink(&leftover)))?;
                report.reclaimed_bytes += meta.len();
            }
        }
        Ok(())
    }

    fn remove_item(&mut self, app: &App, entry: &Reviewed, report: &mut Report) -> Outcome<()> {
        let item = &entry.item;
        if item.kind == Kind::Logs {
            self.remove_log(&item.id, &item.path, item.bytes, report)?;
        } else {
            let result = fault("unlink", &item.path).and_then(|()| durable_unlink(&item.path));
            if item.kind == Kind::Games && !item.path.exists() {
                self.changed();
                self.index_dirty = true;
                crate::ask::games::invalidate(app, &item.id);
            }
            stringify(result)?;
            report.reclaimed_bytes += item.bytes;
            if item.kind == Kind::Games {
                if let Err(e) = stringify(fault("index_remove", &item.path)).and_then(|()| app.records.remove_index_row(&item.id)) {
                    report.removed.push(item.id.clone());
                    return Err(e);
                }
                self.index_dirty = false;
            }
        }
        report.removed.push(item.id.clone());
        Ok(())
    }

    fn execute_removals(&mut self, app: &App, entries: &[Reviewed], limit: Option<u64>, report: &mut Report) -> Outcome<()> {
        let snapshot = self.snapshot(app)?;
        let trash = self.items(Kind::Trash, &snapshot)?;
        let selected: BTreeSet<_> = entries.iter().map(|entry| entry.item.id.as_str()).collect();
        let mut log_groups = BTreeMap::new();
        let mut removed = BTreeSet::new();
        // Validate the same reviewed snapshot for each member of a journal group before any unlink.
        for entry in entries {
            if entry.item.kind == Kind::Games && let Some(session) = entry.item.log.as_deref() {
                let actual = snapshot.logs.get(session).map(|log| &log.pin);
                let current = actual == entry.log.as_ref();
                log_groups.entry(session).and_modify(|matched| *matched &= current).or_insert(current);
            }
        }
        for (index, entry) in entries.iter().enumerate() {
            if let Some(limit) = limit && self.snapshot(app)?.measured_budget()? <= limit {
                report.kept = entries.len() - index;
                break;
            }
            let item = &entry.item;
            if self.settings.stars.contains(&item.id) && item.kind == Kind::Games {
                report.skip(&item.id, "server.storage.starred");
                continue;
            }
            if item.log.as_deref().is_some_and(|session| log_groups.get(session) == Some(&false)) {
                report.skip(&item.id, "server.storage.log_changed");
                continue;
            }
            let allowed = match item.kind {
                Kind::Games => snapshot.games.iter().any(|game| game.id == item.id && !game.protected),
                Kind::Trash => trash.iter().any(|game| game.id == item.id && !game.protected),
                Kind::Logs => snapshot.logs.get(&item.id).is_some_and(|log| {
                    !log.pin.protected && entry.log.as_ref() == Some(&log.pin) && !snapshot.blocked_evidence(log, &trash)
                }),
                _ => true,
            };
            if !allowed {
                if item.kind == Kind::Logs { report.skip(&item.id, "server.storage.log_changed"); }
                else { report.skip(&item.id, "server.storage.protected"); }
                continue;
            }
            if !matches!(FilePin::read(&item.path), Ok(Some(pin)) if pin == entry.pin) {
                report.skip(&item.id, "server.storage.file_changed");
                continue;
            }
            if let Err(e) = self.remove_item(app, entry, report) {
                report.error(&item.id, e);
                self.ready(app)?;
                if limit.is_some() { break; }
                continue;
            }
            removed.insert(item.id.as_str());
            if let Some(session) = item.log.as_deref() && item.kind == Kind::Games
                && let Some(log) = snapshot.logs.get(session)
                && log.pin.slim && !log.pin.protected
                && log.pin.links.iter().all(|id| selected.contains(id.as_str()) && removed.contains(id.as_str()))
                && !snapshot.blocked_evidence(log, &trash)
                && let Err(e) = self.remove_log(session, &log.path, log.pin.file.bytes, report)
            {
                report.error(session, e);
                if limit.is_some() { break; }
            }
        }
        if report.kept > 0 {
            let n = report.kept;
            report.notice = Some(Fail::from(cap_stopped(n)).json());
        }
        Ok(())
    }

    fn enforce(&mut self, app: &App, limit: u64) -> Outcome<()> {
        let snapshot = self.snapshot(app)?;
        if snapshot.measured_budget()? <= limit { return Ok(()); }
        let ordered = oldest(snapshot.games.iter().map(|game| Candidate {
            id: game.id.clone(), when: game.when, bytes: game.bytes, starred: game.starred,
            protected: game.protected, log: game.log.clone(),
        }));
        let by_id = snapshot.games.iter().map(|game| (game.id.as_str(), game)).collect::<BTreeMap<_, _>>();
        let selected = ordered.into_iter().map(|candidate| self.review_item(clone_item(by_id[candidate.id.as_str()]), &snapshot))
            .collect::<Outcome<Vec<_>>>()?;
        self.begin_delete()?;
        let mut report = Report::default();
        if let Err(e) = self.execute_removals(app, &selected, Some(limit), &mut report) { report.error("cap", e); }
        if let Err(e) = self.measure_report(app, &mut report) { report.error("usage", e); }
        let mut result = json!(report);
        if report.over_limit_bytes > 0 {
            result["over_limit"] = Fail::from(over_limit(report.over_limit_bytes)).json();
        }
        self.finish_delete(result.clone())?;
        app.ask.emit(json!({"t": "storage_status", "last_report": result, "open": "storage"}));
        Ok(())
    }
}

fn clone_item(item: &Item) -> Item {
    Item { id: item.id.clone(), path: item.path.clone(), kind: item.kind, bytes: item.bytes, when: item.when,
        starred: item.starred, protected: item.protected, reason: item.reason, log: item.log.clone(), duel: item.duel }
}

fn requested_ids(args: &Value, allowance: usize) -> Result<BTreeSet<String>, Fail> {
    let mut ids = BTreeSet::new();
    let mut bytes = 0usize;
    for id in args["ids"].as_array().into_iter().flatten() {
        let id = id.as_str().ok_or("Invalid storage item ID.")?;
        if id.len() > 160 { return Err(Fail::from("Invalid storage item ID.")); }
        bytes += id.len() + 64;
        if bytes > allowance { return Err(too_large()); }
        ids.insert(id.to_owned());
    }
    Ok(ids)
}

fn selected(item: &Item, ids: &BTreeSet<String>, before: Option<i64>, default_all: bool) -> bool {
    if !ids.is_empty() { return ids.contains(&item.id); }
    before.map_or(default_all, |cutoff| item.when.is_some_and(|time| time < cutoff))
}

impl Preview {
    fn summary(&self, id: &str) -> Value {
        let (count, mut bytes) = if let Some(manifest) = &self.manifest { (manifest.count, manifest.bytes) }
            else { (self.items.len(), self.items.iter().map(|item| item.item.bytes).sum::<u64>()) };
        let mut consequences = self.notices.clone();
        match self.action {
            Action::Delete => {
                consequences.push(if self.kind == Kind::Trash { notice("server.storage.empty_trash") }
                    else { notice("server.storage.permanent") });
                if self.kind == Kind::Logs {
                    consequences.push(notice("server.storage.log_effect"));
                }
            }
            Action::Rebuild => consequences.push(notice("server.storage.rebuild_effect")),
            Action::Cap if self.limit.is_some() => consequences.push(notice("server.storage.cap_effect")),
            _ => {}
        }
        if self.kind == Kind::Games {
            let plural = count > 1;
            let ids: BTreeSet<_> = self.items.iter().map(|item| &item.item.id).collect();
            if self.items.iter().any(|item| item.log.as_ref().is_some_and(|log| log.slim)) {
                consequences.push(if plural { notice("server.storage.slim_effect_many") }
                    else { notice("server.storage.slim_effect_one") });
            }
            if self.items.iter().any(|item| item.log.as_ref().is_some_and(|log| !log.slim)) {
                consequences.push(if plural { notice("server.storage.full_effect_many") }
                    else { notice("server.storage.full_effect_one") });
            }
            let mut included = BTreeSet::new();
            for item in &self.items {
                if let (Some(id), Some(log)) = (&item.item.log, &item.log)
                    && log.slim && !log.protected && log.links.iter().all(|id| ids.contains(id))
                    && included.insert(id)
                { bytes += log.file.bytes + log.marker.as_ref().map_or(0, |pin| pin.bytes); }
            }
            if !included.is_empty() {
                consequences.push(if plural { notice("server.storage.last_effect_many") }
                    else { notice("server.storage.last_effect_one") });
            }
        }
        json!({"preview_id": id, "count": count, "estimated_bytes": bytes, "consequences": consequences, "limit_mib": self.limit,
            "protected_count": self.protected_count, "protected_bytes": self.protected_bytes,
            "projected_usage_bytes": self.projected_usage, "eviction_deferred": self.projected_usage.is_some()})
    }
}

impl State {
    fn confirm(&mut self, app: &App, action: Action, id: &str) -> Result<Value, Fail> {
        if let Some((previous, result)) = self.reports.get(id) {
            return if *previous == action { Ok(result.clone()) } else { Err(expired()) };
        }
        let current = self.previews.get(id).ok_or_else(expired)?;
        if current.action != action || current.binding.is_some_and(|binding| !binding.current(self.generation, self.policy)) {
            return Err(expired());
        }
        let preview = self.previews.take(id).ok_or_else(expired)?;
        let mut report = Report::default();
        match action {
            Action::Cap => {
                let mut next = self.settings.clone();
                next.limit_mib = preview.limit;
                next.suspended = false;
                next.deleting = next.limit().is_some();
                let limit = next.limit();
                self.persist(next, true)?;
                self.policy = self.policy.wrapping_add(1);
                self.previews.retain(|item| item.action != Action::Cap);
                if let Some(limit) = limit
                    && let Err(e) = self.execute_removals(app, &preview.items, Some(limit), &mut report)
                {
                    report.error("cap", e);
                }
            }
            Action::Delete => {
                self.begin_delete()?;
                if let Err(e) = self.execute_removals(app, &preview.items, None, &mut report) { report.error("deletion", e); }
            }
            Action::Restore => {
                for entry in &preview.items {
                    if !matches!(FilePin::read(&entry.item.path), Ok(Some(pin)) if pin == entry.pin) {
                        report.skip(&entry.item.id, "server.storage.file_changed");
                        continue;
                    }
                    self.move_lan(&entry.item.id, &entry.item.path, Some(entry), &mut report);
                }
            }
            Action::Rebuild => {
                for entry in &preview.items {
                    let id = &entry.item.id;
                    if let Err(e) = self.rebuild_item(app, entry) { report.error(id, e); }
                    else { report.rebuilt.push(id.clone()); }
                }
            }
        }
        if let Err(e) = self.ready(app) { report.error("index", e); }
        if let Err(e) = self.measure_report(app, &mut report) { report.error("usage", e); }
        let mut result = json!(report);
        if report.over_limit_bytes > 0 {
            result["over_limit"] = Fail::from(over_limit(report.over_limit_bytes)).json();
        }
        if matches!(action, Action::Delete | Action::Cap) {
            if let Err(e) = self.finish_delete(result.clone()) { result["state_error"] = json!(e); }
        }
        self.remember(id, action, &result);
        Ok(result)
    }

    fn remember(&mut self, id: &str, action: Action, result: &Value) {
        let size = serde_json::to_vec(result).map_or(usize::MAX, |bytes| bytes.len() + 128);
        if self.reports.insert(id.to_owned(), size, (action, result.clone()), true).is_err() {
            eprintln!("ALERT storage: confirmation report exceeded its replay allowance");
        }
    }

    fn rebuild_item(&mut self, app: &App, entry: &Reviewed) -> Outcome<()> {
        let session = entry.item.path.file_name().and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(LOG_SUFFIX)).ok_or("invalid match log basename")?;
        if journal::is_live(&entry.item.path) || stringify(FilePin::read(&entry.item.path))? != Some(entry.pin.clone())
            || stringify(FilePin::read(&Self::marker_path(&entry.item.path, session)))? != entry.log.as_ref().and_then(|log| log.marker.clone())
        {
            return Err("The match log changed. Review deletion again.".into());
        }
        let data = read_journal(&entry.item.path)?;
        let duel = entry.expected.as_ref().and_then(|value| value["duel"].as_u64()).ok_or("no reviewed duel")?;
        let name = entry.item.path.file_name().and_then(|name| name.to_str()).ok_or("no journal basename")?;
        let mut record = derive_duel(&data, duel as usize, &app.journal_ctx(name, None))?;
        let id = &entry.item.id;
        if record["id"].as_str() != Some(id) || existing(app, &record)? { return Err("Reviewed game is no longer missing.".into()); }
        decklight_analysis::complete_v2(&mut record, app.analysis_ctx())?;
        let path = stringify(record_path(&self.root, id))?;
        forget_review(app, &path, id)?;
        self.save(app, &record, &path, false)
    }

    fn set_star(&mut self, args: &Value) -> Result<Value, Fail> {
        let mut ids = requested_ids(args, self.previews.allowance())?;
        if let Some(id) = args["id"].as_str() { ids.insert(id.to_owned()); }
        let starred = args["keep"].as_bool().or_else(|| args["starred"].as_bool()).ok_or("Choose whether to star the game.")?;
        let mut next = self.settings.clone();
        for id in &ids {
            if stringify(regular(&stringify(record_path(&self.root, id))?))?.is_none() {
                return Err(crate::i18n::storage_text("server.storage.game_missing").into());
            }
            if starred { next.stars.insert(id.clone()); }
            else { next.stars.remove(id); }
        }
        self.persist(next, true)?;
        Ok(json!({"ids": ids, "starred": starred}))
    }

    fn usage(&self, app: &App) -> Outcome<Value> {
        let snapshot = self.snapshot(app)?;
        let lan = self.items(Kind::Lan, &snapshot)?;
        let trash = self.items(Kind::Trash, &snapshot)?;
        let analysis = self.items(Kind::Analysis, &snapshot)?;
        let totals = |items: &[Item]| json!({
            "bytes": items.iter().map(|g| g.bytes).sum::<u64>(),
            "count": items.len(),
            "protected_bytes": items.iter().filter(|g| g.protected || g.starred).map(|g| g.bytes).sum::<u64>(),
            "reclaimable_bytes": items.iter().filter(|g| !g.protected && !g.starred).map(|g| g.bytes).sum::<u64>(),
        });
        let root = &app.root;
        let mut paths = vec![
            ("index", self.root.join("index.sqlite")), ("index", self.root.join("index.sqlite-wal")),
            ("index", self.root.join("index.sqlite-shm")), ("ask_history", app.ask_dir.clone()),
            ("user_data", app.user_decks_dir.clone()), ("user_data", root.join("user/primers/studied")),
            ("user_data", root.join("runs/app/online/servers.json")), ("user_data", root.join("runs/app/online/servers.json.tmp")),
            ("protected", root.join("config/app/online_servers.json")), ("protected", root.join("data/primers/studied")),
            ("protected", root.join("data/cards/packs")), ("protected", app.onnx_dir.clone()),
            ("protected", self.root.join("state.json")), ("protected", self.root.join("state.json.bak")),
            ("protected", self.root.join(".records.lock")), ("protected", self.root.join("rooms/index.sqlite")),
            ("protected", root.join(".assets")), ("protected", root.join(".assets_id")),
            ("protected", root.join("settings.json")), ("protected", root.join(".asset-storage.lock")),
            ("downloads", root.join("downloads")), ("downloads", root.join("answer")),
            ("cache", root.join("models/cache")), ("cache", root.join(".trash")),
            ("protected", root.join(".storage-previews")),
            ("logs", root.join("logs")),
        ];
        if let Some(parent) = self.root.parent() { paths.push(("protected", parent.join("install_id"))); }
        for item in snapshot.games.iter().chain(lan.iter()).chain(trash.iter()).chain(analysis.iter()) {
            paths.push(("classified", item.path.clone()));
        }
        for log in snapshot.logs.values() { paths.push(("classified", log.path.clone())); }
        let rooms = stringify(subdir(&self.root, "rooms"))?;
        let replays = match fs::read_dir(&rooms) {
            Ok(entries) => entries.filter_map(|entry| match entry {
                Ok(entry) => Some(entry.path()),
                Err(e) => { eprintln!("ALERT storage: inspecting {}: {e}", rooms.display()); None }
            }).filter(|path| path.extension().is_some_and(|ext| ext == "yrpX" || ext == "yrpx")).collect::<Vec<_>>(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e.to_string()),
        };
        paths.extend(replays.into_iter().map(|path| ("room_replays", path)));
        if app.assets.owns_art() { paths.push(("art", app.pics_dir.clone())); }
        if app.assets.owns_models() { paths.push(("models", root.join("models"))); }
        paths.push(("record_overhead", self.root.clone()));
        let mut inventory = inventory(paths.iter().map(|(kind, path)| (*kind, path.as_path())));
        inventory.remove("classified");
        let over = self.settings.limit().map_or(0, |limit| snapshot.budget.saturating_sub(limit));
        let protected_logs = snapshot.logs.values().filter(|log| log.pin.protected).collect::<Vec<_>>();
        Ok(json!({
            "games": totals(&snapshot.games), "lan": totals(&lan), "trash": totals(&trash), "analysis": totals(&analysis),
            "logs": {"count": snapshot.logs.len(), "bytes": snapshot.logs.values().map(|log| log.pin.file.bytes).sum::<u64>(),
                "protected_count": protected_logs.len(), "protected_bytes": protected_logs.iter().map(|log| log.pin.file.bytes).sum::<u64>(),
                "full_count": snapshot.full_count, "full_bytes": snapshot.full_bytes},
            "owned": inventory, "asset_status": app.assets.status(), "system_managed": ["share", "preferences", "webview_cache"],
            "budget_bytes": snapshot.budget, "budget_unavailable": snapshot.budget_unknown, "limit_mib": self.settings.limit_mib, "suspended": self.settings.suspended,
            "over_limit_bytes": over, "over_limit": (over > 0).then(|| Fail::from(over_limit(over)).json()), "last_report": self.settings.last_report,
            "notices": self.notices,
        }))
    }
}

fn size_of_record(record: &Value) -> Outcome<u64> {
    #[derive(Default)]
    struct Length(u64);
    impl io::Write for Length {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len() as u64;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    let mut compressed = flate2::write::GzEncoder::new(Length::default(), flate2::Compression::default());
    serde_json::to_writer(&mut compressed, record).map_err(|err| err.to_string())?;
    Ok(stringify(compressed.finish())?.0)
}

/// Size as the Storage mocks show it: one decimal under 10 MB, whole MB above.
fn mb(bytes: u64) -> String {
    let mb = bytes as f64 / 1_000_000.0;
    if mb < 10.0 { format!("{mb:.1} MB") } else { format!("{mb:.0} MB") }
}

fn full_kept(n: u64, bytes: u64) -> English {
    let size = mb(bytes);
    English::new(format!("{n} full logs ({size}) kept. Review their retention reasons in Online match logs"),
        Text::new("server.storage.full_kept").int("n", n as i64).string("size", &size))
}

fn logs_protected(n: u64, bytes: u64) -> English {
    let size = mb(bytes);
    English::new(format!("{n} logs ({size}) kept because their games are starred or live"),
        Text::new("server.storage.logs_protected").int("n", n as i64).string("size", &size))
}

fn over_limit(bytes: u64) -> English {
    let size = mb(bytes);
    English::new(format!("Over your limit by {size}"), Text::new("server.storage.over_limit").string("size", &size))
}

pub(crate) fn message_cases() -> [English; 7] {
    [check_message("example", "read failed"), recovered(3), lan_found(3), cap_stopped(3),
        full_kept(3, 1_250_000), logs_protected(3, 1_250_000), over_limit(1_250_000)]
}

fn retention(reason: Option<&str>) -> Value {
    match reason {
        Some("orphan") => notice("server.storage.orphan"),
        Some("unclean") => notice("server.storage.unclean"),
        Some("verification_failed") => notice("server.storage.verify_failed"),
        Some("missing_receipts") => notice("server.storage.receipts_missing"),
        Some("full_unknown") => notice("server.storage.full_unknown"),
        _ => Value::Null,
    }
}

pub(crate) fn accepts(command: &str) -> bool {
    matches!(command, "storage_usage" | "storage_items" | "storage_delete_preview" | "storage_delete_confirm"
        | "storage_rebuild_preview" | "storage_rebuild_confirm" | "storage_lan_restore_preview" | "storage_lan_restore_confirm"
        | "storage_cap_preview" | "storage_cap_confirm" | "storage_preview_dismiss" | "storage_journal" | "game_keep")
}

pub(crate) fn dispatch(app: &App, command: &str, args: &Value) -> Result<Value, Fail> {
    // Asset confirmation releases the records mutex while hashing. A duplicate waits for its report.
    let _confirmation = (command == "storage_delete_confirm").then(|| app.storage.delete_confirm.lock()
        .unwrap_or_else(|e| e.into_inner()));
    if command == "storage_delete_confirm" {
        let id = args["preview_id"].as_str().ok_or_else(expired)?;
        let manifest = {
            let mut state = app.storage.lock();
            if let Some((Action::Delete, result)) = state.reports.get(id) { return Ok(result.clone()); }
            if state.previews.get(id).is_some_and(|p| p.manifest.is_some()) {
                state.previews.take(id).and_then(|p| p.manifest)
            } else { None }
        };
        if let Some(manifest) = manifest {
            let result = crate::storage_assets::confirm(app, &manifest);
            let response = match result {
                Ok(result) => result,
                Err(e) => json!({"error": e.json(), "removed_count": 0, "reclaimed_bytes": 0}),
            };
            let mut state = app.storage.lock();
            if response["error"].is_null() && state.settings_available {
                let mut next = state.settings.clone();
                next.last_report = Some(response.clone());
                if let Err(e) = state.persist(next, true) { eprintln!("ALERT storage: {e}"); }
            }
            state.remember(id, Action::Delete, &response);
            return Ok(response);
        }
    }
    if command == "storage_delete_preview" && matches!(parse_kind(&args["kind"])?, Kind::Art | Kind::Models) {
        let kind = parse_kind(&args["kind"])?;
        let allowance = app.storage.lock().previews.allowance();
        let manifest = crate::storage_assets::preview(app, kind == Kind::Art, args, allowance.saturating_sub(128))?;
        let size = manifest.retained_bytes() + 128;
        let id = random_hex(16);
        let mut state = app.storage.lock();
        let preview = Preview { action: Action::Delete, kind, binding: None,
            limit: None, items: Vec::new(), manifest: Some(Arc::new(manifest)), notices: Vec::new(),
            protected_count: 0, protected_bytes: 0, projected_usage: None };
        let response = preview.summary(&id);
        state.previews.insert(id, size, preview, false).map_err(|failure| match failure {
            ReviewError::Oversized => too_large(),
            ReviewError::Full => Fail::from(crate::i18n::storage_text("server.storage.too_many")),
        })?;
        return Ok(response);
    }
    if command == "storage_items" && !args["preview_id"].is_string() {
        let kind = parse_kind(&args["kind"])?;
        if matches!(kind, Kind::Art | Kind::Models) {
            let offset = args["offset"].as_u64().unwrap_or(0) as usize;
            let limit = args["limit"].as_u64().unwrap_or(30).clamp(1, 100) as usize;
            return crate::storage_assets::items(app, kind == Kind::Art, args, offset, limit);
        }
    }
    let mut state = app.storage.lock();
    state.ready(app)?;
    let preview_id = || args["preview_id"].as_str().ok_or_else(expired);
    match command {
        "storage_usage" => Ok(state.usage(app)?),
        "game_keep" => state.set_star(args),
        "storage_delete_preview" => state.preview(app, Action::Delete, args),
        "storage_rebuild_preview" => state.preview(app, Action::Rebuild, args),
        "storage_lan_restore_preview" => state.preview(app, Action::Restore, args),
        "storage_cap_preview" => state.preview(app, Action::Cap, args),
        "storage_delete_confirm" => state.confirm(app, Action::Delete, preview_id()?),
        "storage_rebuild_confirm" => state.confirm(app, Action::Rebuild, preview_id()?),
        "storage_lan_restore_confirm" => state.confirm(app, Action::Restore, preview_id()?),
        "storage_cap_confirm" => state.confirm(app, Action::Cap, preview_id()?),
        "storage_preview_dismiss" => Ok(json!({"dismissed": state.previews.take(preview_id()?).is_some()})),
        "storage_items" => {
            let offset = args["offset"].as_u64().unwrap_or(0) as usize;
            let limit = args["limit"].as_u64().unwrap_or(30).clamp(1, 100) as usize;
            if args["preview_id"].is_string() {
                let preview = state.previews.get(preview_id()?).ok_or_else(expired)?;
                if preview.binding.is_some_and(|binding| !binding.current(state.generation, state.policy)) { return Err(expired()); }
                if let Some(manifest) = preview.manifest.clone() {
                    drop(state);
                    return crate::storage_assets::page(&manifest, offset, limit);
                }
                let items = preview.items.iter().skip(offset).take(limit).map(|item| &item.item).collect::<Vec<_>>();
                return Ok(json!({"items": items, "total": preview.items.len()}));
            }
            let snapshot = state.snapshot(app)?;
            let kind = parse_kind(&args["kind"])?;
            let items = state.items(kind, &snapshot)?;
            let page = items.iter().skip(offset).take(limit).map(|item| {
                let mut row = json!(item);
                if item.kind == Kind::Logs { row["retention"] = retention(item.reason); }
                row
            }).collect::<Vec<_>>();
            Ok(json!({"items": page, "total": items.len()}))
        }
        "storage_journal" => {
            let id = args["id"].as_str().filter(|id| valid_id(id)).ok_or("Invalid match log ID.")?;
            let snapshot = state.snapshot(app)?;
            let log = snapshot.logs.get(id).ok_or("Match log is unavailable.")?;
            let head = if log.pin.slim {
                stringify(format::inspect_slim(&log.path))?.ok_or("Match log format changed.")?.head
            } else { read_journal(&log.path)?.head };
            let duels = log.ids.iter().enumerate().map(|(duel, id)| {
                let available = log.pin.links.contains(id);
                json!({"id": id, "duel": duel, "available": available,
                    "notice": (!available && log.pin.slim).then(|| notice("server.storage.payload_missing"))})
            }).collect::<Vec<_>>();
            Ok(json!({"id": id, "head": head, "slim": log.pin.slim, "settled": log.settled,
                "duels": duels, "retention": retention(log.reason)}))
        }
        _ => Err(Fail::from("Unknown storage command.")),
    }
}

#[cfg(test)]
#[path = "storage_tests.rs"]
pub(crate) mod tests;
