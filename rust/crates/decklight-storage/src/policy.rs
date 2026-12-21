//! Storage identities, inventory and review state independent of the duel engine.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{fixture, invalid, sha256};

pub const RECORD_SUFFIX: &str = ".match.json.gz";
pub const LOG_SUFFIX: &str = ".journal.jsonl.gz";
pub const REVIEW_LIMIT: usize = 32;

pub fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 128 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

/// Resolve within a previously canonicalized owner root. A symlink is never an owned entry.
pub fn regular(path: &Path) -> io::Result<Option<fs::Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(Some(meta)),
        Ok(_) => Err(invalid(format!("{} is not a regular file", path.display()))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

pub fn subdir(root: &Path, name: &str) -> io::Result<PathBuf> {
    if !valid_id(name) { return Err(invalid("invalid directory name")); }
    let path = root.join(name);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() => Ok(path),
        Ok(_) => Err(invalid(format!("{} is not an owned directory", path.display()))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e),
    }
}

pub fn record_path(dir: &Path, id: &str) -> io::Result<PathBuf> {
    if !valid_id(id) { return Err(invalid("invalid saved game ID")); }
    Ok(dir.join(format!("{id}{RECORD_SUFFIX}")))
}

pub fn entries(dir: &Path, suffix: &str) -> io::Result<Vec<(String, PathBuf)>> {
    let iter = match fs::read_dir(dir) {
        Ok(iter) => iter,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut files = Vec::new();
    for entry in iter {
        let entry = entry?;
        if let Some(id) = entry.file_name().to_str().and_then(|name| name.strip_suffix(suffix)) {
            if !valid_id(id) { return Err(invalid(format!("invalid storage ID {id:?}"))); }
            files.push((id.to_owned(), entry.path()));
        }
    }
    files.sort_unstable();
    Ok(files)
}

pub fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

pub fn create_dir(dir: &Path) -> io::Result<()> {
    if dir.as_os_str().is_empty() || dir.is_dir() { return Ok(()); }
    let parent = dir.parent().ok_or_else(|| invalid("no parent directory"))?;
    create_dir(parent)?;
    match fs::create_dir(dir) {
        Ok(()) => sync_dir(if parent.as_os_str().is_empty() { Path::new(".") } else { parent }),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists && dir.is_dir() => Ok(()),
        Err(e) => Err(e),
    }
}

pub fn durable_rename(source: &Path, destination: &Path) -> io::Result<()> {
    let from = source.parent().ok_or_else(|| invalid("source has no parent"))?;
    let to = destination.parent().ok_or_else(|| invalid("destination has no parent"))?;
    File::open(source)?.sync_all()?;
    fs::rename(source, destination)?;
    sync_dir(to)?;
    if from != to { sync_dir(from)?; }
    Ok(())
}

pub fn durable_unlink(path: &Path) -> io::Result<()> {
    fs::remove_file(path)?;
    sync_dir(path.parent().ok_or_else(|| invalid("file has no parent"))?)
}

pub fn write_json(path: &Path, temp: &Path, value: &impl Serialize) -> io::Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(temp)?;
    let result = serde_json::to_writer(&file, value).map_err(io::Error::from)
        .and_then(|()| durable_rename(temp, path));
    if result.is_err() && temp.exists() {
        if let Err(e) = fs::remove_file(temp) { eprintln!("ALERT storage: {}: {e}", temp.display()); }
    }
    result
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Settlement { Clean, Recovered }

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Marker {
    v: u8,
    pub session: String,
    pub reason: Settlement,
    pub ids: Vec<String>,
}

impl Marker {
    pub fn new(session: &str, reason: Settlement, ids: Vec<String>) -> io::Result<Self> {
        let marker = Self { v: 1, session: session.to_owned(), reason, ids };
        marker.validate(session)?;
        Ok(marker)
    }

    fn validate(&self, session: &str) -> io::Result<()> {
        let mut seen = BTreeSet::new();
        if self.v != 1 || !valid_id(session) || self.session != session || self.ids.is_empty()
            || !self.ids.iter().all(|id| valid_id(id) && seen.insert(id))
        {
            return Err(invalid("invalid settled marker or session binding"));
        }
        Ok(())
    }

    pub fn read(path: &Path, session: &str) -> io::Result<Option<Self>> {
        let Some(meta) = regular(path)? else { return Ok(None) };
        if meta.len() > 1024 * 1024 { return Err(invalid("settled marker too large")); }
        let marker: Self = serde_json::from_reader(File::open(path)?)?;
        marker.validate(session)?;
        Ok(Some(marker))
    }

    pub fn publish(&self, path: &Path, temp: &Path) -> io::Result<()> {
        if regular(path)?.is_some() {
            return Err(io::Error::new(io::ErrorKind::AlreadyExists, "match log already settled"));
        }
        write_json(path, temp, self)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct FilePin {
    pub bytes: u64,
    pub sha256: String,
}

impl FilePin {
    pub fn read(path: &Path) -> io::Result<Option<Self>> {
        regular(path)?.map(|meta| Ok(Self { bytes: meta.len(), sha256: sha256(path)? })).transpose()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Candidate {
    pub id: String,
    pub when: Option<i64>,
    pub bytes: u64,
    pub starred: bool,
    pub protected: bool,
    pub log: Option<String>,
}

impl Candidate {
    pub fn eligible(&self, before: Option<i64>) -> bool {
        !self.starred && !self.protected && before.is_none_or(|cutoff| self.when.is_some_and(|t| t < cutoff))
    }
}

pub fn oldest(items: impl IntoIterator<Item = Candidate>) -> Vec<Candidate> {
    let mut eligible: Vec<_> = items.into_iter().filter(|item| item.when.is_some() && item.eligible(None)).collect();
    eligible.sort_unstable_by(|a, b| (a.when, &a.id).cmp(&(b.when, &b.id)));
    eligible
}

pub struct BudgetLog {
    pub bytes: u64,
    pub removable: bool,
}

pub fn cap_candidates(items: impl IntoIterator<Item = Candidate>, logs: &BTreeMap<String, BudgetLog>, limit: u64) -> Vec<Candidate> {
    let items: Vec<_> = items.into_iter().collect();
    let mut counts = BTreeMap::new();
    let mut usage = 0u64;
    for item in &items {
        usage = usage.saturating_add(item.bytes);
        if let Some(log) = &item.log {
            let count = counts.entry(log.clone()).or_insert(0usize);
            if *count == 0 { usage = usage.saturating_add(logs.get(log).map_or(0, |entry| entry.bytes)); }
            *count += 1;
        }
    }
    let mut plan = Vec::new();
    for item in oldest(items) {
        if usage <= limit { break; }
        usage = usage.saturating_sub(item.bytes);
        if let Some(log) = &item.log {
            let count = counts.get_mut(log).expect("counted every game");
            *count -= 1;
            if *count == 0 && let Some(entry) = logs.get(log) && entry.removable {
                usage = usage.saturating_sub(entry.bytes);
            }
        }
        plan.push(item);
    }
    plan
}

#[derive(Default)]
pub struct TrashEvidence {
    pub unknown: bool,
    pub disputed: BTreeSet<String>,
}

impl TrashEvidence {
    pub fn eligible(&self, id: &str, verified: bool) -> bool {
        verified && !self.unknown && !self.disputed.contains(id)
    }
}

#[derive(Clone, Copy)]
pub struct Binding {
    generation: u64,
    policy: Option<u64>,
}

impl Binding {
    pub fn new(generation: u64, policy: Option<u64>) -> Self { Self { generation, policy } }
    pub fn current(self, generation: u64, policy: u64) -> bool {
        self.generation == generation && self.policy.is_none_or(|reviewed| reviewed == policy)
    }
}

/// Bounded insertion order, used independently for previews and consumed reports.
pub struct Reviews<T> {
    items: VecDeque<(String, usize, T)>,
    bytes: usize,
    allowance: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ReviewError { Oversized, Full }

impl<T> Reviews<T> {
    pub fn new(allowance: usize) -> Self {
        Self { items: VecDeque::new(), bytes: 0, allowance }
    }

    pub fn allowance(&self) -> usize { self.allowance }

    pub fn insert(&mut self, id: String, size: usize, item: T, evict_for_bytes: bool) -> Result<(), ReviewError> {
        if size > self.allowance { return Err(ReviewError::Oversized); }
        if self.items.len() == REVIEW_LIMIT { self.evict(); }
        while size > self.allowance - self.bytes {
            if !evict_for_bytes { return Err(ReviewError::Full); }
            self.evict();
        }
        self.bytes += size;
        self.items.push_back((id, size, item));
        Ok(())
    }

    fn evict(&mut self) {
        if let Some((_, size, _)) = self.items.pop_front() { self.bytes -= size; }
    }

    pub fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        self.items.retain(|(_, size, item)| {
            if keep(item) { true } else {
                self.bytes -= size;
                false
            }
        });
    }

    pub fn get(&self, id: &str) -> Option<&T> {
        self.items.iter().find(|(key, _, _)| key == id).map(|(_, _, item)| item)
    }

    pub fn take(&mut self, id: &str) -> Option<T> {
        let index = self.items.iter().position(|(key, _, _)| key == id)?;
        let (_, size, item) = self.items.remove(index)?;
        self.bytes -= size;
        Some(item)
    }
}

#[derive(Default, Serialize)]
pub struct Usage {
    pub bytes: u64,
    pub files: u64,
    pub unavailable: u64,
}

/// Roots with greater specificity should come first. Ignore symlinks, count every owned path once.
pub fn inventory<'a>(roots: impl IntoIterator<Item = (&'a str, &'a Path)>) -> BTreeMap<String, Usage> {
    let mut visited = BTreeSet::new();
    let mut totals = BTreeMap::new();
    for (kind, root) in roots {
        let usage = totals.entry(kind.to_owned()).or_insert_with(Usage::default);
        let mut pending = vec![root.to_owned()];
        while let Some(path) = pending.pop() {
            match fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_dir() => match fs::read_dir(&path) {
                    Ok(entries) => for entry in entries {
                        match entry {
                            Ok(entry) => pending.push(entry.path()),
                            Err(_) => usage.unavailable += 1,
                        }
                    },
                    Err(_) => usage.unavailable += 1,
                },
                Ok(meta) if meta.is_file() => match path.canonicalize() {
                    Ok(path) if visited.insert(path.clone()) => {
                        usage.bytes += meta.len();
                        usage.files += 1;
                    }
                    Ok(_) => {}
                    Err(_) => usage.unavailable += 1,
                },
                Ok(_) => usage.unavailable += 1,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(_) => usage.unavailable += 1,
            }
        }
    }
    totals
}

#[derive(Deserialize, Serialize)]
pub struct ManifestEntry {
    pub relative: PathBuf,
    pub pin: FilePin,
}

impl ManifestEntry {
    pub fn path(&self, root: &Path) -> io::Result<PathBuf> {
        use std::path::Component;
        if !fixture::is_digest(&self.pin.sha256) { return Err(invalid("invalid manifest digest")); }
        let mut out = root.to_owned();
        let mut components = self.relative.components().peekable();
        if components.peek().is_none() { return Err(invalid("empty manifest path")); }
        while let Some(component) = components.next() {
            let Component::Normal(segment) = component else { return Err(invalid("unscoped manifest path")); };
            out.push(segment);
            if components.peek().is_some() && !fs::symlink_metadata(&out)?.is_dir() {
                return Err(invalid("not an owned manifest directory"));
            }
        }
        Ok(out)
    }
}
