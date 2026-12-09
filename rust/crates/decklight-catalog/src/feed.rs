//! Catalog v2: provider rows, the `catalog update` path and the zero-request `catalog check`.
//!
//! One rule shapes this module: the feed is newest-first and shifts, so an offset-keyed cache can
//! never tell "new row" from "row I already have at another offset". Every update therefore
//! re-reads from offset 0 and merges by `id`; the page files under the cache directory are a page
//! store for idempotence, not a skip list. A second update that sees an all-known page 0 stops
//! after one request and rewrites no record, so the catalog bytes are unchanged.
//!
//! The normalizer keeps the provider's facts exactly: a missing date, placement, player or section
//! stays missing. `tournamentPlayerName` is dropped at fetch time; `player` is never written.
//! `format` is the feed's category tag, while `category_marker` records whether the row itself
//! carried the `(TCG)` marker (2021–2023 rows often do not, and that is never a filter).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::live;
use crate::{
    ArchetypeSource, Catalog, CatalogCounts, CatalogError, CategoryMarker, DateSource, Format,
    FormatSource, ImportBasis, Record, SCHEMA_V2, SectionCounts, Sections, SourceGroup,
    SourceTerms, canonical_value, catalog_json, list_sha256, record_sha256, slugify, validate_day,
};

/// The built-in source id named by the release command.
pub const SOURCE_YGOPRODECK_TCG: &str = "ygoprodeck-tcg";

const USER_AGENT: &str = "Decklight/0.1 catalog update";
const DEFAULT_RATE_MS: u64 = 2_000;
const DEFAULT_PAGE_BYTES: usize = 1 << 20;

// ---------------------------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum FeedError {
    /// Terms forbid an update (exit 6).
    Refused(String),
    /// The provider is unavailable (exit 5).
    Unavailable(String),
    /// A row or the catalog is not what the schema says (exit 1).
    Invalid(String),
    /// A missing/invalid option or path (exit 2).
    Usage(String),
}

impl std::fmt::Display for FeedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FeedError::Refused(msg)
            | FeedError::Unavailable(msg)
            | FeedError::Invalid(msg)
            | FeedError::Usage(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for FeedError {}

impl From<CatalogError> for FeedError {
    fn from(value: CatalogError) -> Self {
        match value {
            CatalogError::Io { .. } => FeedError::Usage(value.to_string()),
            _ => FeedError::Invalid(value.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Source spec

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceSpec {
    /// The catalog's source id, e.g. `ygoprodeck-tcg`.
    pub id: String,
    /// The provider's own name, e.g. `ygoprodeck`.
    pub provider: String,
    /// The catalog format tag carried by every row of this feed (`tcg`, `genesys`, …).
    pub feed: String,
    /// The page endpoint, without a query string.
    pub endpoint: String,
    /// The provider's `format` query value, e.g. `Tournament Meta Decks`.
    pub category: String,
    pub terms: SourceTerms,
    /// Minimum gap between requests. A source file may lower it; the built-in stays at 2 s.
    #[serde(default = "default_rate_ms")]
    pub rate_ms: u64,
    /// Per-page byte cap.
    #[serde(default = "default_page_bytes")]
    pub page_bytes: usize,
}

fn default_rate_ms() -> u64 {
    DEFAULT_RATE_MS
}

fn default_page_bytes() -> usize {
    DEFAULT_PAGE_BYTES
}

impl SourceSpec {
    pub fn format(&self) -> Result<Format, FeedError> {
        Format::parse(&self.feed).ok_or_else(|| {
            FeedError::Usage(format!(
                "source {:?}: feed {:?} is not tcg, ocg, genesys or genesys_ocg",
                self.id, self.feed
            ))
        })
    }

    fn group(&self, records: usize, fetched: Option<String>) -> SourceGroup {
        SourceGroup {
            id: self.id.clone(),
            kind: ImportBasis::ProviderJson,
            path: None,
            fetched,
            records,
            provider: Some(self.provider.clone()),
            feed: Some(self.feed.clone()),
            endpoint: Some(self.endpoint.clone()),
            terms: Some(self.terms.clone()),
        }
    }
}

/// The one built-in source; `--source` also accepts a path to a JSON `SourceSpec` (used by the
/// tests, a new feed, or a reproduction) so an update never needs a compiled-in host.
pub fn builtin_source(id: &str) -> Option<SourceSpec> {
    (id == SOURCE_YGOPRODECK_TCG).then(|| SourceSpec {
        id: SOURCE_YGOPRODECK_TCG.to_string(),
        provider: live::PROVIDER.to_string(),
        feed: "tcg".to_string(),
        endpoint: live::ENDPOINT.to_string(),
        category: live::CATEGORY_TCG.to_string(),
        terms: SourceTerms {
            url: "https://ygoprodeck.com/api-guide/".to_string(),
            read: "2026-12-07".to_string(),
            allow: "yes_undocumented".to_string(),
            why: "the deck endpoint is undocumented on the API guide; robots.txt permits all paths and no linked ToS forbids it"
                .to_string(),
            rate: "1 request / 2 s".to_string(),
            store: "data/cache/catalog/ygoprodeck".to_string(),
        },
        rate_ms: DEFAULT_RATE_MS,
        page_bytes: DEFAULT_PAGE_BYTES,
    })
}

pub fn resolve_source(value: &str) -> Result<SourceSpec, FeedError> {
    if let Some(spec) = builtin_source(value) {
        return Ok(spec);
    }
    let path = Path::new(value);
    if path.is_file() {
        let text = fs::read_to_string(path).map_err(|error| {
            FeedError::Usage(format!("cannot read source {}: {error}", path.display()))
        })?;
        let spec: SourceSpec = serde_json::from_str(&text).map_err(|error| {
            FeedError::Usage(format!("{}: invalid source JSON: {error}", path.display()))
        })?;
        if spec.id.trim().is_empty() {
            return Err(FeedError::Usage(format!(
                "{}: source id is empty",
                path.display()
            )));
        }
        return Ok(spec);
    }
    Err(FeedError::Usage(format!(
        "unknown source {value:?}: use {SOURCE_YGOPRODECK_TCG} or a path to a source JSON"
    )))
}

// ---------------------------------------------------------------------------------------------
// Update

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub source: String,
    pub since: Option<String>,
    pub max_requests: usize,
    pub cache: PathBuf,
    pub out: PathBuf,
    pub refresh: bool,
    /// Read the page store under `cache` only; no request is made. Terms are still recorded in the
    /// output group but are not a refusal, because nothing is fetched.
    pub offline: bool,
    /// Tracked list directories imported into the catalogue after the feed rows (`pool`,
    /// `meta-2026-11`, `gauntlet`). A tracked record wins an id collision with a feed row.
    pub add_lists: Vec<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateReport {
    pub source_id: String,
    pub out: String,
    pub requests: usize,
    pub pages: usize,
    pub rows: usize,
    pub added: usize,
    pub changed: usize,
    pub unchanged: usize,
    pub rejected: usize,
    pub records: usize,
    pub content_sha256: String,
    pub truncated: bool,
    pub stopped: String,
    pub since: Option<String>,
    pub refresh: bool,
    pub offline: bool,
}

pub trait PageFetcher {
    fn get(&mut self, url: &str, max_bytes: usize) -> Result<String, FeedError>;
}

/// `--offline`: the page store is the input. The offset is read back from the URL the loop would
/// have requested, so the same page contract and the same merge apply.
struct CachedFetcher {
    dir: PathBuf,
}

impl PageFetcher for CachedFetcher {
    fn get(&mut self, url: &str, _max_bytes: usize) -> Result<String, FeedError> {
        let offset = url
            .rsplit_once("offset=")
            .map(|(_, tail)| tail.split('&').next().unwrap_or(tail))
            .ok_or_else(|| FeedError::Invalid(format!("{url}: no offset in the page URL")))?;
        let path = self.dir.join(format!("page-{offset}.json"));
        fs::read_to_string(&path).map_err(|e| {
            FeedError::Unavailable(format!("offline page {}: {e}", path.display()))
        })
    }
}

struct HttpFetcher {
    agent: ureq::Agent,
}

impl HttpFetcher {
    fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(5))
            .timeout(Duration::from_secs(30))
            .redirects(0)
            .user_agent(USER_AGENT)
            .build();
        Self { agent }
    }
}

impl PageFetcher for HttpFetcher {
    fn get(&mut self, url: &str, max_bytes: usize) -> Result<String, FeedError> {
        let response = self
            .agent
            .get(url)
            .set("Accept", "application/json")
            .call()
            .map_err(|error| FeedError::Unavailable(format!("{url}: {error}")))?;
        let mut data = Vec::new();
        response
            .into_reader()
            .take((max_bytes + 1) as u64)
            .read_to_end(&mut data)
            .map_err(|error| {
                FeedError::Unavailable(format!("{url}: could not read the answer ({error})"))
            })?;
        if data.len() > max_bytes {
            return Err(FeedError::Invalid(format!(
                "{url}: answer is larger than the {max_bytes}-byte cap"
            )));
        }
        String::from_utf8(data)
            .map_err(|_| FeedError::Unavailable(format!("{url}: the answer is not UTF-8")))
    }
}

pub fn update(options: &UpdateOptions) -> Result<UpdateReport, FeedError> {
    if options.max_requests == 0 {
        return Err(FeedError::Usage("--max-requests must be at least 1".into()));
    }
    if let Some(since) = &options.since {
        validate_day(since).map_err(|msg| FeedError::Usage(format!("--since {msg}")))?;
    }
    let source = resolve_source(&options.source)?;
    source.format()?;
    if !options.offline && !source.terms.permits_update() {
        return Err(FeedError::Refused(format!(
            "source {} is refused: terms {} say allow={:?}; no request was made",
            source.id, source.terms.url, source.terms.allow
        )));
    }
    if options.offline {
        let mut fetcher = CachedFetcher { dir: options.cache.clone() };
        return update_with(&source, options, &mut fetcher);
    }
    let mut fetcher = HttpFetcher::new();
    update_with(&source, options, &mut fetcher)
}

pub fn update_with(
    source: &SourceSpec,
    options: &UpdateOptions,
    fetcher: &mut dyn PageFetcher,
) -> Result<UpdateReport, FeedError> {
    let format = source.format()?;

    // An existing full catalog is merged, not replaced; it must already be v2.
    let (mut records_by_id, previous_sources, catalog_version, notes) =
        if options.out.is_file() {
            let text = fs::read_to_string(&options.out).map_err(|error| {
                FeedError::Usage(format!("cannot read {}: {error}", options.out.display()))
            })?;
            let catalog = Catalog::from_json(&text).map_err(|error| {
                FeedError::Invalid(format!("{}: {error}", options.out.display()))
            })?;
            if catalog.schema != SCHEMA_V2 {
                return Err(FeedError::Invalid(format!(
                    "{}: update merges a v2 catalog, found schema {:?}",
                    options.out.display(),
                    catalog.schema
                )));
            }
            let records: BTreeMap<String, Record> = catalog
                .records
                .into_iter()
                .map(|record| (record.id.clone(), record))
                .collect();
            (records, catalog.sources, catalog.catalog_version, catalog.notes)
        } else {
            (
                BTreeMap::new(),
                Vec::new(),
                "tournament-v2".to_string(),
                v2_notes(),
            )
        };
    let known: BTreeSet<String> = records_by_id.keys().cloned().collect();

    fs::create_dir_all(&options.cache).map_err(|error| {
        FeedError::Usage(format!(
            "cannot create cache {}: {error}",
            options.cache.display()
        ))
    })?;

    let today = today_utc();
    let mut report = UpdateReport {
        source_id: source.id.clone(),
        out: options.out.display().to_string(),
        requests: 0,
        pages: 0,
        rows: 0,
        added: 0,
        changed: 0,
        unchanged: 0,
        rejected: 0,
        records: 0,
        content_sha256: String::new(),
        truncated: false,
        stopped: "unknown".to_string(),
        since: options.since.clone(),
        refresh: options.refresh,
        offline: options.offline,
    };

    let mut offset = 0usize;
    let mut page_size: Option<usize> = None;
    let mut last_request: Option<Instant> = None;
    loop {
        if report.requests >= options.max_requests {
            report.truncated = true;
            report.stopped = "max-requests".to_string();
            break;
        }
        if let Some(last) = last_request
            && source.rate_ms > 0
            && !options.offline
        {
            let gap = Duration::from_millis(source.rate_ms);
            let elapsed = last.elapsed();
            if elapsed < gap {
                std::thread::sleep(gap - elapsed);
            }
        }
        let url = page_url(source, offset);
        let body = fetcher.get(&url, source.page_bytes)?;
        last_request = Some(Instant::now());
        report.requests += 1;

        if !options.offline {
            let page_path = options.cache.join(format!("page-{offset}.json"));
            fs::write(&page_path, &body).map_err(|error| {
                FeedError::Usage(format!("cannot write {}: {error}", page_path.display()))
            })?;
        }

        let rows = parse_page(&body, &url)?;
        if rows.is_empty() {
            report.stopped = "empty-page".to_string();
            break;
        }
        report.pages += 1;
        report.rows += rows.len();
        if let Some(size) = page_size {
            if rows.len() > size {
                return Err(FeedError::Invalid(format!(
                    "{url}: {} rows after a {size}-row page; the offset contract changed",
                    rows.len()
                )));
            }
        } else {
            page_size = Some(rows.len());
        }
        let short_page = page_size.is_some_and(|size| rows.len() < size);

        let mut parsed = Vec::with_capacity(rows.len());
        for row in &rows {
            match record_from_row(row, source, format, &today) {
                Ok(record) => parsed.push(record),
                // A row the provider cannot express (no event name, a bad passcode) is counted
                // and dropped; a feed-wide failure still leaves zero records and refuses to write.
                Err(_) => report.rejected += 1,
            }
        }
        let all_known = parsed.iter().all(|record| known.contains(&record.id));
        let page_newer = options.since.as_deref().is_some_and(|since| {
            parsed.iter().any(|record| {
                record
                    .event_date
                    .as_deref()
                    .is_some_and(|day| day >= since)
            })
        });

        for record in parsed {
            match records_by_id.get(&record.id) {
                Some(old) if same_listing(old, &record) => report.unchanged += 1,
                Some(_) => {
                    report.changed += 1;
                    records_by_id.insert(record.id.clone(), record);
                }
                None => {
                    report.added += 1;
                    records_by_id.insert(record.id.clone(), record);
                }
            }
        }

        if short_page {
            report.stopped = "short-page".to_string();
            break;
        }
        if !options.refresh && all_known && !page_newer {
            report.stopped = "all-known".to_string();
            break;
        }
        offset += rows.len();
    }

    if records_by_id.is_empty() {
        return Err(FeedError::Invalid(
            "the feed produced no records; refusing to write an empty catalog".into(),
        ));
    }

    let mut groups: BTreeMap<String, SourceGroup> = previous_sources
        .into_iter()
        .map(|group| (group.id.clone(), group))
        .collect();
    for dir in &options.add_lists {
        let imported = crate::prior::import_lists(dir, None)
            .map_err(|error| FeedError::Invalid(format!("--add-lists: {error}")))?;
        for record in imported.records {
            match records_by_id.get(&record.id) {
                Some(existing) if existing.list_sha256 == record.list_sha256 => {
                    // The tracked record carries the file's provenance; keep it over the feed row.
                    records_by_id.insert(record.id.clone(), record);
                }
                Some(_) => {
                    return Err(FeedError::Invalid(format!(
                        "{}: a tracked list and a feed row share this id with different lists",
                        record.id
                    )));
                }
                None => {
                    records_by_id.insert(record.id.clone(), record);
                }
            }
        }
        for group in imported.sources {
            groups.insert(group.id.clone(), group);
        }
    }

    let mut records: Vec<Record> = records_by_id.into_values().collect();
    records.sort_by(|left, right| left.id.cmp(&right.id));
    let feed_records: Vec<&Record> = records
        .iter()
        .filter(|record| record.source_id.as_deref() == Some(source.id.as_str()))
        .collect();
    if feed_records.is_empty() {
        return Err(FeedError::Invalid(format!(
            "no record names source {:?}",
            source.id
        )));
    }
    let fetched = feed_records
        .iter()
        .map(|record| record.fetched.as_str())
        .max()
        .map(str::to_string);
    groups.insert(
        source.id.clone(),
        source.group(feed_records.len(), fetched),
    );
    for (id, group) in groups.iter_mut() {
        if id == &source.id {
            continue;
        }
        group.records = records
            .iter()
            .filter(|record| record.source_id.as_deref() == Some(id.as_str()))
            .count();
    }
    groups.retain(|_, group| group.records > 0);
    let sources: Vec<SourceGroup> = groups.into_values().collect();

    let counts = counts_of(&records);
    let content = crate::content_sha256(&records);
    let catalog = Catalog {
        schema: SCHEMA_V2.to_string(),
        catalog_version,
        notes,
        sources,
        counts,
        records,
        content_sha256: content.clone(),
    };
    catalog
        .validate()
        .map_err(|error| FeedError::Invalid(error.to_string()))?;
    let text = catalog_json(&catalog)?;
    if let Some(parent) = options.out.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|error| {
            FeedError::Usage(format!("cannot create {}: {error}", parent.display()))
        })?;
    }
    fs::write(&options.out, text).map_err(|error| {
        FeedError::Usage(format!("cannot write {}: {error}", options.out.display()))
    })?;

    report.records = catalog.records.len();
    report.content_sha256 = content;
    Ok(report)
}

fn v2_notes() -> Vec<String> {
    vec![
        "Schema v2: a provider row carries source_id and url; a tracked record carries source_path."
            .to_string(),
        "event_date is the event date from the provider description or tracked header; fetched is the day the list's content last changed."
            .to_string(),
        "format is the feed's category tag; category_marker records the row's own (TCG) marker and is never a filter."
            .to_string(),
        "player is null: provider player names are dropped at fetch time."
            .to_string(),
        "Passcodes are copied unchanged; no card database is consulted here."
            .to_string(),
    ]
}

fn counts_of(records: &[Record]) -> CatalogCounts {
    let mut by_import: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
    for record in records {
        *by_import.entry(record.import.to_string()).or_default() += 1;
        *by_format
            .entry(
                record
                    .format
                    .map(|format| format.as_str().to_string())
                    .unwrap_or_else(|| "unknown".into()),
            )
            .or_default() += 1;
    }
    CatalogCounts {
        records: records.len(),
        by_import,
        by_format,
    }
}

fn page_url(source: &SourceSpec, offset: usize) -> String {
    let separator = if source.endpoint.contains('?') { '&' } else { '?' };
    format!(
        "{}{separator}format={}&offset={offset}",
        source.endpoint,
        percent_encode(&source.category)
    )
}

fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

fn parse_page(body: &str, url: &str) -> Result<Vec<Value>, FeedError> {
    let value: Value = serde_json::from_str(body)
        .map_err(|_| FeedError::Unavailable(format!("{url}: the answer is not JSON")))?;
    value
        .as_array()
        .cloned()
        .ok_or_else(|| FeedError::Unavailable(format!("{url}: the answer is not a JSON list")))
}

// ---------------------------------------------------------------------------------------------
// Row -> record

/// Convert one 30-key feed row into a v2 record. Never prints or keeps the player name.
pub fn record_from_row(
    entry: &Value,
    source: &SourceSpec,
    format: Format,
    fetched: &str,
) -> Result<Record, FeedError> {
    let deck_num = entry
        .get("deckNum")
        .and_then(live::whole)
        .filter(|number| *number > 0)
        .ok_or_else(|| FeedError::Invalid("row has no positive deckNum".into()))?;
    let name = entry
        .get("deck_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| FeedError::Invalid(format!("row {deck_num} has no deck_name")))?
        .to_string();
    let archetype = slugify(&name);
    if archetype.is_empty() {
        return Err(FeedError::Invalid(format!(
            "row {deck_num}: deck_name {name:?} has no letters or digits"
        )));
    }
    let main = live::raw_section(entry.get("main_deck"))
        .map_err(|error| FeedError::Invalid(format!("row {deck_num}: {error}")))?;
    let extra = live::raw_section(entry.get("extra_deck"))
        .map_err(|error| FeedError::Invalid(format!("row {deck_num}: {error}")))?;
    let side = live::raw_section(entry.get("side_deck"))
        .map_err(|error| FeedError::Invalid(format!("row {deck_num}: {error}")))?;
    let sections = Sections { main, extra, side };
    let text = entry
        .get("deck_description")
        .and_then(Value::as_str)
        .map(live::strip_html)
        .unwrap_or_default();

    let marker = if field_line(&text, "category:")
        .is_some_and(|line| line.to_ascii_lowercase().contains("(tcg)"))
    {
        CategoryMarker::Tcg
    } else {
        CategoryMarker::Absent
    };

    let (description_event, description_date) = tournament_segment(&text);
    let event = entry
        .get("tournamentName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or(description_event)
        .ok_or_else(|| FeedError::Invalid(format!("row {deck_num} has no event name")))?;
    let placement = entry
        .get("tournamentPlacement")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or_else(|| {
            field_line(&text, "placement:")
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        });
    let placement_rank = placement.as_deref().and_then(live::placement_rank);
    let player_count = entry
        .get("tournamentPlayerCount")
        .and_then(live::whole)
        .and_then(|count| u32::try_from(count).ok());
    let url = provider_url(entry, deck_num);

    let mut record = Record {
        id: format!("{}:{deck_num}", source.provider),
        provider: source.provider.clone(),
        url: Some(url),
        event,
        event_date: description_date.clone(),
        date_source: if description_date.is_some() {
            DateSource::ProviderDescription
        } else {
            DateSource::Unknown
        },
        format: Some(format),
        format_source: FormatSource::ProviderCategory,
        archetype,
        archetype_label: name,
        player: None,
        player_source: crate::PlayerSource::Unknown,
        placement,
        placement_rank,
        import: ImportBasis::ProviderJson,
        source_path: String::new(),
        fetched: fetched.to_string(),
        counts: section_counts(&sections),
        list_sha256: list_sha256(&sections),
        sections,
        record_sha256: String::new(),
        source_id: Some(source.id.clone()),
        category_marker: Some(marker),
        player_count,
        archetype_source: Some(ArchetypeSource::Label),
    };
    record.record_sha256 = record_sha256(&record)?;
    Ok(record)
}

fn field_line<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let line = line.trim();
        if line.to_ascii_lowercase().starts_with(prefix) {
            Some(&line[prefix.len()..])
        } else {
            None
        }
    })
}

/// The event name before the last dash, and the last date after it. A segment with no dash has no
/// date: the design's rule is deliberately "after the last dash", never a date in the event name.
///
/// Only a dash followed by whitespace is a separator: the feed writes date ranges as
/// `April 10th-11th 2021`, where the range hyphen is not the event/date separator.
fn tournament_segment(text: &str) -> (Option<String>, Option<String>) {
    let Some(line) = field_line(text, "tournament:") else {
        return (None, None);
    };
    let line = line.trim();
    let split = line
        .char_indices()
        .filter(|(_, ch)| matches!(ch, '-' | '–' | '—'))
        .filter(|(index, ch)| {
            line[index + ch.len_utf8()..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        })
        .last()
        .map(|(index, ch)| (index, index + ch.len_utf8()));
    let (event_part, date_part) = match split {
        Some((dash, after)) => (&line[..dash], &line[after..]),
        None => (line, ""),
    };
    let event = event_part
        .trim()
        .trim_end_matches(['-', '–', '—', ':', ' '])
        .trim();
    let event = (!event.is_empty()).then(|| event.to_string());
    (event, last_date(date_part))
}

fn last_date(text: &str) -> Option<String> {
    let mut rest = text;
    let mut found = None;
    loop {
        let Some((day, start)) = live::find_date(rest) else {
            break;
        };
        found = Some(day);
        // `find_date` returns the start of the date, not the bytes consumed; advance past its
        // first character so a date at offset 0 cannot loop forever.
        let advance = start + 1;
        if advance >= rest.len() {
            break;
        }
        rest = &rest[advance..];
    }
    found
}

fn provider_url(entry: &Value, deck_num: u64) -> String {
    let pretty = entry
        .get("pretty_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|slug| {
            !slug.is_empty()
                && slug.len() <= 200
                && slug
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
        });
    match pretty {
        Some(slug) => format!("{}{slug}", live::DECK_PAGE),
        None => format!("{}-{deck_num}", live::DECK_PAGE),
    }
}

fn section_counts(sections: &Sections) -> SectionCounts {
    let one = |name: &str| {
        let section = sections.get(name).expect("known section");
        match section.state {
            crate::SectionState::Absent => None,
            _ => Some(section.count()),
        }
    };
    SectionCounts {
        main: one("main"),
        extra: one("extra"),
        side: one("side"),
    }
}

/// The list content and provenance, excluding the day it was last changed and the hash that
/// covers that day. An unchanged re-read keeps the previous record (and its `fetched`).
fn same_listing(left: &Record, right: &Record) -> bool {
    let stripped = |record: &Record| {
        let mut value = serde_json::to_value(record).expect("record serialises");
        if let Some(object) = value.as_object_mut() {
            object.remove("fetched");
            object.remove("record_sha256");
        }
        canonical_value(value)
    };
    stripped(left) == stripped(right)
}

// ---------------------------------------------------------------------------------------------
// Check

#[derive(Debug, Clone, Serialize)]
pub struct CheckReport {
    pub path: String,
    pub schema: String,
    pub catalog_version: String,
    pub records: usize,
    pub sources: Vec<CheckSource>,
    pub content_sha256: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckSource {
    pub id: String,
    pub kind: String,
    pub records: usize,
    pub fetched: Option<String>,
    pub terms_allow: Option<String>,
}

/// Validate the checked-in catalog: hashes, ids, counts and source terms. No network, no `data/`.
pub fn check(path: &Path) -> Result<CheckReport, CatalogError> {
    let catalog = Catalog::load(path)?;
    Ok(CheckReport {
        path: path.display().to_string(),
        schema: catalog.schema.clone(),
        catalog_version: catalog.catalog_version.clone(),
        records: catalog.records.len(),
        sources: catalog
            .sources
            .iter()
            .map(|source| CheckSource {
                id: source.id.clone(),
                kind: source.kind.to_string(),
                records: source.records,
                fetched: source.fetched.clone(),
                terms_allow: source.terms.as_ref().map(|terms| terms.allow.clone()),
            })
            .collect(),
        content_sha256: catalog.content_sha256.clone(),
    })
}

// ---------------------------------------------------------------------------------------------
// Clock (the one non-pure input of an update, used only for a changed record's `fetched`)

fn today_utc() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    civil_from_days((seconds / 86_400) as i64)
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01 -> `YYYY-MM-DD`).
fn civil_from_days(days: i64) -> String {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    year += i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_round_trip_the_epoch_and_a_leap_day() {
        assert_eq!(civil_from_days(0), "1970-01-01");
        assert_eq!(civil_from_days(19_000), "2022-01-08");
        assert_eq!(civil_from_days(19_782), "2024-02-29");
    }

    #[test]
    fn the_date_is_the_last_date_after_the_last_dash() {
        let text = "Category: Tournament Meta Decks (TCG)\n\
                    Tournament: Italian Open Rome 2026 - December 14th 2025\n\
                    Placement: Top 8\n";
        let (event, date) = tournament_segment(text);
        assert_eq!(event.as_deref(), Some("Italian Open Rome 2026"));
        assert_eq!(date.as_deref(), Some("2025-12-14"));

        // A date range uses a hyphen inside the date, not the event/date separator.
        let (event, date) = tournament_segment("Tournament: LCS XII - April 10th-11th 2021");
        assert_eq!(event.as_deref(), Some("LCS XII"));
        assert_eq!(date.as_deref(), Some("2021-04-10"));

        let (event, date) = tournament_segment("Tournament: Some Local, no date");
        assert_eq!(event.as_deref(), Some("Some Local, no date"));
        assert_eq!(date, None);
    }

    #[test]
    fn the_marker_is_read_but_never_needed_for_the_format() {
        let source = builtin_source(SOURCE_YGOPRODECK_TCG).unwrap();
        let row = serde_json::json!({
            "deckNum": 7,
            "deck_name": "Test Deck",
            "main_deck": "[1,1,2]",
            "extra_deck": "[]",
            "side_deck": null,
            "deck_description": "<p>Category: Tournament Meta Deck</p>\
                <p>Tournament: A Regional - January 2nd 2022</p><p>Placement: Top 8</p>",
            "tournamentName": "A Regional",
            "tournamentPlacement": "Top 8",
            "tournamentPlayerCount": 150,
            "tournamentPlayerName": "Must Not Be Kept",
            "pretty_url": "test-deck-7",
            "format": "Tournament Meta Decks"
        });
        let record = record_from_row(&row, &source, Format::Tcg, "2026-12-08").unwrap();
        assert_eq!(record.id, "ygoprodeck:7");
        assert_eq!(record.format, Some(Format::Tcg));
        assert_eq!(record.category_marker, Some(CategoryMarker::Absent));
        assert_eq!(record.event_date.as_deref(), Some("2022-01-02"));
        assert_eq!(record.date_source, DateSource::ProviderDescription);
        assert_eq!(record.player, None);
        assert!(!serde_json::to_string(&record).unwrap().contains("Must Not Be Kept"));
        assert_eq!(record.player_count, Some(150));
    }

    #[test]
    fn real_feed_rows_load_and_2021_2023_keep_tcg_and_no_marker() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let dir = root.join("data/cache/meta_decks");
        if !dir.is_dir() {
            eprintln!(
                "SKIP real feed row: {} is absent (data/ is not in git)",
                dir.display()
            );
            return;
        }
        let spec = builtin_source(SOURCE_YGOPRODECK_TCG).unwrap();
        let mut first: Option<Record> = None;
        let mut years: BTreeMap<String, Record> = BTreeMap::new();
        let mut pages = 0usize;
        let mut rows_total = 0usize;
        let mut rejected = 0usize;
        for entry in fs::read_dir(&dir).expect("read the feed cache") {
            let path = entry.expect("cache entry").path();
            let name = path.file_name().and_then(|name| name.to_str()).unwrap_or("");
            if !name.starts_with("page-") || !name.ends_with(".json") {
                continue;
            }
            pages += 1;
            let text = fs::read_to_string(&path).expect("read a cached page");
            let rows: Vec<Value> = serde_json::from_str(&text).expect("a cached page is JSON");
            for row in rows {
                rows_total += 1;
                let Ok(record) = record_from_row(&row, &spec, Format::Tcg, "2026-12-08") else {
                    rejected += 1;
                    continue;
                };
                if first.is_none()
                    && row.as_object().map(serde_json::Map::len) == Some(30)
                {
                    first = Some(record.clone());
                }
                if let Some(day) = &record.event_date
                    && matches!(&day[..4], "2021" | "2022" | "2023")
                    && record.category_marker == Some(CategoryMarker::Absent)
                    && !years.contains_key(&day[..4])
                {
                    years.insert(day[..4].to_string(), record.clone());
                }
            }
        }
        assert!(pages > 0, "no page-*.json files in {}", dir.display());
        let first = first.expect("at least one real 30-key feed row converts");
        let mut by_id: BTreeMap<String, Record> = BTreeMap::new();
        by_id.insert(first.id.clone(), first);
        for year in ["2021", "2022", "2023"] {
            let record = years
                .get(year)
                .unwrap_or_else(|| panic!("no {year} row without the (TCG) marker in the cache"));
            assert_eq!(record.format, Some(Format::Tcg), "{year}");
            assert_eq!(
                record.category_marker,
                Some(CategoryMarker::Absent),
                "{year} should keep the row's absent marker"
            );
            by_id.insert(record.id.clone(), record.clone());
        }
        let records: Vec<Record> = by_id.into_values().collect();
        let mut catalog = Catalog {
            schema: SCHEMA_V2.to_string(),
            catalog_version: "fixture-real-feed".to_string(),
            notes: v2_notes(),
            sources: vec![spec.group(records.len(), Some("2026-12-08".to_string()))],
            counts: counts_of(&records),
            records,
            content_sha256: String::new(),
        };
        catalog.content_sha256 = crate::content_sha256(&catalog.records);
        catalog
            .validate()
            .expect("a catalog built from real feed rows validates");
        eprintln!(
            "real feed: {pages} pages / {rows_total} rows scanned, {rejected} rejected; \
             a 30-key row and 2021/2022/2023 rows (format=tcg, category_marker=none) load \
             in a {} -record v2 catalog",
            catalog.records.len()
        );
    }
}
