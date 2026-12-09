//! Offline, engine-free tournament deck catalogue.
//!
//! One checked-in JSON file (`config/catalog/tournament.v2.json`) is loaded, validated against its
//! own hashes, and queried by the `decklight` binary.  The same functions are the read API for the
//! app/Ask integration, so the CLI and any other caller see identical records, counts and hashes.
//! The v1 schema stays loadable for one release: its tracked-file shape is the small fixture under
//! `tests/fixtures/v1.json`, while [`feed`] builds and refreshes the v2 provider rows.
//!
//! Invariants kept by this crate:
//!
//! - no network, card database or clock: every operation is a pure function of the file;
//! - `event_date` is only ever the tracked event date — the fetch date lives in `fetched`;
//! - a section is `present`, `empty` or `absent`, and an absent section never becomes "0 cards";
//! - every passcode is preserved, including one no card database knows;
//! - `list_sha256` covers the card multiset plus section presence, `record_sha256` also covers
//!   provenance, and `content_sha256` covers the record array; a load recomputes all three;
//! - format tags describe the event source and are not a legality claim.
//!
//! The catalog operations stay offline and pure. The one network module is [`live`], the shared
//! on-demand YGOPRODeck provider the CLI and Ask call; it is separate from `Catalog` and never
//! supplies a pinned fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use decklight_deck::Deck;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod draft;
pub use draft::{
    BaseContent, BaseIdentity, Change, DraftDiff, DraftEntry, DraftError, DraftExport, DraftResult,
    DraftSectionChange, SourceRef, ValidationCoverage, ValidationReport, draft, empty_base,
    saved_base, ydk_base,
};
pub use decklight_deck::SectionPresence;
pub use decklight_deck::SectionState;

pub mod ask;
pub mod feed;
pub mod live;
pub mod prior;

/// The v1 schema: tracked `.ydk` files and their tracked provenance only.
pub const SCHEMA_V1: &str = "decklight.tournament-catalog/v1";
/// The v2 schema: provider rows (and tracked files) with a per-record `source_id`.
pub const SCHEMA_V2: &str = "decklight.tournament-catalog/v2";
/// Kept for the v1-only callers and fixtures; `Catalog::validate` accepts both schemas.
pub const SCHEMA: &str = SCHEMA_V1;
pub const EXPORT_SCHEMA: &str = "decklight.catalog-export/v1";
pub const SECTIONS: [&str; 3] = ["main", "extra", "side"];

/// Terms values a source may declare; only the first two permit an update.
pub const TERMS_ALLOWED: [&str; 2] = ["yes", "yes_undocumented"];
pub const TERMS_REFUSED: &str = "no";

// ---------------------------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum CatalogError {
    Io {
        path: String,
        source: std::io::Error,
    },
    Json(serde_json::Error),
    Invalid(String),
    NotFound(String),
    Integrity(String),
}

impl fmt::Display for CatalogError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CatalogError::Io { path, source } => write!(f, "{path}: {source}"),
            CatalogError::Json(e) => write!(f, "invalid catalogue JSON: {e}"),
            CatalogError::Invalid(msg) => write!(f, "invalid catalogue: {msg}"),
            CatalogError::NotFound(id) => write!(f, "no catalogue record with id {id}"),
            CatalogError::Integrity(msg) => write!(f, "catalogue integrity failure: {msg}"),
        }
    }
}

impl std::error::Error for CatalogError {}

impl From<serde_json::Error> for CatalogError {
    fn from(value: serde_json::Error) -> Self {
        CatalogError::Json(value)
    }
}

// ---------------------------------------------------------------------------------------------
// Schema

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DateSource {
    YdkHeader,
    SourcesMd,
    /// A date parsed from the provider's own deck description (v2 feed records).
    ProviderDescription,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImportBasis {
    YdkHeader,
    SourcesMd,
    /// A row from a provider feed (YGOPRODeck's deck endpoint).
    ProviderJson,
    /// A tracked gauntlet list (v0.3.0), kept as full-catalog provenance.
    GauntletV030,
}

impl ImportBasis {
    pub fn as_str(self) -> &'static str {
        match self {
            ImportBasis::YdkHeader => "ydk_header",
            ImportBasis::SourcesMd => "sources_md",
            ImportBasis::ProviderJson => "provider_json",
            ImportBasis::GauntletV030 => "gauntlet_v030",
        }
    }

    /// Whether a record of this kind keeps a tracked file path.
    pub fn is_tracked(self) -> bool {
        matches!(
            self,
            ImportBasis::YdkHeader | ImportBasis::SourcesMd | ImportBasis::GauntletV030
        )
    }
}

impl fmt::Display for ImportBasis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Tcg,
    Ocg,
    Genesys,
    #[serde(rename = "genesys_ocg")]
    GenesysOcg,
}

impl Format {
    pub fn as_str(self) -> &'static str {
        match self {
            Format::Tcg => "tcg",
            Format::Ocg => "ocg",
            Format::Genesys => "genesys",
            Format::GenesysOcg => "genesys_ocg",
        }
    }

    pub fn parse(text: &str) -> Option<Format> {
        match text.to_ascii_lowercase().as_str() {
            "tcg" => Some(Format::Tcg),
            "ocg" => Some(Format::Ocg),
            "genesys" => Some(Format::Genesys),
            "genesys_ocg" | "genesys-ocg" => Some(Format::GenesysOcg),
            _ => None,
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FormatSource {
    SourcesMd,
    /// The feed category (the provider's `format` field), v2 records.
    ProviderCategory,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlayerSource {
    Unknown,
}

/// The row's own `(TCG)` marker in the provider description. It is recorded, never used as a
/// filter: 2021–2023 rows often lack it while still belonging to the TCG feed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CategoryMarker {
    #[serde(rename = "tcg")]
    Tcg,
    #[serde(rename = "none")]
    Absent,
}

impl CategoryMarker {
    pub fn as_str(self) -> &'static str {
        match self {
            CategoryMarker::Tcg => "tcg",
            CategoryMarker::Absent => "none",
        }
    }
}

impl fmt::Display for CategoryMarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Where `archetype_label` came from. v0.4 writes `label` (the deck title is the only public
/// archetype-like field the feed carries).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchetypeSource {
    Label,
    Provider,
    Unknown,
}

/// The source's published terms, carried in the catalog so `update` can refuse before a request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceTerms {
    pub url: String,
    pub read: String,
    pub allow: String,
    pub why: String,
    pub rate: String,
    pub store: String,
}

impl SourceTerms {
    pub fn permits_update(&self) -> bool {
        TERMS_ALLOWED.contains(&self.allow.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    pub state: SectionState,
    /// `[passcode, count]`, sorted by passcode; counts are lossless (a YDK repeats the code).
    pub cards: Vec<(u32, u32)>,
}

impl Section {
    /// Checked card total; a section whose counts overflow `u32` is rejected on load.
    pub fn count_checked(&self) -> Option<u32> {
        self.cards
            .iter()
            .try_fold(0u32, |total, (_, count)| total.checked_add(*count))
    }

    /// Saturating card total, safe on any constructed section.
    pub fn count(&self) -> u32 {
        self.cards
            .iter()
            .map(|(_, count)| u64::from(*count))
            .sum::<u64>()
            .min(u64::from(u32::MAX)) as u32
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sections {
    pub main: Section,
    pub extra: Section,
    pub side: Section,
}

impl Sections {
    pub fn get(&self, name: &str) -> Option<&Section> {
        match name {
            "main" => Some(&self.main),
            "extra" => Some(&self.extra),
            "side" => Some(&self.side),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionCounts {
    /// `null` exactly when the source had no section; `0` when the section was present and empty.
    pub main: Option<u32>,
    pub extra: Option<u32>,
    pub side: Option<u32>,
}

impl SectionCounts {
    pub fn get(&self, name: &str) -> Option<u32> {
        match name {
            "main" => self.main,
            "extra" => self.extra,
            "side" => self.side,
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub id: String,
    pub provider: String,
    /// The provider page (v1: always present; v2: `None` for our own `ygo-zero` decks).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    pub event: String,
    pub event_date: Option<String>,
    pub date_source: DateSource,
    pub format: Option<Format>,
    pub format_source: FormatSource,
    pub archetype: String,
    pub archetype_label: String,
    pub player: Option<String>,
    pub player_source: PlayerSource,
    pub placement: Option<String>,
    pub placement_rank: Option<u32>,
    pub import: ImportBasis,
    /// Empty for a provider row; a tracked path for every tracked import kind (v2 rule).
    pub source_path: String,
    pub fetched: String,
    pub sections: Sections,
    pub counts: SectionCounts,
    pub list_sha256: String,
    pub record_sha256: String,
    /// The source group this record belongs to (required in v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category_marker: Option<CategoryMarker>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archetype_source: Option<ArchetypeSource>,
}

impl Record {
    pub fn section_counts(&self) -> BTreeMap<&'static str, Option<u32>> {
        SECTIONS
            .iter()
            .map(|name| (*name, self.counts.get(name)))
            .collect()
    }

    pub fn section_states(&self) -> BTreeMap<&'static str, SectionState> {
        SECTIONS
            .iter()
            .map(|name| (*name, self.sections.get(name).expect("known section").state))
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceGroup {
    pub id: String,
    pub kind: ImportBasis,
    /// The tracked path (tracked kinds) or `None` for a provider feed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// The day the group was last read (or its records' newest content day).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fetched: Option<String>,
    pub records: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feed: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terms: Option<SourceTerms>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogCounts {
    pub records: usize,
    pub by_import: BTreeMap<String, usize>,
    pub by_format: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema: String,
    pub catalog_version: String,
    pub notes: Vec<String>,
    pub sources: Vec<SourceGroup>,
    pub counts: CatalogCounts,
    pub records: Vec<Record>,
    pub content_sha256: String,
}

// ---------------------------------------------------------------------------------------------
// Hashing (must stay byte-identical to scripts/data/build_catalog.py)

pub(crate) fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

pub(crate) fn sha256_hex(text: &str) -> String {
    sha256_bytes(text.as_bytes())
}

/// Recursively write every object's keys in ascending order.
///
/// `serde_json::Map` is a `BTreeMap` only while its `preserve_order` feature is off. The app and
/// server build enable that feature through `decklight-core`, so the catalog must sort explicitly
/// to stay byte-identical to `scripts/data/build_catalog.py` (`sort_keys=True`).
pub(crate) fn canonical_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(object) => {
            let mut entries: Vec<(String, serde_json::Value)> = object.into_iter().collect();
            entries.sort_by(|left, right| left.0.cmp(&right.0));
            let mut sorted = serde_json::Map::new();
            for (key, value) in entries {
                sorted.insert(key, canonical_value(value));
            }
            serde_json::Value::Object(sorted)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonical_value).collect())
        }
        other => other,
    }
}

fn canonical_json<T: Serialize>(value: &T) -> Result<String, CatalogError> {
    let value = canonical_value(serde_json::to_value(value)?);
    // Separators are compact by default, matching Python's `json.dumps(..., separators=(",", ":"))`.
    Ok(serde_json::to_string(&value)?)
}

/// The on-disk form of a catalog: sorted object keys at every level, two-space indent and one
/// trailing newline. Sorting explicitly keeps a test build (`preserve_order` is unified through
/// the dev-dependency) byte-identical to a release build.
pub fn catalog_json(catalog: &Catalog) -> Result<String, CatalogError> {
    let value = canonical_value(serde_json::to_value(catalog)?);
    Ok(serde_json::to_string_pretty(&value)? + "\n")
}

/// Hash of the card multiset and section presence only; provenance is excluded.
pub fn list_sha256(sections: &Sections) -> String {
    let mut text = String::from("decklight-list-v1\n");
    for name in SECTIONS {
        let section = sections.get(name).expect("known section");
        text.push_str(name);
        text.push(':');
        text.push_str(section.state.as_str());
        text.push('\n');
        for (code, count) in &section.cards {
            text.push_str(&format!("{code}:{count}\n"));
        }
    }
    sha256_hex(&text)
}

/// Hash of a record including provenance; the `record_sha256` field itself is excluded.
pub fn record_sha256(record: &Record) -> Result<String, CatalogError> {
    let mut value = serde_json::to_value(record)?;
    if let Some(object) = value.as_object_mut() {
        object.remove("record_sha256");
    }
    Ok(sha256_hex(&canonical_json(&value)?))
}

/// Hash of the ordered record array (which includes each record's own hash).
pub fn content_sha256(records: &[Record]) -> String {
    sha256_hex(&canonical_json(&records).expect("records serialise"))
}

pub fn slugify(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut pending_dash = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            pending_dash = false;
            out.push(ch.to_ascii_lowercase());
        } else {
            pending_dash = true;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Loading and validation

impl Catalog {
    pub fn load(path: &Path) -> Result<Self, CatalogError> {
        let text = std::fs::read_to_string(path).map_err(|source| CatalogError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self, CatalogError> {
        let catalog: Catalog = serde_json::from_str(text)?;
        catalog.validate()?;
        Ok(catalog)
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    pub fn get(&self, id: &str) -> Option<&Record> {
        self.records.iter().find(|record| record.id == id)
    }

    pub fn require(&self, id: &str) -> Result<&Record, CatalogError> {
        self.get(id)
            .ok_or_else(|| CatalogError::NotFound(id.to_string()))
    }

    /// Recompute every hash and check the structural invariants; any mismatch is an integrity
    /// error naming the record.
    ///
    /// The schema string selects the rules: v1 keeps the tracked-file contract byte for byte,
    /// v2 adds provider rows (empty `source_path`, `source_id`, source terms) while keeping every
    /// v1 record invariant.
    pub fn validate(&self) -> Result<(), CatalogError> {
        let v2 = match self.schema.as_str() {
            SCHEMA_V1 => false,
            SCHEMA_V2 => true,
            other => {
                return Err(CatalogError::Invalid(format!(
                    "schema {other:?}, expected {SCHEMA_V1:?} or {SCHEMA_V2:?}"
                )));
            }
        };
        if self.catalog_version.trim().is_empty() {
            return Err(CatalogError::Invalid("empty catalog_version".into()));
        }
        if self.records.is_empty() {
            return Err(CatalogError::Invalid("no records".into()));
        }
        if self.counts.records != self.records.len() {
            return Err(CatalogError::Invalid(format!(
                "counts.records {} != actual {}",
                self.counts.records,
                self.records.len()
            )));
        }

        let mut ids = BTreeSet::new();
        let mut by_import: BTreeMap<String, usize> = BTreeMap::new();
        let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
        for record in &self.records {
            if !ids.insert(record.id.as_str()) {
                return Err(CatalogError::Invalid(format!("duplicate id {}", record.id)));
            }
            validate_id(&record.id)?;
            if v2 {
                if record.provider.trim().is_empty() {
                    return Err(CatalogError::Invalid(format!("{}: empty provider", record.id)));
                }
                match record.url.as_deref() {
                    Some(url) if !url.trim().is_empty() => {
                        if record.provider == "ygo-zero" {
                            return Err(CatalogError::Invalid(format!(
                                "{}: a ygo-zero record has no provider page, but url is {url:?}",
                                record.id
                            )));
                        }
                    }
                    Some(_) => {
                        return Err(CatalogError::Invalid(format!(
                            "{}: empty url",
                            record.id
                        )));
                    }
                    None if record.provider != "ygo-zero" => {
                        return Err(CatalogError::Invalid(format!(
                            "{}: missing url for provider {:?}",
                            record.id, record.provider
                        )));
                    }
                    None => {}
                }
                match record.source_id.as_deref() {
                    Some(source_id) if !source_id.trim().is_empty() => {}
                    _ => {
                        return Err(CatalogError::Invalid(format!(
                            "{}: missing source_id",
                            record.id
                        )));
                    }
                }
                if record.import == ImportBasis::ProviderJson {
                    if !record.source_path.is_empty() {
                        return Err(CatalogError::Invalid(format!(
                            "{}: a provider_json record carries an empty source_path",
                            record.id
                        )));
                    }
                } else if record.source_path.trim().is_empty() {
                    return Err(CatalogError::Invalid(format!(
                        "{}: empty source_path for import {}",
                        record.id, record.import
                    )));
                }
            } else {
                if record.provider.trim().is_empty()
                    || record.url.as_deref().map_or(true, |url| url.trim().is_empty())
                {
                    return Err(CatalogError::Invalid(format!(
                        "{}: empty provider or url",
                        record.id
                    )));
                }
                if record.source_path.trim().is_empty() {
                    return Err(CatalogError::Invalid(format!(
                        "{}: empty source_path",
                        record.id
                    )));
                }
            }
            if record.event.trim().is_empty() {
                return Err(CatalogError::Invalid(format!("{}: empty event", record.id)));
            }
            if let Some(date) = &record.event_date {
                validate_day(date).map_err(|msg| {
                    CatalogError::Invalid(format!("{}: event_date {msg}", record.id))
                })?;
                if record.date_source == DateSource::Unknown {
                    return Err(CatalogError::Invalid(format!(
                        "{}: event_date present but date_source is unknown",
                        record.id
                    )));
                }
            } else if record.date_source != DateSource::Unknown {
                return Err(CatalogError::Invalid(format!(
                    "{}: missing event_date but date_source is {:?}",
                    record.id, record.date_source
                )));
            }
            validate_day(&record.fetched).map_err(|msg| {
                CatalogError::Invalid(format!("{}: fetched {msg}", record.id))
            })?;
            match record.format {
                Some(_) if record.format_source == FormatSource::Unknown => {
                    return Err(CatalogError::Invalid(format!(
                        "{}: format present but format_source is unknown",
                        record.id
                    )));
                }
                None if record.format_source != FormatSource::Unknown => {
                    return Err(CatalogError::Invalid(format!(
                        "{}: format missing but format_source is {:?}",
                        record.id, record.format_source
                    )));
                }
                _ => {}
            }
            if record.player.is_none() && record.player_source != PlayerSource::Unknown {
                return Err(CatalogError::Invalid(format!(
                    "{}: player missing with a non-unknown source",
                    record.id
                )));
            }
            if record.placement.is_none() && record.placement_rank.is_some() {
                return Err(CatalogError::Invalid(format!(
                    "{}: placement_rank without placement",
                    record.id
                )));
            }
            if record.placement_rank == Some(0) {
                return Err(CatalogError::Invalid(format!(
                    "{}: placement_rank 0",
                    record.id
                )));
            }
            if record.archetype != slugify(&record.archetype_label) {
                return Err(CatalogError::Invalid(format!(
                    "{}: archetype {:?} does not match label {:?}",
                    record.id, record.archetype, record.archetype_label
                )));
            }

            for name in SECTIONS {
                let section = record.sections.get(name).expect("known section");
                let expected_count = record.counts.get(name);
                match section.state {
                    SectionState::Absent => {
                        if !section.cards.is_empty() || expected_count.is_some() {
                            return Err(CatalogError::Invalid(format!(
                                "{}: {name} is absent but has cards or a count",
                                record.id
                            )));
                        }
                    }
                    SectionState::Empty => {
                        if !section.cards.is_empty() || expected_count != Some(0) {
                            return Err(CatalogError::Invalid(format!(
                                "{}: {name} is empty but has cards or count {expected_count:?}",
                                record.id
                            )));
                        }
                    }
                    SectionState::Present => {
                        let actual = section.count_checked().ok_or_else(|| {
                            CatalogError::Invalid(format!(
                                "{}: {name} counts overflow u32",
                                record.id
                            ))
                        })?;
                        if section.cards.is_empty() || expected_count != Some(actual) {
                            return Err(CatalogError::Invalid(format!(
                                "{}: {name} is present but cards/count disagree",
                                record.id
                            )));
                        }
                        let mut previous = 0u32;
                        for (code, count) in &section.cards {
                            if *count == 0 {
                                return Err(CatalogError::Invalid(format!(
                                    "{}: {name} has a zero count for {code}",
                                    record.id
                                )));
                            }
                            if *code <= previous {
                                return Err(CatalogError::Invalid(format!(
                                    "{}: {name} cards are not sorted/unique ({code})",
                                    record.id
                                )));
                            }
                            previous = *code;
                        }
                    }
                }
            }

            let list = list_sha256(&record.sections);
            if list != record.list_sha256 {
                return Err(CatalogError::Integrity(format!(
                    "{}: list_sha256 {} != recomputed {list}",
                    record.id, record.list_sha256
                )));
            }
            let record_hash = record_sha256(record)?;
            if record_hash != record.record_sha256 {
                return Err(CatalogError::Integrity(format!(
                    "{}: record_sha256 {} != recomputed {record_hash}",
                    record.id, record.record_sha256
                )));
            }

            *by_import.entry(record.import.to_string()).or_default() += 1;
            *by_format
                .entry(record.format.map(|f| f.as_str().to_string()).unwrap_or_else(|| "unknown".into()))
                .or_default() += 1;
        }

        if by_import != self.counts.by_import {
            return Err(CatalogError::Invalid(format!(
                "counts.by_import {:?} != actual {by_import:?}",
                self.counts.by_import
            )));
        }
        if by_format != self.counts.by_format {
            return Err(CatalogError::Invalid(format!(
                "counts.by_format {:?} != actual {by_format:?}",
                self.counts.by_format
            )));
        }

        if v2 {
            let mut members: BTreeMap<&str, usize> = BTreeMap::new();
            for record in &self.records {
                let source_id = record.source_id.as_deref().expect("checked above");
                *members.entry(source_id).or_default() += 1;
            }
            let mut source_ids = BTreeSet::new();
            let mut source_total = 0usize;
            for source in &self.sources {
                if !source_ids.insert(source.id.as_str()) {
                    return Err(CatalogError::Invalid(format!(
                        "duplicate source id {:?}",
                        source.id
                    )));
                }
                let members_here = members.get(source.id.as_str()).copied().unwrap_or(0);
                if members_here == 0 || source.records != members_here {
                    return Err(CatalogError::Invalid(format!(
                        "source {:?}: records {} != its {members_here} members",
                        source.id, source.records
                    )));
                }
                let fetched = source.fetched.as_deref().ok_or_else(|| {
                    CatalogError::Invalid(format!("source {:?}: missing fetched", source.id))
                })?;
                validate_day(fetched).map_err(|msg| {
                    CatalogError::Invalid(format!("source {:?}: fetched {msg}", source.id))
                })?;
                match source.kind {
                    ImportBasis::ProviderJson => {
                        if source.path.as_deref().is_some_and(|path| !path.trim().is_empty()) {
                            return Err(CatalogError::Invalid(format!(
                                "source {:?}: a provider_json source has no tracked path",
                                source.id
                            )));
                        }
                        for (name, value) in [
                            ("provider", source.provider.as_deref()),
                            ("feed", source.feed.as_deref()),
                            ("endpoint", source.endpoint.as_deref()),
                        ] {
                            if value.map_or(true, |text| text.trim().is_empty()) {
                                return Err(CatalogError::Invalid(format!(
                                    "source {:?}: provider_json requires a non-empty {name}",
                                    source.id
                                )));
                            }
                        }
                        let terms = source.terms.as_ref().ok_or_else(|| {
                            CatalogError::Invalid(format!(
                                "source {:?}: provider_json requires terms",
                                source.id
                            ))
                        })?;
                        if !TERMS_ALLOWED.contains(&terms.allow.as_str())
                            && terms.allow != TERMS_REFUSED
                        {
                            return Err(CatalogError::Invalid(format!(
                                "source {:?}: terms.allow {:?} is not yes, yes_undocumented or no",
                                source.id, terms.allow
                            )));
                        }
                        if terms.url.trim().is_empty() {
                            return Err(CatalogError::Invalid(format!(
                                "source {:?}: terms.url is empty",
                                source.id
                            )));
                        }
                    }
                    ImportBasis::YdkHeader
                    | ImportBasis::SourcesMd
                    | ImportBasis::GauntletV030 => {
                        if source.path.as_deref().map_or(true, |path| path.trim().is_empty()) {
                            return Err(CatalogError::Invalid(format!(
                                "source {:?}: tracked kind {} requires a path",
                                source.id, source.kind
                            )));
                        }
                    }
                }
                source_total += source.records;
            }
            if let Some(unknown) = members.keys().find(|id| !source_ids.contains(**id)) {
                return Err(CatalogError::Invalid(format!(
                    "record source_id {unknown:?} names no source group"
                )));
            }
            if source_total != self.records.len() {
                return Err(CatalogError::Invalid(format!(
                    "sources cover {source_total} records, catalogue has {}",
                    self.records.len()
                )));
            }
        } else {
            let mut source_total = 0usize;
            for source in &self.sources {
                if source.records == 0
                    || source.path.as_deref().map_or(true, |path| path.trim().is_empty())
                {
                    return Err(CatalogError::Invalid(format!(
                        "source {:?}: empty path or zero records",
                        source.id
                    )));
                }
                let fetched = source.fetched.as_deref().ok_or_else(|| {
                    CatalogError::Invalid(format!("source {:?}: missing fetched", source.id))
                })?;
                validate_day(fetched).map_err(|msg| {
                    CatalogError::Invalid(format!("source {:?}: fetched {msg}", source.id))
                })?;
                source_total += source.records;
            }
            if source_total != self.records.len() {
                return Err(CatalogError::Invalid(format!(
                    "sources cover {source_total} records, catalogue has {}",
                    self.records.len()
                )));
            }
        }

        let content = content_sha256(&self.records);
        if content != self.content_sha256 {
            return Err(CatalogError::Integrity(format!(
                "content_sha256 {} != recomputed {content}",
                self.content_sha256
            )));
        }
        Ok(())
    }
}

fn validate_id(id: &str) -> Result<(), CatalogError> {
    let (provider, rest) = id.split_once(':').ok_or_else(|| {
        CatalogError::Invalid(format!("id {id:?} is not <provider>:<source-id>"))
    })?;
    if provider.is_empty() || rest.is_empty() || rest.contains(':') {
        return Err(CatalogError::Invalid(format!(
            "id {id:?} is not <provider>:<source-id>"
        )));
    }
    Ok(())
}

pub(crate) fn validate_day(day: &str) -> Result<(), String> {
    let bytes = day.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return Err(format!("{day:?} is not YYYY-MM-DD"));
    }
    if !bytes
        .iter()
        .enumerate()
        .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit())
    {
        return Err(format!("{day:?} is not YYYY-MM-DD"));
    }
    let month: u32 = day[5..7].parse().map_err(|_| format!("{day:?} bad month"))?;
    let date: u32 = day[8..10].parse().map_err(|_| format!("{day:?} bad day"))?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&date) {
        return Err(format!("{day:?} is not a real day"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Query

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ArchetypeMatch {
    Exact,
    Prefix,
}

impl ArchetypeMatch {
    pub fn as_str(self) -> &'static str {
        match self {
            ArchetypeMatch::Exact => "exact",
            ArchetypeMatch::Prefix => "prefix",
        }
    }
}

impl fmt::Display for ArchetypeMatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default)]
pub struct Query {
    /// Archetype slug; a caller may pass a display name and it is slugified once. `Some("")` is
    /// treated as no filter (an empty search is not an empty result).
    pub archetype: Option<String>,
    pub archetype_match: Option<ArchetypeMatch>,
    pub format: Option<Format>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub rank_max: Option<u32>,
    /// Case-insensitive substring of the record's `event` text, trimmed.
    pub event: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct QueryEcho {
    pub archetype: Option<String>,
    pub archetype_match: Option<&'static str>,
    pub format: Option<&'static str>,
    pub from: Option<String>,
    pub to: Option<String>,
    pub rank_max: Option<u32>,
    pub event: Option<String>,
    pub limit: Option<usize>,
}

/// One near archetype offered when a search matched nothing (bounded by the caller).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Suggestion {
    pub archetype: String,
    pub label: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Excluded {
    pub format_unknown: usize,
    pub date_unknown: usize,
    pub placement_unknown: usize,
}

#[derive(Debug, Clone)]
pub struct SearchResult<'a> {
    pub query: QueryEcho,
    pub matched: usize,
    pub returned: usize,
    pub excluded: Excluded,
    pub records: Vec<&'a Record>,
    /// Up to five near archetypes when an archetype filter matched nothing.
    pub suggestions: Vec<Suggestion>,
}

impl Catalog {
    /// Filter, then order (newest event date first, null dates last, id ascending) and limit.
    ///
    /// `matched` is the count after filters and before `limit`.  A record dropped because a
    /// requested filter needs a field it does not carry is counted in `excluded`; the filters run
    /// in the order archetype, event, format, date, placement, so `excluded` counts the first
    /// failing filter only (an event or archetype miss is not an "unknown metadata" exclusion).
    pub fn search(&self, query: &Query) -> Result<SearchResult<'_>, CatalogError> {
        let archetype = query
            .archetype
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(slugify);
        let event = query
            .event
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_lowercase);
        if let Some(day) = &query.from {
            validate_day(day).map_err(CatalogError::Invalid)?;
        }
        if let Some(day) = &query.to {
            validate_day(day).map_err(CatalogError::Invalid)?;
        }
        if let (Some(from), Some(to)) = (&query.from, &query.to)
            && from > to
        {
            return Err(CatalogError::Invalid(format!(
                "from {from} is after to {to}"
            )));
        }
        let archetype_match = query.archetype_match.unwrap_or(ArchetypeMatch::Exact);
        let echo = QueryEcho {
            archetype: archetype.clone(),
            archetype_match: query.archetype.as_ref().filter(|text| !text.trim().is_empty()).map(|_| archetype_match.as_str()),
            format: query.format.map(Format::as_str),
            from: query.from.clone(),
            to: query.to.clone(),
            rank_max: query.rank_max,
            event: query.event.as_deref().map(str::trim).filter(|text| !text.is_empty()).map(str::to_string),
            limit: query.limit,
        };

        let mut excluded = Excluded::default();
        let mut hits: Vec<&Record> = Vec::new();
        for record in &self.records {
            if let Some(needle) = &archetype {
                let ok = match archetype_match {
                    ArchetypeMatch::Exact => record.archetype == *needle,
                    ArchetypeMatch::Prefix => record.archetype.starts_with(needle.as_str()),
                };
                if !ok {
                    continue;
                }
            }
            if let Some(needle) = &event
                && !record.event.to_lowercase().contains(needle.as_str())
            {
                continue;
            }
            if let Some(wanted) = query.format {
                match record.format {
                    None => {
                        excluded.format_unknown += 1;
                        continue;
                    }
                    Some(actual) if actual != wanted => continue,
                    Some(_) => {}
                }
            }
            if query.from.is_some() || query.to.is_some() {
                match &record.event_date {
                    None => {
                        excluded.date_unknown += 1;
                        continue;
                    }
                    Some(day) => {
                        if let Some(from) = &query.from
                            && day < from
                        {
                            continue;
                        }
                        if let Some(to) = &query.to
                            && day > to
                        {
                            continue;
                        }
                    }
                }
            }
            if let Some(max) = query.rank_max {
                match record.placement_rank {
                    None => {
                        excluded.placement_unknown += 1;
                        continue;
                    }
                    Some(rank) if rank > max => continue,
                    Some(_) => {}
                }
            }
            hits.push(record);
        }

        let matched = hits.len();
        let suggestions = if matched == 0 {
            archetype
                .as_deref()
                .map(|needle| self.suggestions(needle))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        hits.sort_by(|a, b| match (&a.event_date, &b.event_date) {
            (Some(left), Some(right)) => right.cmp(left).then(a.id.cmp(&b.id)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.id.cmp(&b.id),
        });
        if let Some(limit) = query.limit {
            hits.truncate(limit);
        }
        Ok(SearchResult {
            query: echo,
            matched,
            returned: hits.len(),
            excluded,
            records: hits,
            suggestions,
        })
    }

    /// Up to five archetype slugs/labels related to `needle`: a prefix either way, else a token
    /// that is a prefix of the other ("sky-strikers" finds "sky-striker"), in catalog order.
    fn suggestions(&self, needle: &str) -> Vec<Suggestion> {
        let tokens = |slug: &str| -> Vec<String> {
            slug.split('-')
                .filter(|token| !token.is_empty())
                .map(str::to_string)
                .collect()
        };
        let wanted = tokens(needle);
        let mut seen = BTreeSet::new();
        let mut scored: Vec<(u8, &Record)> = Vec::new();
        for record in &self.records {
            if !seen.insert(record.archetype.as_str()) {
                continue;
            }
            let slug = record.archetype.as_str();
            let score = if slug.starts_with(needle) || needle.starts_with(slug) {
                Some(0)
            } else {
                let candidates = tokens(slug);
                candidates
                    .iter()
                    .any(|a| {
                        wanted.iter().any(|b| {
                            a.starts_with(b.as_str()) || b.starts_with(a.as_str())
                        })
                    })
                    .then_some(1)
            };
            if let Some(score) = score {
                scored.push((score, record));
            }
        }
        scored.sort_by(|(left_score, left), (right_score, right)| {
            left_score
                .cmp(right_score)
                .then_with(|| left.archetype.cmp(&right.archetype))
        });
        scored
            .into_iter()
            .take(5)
            .map(|(_, record)| Suggestion {
                archetype: record.archetype.clone(),
                label: record.archetype_label.clone(),
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Canonical YDK export

impl Catalog {
    /// Canonical `.ydk` text, byte-identical to `decklight_server::userdecks::to_ydk`:
    /// `#created by decklight`, `#main`, `#extra`, `!side`, cards expanded from sorted counts.
    ///
    /// A `.ydk` has no way to say "section absent": an absent section is emitted empty and is
    /// reported by [`Catalog::lossy_sections`] and in the export manifest.
    pub fn ydk(&self, record: &Record) -> String {
        decklight_deck::to_ydk(&deck_from_sections(&record.sections))
    }

    /// Sections whose absent-vs-empty distinction the `.ydk` text cannot carry.
    pub fn lossy_sections(&self, record: &Record) -> Vec<&'static str> {
        SECTIONS
            .iter()
            .filter(|name| {
                record
                    .sections
                    .get(name)
                    .is_some_and(|section| section.state == SectionState::Absent)
            })
            .copied()
            .collect()
    }

    /// Re-read exported text and prove it still holds the record's cards; returns the lossy
    /// section names.  Used by the CLI after writing the file to disk.
    pub fn verify_export(&self, record: &Record, text: &str) -> Result<Vec<&'static str>, CatalogError> {
        let canonical = self.ydk(record);
        if canonical != text {
            return Err(CatalogError::Integrity(format!(
                "{}: exported bytes are not canonical ({} vs {} bytes)",
                record.id,
                text.len(),
                canonical.len()
            )));
        }
        let parsed = parse_ydk(text)?;
        for name in SECTIONS {
            let section = record.sections.get(name).expect("known section");
            let expected = &section.cards;
            let actual = match name {
                "main" => &parsed.main,
                "extra" => &parsed.extra,
                _ => &parsed.side,
            };
            let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
            for code in actual {
                *counts.entry(*code).or_default() += 1;
            }
            let actual: Vec<(u32, u32)> = counts.into_iter().collect();
            if &actual != expected {
                return Err(CatalogError::Integrity(format!(
                    "{}: {name} round-trip cards differ",
                    record.id
                )));
            }
            // A `.ydk` always writes the three markers, so an absent source section reads back
            // as empty; present and empty must round-trip exactly.
            let parsed_state = parsed
                .presence
                .get(name)
                .expect("known section presence");
            let ok = match section.state {
                SectionState::Present => parsed_state == SectionState::Present,
                SectionState::Empty => parsed_state == SectionState::Empty,
                SectionState::Absent => parsed_state == SectionState::Empty,
            };
            if !ok {
                return Err(CatalogError::Integrity(format!(
                    "{}: {name} round-trip presence differs ({} -> {})",
                    record.id,
                    section.state.as_str(),
                    parsed_state.as_str()
                )));
            }
        }
        Ok(self.lossy_sections(record))
    }

    pub fn export_manifest(
        &self,
        record: &Record,
        ydk_text: &str,
        verified: bool,
    ) -> ExportManifest {
        ExportManifest {
            schema: EXPORT_SCHEMA.to_string(),
            catalog_version: self.catalog_version.clone(),
            catalog_content_sha256: self.content_sha256.clone(),
            record: record.clone(),
            ydk_sha256: sha256_hex(ydk_text),
            verified,
            lossy_sections: self
                .lossy_sections(record)
                .into_iter()
                .map(str::to_string)
                .collect(),
        }
    }
}

pub(crate) fn deck_from_sections(sections: &Sections) -> Deck {
    let expand = |section: &Section| -> Vec<u32> {
        let mut codes = Vec::new();
        for (code, count) in &section.cards {
            for _ in 0..*count {
                codes.push(*code);
            }
        }
        codes
    };
    Deck {
        main: expand(&sections.main),
        extra: expand(&sections.extra),
        side: expand(&sections.side),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ExportManifest {
    pub schema: String,
    pub catalog_version: String,
    pub catalog_content_sha256: String,
    pub record: Record,
    pub ydk_sha256: String,
    pub verified: bool,
    /// Sections that were absent in the source and are empty in the `.ydk`; the record keeps the
    /// distinction.
    pub lossy_sections: Vec<String>,
}

#[derive(Debug, Default)]
pub struct ParsedYdk {
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub side: Vec<u32>,
    pub comments: Vec<String>,
    pub unknown: Vec<String>,
    /// Present/empty/absent for each section, as the shared reader derives it.
    pub presence: SectionPresence,
}

/// Parse a `.ydk` for export verification and draft bases.  This is the shared strict reader:
/// `ydke://`, zero codes and every non-numeric line are rejected, so a corrupt write or input
/// fails loudly instead of silently shrinking a deck.  Implicit pre-marker Main entries follow
/// the editor rule; a section without a marker is absent.
pub fn parse_ydk(text: &str) -> Result<ParsedYdk, CatalogError> {
    let parsed =
        decklight_deck::parse_ydk_strict(text).map_err(|e| CatalogError::Invalid(e.to_string()))?;
    Ok(ParsedYdk {
        main: parsed.deck.main,
        extra: parsed.deck.extra,
        side: parsed.deck.side,
        comments: parsed.comments,
        unknown: parsed.unknown_lines,
        presence: parsed.presence,
    })
}

// ---------------------------------------------------------------------------------------------
// Helpers shared with the binary

pub fn parse<T: DeserializeOwned>(text: &str) -> Result<T, CatalogError> {
    Ok(serde_json::from_str(text)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(state: SectionState, cards: &[(u32, u32)]) -> Section {
        Section {
            state,
            cards: cards.iter().copied().collect(),
        }
    }

    fn counts(section: &Section) -> Option<u32> {
        match section.state {
            SectionState::Absent => None,
            SectionState::Empty => Some(0),
            SectionState::Present => Some(section.count()),
        }
    }

    fn record(id: &str, date: Option<&str>, format: Option<Format>) -> Record {
        let main = section(SectionState::Present, &[(1, 3), (2, 2)]);
        let extra = section(SectionState::Present, &[(10, 2)]);
        let side = section(SectionState::Present, &[(20, 1)]);
        let sections = Sections {
            main: main.clone(),
            extra: extra.clone(),
            side: side.clone(),
        };
        let counts = SectionCounts {
            main: counts(&main),
            extra: counts(&extra),
            side: counts(&side),
        };
        let mut record = Record {
            id: id.to_string(),
            provider: "ygoprodeck".into(),
            url: Some(format!("https://example.invalid/{id}")),
            event: "Test Regional".into(),
            event_date: date.map(str::to_string),
            date_source: if date.is_some() {
                DateSource::YdkHeader
            } else {
                DateSource::Unknown
            },
            format,
            format_source: if format.is_some() {
                FormatSource::SourcesMd
            } else {
                FormatSource::Unknown
            },
            archetype: "sky-striker".into(),
            archetype_label: "Sky Striker".into(),
            player: None,
            player_source: PlayerSource::Unknown,
            placement: Some("Top 8".into()),
            placement_rank: Some(8),
            import: ImportBasis::YdkHeader,
            source_path: "decks/pool/test.ydk".into(),
            fetched: "2026-10-03".into(),
            sections,
            counts,
            list_sha256: String::new(),
            record_sha256: String::new(),
            source_id: None,
            category_marker: None,
            player_count: None,
            archetype_source: None,
        };
        record.list_sha256 = list_sha256(&record.sections);
        record.record_sha256 = record_sha256(&record).unwrap();
        record
    }

    fn catalog(records: Vec<Record>) -> Catalog {
        let content = content_sha256(&records);
        let mut by_import: BTreeMap<String, usize> = BTreeMap::new();
        let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
        for record in &records {
            *by_import.entry(record.import.to_string()).or_default() += 1;
            *by_format
                .entry(
                    record
                        .format
                        .map(|f| f.as_str().to_string())
                        .unwrap_or_else(|| "unknown".into()),
                )
                .or_default() += 1;
        }
        Catalog {
            schema: SCHEMA.into(),
            catalog_version: "test-v1".into(),
            notes: vec!["test".into()],
            sources: vec![SourceGroup {
                id: "test".into(),
                kind: ImportBasis::YdkHeader,
                path: Some("decks/pool/*.ydk".into()),
                fetched: Some("2026-10-03".into()),
                records: records.len(),
                provider: None,
                feed: None,
                endpoint: None,
                terms: None,
            }],
            counts: CatalogCounts {
                records: records.len(),
                by_import,
                by_format,
            },
            records,
            content_sha256: content,
        }
    }

    fn reload(c: &Catalog) -> Catalog {
        Catalog::from_json(&serde_json::to_string(c).unwrap()).unwrap()
    }

    /// The tracked fixture is generated by the same rules as the v1 builder; this proves the Rust
    /// hash/parse contract agrees with it byte for byte and that the v1 schema still loads.
    #[test]
    fn committed_catalog_validates_and_matches_python_hashes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1.json");
        let c = Catalog::load(&path).expect("v1 fixture loads");
        assert_eq!(c.catalog_version, "fixture-v1");
        assert_eq!(c.records.len(), 4);
        assert_eq!(c.counts.by_import["ydk_header"], 3);
        assert_eq!(c.counts.by_import["sources_md"], 1);
        assert_eq!(c.counts.by_format["tcg"], 2);
        assert_eq!(c.counts.by_format["unknown"], 2);
        for record in &c.records {
            assert_eq!(record.list_sha256, list_sha256(&record.sections));
            assert_eq!(record.record_sha256, record_sha256(record).unwrap());
        }
        assert_eq!(c.content_sha256, content_sha256(&c.records));

        let ss = c
            .search(&Query {
                archetype: Some("Sky Striker".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(ss.matched, 2);
        assert_eq!(
            ss.records.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            ["ygoprodeck:200", "ygoprodeck:100"]
        );
        assert!(ss.records[0].event_date.as_deref() == Some("2026-09-27"));
        assert_eq!(ss.records[0].format, Some(Format::Tcg));
        assert_eq!(ss.records[1].format, None);
    }

    #[test]
    fn search_counts_limit_and_exclusions() {
        let mut a = record("ygoprodeck:1", Some("2026-09-26"), None);
        let b = record("ygoprodeck:2", Some("2026-09-27"), Some(Format::Tcg));
        let c = record("ygoprodeck:3", None, None);
        a.archetype = "sky-striker-r-b".into();
        a.archetype_label = "Sky Striker R.B.".into();
        a.record_sha256 = record_sha256(&a).unwrap();
        let cat = catalog(vec![a, b, c]);
        let cat = reload(&cat);

        let all = cat.search(&Query::default()).unwrap();
        assert_eq!((all.matched, all.returned), (3, 3));
        // newest first, null date last, id tiebreak
        assert_eq!(
            all.records.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
            ["ygoprodeck:2", "ygoprodeck:1", "ygoprodeck:3"]
        );

        let limited = cat
            .search(&Query {
                archetype: Some("sky-striker".into()),
                limit: Some(1),
                ..Default::default()
            })
            .unwrap();
        assert_eq!((limited.matched, limited.returned), (2, 1));
        assert_eq!(limited.records[0].id, "ygoprodeck:2");

        let prefix = cat
            .search(&Query {
                archetype: Some("sky-striker".into()),
                archetype_match: Some(ArchetypeMatch::Prefix),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(prefix.matched, 3);

        let tcg = cat
            .search(&Query {
                format: Some(Format::Tcg),
                ..Default::default()
            })
            .unwrap();
        assert_eq!((tcg.matched, tcg.excluded.format_unknown), (1, 2));

        let dated = cat
            .search(&Query {
                from: Some("2026-09-27".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!((dated.matched, dated.excluded.date_unknown), (1, 1));

        assert!(cat
            .search(&Query {
                from: Some("2026-09-28".into()),
                to: Some("2026-09-27".into()),
                ..Default::default()
            })
            .is_err());
    }

    #[test]
    fn absent_and_empty_sections_stay_distinct() {
        let absent_side = section(SectionState::Absent, &[]);
        let empty_extra = section(SectionState::Empty, &[]);
        let mut rec = record("ygoprodeck:9", Some("2026-10-01"), None);
        rec.sections.side = absent_side;
        rec.sections.extra = empty_extra;
        rec.counts.side = None;
        rec.counts.extra = Some(0);
        rec.list_sha256 = list_sha256(&rec.sections);
        rec.record_sha256 = record_sha256(&rec).unwrap();
        let cat = reload(&catalog(vec![rec.clone()]));
        let loaded = cat.get("ygoprodeck:9").unwrap();
        assert_eq!(loaded.sections.side.state, SectionState::Absent);
        assert_eq!(loaded.sections.extra.state, SectionState::Empty);
        assert_eq!(loaded.counts.side, None);
        assert_eq!(loaded.counts.extra, Some(0));

        let ydk = cat.ydk(loaded);
        assert!(ydk.contains("#extra\n"));
        assert_eq!(cat.lossy_sections(loaded), vec!["side"]);
        let manifest = cat.export_manifest(loaded, &ydk, true);
        assert_eq!(manifest.lossy_sections, vec!["side"]);
        assert_eq!(cat.verify_export(loaded, &ydk).unwrap(), vec!["side"]);
    }

    #[test]
    fn unknown_passcode_is_preserved() {
        let mut rec = record("ygoprodeck:10", Some("2026-10-01"), None);
        rec.sections.main = section(SectionState::Present, &[(999_999_999, 2)]);
        rec.counts.main = Some(2);
        rec.list_sha256 = list_sha256(&rec.sections);
        rec.record_sha256 = record_sha256(&rec).unwrap();
        let cat = reload(&catalog(vec![rec]));
        let loaded = cat.get("ygoprodeck:10").unwrap();
        let ydk = cat.ydk(loaded);
        assert_eq!(ydk.matches("999999999\n").count(), 2);
        assert_eq!(cat.verify_export(loaded, &ydk).unwrap(), Vec::<&str>::new());
        let parsed = parse_ydk(&ydk).unwrap();
        assert_eq!(parsed.main, vec![999_999_999, 999_999_999]);
    }

    #[test]
    fn tampering_is_rejected() {
        let cat = catalog(vec![record("ygoprodeck:1", Some("2026-09-26"), None)]);
        let original = serde_json::to_value(&cat).unwrap();

        let mut cards = original.clone();
        let record = &mut cards["records"][0];
        record["sections"]["main"]["cards"][0][1] = serde_json::json!(2);
        let text = serde_json::to_string(&cards).unwrap();
        let err = Catalog::from_json(&text).unwrap_err().to_string();
        assert!(err.contains("list_sha256") || err.contains("cards/count"), "{err}");

        let mut provenance = original.clone();
        provenance["records"][0]["event"] = serde_json::json!("Other Regional");
        let text = serde_json::to_string(&provenance).unwrap();
        let err = Catalog::from_json(&text).unwrap_err().to_string();
        assert!(err.contains("record_sha256"), "{err}");

        let mut unknown = original;
        unknown["records"][0]["format"] = serde_json::json!("tcg");
        let text = serde_json::to_string(&unknown).unwrap();
        let err = Catalog::from_json(&text).unwrap_err().to_string();
        assert!(err.contains("format_source"), "{err}");
    }

    #[test]
    fn player_and_missing_fields_are_null_not_invented() {
        let cat = reload(&catalog(vec![record("ygoprodeck:1", None, None)]));
        let rec = &cat.records()[0];
        assert_eq!(rec.event_date, None);
        assert_eq!(rec.format, None);
        assert_eq!(rec.player, None);
        assert_eq!(rec.date_source, DateSource::Unknown);
        assert_eq!(rec.format_source, FormatSource::Unknown);
        let value = serde_json::to_value(rec).unwrap();
        assert!(value["event_date"].is_null());
        assert!(value["format"].is_null());
        assert!(value["player"].is_null());
    }

    #[test]
    fn canonical_json_sorts_keys_at_every_level() {
        // `json!` builds in insertion order whenever `preserve_order` is unified into this graph
        // (the app does exactly that through decklight-core), so this assertion exercises the
        // explicit recursive sort rather than relying on `serde_json::Map` being a BTreeMap.
        let value = serde_json::json!({
            "z": {"b": 2, "a": [{"y": 1, "x": 0}]},
            "a": [true, null],
        });
        assert_eq!(
            canonical_json(&value).unwrap(),
            r#"{"a":[true,null],"z":{"a":[{"x":0,"y":1}],"b":2}}"#
        );
    }

    #[test]
    fn the_committed_catalog_hashes_hold_with_preserve_order() {
        // This is the app/Android failure: serde_json with `preserve_order` used to re-serialize
        // the record in struct order and report a hash the builder never wrote. Loading the v1
        // fixture recomputes every record and the content hash, so a passing load is the gate.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1.json");
        let catalog = Catalog::load(&path).expect("v1 fixture validates");
        assert_eq!(catalog.records.len(), 4);
        assert_eq!(catalog.records[0].id, "ygoprodeck:100");
        assert_eq!(
            catalog.records[0].record_sha256,
            "c26c72fc471ab06d593c03d107c754fd7acfa89870835ce39254bfda836bba60"
        );
        assert_eq!(
            catalog.content_sha256,
            "90d02052ac51bf26b71bc9c0bf54a5a0c92f3297e7ac4e1d8da96dabebbf08ac"
        );
        assert_eq!(catalog.counts.by_format["tcg"], 2);
        assert_eq!(catalog.counts.by_format["unknown"], 2);
    }

    #[test]
    fn event_filter_is_case_insensitive_and_echoed() {
        let a = record("ygoprodeck:1", Some("2026-09-26"), None);
        let mut b = record("ygoprodeck:2", Some("2026-09-27"), Some(Format::Tcg));
        b.event = "YCS Orlando".into();
        b.record_sha256 = record_sha256(&b).unwrap();
        let cat = reload(&catalog(vec![a, b]));

        let hits = cat
            .search(&Query {
                event: Some("ycs ORLANDO".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(hits.matched, 1);
        assert_eq!(hits.records[0].id, "ygoprodeck:2");
        assert_eq!(hits.query.event.as_deref(), Some("ycs ORLANDO"));

        let blank = cat
            .search(&Query {
                event: Some("   ".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(blank.matched, 2, "a blank event is no filter");
        assert_eq!(blank.query.event, None);
    }

    #[test]
    fn an_empty_archetype_is_no_filter_and_a_miss_suggests_slugs() {
        let mut a = record("ygoprodeck:1", Some("2026-09-26"), None);
        a.archetype = "sky-striker".into();
        a.archetype_label = "Sky Striker".into();
        a.record_sha256 = record_sha256(&a).unwrap();
        let cat = reload(&catalog(vec![a]));

        let blank = cat
            .search(&Query {
                archetype: Some("  ".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(blank.matched, 1);
        assert_eq!(blank.query.archetype, None);

        let miss = cat
            .search(&Query {
                archetype: Some("Sky Strikers".into()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(miss.matched, 0);
        assert_eq!(miss.suggestions.len(), 1);
        assert_eq!(miss.suggestions[0].archetype, "sky-striker");
        assert_eq!(miss.suggestions[0].label, "Sky Striker");
    }

    fn v2_fixture() -> Catalog {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v2.json");
        Catalog::load(&path).expect("v2 fixture loads")
    }

    fn reseal(catalog: &mut Catalog) {
        for record in &mut catalog.records {
            record.list_sha256 = list_sha256(&record.sections);
            record.record_sha256 = record_sha256(record).unwrap();
        }
        catalog.content_sha256 = content_sha256(&catalog.records);
    }

    #[test]
    fn v2_enum_spellings_round_trip() {
        for (format, text) in [
            (Format::Tcg, "tcg"),
            (Format::Ocg, "ocg"),
            (Format::Genesys, "genesys"),
            (Format::GenesysOcg, "genesys_ocg"),
        ] {
            assert_eq!(serde_json::to_string(&format).unwrap(), format!("\"{text}\""));
            assert_eq!(Format::parse(text), Some(format));
        }
        assert_eq!(serde_json::to_string(&ImportBasis::ProviderJson).unwrap(), "\"provider_json\"");
        assert_eq!(
            serde_json::to_string(&ImportBasis::GauntletV030).unwrap(),
            "\"gauntlet_v030\""
        );
        assert_eq!(
            serde_json::to_string(&FormatSource::ProviderCategory).unwrap(),
            "\"provider_category\""
        );
        assert_eq!(serde_json::to_string(&CategoryMarker::Absent).unwrap(), "\"none\"");
        assert_eq!(serde_json::to_string(&CategoryMarker::Tcg).unwrap(), "\"tcg\"");
        assert_eq!(
            serde_json::to_string(&ArchetypeSource::Label).unwrap(),
            "\"label\""
        );
    }

    #[test]
    fn v2_fixture_validates_both_shapes() {
        let catalog = v2_fixture();
        assert_eq!(catalog.schema, SCHEMA_V2);
        assert_eq!(catalog.records.len(), 3);
        assert_eq!(catalog.sources.len(), 2);
        assert_eq!(catalog.content_sha256, content_sha256(&catalog.records));

        let provider = catalog.require("ygoprodeck:1000").unwrap();
        assert_eq!(provider.import, ImportBasis::ProviderJson);
        assert_eq!(provider.source_path, "");
        assert_eq!(provider.source_id.as_deref(), Some("ygoprodeck-tcg"));
        assert_eq!(provider.url.as_deref(), Some("https://ygoprodeck.com/deck/test-1000"));
        assert_eq!(provider.format, Some(Format::Tcg));
        assert_eq!(provider.format_source, FormatSource::ProviderCategory);
        assert_eq!(provider.category_marker, Some(CategoryMarker::Absent));
        assert_eq!(provider.date_source, DateSource::ProviderDescription);
        assert_eq!(provider.archetype_source, Some(ArchetypeSource::Label));

        let own = catalog.require("ygo-zero:pool-1").unwrap();
        assert_eq!(own.provider, "ygo-zero");
        assert_eq!(own.url, None);
        assert_eq!(own.source_path, "decks/pool/sky-striker.ydk");
        assert_eq!(own.import, ImportBasis::YdkHeader);

        let feed = catalog.sources.iter().find(|s| s.id == "ygoprodeck-tcg").unwrap();
        assert_eq!(feed.kind, ImportBasis::ProviderJson);
        assert_eq!(feed.path, None);
        assert_eq!(feed.records, 2);
        assert_eq!(feed.terms.as_ref().unwrap().allow, "yes_undocumented");
    }

    #[test]
    fn v2_source_path_rule_branches_on_import() {
        // The same empty path validates as provider_json and fails as ydk_header.
        let mut catalog = v2_fixture();
        let index = catalog
            .records
            .iter()
            .position(|record| record.id == "ygoprodeck:1000")
            .unwrap();
        catalog.records[index].import = ImportBasis::YdkHeader;
        reseal(&mut catalog);
        let error = catalog.validate().unwrap_err().to_string();
        assert!(error.contains("empty source_path"), "{error}");

        catalog.records[index].import = ImportBasis::ProviderJson;
        reseal(&mut catalog);
        catalog.validate().expect("provider_json with an empty path is valid");
        eprintln!(
            "source_path rule: provider_json + \"\" validates; ydk_header + \"\" is refused"
        );
    }

    #[test]
    fn v2_rejects_an_unknown_terms_value() {
        let mut catalog = v2_fixture();
        catalog.sources[0].terms.as_mut().unwrap().allow = "maybe".into();
        let error = catalog.validate().unwrap_err().to_string();
        assert!(error.contains("terms.allow"), "{error}");
    }

    #[test]
    fn an_unknown_schema_is_rejected_for_either_shape() {
        for fixture in ["v1.json", "v2.json"] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(fixture);
            let mut value: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            value["schema"] = serde_json::json!("decklight.tournament-catalog/v9");
            let error = Catalog::from_json(&serde_json::to_string(&value).unwrap())
                .unwrap_err()
                .to_string();
            assert!(error.contains("expected"), "{fixture}: {error}");
        }
    }

    #[test]
    fn a_v1_record_reserialises_without_any_new_field() {
        let catalog = Catalog::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v1.json"),
        )
        .unwrap();
        for record in &catalog.records {
            let value = serde_json::to_value(record).unwrap();
            assert!(value["url"].is_string(), "{}", record.id);
            for absent in [
                "source_id",
                "category_marker",
                "player_count",
                "archetype_source",
            ] {
                assert!(value.get(absent).is_none(), "{} has {absent}", record.id);
            }
            assert_eq!(record.record_sha256, record_sha256(record).unwrap());
        }
    }
}
