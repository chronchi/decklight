//! `catalog prior`: the public opponent-deck prior build (design §4, rev 4).
//!
//! Two input shapes share every writer, the report and the byte-identical rebuild gate:
//!
//! - `--catalog-full PATH`: a v2 catalogue (the feed-derived full catalogue). Selection is the
//!   stratified 500-list unit of §4.2: a year quota, then weight order, under the family and label
//!   caps. The shipped catalogue is the 500 selected records plus every v1 id that is not selected.
//! - `--from-lists DIR ...`: `prior-v1` (§4.6), built from `.ydk` files and their own headers or a
//!   directory's `SOURCES.md`; it reads no catalogue file, applies no caps and no year quota, and
//!   writes all of its lists.
//!
//! Nothing here reads a clock, an mtime or `submit_date`; `fetched` comes from a tracked header or
//! the weights file's declared directory day. The card database is read for the known-code filter,
//! the dominant-setcode family key, the alias/vanilla resolution and the script index.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::{
    ArchetypeSource, Catalog, CatalogCounts, CatalogError, DateSource, Format, FormatSource,
    ImportBasis, PlayerSource, Record, SCHEMA_V2, Section, SectionCounts, Sections, SourceGroup,
    catalog_json, content_sha256, list_sha256, record_sha256, sha256_bytes, slugify, validate_day,
};

// ---------------------------------------------------------------------------------------------
// Errors and options

#[derive(Debug)]
pub enum PriorError {
    /// A missing or invalid option/path, or an input that cannot be used without inventing data.
    Usage(String),
    /// An alarm from §4.3 tripped, or a stem collision.
    Integrity(String),
}

impl std::fmt::Display for PriorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PriorError::Usage(msg) | PriorError::Integrity(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for PriorError {}

impl From<CatalogError> for PriorError {
    fn from(value: CatalogError) -> Self {
        PriorError::Usage(value.to_string())
    }
}

#[derive(Debug, Clone)]
pub struct PriorOptions {
    pub catalog_full: Option<PathBuf>,
    pub from_lists: Vec<PathBuf>,
    pub weights: PathBuf,
    pub cards_db: PathBuf,
    pub scripts: PathBuf,
    pub gauntlet: Option<PathBuf>,
    pub strings: Option<PathBuf>,
    pub out: PathBuf,
}

// ---------------------------------------------------------------------------------------------
// Weights config (schemas v2 for the catalogue build, v1 for prior-v1)

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyConfig {
    pub key: String,
    pub min_copies: u32,
    pub max_lists_fraction: f64,
    pub mass_alarm: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelConfig {
    pub max_lists_per_label: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PriorWeights {
    pub schema: String,
    pub half_life_days: f64,
    pub floor: f64,
    pub placement: BTreeMap<String, f64>,
    #[serde(default)]
    pub min_weight: Option<f64>,
    #[serde(default)]
    pub max_lists: Option<usize>,
    #[serde(default)]
    pub year_quota: Option<usize>,
    #[serde(default)]
    pub fill: Option<String>,
    #[serde(default)]
    pub undated: Option<String>,
    #[serde(default)]
    pub sources_excluded: Vec<String>,
    #[serde(default)]
    pub family: Option<FamilyConfig>,
    #[serde(default)]
    pub label: Option<LabelConfig>,
    #[serde(default)]
    pub as_of: Option<String>,
    #[serde(default)]
    pub undated_weight: Option<f64>,
    #[serde(default)]
    pub directories: BTreeMap<String, String>,
}

const SCHEMA_WEIGHTS_V2: &str = "decklight.prior-weights/v2";
const SCHEMA_WEIGHTS_V1: &str = "decklight.prior-weights/v1";

impl PriorWeights {
    fn load(path: &Path) -> Result<Self, PriorError> {
        let text = fs::read_to_string(path)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
        let weights: PriorWeights = serde_json::from_str(&text)
            .map_err(|e| PriorError::Usage(format!("{}: invalid JSON: {e}", path.display())))?;
        weights.validate()?;
        Ok(weights)
    }

    fn validate(&self) -> Result<(), PriorError> {
        if !(self.floor >= 0.0 && self.floor < 1.0) {
            return Err(PriorError::Usage(format!("floor must be in [0, 1), got {}", self.floor)));
        }
        if !(self.half_life_days > 0.0 && self.half_life_days.is_finite()) {
            return Err(PriorError::Usage(format!(
                "half_life_days must be positive, got {}",
                self.half_life_days
            )));
        }
        for key in ["1", "2", "top4", "top8", "top16", "top32", "other", "unknown"] {
            if !self.placement.contains_key(key) {
                return Err(PriorError::Usage(format!("placement is missing the {key:?} bucket")));
            }
        }
        match self.schema.as_str() {
            SCHEMA_WEIGHTS_V2 => {
                for (name, value) in [
                    ("max_lists", self.max_lists),
                    ("year_quota", self.year_quota),
                ] {
                    if value.is_none_or(|v| v == 0) {
                        return Err(PriorError::Usage(format!("{SCHEMA_WEIGHTS_V2} needs {name} > 0")));
                    }
                }
                if self.fill.as_deref() != Some("weight") {
                    return Err(PriorError::Usage(
                        "schema v2 supports fill: \"weight\" only".into(),
                    ));
                }
                if self.undated.as_deref() != Some("exclude") {
                    return Err(PriorError::Usage(
                        "schema v2 supports undated: \"exclude\" only".into(),
                    ));
                }
                let family = self.family.as_ref().ok_or_else(|| {
                    PriorError::Usage(format!("{SCHEMA_WEIGHTS_V2} needs a family block"))
                })?;
                if family.key != "dominant_setcode" {
                    return Err(PriorError::Usage(format!(
                        "family.key {:?} is not dominant_setcode",
                        family.key
                    )));
                }
                if self.label.is_none() {
                    return Err(PriorError::Usage(format!(
                        "{SCHEMA_WEIGHTS_V2} needs a label block"
                    )));
                }
            }
            SCHEMA_WEIGHTS_V1 => {
                if self.as_of.as_deref().is_none_or(|day| validate_day_if(day).is_some()) {
                    return Err(PriorError::Usage(
                        "schema v1 needs a valid as_of day".into(),
                    ));
                }
                if self.undated_weight.is_none_or(|weight| !(weight > 0.0 && weight.is_finite())) {
                    return Err(PriorError::Usage(
                        "schema v1 needs a positive undated_weight".into(),
                    ));
                }
                for (dir, day) in &self.directories {
                    if let Some(bad) = validate_day_if(day) {
                        return Err(PriorError::Usage(format!(
                            "directories[{dir:?}]: {bad}"
                        )));
                    }
                }
            }
            other => {
                return Err(PriorError::Usage(format!(
                    "unknown weights schema {other:?}; expected {SCHEMA_WEIGHTS_V2:?} or {SCHEMA_WEIGHTS_V1:?}"
                )));
            }
        }
        Ok(())
    }

    fn is_v2(&self) -> bool {
        self.schema == SCHEMA_WEIGHTS_V2
    }

    fn max_lists(&self) -> usize {
        self.max_lists.unwrap_or(0)
    }

    fn year_quota(&self) -> usize {
        self.year_quota.unwrap_or(0)
    }

    fn max_family(&self) -> Option<usize> {
        self.family
            .as_ref()
            .map(|family| (family.max_lists_fraction * self.max_lists() as f64).floor() as usize)
    }

    fn max_label(&self) -> Option<usize> {
        self.label.as_ref().map(|label| label.max_lists_per_label)
    }
}

fn validate_day_if(day: &str) -> Option<String> {
    validate_day(day).err()
}

/// `YYYY-MM-DD` -> days since 1970-01-01 (Howard Hinnant's `days_from_civil`).
fn days_from_civil(date: &str) -> i64 {
    let year: i64 = date[0..4].parse().unwrap_or(1970);
    let month: i64 = date[5..7].parse().unwrap_or(1);
    let day: i64 = date[8..10].parse().unwrap_or(1);
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn age_days(event_date: &str, as_of: &str) -> i64 {
    (days_from_civil(as_of) - days_from_civil(event_date)).max(0)
}

// ---------------------------------------------------------------------------------------------
// Card data and scripts

#[derive(Debug, Clone, Copy)]
struct Card {
    alias: u32,
    setcode: u64,
    type_: u32,
}

impl Card {
    fn chunks(self) -> [u16; 4] {
        [
            (self.setcode & 0xFFFF) as u16,
            ((self.setcode >> 16) & 0xFFFF) as u16,
            ((self.setcode >> 32) & 0xFFFF) as u16,
            ((self.setcode >> 48) & 0xFFFF) as u16,
        ]
    }

    /// A plain Normal monster: a Monster with none of the ability bits (needs no script).
    fn is_vanilla(self) -> bool {
        self.type_ & 0x10 != 0
            && self.type_ & (0x20 | 0x200 | 0x400 | 0x800 | 0x4000) == 0
    }
}

fn official_cdbs(dir: &Path) -> Result<Vec<PathBuf>, PriorError> {
    if !dir.is_dir() {
        return Err(PriorError::Usage(format!(
            "--cards-db {} is not a directory (the loader's table is cards.cdb + release-*.cdb + prerelease-*.cdb)",
            dir.display()
        )));
    }
    let mut paths = vec![dir.join("cards.cdb")];
    let mut release = Vec::new();
    let mut prerelease = Vec::new();
    for entry in fs::read_dir(dir)
        .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", dir.display())))?
    {
        let path = entry
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", dir.display())))?
            .path();
        let name = match path.file_name().and_then(|n| n.to_str()) {
            Some(name) if path.is_file() && name.ends_with(".cdb") => name,
            _ => continue,
        };
        if name.starts_with("release-") {
            release.push(path);
        } else if name.starts_with("prerelease-") && !name.contains("rush") {
            prerelease.push(path);
        }
    }
    release.sort();
    prerelease.sort();
    paths.extend(release);
    paths.extend(prerelease);
    if !paths[0].is_file() {
        return Err(PriorError::Usage(format!(
            "{} has no cards.cdb",
            dir.display()
        )));
    }
    Ok(paths)
}

fn load_cards(dir: &Path) -> Result<BTreeMap<u32, Card>, PriorError> {
    let paths = official_cdbs(dir)?;
    let mut cards = BTreeMap::new();
    for path in paths {
        let connection = rusqlite::Connection::open_with_flags(
            &path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .map_err(|e| PriorError::Usage(format!("{}: {e}", path.display())))?;
        let mut statement = connection
            .prepare("SELECT id, alias, setcode, type FROM datas")
            .map_err(|e| PriorError::Usage(format!("{}: {e}", path.display())))?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                ))
            })
            .map_err(|e| PriorError::Usage(format!("{}: {e}", path.display())))?;
        for row in rows {
            let (id, alias, setcode, type_) =
                row.map_err(|e| PriorError::Usage(format!("{}: {e}", path.display())))?;
            if let Ok(code) = u32::try_from(id) {
                cards.insert(
                    code,
                    Card {
                        alias: u32::try_from(alias).unwrap_or(0),
                        setcode: setcode as u64,
                        type_: type_ as u32,
                    },
                );
            }
        }
    }
    if cards.is_empty() {
        return Err(PriorError::Usage(format!(
            "{}: the card table has no rows",
            dir.display()
        )));
    }
    Ok(cards)
}

fn load_script_codes(dir: &Path) -> Result<(HashSet<u32>, HashSet<u32>), PriorError> {
    if !dir.is_dir() {
        return Err(PriorError::Usage(format!(
            "--scripts {} is not a directory",
            dir.display()
        )));
    }
    let mut codes = HashSet::new();
    let mut official = HashSet::new();
    for sub in ["", "official", "pre-release"] {
        let path = if sub.is_empty() {
            dir.to_path_buf()
        } else {
            dir.join(sub)
        };
        let Ok(entries) = fs::read_dir(&path) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            let Some(digits) = name
                .strip_prefix('c')
                .and_then(|rest| rest.strip_suffix(".lua"))
            else {
                continue;
            };
            if let Ok(code) = digits.parse::<u32>() {
                codes.insert(code);
                if sub == "official" {
                    official.insert(code);
                }
            }
        }
    }
    if codes.is_empty() {
        return Err(PriorError::Usage(format!(
            "{}: the script index is empty",
            dir.display()
        )));
    }
    Ok((codes, official))
}

fn load_setnames(path: Option<&Path>) -> Result<BTreeMap<u16, String>, PriorError> {
    let Some(path) = path else {
        return Ok(BTreeMap::new());
    };
    let text = fs::read_to_string(path)
        .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
    let mut names = BTreeMap::new();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("!setname") else {
            continue;
        };
        let rest = rest.trim_start();
        let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) else {
            continue;
        };
        let (code, name) = match hex.split_once(char::is_whitespace) {
            Some((code, name)) => (code, name.trim()),
            None => continue,
        };
        if name.is_empty() {
            continue;
        }
        if let Ok(code) = u16::from_str_radix(code, 16) {
            names.insert(code, name.to_string());
        }
    }
    Ok(names)
}

fn family_name(chunk: u16, names: &BTreeMap<u16, String>) -> String {
    names
        .get(&chunk)
        .cloned()
        .unwrap_or_else(|| format!("setcode:0x{chunk:x}"))
}

// ---------------------------------------------------------------------------------------------
// Tracked list import (shared with `catalog update --add-lists`)

pub struct ImportedLists {
    pub records: Vec<Record>,
    pub sources: Vec<SourceGroup>,
    /// Lists whose `fetched` fell back to the directory's declared day (no `#created by` day).
    pub fetched_fallbacks: usize,
}

/// Import a tracked list directory. `default_fetched` is the directory's declared day (the weights
/// file's `directories` entry); when absent the newest `#created by` day in the directory is used.
pub fn import_lists(
    dir: &Path,
    default_fetched: Option<&str>,
) -> Result<ImportedLists, PriorError> {
    if !dir.is_dir() {
        return Err(PriorError::Usage(format!(
            "--from-lists {} is not a directory",
            dir.display()
        )));
    }
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("lists");
    let sources_md = dir.join("SOURCES.md");
    if sources_md.is_file() && dir_has_source_table(&sources_md) {
        return import_sources_md(dir, &sources_md);
    }
    let files = ydk_files(dir)?;
    if files.is_empty() {
        return Err(PriorError::Usage(format!(
            "{} has no .ydk files",
            dir.display()
        )));
    }
    let default_fetched = match default_fetched {
        Some(day) => day.to_string(),
        None => dir_default_fetched(dir, &files)?,
    };
    let mut records = Vec::new();
    let mut fetched_fallbacks = 0usize;
    let mut pool_meta = Vec::new();
    let mut pool_muse = Vec::new();
    let mut gauntlet = Vec::new();
    let mut generic = Vec::new();
    let pool = name == "pool";
    let is_gauntlet = name == "gauntlet";
    for path in &files {
        let text = fs::read_to_string(path)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
        let stem = stem_of(path);
        let meta = is_pool_meta(&stem);
        let has_created_day = text
            .lines()
            .find(|line| line.starts_with("#created by"))
            .and_then(first_iso_day)
            .is_some();
        if !has_created_day {
            fetched_fallbacks += 1;
        }
        if meta {
            let record = pool_meta_record(path, &stem, &text, &default_fetched)?;
            pool_meta.push(record);
        } else if is_gauntlet {
            gauntlet.push(owned_record(
                path,
                &stem,
                &text,
                &default_fetched,
                "ygo-zero gauntlet",
                ImportBasis::GauntletV030,
                "gauntlet-v0.3.0",
            )?);
        } else if pool {
            pool_muse.push(owned_record(
                path,
                &stem,
                &text,
                &default_fetched,
                "ygo-zero pool",
                ImportBasis::YdkHeader,
                "pool-muse-v0.4",
            )?);
        } else {
            let source_id = format!("{name}-ydk-headers");
            generic.push(owned_record(
                path,
                &stem,
                &text,
                &default_fetched,
                "ygo-zero lists",
                ImportBasis::YdkHeader,
                &source_id,
            )?);
        }
    }
    let mut sources = Vec::new();
    if !pool_meta.is_empty() {
        sources.push(group(
            "pool-ydk-headers",
            ImportBasis::YdkHeader,
            Some(format!("{}/*-meta*.ydk", dir.display())),
            &pool_meta,
        ));
    }
    if !pool_muse.is_empty() {
        sources.push(group(
            "pool-muse-v0.4",
            ImportBasis::YdkHeader,
            Some(format!("{}/*.ydk", dir.display())),
            &pool_muse,
        ));
    }
    if !gauntlet.is_empty() {
        sources.push(group(
            "gauntlet-v0.3.0",
            ImportBasis::GauntletV030,
            Some(format!("{}/*.ydk", dir.display())),
            &gauntlet,
        ));
    }
    if !generic.is_empty() {
        sources.push(group(
            &format!("{name}-ydk-headers"),
            ImportBasis::YdkHeader,
            Some(format!("{}/*.ydk", dir.display())),
            &generic,
        ));
    }
    records.extend(pool_meta);
    records.extend(pool_muse);
    records.extend(gauntlet);
    records.extend(generic);
    Ok(ImportedLists {
        records,
        sources,
        fetched_fallbacks,
    })
}

fn group(id: &str, kind: ImportBasis, path: Option<String>, records: &[Record]) -> SourceGroup {
    SourceGroup {
        id: id.to_string(),
        kind,
        path,
        fetched: records.iter().map(|r| r.fetched.clone()).max(),
        records: records.len(),
        provider: None,
        feed: None,
        endpoint: None,
        terms: None,
    }
}

fn ydk_files(dir: &Path) -> Result<Vec<PathBuf>, PriorError> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", dir.display())))?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path.extension().and_then(|e| e.to_str()) == Some("ydk")
        })
        .collect();
    files.sort();
    Ok(files)
}

fn stem_of(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("deck")
        .to_string()
}

fn is_pool_meta(stem: &str) -> bool {
    stem.contains("-meta")
}

fn dir_has_source_table(path: &Path) -> bool {
    fs::read_to_string(path)
        .map(|text| text.lines().any(|line| {
            let cells: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
            cells == ["file", "deck", "event", "source"]
        }))
        .unwrap_or(false)
}

/// The newest ISO day in the directory's `#created by` headers (a tracked day, never a clock).
fn dir_default_fetched(dir: &Path, files: &[PathBuf]) -> Result<String, PriorError> {
    let mut newest: Option<String> = None;
    for path in files {
        let text = fs::read_to_string(path)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
        for line in text.lines() {
            if !line.starts_with("#created by") {
                continue;
            }
            if let Some(day) = first_iso_day(line)
                && newest.as_deref().is_none_or(|old| day > old)
            {
                newest = Some(day.to_string());
            }
        }
    }
    newest.or_else(|| readme_day(dir)).ok_or_else(|| {
        PriorError::Usage(format!(
            "{}: no '#created by' day or declared directory day; pass the day in the weights file",
            dir.display()
        ))
    })
}

fn readme_day(dir: &Path) -> Option<String> {
    let text = fs::read_to_string(dir.join("README.md")).ok()?;
    first_iso_day(&text).map(str::to_string)
}

/// The first `YYYY-MM-DD` in a line.
fn first_iso_day(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index + 10 <= bytes.len() {
        let candidate = &text[index..index + 10];
        let shape = candidate.as_bytes()[4] == b'-'
            && candidate.as_bytes()[7] == b'-'
            && candidate
                .bytes()
                .enumerate()
                .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit());
        if shape && validate_day(candidate).is_ok() {
            return Some(candidate);
        }
        index += 1;
    }
    None
}

fn sections_from_text(text: &str, path: &Path) -> Result<Sections, PriorError> {
    let parsed = crate::parse_ydk(text)
        .map_err(|e| PriorError::Usage(format!("{}: {e}", path.display())))?;
    let section = |name: &str, codes: &[u32]| {
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for code in codes {
            *counts.entry(*code).or_default() += 1;
        }
        Section {
            state: parsed.presence.get(name).expect("known section"),
            cards: counts.into_iter().collect(),
        }
    };
    Ok(Sections {
        main: section("main", &parsed.main),
        extra: section("extra", &parsed.extra),
        side: section("side", &parsed.side),
    })
}

fn section_counts(sections: &Sections) -> SectionCounts {
    let one = |name: &str| {
        let section = sections.get(name).expect("known section");
        match section.state {
            decklight_deck::SectionState::Absent => None,
            _ => Some(section.count()),
        }
    };
    SectionCounts {
        main: one("main"),
        extra: one("extra"),
        side: one("side"),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_record(
    id: String,
    provider: &str,
    url: Option<String>,
    event: String,
    event_date: Option<String>,
    date_source: DateSource,
    format: Option<Format>,
    format_source: FormatSource,
    archetype_label: String,
    placement: Option<String>,
    placement_rank: Option<u32>,
    import: ImportBasis,
    source_path: String,
    fetched: String,
    sections: Sections,
    source_id: &str,
) -> Result<Record, PriorError> {
    let counts = section_counts(&sections);
    let mut record = Record {
        id,
        provider: provider.to_string(),
        url,
        event,
        event_date,
        date_source,
        format,
        format_source,
        archetype: slugify(&archetype_label),
        archetype_label,
        player: None,
        player_source: PlayerSource::Unknown,
        placement,
        placement_rank,
        import,
        source_path,
        fetched,
        list_sha256: list_sha256(&sections),
        sections,
        counts,
        record_sha256: String::new(),
        source_id: Some(source_id.to_string()),
        category_marker: None,
        player_count: None,
        archetype_source: Some(ArchetypeSource::Label),
    };
    record.record_sha256 = record_sha256(&record)?;
    Ok(record)
}

/// A pool `*-meta*.ydk`: its own `#created by`/`#source`/`#tournament` headers.
fn pool_meta_record(
    path: &Path,
    _stem: &str,
    text: &str,
    default_fetched: &str,
) -> Result<Record, PriorError> {
    let mut created = None;
    let mut source = None;
    let mut tournament = None;
    for line in text.lines() {
        if line.starts_with("#created by") {
            created.get_or_insert(line);
        } else if line.starts_with("#source ") {
            source.get_or_insert(line);
        } else if line.starts_with("#tournament ") {
            tournament.get_or_insert(line);
        }
    }
    let created = created.ok_or_else(|| {
        PriorError::Usage(format!("{}: no '#created by' header", path.display()))
    })?;
    let (_fetched, label) = parse_created_meta(created).ok_or_else(|| {
        PriorError::Usage(format!(
            "{}: no tracked meta collector header (expected '#created by ... (ygoprodeck meta, DATE): NAME')",
            path.display()
        ))
    })?;
    let source = source.ok_or_else(|| {
        PriorError::Usage(format!("{}: no '#source' header", path.display()))
    })?;
    let (url, deck_number) = parse_source_url(source).ok_or_else(|| {
        PriorError::Usage(format!(
            "{}: no #source URL ending in a numeric deck id",
            path.display()
        ))
    })?;
    let tournament = tournament.ok_or_else(|| {
        PriorError::Usage(format!("{}: no '#tournament' header", path.display()))
    })?;
    let (event, placement, date) = parse_tournament_header(tournament).ok_or_else(|| {
        PriorError::Usage(format!(
            "{}: unparseable #tournament header: {tournament:?}",
            path.display()
        ))
    })?;
    if event.trim().is_empty() {
        return Err(PriorError::Usage(format!(
            "{}: empty event in #tournament header",
            path.display()
        )));
    }
    let files_fetched = first_iso_day(created).unwrap_or(default_fetched).to_string();
    let sections = sections_from_text(text, path)?;
    let (event_date, date_source) = match date {
        Some(day) => (Some(day), DateSource::YdkHeader),
        None => (None, DateSource::Unknown),
    };
    make_record(
        format!("ygoprodeck:{deck_number}"),
        "ygoprodeck",
        Some(url),
        event,
        event_date,
        date_source,
        Some(Format::Tcg),
        FormatSource::ProviderCategory,
        label,
        placement.clone(),
        placement.as_deref().and_then(placement_rank),
        ImportBasis::YdkHeader,
        path.display().to_string(),
        files_fetched,
        sections,
        "pool-ydk-headers",
    )
}

/// Our own pool/gauntlet list: no event page, a name from the file stem.
fn owned_record(
    path: &Path,
    stem: &str,
    text: &str,
    default_fetched: &str,
    event: &str,
    import: ImportBasis,
    source_id: &str,
) -> Result<Record, PriorError> {
    let fetched = text
        .lines()
        .find(|line| line.starts_with("#created by"))
        .and_then(first_iso_day)
        .unwrap_or(default_fetched)
        .to_string();
    let sections = sections_from_text(text, path)?;
    make_record(
        format!("ygo-zero:{stem}"),
        "ygo-zero",
        None,
        event.to_string(),
        None,
        DateSource::Unknown,
        None,
        FormatSource::Unknown,
        stem.to_string(),
        None,
        None,
        import,
        path.display().to_string(),
        fetched,
        sections,
        source_id,
    )
}

fn import_sources_md(dir: &Path, path: &Path) -> Result<ImportedLists, PriorError> {
    let text = fs::read_to_string(path)
        .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
    let fetched = text
        .lines()
        .find_map(|line| {
            line.find("fetched ")
                .and_then(|at| first_iso_day(&line[at..]).map(str::to_string))
        })
        .ok_or_else(|| {
            PriorError::Usage(format!("{}: no 'fetched YYYY-MM-DD' line", path.display()))
        })?;
    let dir_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("lists");
    let source_id = format!("{dir_name}-sources-md");
    let mut records = Vec::new();
    let mut seen_files = BTreeSet::new();
    for (lineno, line) in text.lines().enumerate() {
        if !line.trim_start().starts_with('|') {
            continue;
        }
        let cells: Vec<&str> = line.trim().trim_matches('|').split('|').map(str::trim).collect();
        if cells.len() != 4 || cells == ["file", "deck", "event", "source"] {
            continue;
        }
        if cells.iter().all(|cell| cell.chars().all(|ch| ch == '-' || ch == ':')) {
            continue;
        }
        let file = cells[0];
        seen_files.insert(file.to_string());
        let deck = cells[1];
        let event_cell = cells[2];
        let url = cells[3];
        let Some((event, date_text, placement)) = parse_meta_event_cell(event_cell) else {
            return Err(PriorError::Usage(format!(
                "{}:{}: unparseable source-table event {event_cell:?}",
                path.display(),
                lineno + 1
            )));
        };
        let (url, deck_number) = parse_source_url(url).ok_or_else(|| {
            PriorError::Usage(format!(
                "{}:{}: source URL has no numeric deck id: {url:?}",
                path.display(),
                lineno + 1
            ))
        })?;
        let list_path = dir.join(format!("{file}.ydk"));
        if !list_path.is_file() {
            return Err(PriorError::Usage(format!(
                "{}: row names a missing file: {file}.ydk",
                path.display()
            )));
        }
        let list_text = fs::read_to_string(&list_path)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", list_path.display())))?;
        // A `.ydk` header and a SOURCES.md row that disagree are a hard error, never merged.
        if let Some(header) = list_text.lines().find(|line| line.starts_with("#source ")) {
            let header_url = parse_source_url(header).map(|(url, _)| url);
            if header_url.as_deref() != Some(url.as_str()) {
                return Err(PriorError::Integrity(format!(
                    "{}: #source header disagrees with the SOURCES.md row",
                    list_path.display()
                )));
            }
        }
        if let Some(header) = list_text.lines().find(|line| line.starts_with("#tournament ")) {
            let header_row = parse_tournament_header(header);
            let row = Some((event.clone(), placement.clone(), Some(date_text.clone())));
            if header_row != row {
                return Err(PriorError::Integrity(format!(
                    "{}: #tournament header disagrees with the SOURCES.md row",
                    list_path.display()
                )));
            }
        }
        let sections = sections_from_text(&list_text, &list_path)?;
        records.push(make_record(
            format!("ygoprodeck:{deck_number}"),
            "ygoprodeck",
            Some(url),
            event,
            Some(date_text),
            DateSource::SourcesMd,
            Some(Format::Tcg),
            FormatSource::SourcesMd,
            deck.to_string(),
            placement.clone(),
            placement.as_deref().and_then(placement_rank),
            ImportBasis::SourcesMd,
            list_path.display().to_string(),
            fetched.clone(),
            sections,
            &source_id,
        )?);
    }
    let files: BTreeSet<String> = ydk_files(dir)?.iter().map(|p| stem_of(p)).collect();
    if let Some(missing) = files.difference(&seen_files).next() {
        return Err(PriorError::Usage(format!(
            "{}: {missing}.ydk has no source-table row",
            path.display()
        )));
    }
    if records.is_empty() {
        return Err(PriorError::Usage(format!(
            "{}: no data rows",
            path.display()
        )));
    }
    let sources = vec![group(
        &source_id,
        ImportBasis::SourcesMd,
        Some(path.display().to_string()),
        &records,
    )];
    let fetched_fallbacks = records.len();
    Ok(ImportedLists {
        records,
        sources,
        fetched_fallbacks,
    })
}

/// `#created by ygo-zero fetch_meta_decks (ygoprodeck meta, 2026-10-03): Sky Striker`
fn parse_created_meta(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix("#created by")?.trim();
    let marker = "(ygoprodeck meta, ";
    let at = rest.find(marker)?;
    let date = first_iso_day(&rest[at..])?;
    let after = &rest[at + marker.len()..];
    let label = after.strip_prefix(&format!("{date}): "))?;
    let label = label.trim();
    (!label.is_empty()).then(|| (date.to_string(), label.to_string()))
}

/// `#source https://ygoprodeck.com/deck/<slug>-<number>` -> (url without a trailing slash, number)
fn parse_source_url(line: &str) -> Option<(String, String)> {
    let url = line.strip_prefix("#source ").unwrap_or(line).trim().trim_end_matches('/');
    let (_, tail) = url.rsplit_once('-')?;
    if tail.len() > 20 || tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if !url.starts_with("https://ygoprodeck.com/deck/") {
        return None;
    }
    Some((url.to_string(), tail.to_string()))
}

/// `#tournament <event> | placement <p> | date <YYYY-MM-DD>` -> (event, placement, date)
fn parse_tournament_header(line: &str) -> Option<(String, Option<String>, Option<String>)> {
    let rest = line.strip_prefix("#tournament ")?;
    let (rest, date) = match rest.rsplit_once(" | date ") {
        Some((head, tail)) => (head, Some(tail.trim())),
        None => (rest, None),
    };
    let (event, placement) = match rest.split_once(" | placement ") {
        Some((head, tail)) => (head, Some(tail.trim())),
        None => (rest, None),
    };
    let date = match date {
        Some("") | None => None,
        Some(day) => {
            if validate_day(day).is_err() {
                return None;
            }
            Some(day.to_string())
        }
    };
    let placement = placement
        .filter(|p| !p.is_empty())
        .map(str::to_string);
    let event = event.trim().trim_end_matches(':').trim().to_string();
    if event.is_empty() {
        return None;
    }
    Some((event, placement, date))
}

/// `YCS Orlando - November 7th 2026, Top 8` -> (event, day, placement)
fn parse_meta_event_cell(cell: &str) -> Option<(String, String, Option<String>)> {
    let (event_date, placement) = match cell.rsplit_once(", ") {
        Some((head, tail)) => (head, Some(tail.trim())),
        None => (cell, None),
    };
    let (event, date_text) = match event_date.rsplit_once(" - ") {
        Some((head, tail)) => (head, tail),
        None => return None,
    };
    let parsed = crate::live::find_date(date_text)?;
    // The parse is anchored at the start of the segment after the last separator.
    if parsed.1 != 0 {
        return None;
    }
    let day = parsed.0;
    let placement = placement.filter(|p| !p.is_empty()).map(str::to_string);
    let event = event.trim().to_string();
    (!event.is_empty()).then_some((event, day, placement))
}

fn placement_rank(placement: &str) -> Option<u32> {
    let text = placement.to_lowercase();
    if text.contains("1st") || text.contains("winner") || text.contains("champion") {
        return Some(1);
    }
    if text.contains("runner-up") || text.contains("runner up") || text.contains("2nd") {
        return Some(2);
    }
    for rank in [3u32, 4] {
        let suffix = match rank {
            3 => "3rd",
            _ => "4th",
        };
        if text.contains(suffix) {
            return Some(rank);
        }
    }
    if let Some(at) = text.find("top") {
        let digits: String = text[at + 3..]
            .trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        if let Ok(rank) = digits.parse::<u32>() {
            return Some(rank);
        }
    }
    None
}

fn placement_bucket(record: &Record, _weights: &PriorWeights) -> &'static str {
    let key = match record.placement_rank {
        Some(1) => "1",
        Some(2) => "2",
        Some(rank) if rank <= 4 => "top4",
        Some(rank) if rank <= 8 => "top8",
        Some(rank) if rank <= 16 => "top16",
        Some(rank) if rank <= 32 => "top32",
        Some(_) => "other",
        None if record.placement.is_some() => "other",
        None => "unknown",
    };
    match key {
        "1" => "1",
        "2" => "2",
        "top4" => "top4",
        "top8" => "top8",
        "top16" => "top16",
        "top32" => "top32",
        "other" => "other",
        _ => "unknown",
    }
}

fn weight_of(record: &Record, weights: &PriorWeights, as_of: &str) -> f64 {
    let Some(date) = record.event_date.as_deref() else {
        return weights.undated_weight.unwrap_or(0.0);
    };
    let age = age_days(date, as_of);
    let decay = weights.floor + (1.0 - weights.floor) * 0.5_f64.powf(age as f64 / weights.half_life_days);
    let bucket = placement_bucket(record, weights);
    decay * weights.placement.get(bucket).copied().unwrap_or(0.0)
}

// ---------------------------------------------------------------------------------------------
// Family key

fn record_codes(record: &Record, sections: &[&str]) -> Vec<u32> {
    let mut codes = Vec::new();
    for name in sections {
        for (code, count) in &record.sections.get(name).expect("known section").cards {
            for _ in 0..*count {
                codes.push(*code);
            }
        }
    }
    codes
}

fn family_of(
    record: &Record,
    cards: &BTreeMap<u32, Card>,
    min_copies: u32,
    all_families: bool,
) -> (String, Vec<String>) {
    let mut counts: BTreeMap<u16, u32> = BTreeMap::new();
    for name in ["main", "extra"] {
        for (code, copies) in &record.sections.get(name).expect("known section").cards {
            let Some(card) = cards.get(code) else { continue };
            for chunk in card.chunks() {
                if chunk == 0 {
                    continue;
                }
                *counts.entry(chunk).or_default() += copies;
            }
        }
    }
    let mut reached: Vec<(u16, u32)> = counts
        .into_iter()
        .filter(|(_, copies)| *copies >= min_copies)
        .collect();
    reached.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let dominant = reached
        .first()
        .map(|(chunk, _)| format!("0x{chunk:x}"))
        .unwrap_or_else(|| "generic".to_string());
    let contained = if all_families {
        reached
            .iter()
            .map(|(chunk, _)| format!("0x{chunk:x}"))
            .collect()
    } else {
        Vec::new()
    };
    (dominant, contained)
}

// ---------------------------------------------------------------------------------------------
// Selection

struct Candidate {
    record: Record,
    weight: f64,
    year: String,
    family: String,
    families: Vec<String>,
}

fn v1_rank(record: &Record) -> u8 {
    match record.source_id.as_deref() {
        Some("pool-ydk-headers") | Some("meta-2026-11-sources-md") => 0,
        _ => 1,
    }
}

fn dedupe(records: Vec<Record>) -> Vec<Record> {
    let mut by_sha: BTreeMap<String, Record> = BTreeMap::new();
    for record in records {
        match by_sha.get(&record.list_sha256) {
            None => {
                by_sha.insert(record.list_sha256.clone(), record);
            }
            Some(current) => {
                let better = match (current.placement_rank, record.placement_rank) {
                    (None, Some(_)) => true,
                    (Some(_), None) => false,
                    (Some(left), Some(right)) => right < left,
                    (None, None) => false,
                };
                let better = better
                    || (current.placement_rank == record.placement_rank
                        && match (&record.event_date, &current.event_date) {
                            (Some(new), Some(old)) => new > old,
                            (Some(_), None) => true,
                            _ => false,
                        })
                    || (current.placement_rank == record.placement_rank
                        && current.event_date == record.event_date
                        && (v1_rank(&record) < v1_rank(current)
                            || (v1_rank(&record) == v1_rank(current)
                                && record.id < current.id)));
                if better {
                    by_sha.insert(record.list_sha256.clone(), record);
                }
            }
        }
    }
    let mut records: Vec<Record> = by_sha.into_values().collect();
    records.sort_by(|left, right| left.id.cmp(&right.id));
    records
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Dropped {
    pub undated: usize,
    pub unknown_code: usize,
    pub below_min_weight: usize,
    pub excluded_source: usize,
    pub not_tcg: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct YearRow {
    pub year: String,
    pub lists: usize,
    pub mass: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FamilyRow {
    pub family: String,
    pub name: String,
    pub lists: usize,
    pub list_fraction: f64,
    pub mass: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Coverage {
    pub gauntlet_lists: usize,
    pub fill_at_least_0_8: usize,
    pub fill_at_least_0_7: usize,
    pub fill_at_least_0_6: usize,
    pub fill_median: f64,
    pub fill_min: f64,
    pub top20_at_least_0_7: usize,
    pub top20_median: f64,
    pub top20_min: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GroupRow {
    pub id: String,
    pub lists: usize,
    pub mass: f64,
    pub weight_min: f64,
    pub weight_max: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct SourceRow {
    pub id: String,
    pub kind: String,
    pub records: usize,
    pub fetched: Option<String>,
    pub terms_url: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PriorReport {
    pub unit: String,
    pub schema: String,
    pub out: String,
    pub catalog: Option<String>,
    pub as_of: String,
    pub lists: usize,
    pub distinct_stems: usize,
    pub years: Vec<YearRow>,
    pub labels: usize,
    pub top_labels: Vec<String>,
    pub families: Vec<FamilyRow>,
    pub family_max_list_fraction: f64,
    pub family_max_mass: f64,
    pub families_by_contained_copies: Vec<FamilyRow>,
    pub distinct_codes: usize,
    pub unknown_codes: usize,
    pub scriptless_codes: Vec<u32>,
    pub lists_with_scriptless: usize,
    pub naive_unscripted_codes: usize,
    pub coverage: Option<Coverage>,
    pub dropped: Dropped,
    pub fetched_fallbacks: usize,
    pub total_weight: f64,
    pub groups: Vec<GroupRow>,
    pub sources: Vec<SourceRow>,
    pub tracked_in_selection: usize,
    pub gauntlet_exact: usize,
    pub gauntlet_max_overlap: f64,
    pub definitions: BTreeMap<String, String>,
    pub catalog_content_sha256: Option<String>,
    pub lists_content_sha256: String,
    pub weights_sha256: String,
    pub files_sha256: BTreeMap<String, String>,
    pub rebuild: String,
    pub alarms: Vec<String>,
}

const DEFINITION_SCRIPTLESS: &str = "A code is scriptless when all of: (a) the unit plays it; (b) there is no third_party/CardScripts/{,official/,pre-release/}c<code>.lua; (c) no datas.alias within |code - alias| < 10 has such a script; (d) it is not a plain Normal monster (type & 0x10 set and none of 0x20, 0x200, 0x400, 0x800, 0x4000).";
const DEFINITION_FILL: &str = "Best-list fill: for each gauntlet list, denominator = its distinct main+extra codes (side excluded); numerator = how many appear anywhere in the best prior .ydk's main+extra (copies not compared); the best list maximises that ratio (ties: lowest stem).";
const DEFINITION_TOP20: &str = "Top-20 coverage: the gauntlet list's 20 highest-copy distinct main+extra codes (ties ascending code), and the fraction of those present in that same best-fill prior list's distinct main+extra codes.";

struct BuildInputs {
    records: Vec<Record>,
    sources: Vec<SourceGroup>,
    unit: String,
    as_of: String,
    catalog_path: Option<String>,
    v1_source_ids: BTreeSet<String>,
    fetched_fallbacks: usize,
}

fn load_inputs(opts: &PriorOptions, weights: &PriorWeights) -> Result<BuildInputs, PriorError> {
    if !opts.from_lists.is_empty() && opts.catalog_full.is_some() {
        return Err(PriorError::Usage(
            "give either --catalog-full or --from-lists, not both".into(),
        ));
    }
    if opts.from_lists.is_empty() {
        if !weights.is_v2() {
            return Err(PriorError::Usage(
                "--catalog-full uses the decklight.prior-weights/v2 schema (prior-v1 is --from-lists)"
                    .into(),
            ));
        }
        let path = opts.catalog_full.as_ref().ok_or_else(|| {
            PriorError::Usage("catalog prior needs --catalog-full PATH or --from-lists DIR".into())
        })?;
        let catalog = Catalog::load(path)?;
        if catalog.schema != SCHEMA_V2 {
            return Err(PriorError::Usage(format!(
                "{}: the full catalogue is {}, expected {SCHEMA_V2}",
                path.display(),
                catalog.schema
            )));
        }
        let as_of = catalog
            .records
            .iter()
            .filter(|record| record.source_id.as_deref() == Some("ygoprodeck-tcg"))
            .filter_map(|record| record.event_date.clone())
            .max()
            .ok_or_else(|| {
                PriorError::Usage(format!(
                    "{}: no dated ygoprodeck-tcg record; as_of is undefined",
                    path.display()
                ))
            })?;
        let mut v1_source_ids = BTreeSet::new();
        for source in &catalog.sources {
            if source.id == "pool-ydk-headers" || source.id == "meta-2026-11-sources-md" {
                v1_source_ids.insert(source.id.clone());
            }
        }
        return Ok(BuildInputs {
            records: catalog.records,
            sources: catalog.sources,
            unit: "public".into(),
            as_of,
            catalog_path: Some(path.display().to_string()),
            v1_source_ids,
            fetched_fallbacks: 0,
        });
    }
    if weights.is_v2() {
        return Err(PriorError::Usage(
            "--from-lists uses the decklight.prior-weights/v1 schema (prior-v1 has no quota or caps)"
                .into(),
        ));
    }
    let mut records = Vec::new();
    let mut sources = Vec::new();
    let mut fetched_fallbacks = 0usize;
    for dir in &opts.from_lists {
        let key = dir.display().to_string();
        let key = key.trim_start_matches("./").to_string();
        let default = weights
            .directories
            .get(&key)
            .or_else(|| weights.directories.get(dir.to_str().unwrap_or("")))
            .map(String::as_str);
        let imported = import_lists(dir, default)?;
        fetched_fallbacks += imported.fetched_fallbacks;
        records.extend(imported.records);
        for group in imported.sources {
            if let Some(existing) = sources.iter_mut().find(|s: &&mut SourceGroup| s.id == group.id) {
                existing.records += group.records;
            } else {
                sources.push(group);
            }
        }
    }
    let as_of = records
        .iter()
        .filter_map(|record| record.event_date.clone())
        .max()
        .ok_or_else(|| PriorError::Usage("--from-lists produced no dated list".into()))?;
    Ok(BuildInputs {
        records,
        sources,
        unit: "prior-v1".into(),
        as_of,
        catalog_path: None,
        v1_source_ids: BTreeSet::new(),
        fetched_fallbacks,
    })
}

fn select(
    inputs: &BuildInputs,
    weights: &PriorWeights,
    cards: &BTreeMap<u32, Card>,
) -> Result<(Vec<Candidate>, Dropped), PriorError> {
    let mut dropped = Dropped::default();
    let excluded: BTreeSet<&str> = weights.sources_excluded.iter().map(String::as_str).collect();
    let mut pool = Vec::new();
    for record in &inputs.records {
        if excluded.contains(record.source_id.as_deref().unwrap_or("")) {
            dropped.excluded_source += 1;
            continue;
        }
        if weights.is_v2() && record.format != Some(Format::Tcg) {
            dropped.not_tcg += 1;
            continue;
        }
        if record.event_date.is_none() {
            if weights.is_v2() {
                dropped.undated += 1;
                continue;
            }
        }
        let codes = record_codes(record, &["main", "extra"]);
        if codes.iter().any(|code| !cards.contains_key(code)) {
            dropped.unknown_code += 1;
            continue;
        }
        pool.push(record.clone());
    }
    let deduped = dedupe(pool);
    let mut candidates = Vec::with_capacity(deduped.len());
    for record in deduped {
        let weight = weight_of(&record, weights, &inputs.as_of);
        if weights.is_v2() {
            if weight < weights.min_weight.unwrap_or(0.0) {
                dropped.below_min_weight += 1;
                continue;
            }
        }
        let (family, families) = family_of(
            &record,
            cards,
            weights.family.as_ref().map(|f| f.min_copies).unwrap_or(6),
            true,
        );
        let year = record
            .event_date
            .as_deref()
            .map(|date| date[..4].to_string())
            .unwrap_or_default();
        candidates.push(Candidate {
            record,
            weight,
            year,
            family,
            families,
        });
    }
    candidates.sort_by(|left, right| {
        right
            .weight
            .total_cmp(&left.weight)
            .then_with(|| left.record.id.cmp(&right.record.id))
    });
    Ok((candidates, dropped))
}

fn choose(
    candidates: &[Candidate],
    weights: &PriorWeights,
    v1: bool,
) -> Result<Vec<usize>, PriorError> {
    if v1 {
        return Ok((0..candidates.len()).collect());
    }
    let max_lists = weights.max_lists();
    let quota = weights.year_quota();
    let max_family = weights.max_family();
    let max_label = weights.max_label();
    let mut selected: Vec<usize> = Vec::with_capacity(max_lists);
    let mut chosen = vec![false; candidates.len()];
    let mut family_count: HashMap<String, usize> = HashMap::new();
    let mut label_count: HashMap<String, usize> = HashMap::new();
    let mut years: Vec<String> = candidates.iter().map(|c| c.year.clone()).collect();
    years.sort();
    years.dedup();
    let take = |index: usize,
                    selected: &mut Vec<usize>,
                    chosen: &mut Vec<bool>,
                    family_count: &mut HashMap<String, usize>,
                    label_count: &mut HashMap<String, usize>| {
        chosen[index] = true;
        *family_count.entry(candidates[index].family.clone()).or_default() += 1;
        *label_count
            .entry(candidates[index].record.archetype_label.clone())
            .or_default() += 1;
        selected.push(index);
    };
    for year in &years {
        if year.is_empty() {
            continue;
        }
        let mut taken = 0usize;
        for (index, candidate) in candidates.iter().enumerate() {
            if taken >= quota || selected.len() >= max_lists {
                break;
            }
            if candidate.year != *year || chosen[index] || candidate.year.is_empty() {
                continue;
            }
            if max_family.is_some_and(|cap| {
                family_count.get(&candidate.family).copied().unwrap_or(0) >= cap
            }) {
                continue;
            }
            if max_label.is_some_and(|cap| {
                label_count
                    .get(&candidate.record.archetype_label)
                    .copied()
                    .unwrap_or(0)
                    >= cap
            }) {
                continue;
            }
            take(
                index,
                &mut selected,
                &mut chosen,
                &mut family_count,
                &mut label_count,
            );
            taken += 1;
        }
    }
    for (index, candidate) in candidates.iter().enumerate() {
        if selected.len() >= max_lists {
            break;
        }
        if chosen[index] {
            continue;
        }
        if max_family.is_some_and(|cap| {
            family_count.get(&candidate.family).copied().unwrap_or(0) >= cap
        }) {
            continue;
        }
        if max_label.is_some_and(|cap| {
            label_count
                .get(&candidate.record.archetype_label)
                .copied()
                .unwrap_or(0)
                >= cap
        }) {
            continue;
        }
        take(
            index,
            &mut selected,
            &mut chosen,
            &mut family_count,
            &mut label_count,
        );
    }
    if selected.len() != max_lists {
        return Err(PriorError::Integrity(format!(
            "selected {} lists, the config asks for {max_lists}; the caps or the pool bound the unit",
            selected.len()
        )));
    }
    Ok(selected)
}

// ---------------------------------------------------------------------------------------------
// Coverage (best-list fill and top-20)

fn coverage(selected: &[&Candidate], gauntlet: &Path) -> Result<Option<Coverage>, PriorError> {
    if !gauntlet.is_dir() {
        return Ok(None);
    }
    let files = ydk_files(gauntlet)?;
    if files.is_empty() {
        return Ok(None);
    }
    let prior: Vec<(String, HashSet<u32>)> = selected
        .iter()
        .map(|candidate| {
            let stem = stem_for(&candidate.record);
            let codes = record_codes(&candidate.record, &["main", "extra"])
                .into_iter()
                .collect();
            (stem, codes)
        })
        .collect();
    let mut fills = Vec::new();
    let mut tops = Vec::new();
    for file in files {
        let text = fs::read_to_string(&file)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", file.display())))?;
        let parsed = crate::parse_ydk(&text)
            .map_err(|e| PriorError::Usage(format!("{}: {e}", file.display())))?;
        let codes: Vec<u32> = parsed.main.iter().chain(parsed.extra.iter()).copied().collect();
        let distinct: HashSet<u32> = codes.iter().copied().collect();
        let mut best: Option<(f64, &str, &HashSet<u32>)> = None;
        for (stem, pool) in &prior {
            let ratio = distinct.intersection(pool).count() as f64 / distinct.len().max(1) as f64;
            let replace = match best {
                None => true,
                Some((current, current_stem, _)) => {
                    ratio > current || (ratio == current && stem.as_str() < current_stem)
                }
            };
            if replace {
                best = Some((ratio, stem.as_str(), pool));
            }
        }
        let (ratio, _, pool) = best.expect("the unit is not empty");
        fills.push(ratio);
        let mut copies: BTreeMap<u32, u32> = BTreeMap::new();
        for code in &codes {
            *copies.entry(*code).or_default() += 1;
        }
        let mut ranked: Vec<(u32, u32)> = copies.into_iter().collect();
        ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
        let top: Vec<u32> = ranked.iter().take(20).map(|(code, _)| *code).collect();
        let hit = top.iter().filter(|code| pool.contains(code)).count();
        tops.push(hit as f64 / top.len().max(1) as f64);
    }
    fills.sort_by(f64::total_cmp);
    tops.sort_by(f64::total_cmp);
    Ok(Some(Coverage {
        gauntlet_lists: fills.len(),
        fill_at_least_0_8: fills.iter().filter(|f| **f >= 0.8).count(),
        fill_at_least_0_7: fills.iter().filter(|f| **f >= 0.7).count(),
        fill_at_least_0_6: fills.iter().filter(|f| **f >= 0.6).count(),
        fill_median: median(&fills),
        fill_min: fills.first().copied().unwrap_or(0.0),
        top20_at_least_0_7: tops.iter().filter(|t| **t >= 0.7).count(),
        top20_median: median(&tops),
        top20_min: tops.first().copied().unwrap_or(0.0),
    }))
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

fn stem_for(record: &Record) -> String {
    let slug: String = slugify(&record.archetype_label).chars().take(40).collect();
    let slug = if slug.is_empty() { "deck".to_string() } else { slug };
    format!("{}-{slug}", &record.list_sha256[..16])
}

// ---------------------------------------------------------------------------------------------
// Scriptless / naive

fn scriptless(
    selected: &[&Candidate],
    cards: &BTreeMap<u32, Card>,
    scripts: &HashSet<u32>,
    official_scripts: &HashSet<u32>,
) -> (Vec<u32>, usize, usize) {
    let mut unit: BTreeSet<u32> = BTreeSet::new();
    for candidate in selected {
        for name in ["main", "extra"] {
            for (code, _) in &candidate.record.sections.get(name).expect("known section").cards {
                unit.insert(*code);
            }
        }
    }
    let mut naive = 0usize;
    let mut resolved = Vec::new();
    for code in &unit {
        if !official_scripts.contains(code) {
            naive += 1;
        }
        if scripts.contains(code) {
            continue;
        }
        let Some(card) = cards.get(code) else {
            continue;
        };
        if card.alias != 0
            && code.abs_diff(card.alias) < 10
            && scripts.contains(&card.alias)
        {
            continue;
        }
        if card.is_vanilla() {
            continue;
        }
        resolved.push(*code);
    }
    let lists = selected
        .iter()
        .filter(|candidate| {
            ["main", "extra"].iter().any(|name| {
                candidate
                    .record
                    .sections
                    .get(name)
                    .expect("known section")
                    .cards
                    .iter()
                    .any(|(code, _)| resolved.contains(code))
            })
        })
        .count();
    (resolved, lists, naive)
}

// ---------------------------------------------------------------------------------------------
// Output

fn render_weights(stems: &BTreeMap<String, f64>) -> Result<Vec<u8>, PriorError> {
    let text = serde_json::to_string_pretty(stems)
        .map_err(|e| PriorError::Usage(format!("cannot render weights.json: {e}")))?;
    Ok(format!("{text}\n").into_bytes())
}

fn render_json<T: Serialize>(value: &T) -> Result<Vec<u8>, PriorError> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| PriorError::Usage(format!("cannot render JSON: {e}")))?;
    Ok(format!("{text}\n").into_bytes())
}

fn write_outputs(out: &Path, outputs: &BTreeMap<String, Vec<u8>>) -> Result<bool, PriorError> {
    if out.exists() {
        if !out.is_dir() {
            return Err(PriorError::Usage(format!(
                "{} exists and is not a directory",
                out.display()
            )));
        }
        let existing: BTreeSet<String> = fs::read_dir(out)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", out.display())))?
            .flatten()
            .filter(|entry| entry.path().is_file())
            .filter_map(|entry| entry.file_name().to_str().map(str::to_string))
            .collect();
        let expected: BTreeSet<String> = outputs.keys().cloned().collect();
        if existing != expected {
            let missing: Vec<&String> = expected.difference(&existing).collect();
            let extra: Vec<&String> = existing.difference(&expected).collect();
            return Err(PriorError::Integrity(format!(
                "{} differs from a previous run (missing {missing:?}, extra {extra:?}); remove it to rebuild",
                out.display()
            )));
        }
        for (name, bytes) in outputs {
            let path = out.join(name);
            let existing = fs::read(&path)
                .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", path.display())))?;
            if &existing != bytes {
                return Err(PriorError::Integrity(format!(
                    "{} differs from a previous run; the rebuild is not byte-identical",
                    path.display()
                )));
            }
        }
        return Ok(true);
    }
    fs::create_dir_all(out)
        .map_err(|e| PriorError::Usage(format!("cannot create {}: {e}", out.display())))?;
    for (name, bytes) in outputs {
        let path = out.join(name);
        fs::write(&path, bytes)
            .map_err(|e| PriorError::Usage(format!("cannot write {}: {e}", path.display())))?;
    }
    Ok(false)
}

// ---------------------------------------------------------------------------------------------
// Build

pub fn build(options: &PriorOptions) -> Result<PriorReport, PriorError> {
    let weights = PriorWeights::load(&options.weights)?;
    let inputs = load_inputs(options, &weights)?;
    let v1 = !weights.is_v2();
    if v1 {
        if let Some(expected) = &weights.as_of
            && expected != &inputs.as_of
        {
            return Err(PriorError::Integrity(format!(
                "weights as_of {expected} != max(event_date) {} over the unit",
                inputs.as_of
            )));
        }
    }
    let cards = load_cards(&options.cards_db)?;
    let (scripts, official_scripts) = load_script_codes(&options.scripts)?;
    let setnames = load_setnames(options.strings.as_deref())?;

    let (candidates, dropped) = select(&inputs, &weights, &cards)?;
    let chosen = choose(&candidates, &weights, v1)?;
    let selected: Vec<&Candidate> = chosen.iter().map(|index| &candidates[*index]).collect();

    // Stems and weights.
    let mut stems: BTreeMap<String, f64> = BTreeMap::new();
    let mut files_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut outputs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for candidate in &selected {
        let stem = stem_for(&candidate.record);
        if stems.insert(stem.clone(), candidate.weight).is_some() {
            return Err(PriorError::Integrity(format!(
                "two lists share the stem {stem:?}; the build refuses to suffix"
            )));
        }
        let text = decklight_deck::to_ydk(&crate::deck_from_sections(&candidate.record.sections));
        files_sha256.insert(format!("{stem}.ydk"), sha256_bytes(text.as_bytes()));
        outputs.insert(format!("{stem}.ydk"), text.into_bytes());
    }
    let total_weight: f64 = stems.values().sum();

    // Shipped catalog: the unit's own records, plus every v1 id when this is the catalogue build.
    let mut shipped_records: Vec<Record> = selected.iter().map(|c| c.record.clone()).collect();
    let selected_ids: BTreeSet<String> = shipped_records.iter().map(|r| r.id.clone()).collect();
    let mut tracked_in_selection = 0usize;
    if !v1 {
        tracked_in_selection = shipped_records
            .iter()
            .filter(|record| {
                record
                    .source_id
                    .as_deref()
                    .is_some_and(|id| inputs.v1_source_ids.contains(id))
            })
            .count();
        for record in &inputs.records {
            if record
                .source_id
                .as_deref()
                .is_some_and(|id| inputs.v1_source_ids.contains(id))
                && !selected_ids.contains(&record.id)
            {
                shipped_records.push(record.clone());
            }
        }
    }
    shipped_records.sort_by(|left, right| left.id.cmp(&right.id));
    let shipped = make_catalog(shipped_records, &inputs, v1)?;
    let shipped_text = catalog_json(&shipped).map_err(PriorError::from)?;
    outputs.insert("catalog.shipped.json".into(), shipped_text.into_bytes());

    let weights_bytes = render_weights(&stems)?;
    let weights_sha256 = sha256_bytes(&weights_bytes);
    outputs.insert("weights.json".into(), weights_bytes);

    // Report.
    let lists = selected.len();
    let mut years: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut families: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    let mut contained: BTreeMap<String, usize> = BTreeMap::new();
    for candidate in &selected {
        let year = if candidate.year.is_empty() {
            "undated".to_string()
        } else {
            candidate.year.clone()
        };
        years
            .entry(year)
            .and_modify(|(count, mass)| {
                *count += 1;
                *mass += candidate.weight;
            })
            .or_insert((1, candidate.weight));
        *labels
            .entry(candidate.record.archetype_label.clone())
            .or_default() += 1;
        families
            .entry(candidate.family.clone())
            .and_modify(|(count, mass)| {
                *count += 1;
                *mass += candidate.weight;
            })
            .or_insert((1, candidate.weight));
        for family in &candidate.families {
            *contained.entry(family.clone()).or_default() += 1;
        }
    }
    let mut groups: BTreeMap<String, (usize, f64, f64, f64)> = BTreeMap::new();
    for candidate in &selected {
        let id = candidate.record.source_id.clone().unwrap_or_default();
        groups
            .entry(id)
            .and_modify(|(count, mass, min, max)| {
                *count += 1;
                *mass += candidate.weight;
                *min = min.min(candidate.weight);
                *max = max.max(candidate.weight);
            })
            .or_insert((1, candidate.weight, candidate.weight, candidate.weight));
    }
    let group_rows: Vec<GroupRow> = groups
        .into_iter()
        .map(|(id, (lists, mass, weight_min, weight_max))| GroupRow {
            id,
            lists,
            mass: mass / total_weight,
            weight_min,
            weight_max,
        })
        .collect();
    let year_rows: Vec<YearRow> = years
        .iter()
        .map(|(year, (count, mass))| YearRow {
            year: year.clone(),
            lists: *count,
            mass: *mass / total_weight,
        })
        .collect();
    let mut family_rows: Vec<FamilyRow> = families
        .iter()
        .map(|(family, (count, mass))| FamilyRow {
            family: family.clone(),
            name: family
                .strip_prefix("0x")
                .and_then(|hex| u16::from_str_radix(hex, 16).ok())
                .map(|chunk| family_name(chunk, &setnames))
                .unwrap_or_else(|| "generic".to_string()),
            lists: *count,
            list_fraction: *count as f64 / lists.max(1) as f64,
            mass: *mass / total_weight,
        })
        .collect();
    family_rows.sort_by(|left, right| {
        right
            .lists
            .cmp(&left.lists)
            .then_with(|| right.mass.total_cmp(&left.mass))
            .then_with(|| left.family.cmp(&right.family))
    });
    let family_max_list_fraction = family_rows
        .iter()
        .map(|row| row.list_fraction)
        .fold(0.0, f64::max);
    let family_max_mass = family_rows.iter().map(|row| row.mass).fold(0.0, f64::max);
    let mut contained_rows: Vec<FamilyRow> = contained
        .iter()
        .map(|(family, count)| FamilyRow {
            family: family.clone(),
            name: family
                .strip_prefix("0x")
                .and_then(|hex| u16::from_str_radix(hex, 16).ok())
                .map(|chunk| family_name(chunk, &setnames))
                .unwrap_or_else(|| "generic".to_string()),
            lists: *count,
            list_fraction: *count as f64 / lists.max(1) as f64,
            mass: 0.0,
        })
        .collect();
    contained_rows.sort_by(|left, right| {
        right
            .lists
            .cmp(&left.lists)
            .then_with(|| left.family.cmp(&right.family))
    });
    let mut top_labels: Vec<(String, usize)> = labels.iter().map(|(k, v)| (k.clone(), *v)).collect();
    top_labels.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    let top_labels: Vec<String> = top_labels.into_iter().take(20).map(|(label, _)| label).collect();

    let (scriptless_codes, lists_with_scriptless, naive_unscripted_codes) =
        scriptless(&selected, &cards, &scripts, &official_scripts);
    let coverage = if let Some(gauntlet) = &options.gauntlet {
        coverage(&selected, gauntlet)?
    } else {
        None
    };

    // Gauntlet identity: exact list-sha overlap and the loader's near-duplicate rule.
    let (gauntlet_exact, gauntlet_max_overlap) = if let Some(gauntlet) = &options.gauntlet {
        gauntlet_overlap(&selected, gauntlet)?
    } else {
        (0, 0.0)
    };

    let mut definitions = BTreeMap::new();
    definitions.insert("scriptless".into(), DEFINITION_SCRIPTLESS.to_string());
    definitions.insert("best_list_fill".into(), DEFINITION_FILL.to_string());
    definitions.insert("top20_coverage".into(), DEFINITION_TOP20.to_string());

    let source_rows: Vec<SourceRow> = inputs
        .sources
        .iter()
        .filter_map(|group| {
            let records = shipped
                .sources
                .iter()
                .find(|s| s.id == group.id)
                .map(|s| s.records)
                .unwrap_or(0);
            (records > 0).then(|| SourceRow {
                id: group.id.clone(),
                kind: group.kind.to_string(),
                records,
                fetched: group.fetched.clone(),
                terms_url: group.terms.as_ref().map(|terms| terms.url.clone()),
            })
        })
        .collect();

    let mut lists_material = String::new();
    for (stem, _) in &stems {
        lists_material.push_str(stem);
        lists_material.push('\n');
        let record = selected
            .iter()
            .find(|candidate| stem_for(&candidate.record) == *stem)
            .expect("every stem is a selected list");
        lists_material.push_str(&record.record.list_sha256);
        lists_material.push('\n');
    }

    let mut report = PriorReport {
        unit: inputs.unit.clone(),
        schema: weights.schema.clone(),
        out: options.out.display().to_string(),
        catalog: inputs.catalog_path.clone(),
        as_of: inputs.as_of.clone(),
        lists,
        distinct_stems: stems.len(),
        years: year_rows,
        labels: labels.len(),
        top_labels,
        families: family_rows,
        family_max_list_fraction,
        family_max_mass,
        families_by_contained_copies: contained_rows,
        distinct_codes: distinct_codes(&selected),
        unknown_codes: 0,
        scriptless_codes,
        lists_with_scriptless,
        naive_unscripted_codes,
        coverage,
        dropped,
        fetched_fallbacks: inputs.fetched_fallbacks,
        total_weight,
        groups: group_rows,
        sources: source_rows,
        tracked_in_selection,
        gauntlet_exact,
        gauntlet_max_overlap,
        definitions,
        catalog_content_sha256: if v1 {
            None
        } else {
            Some(shipped.content_sha256.clone())
        },
        lists_content_sha256: sha256_bytes(lists_material.as_bytes()),
        weights_sha256,
        files_sha256: files_sha256.clone(),
        rebuild: String::new(),
        alarms: Vec::new(),
    };

    // Alarms of §4.3 (v2 only; prior-v1 has no quota or caps by construction).
    if !v1 {
        let mut alarms = Vec::new();
        let required_years: BTreeSet<String> = candidates
            .iter()
            .filter(|candidate| !candidate.year.is_empty())
            .map(|candidate| candidate.year.clone())
            .collect();
        let present: BTreeSet<String> = report
            .years
            .iter()
            .map(|row| row.year.clone())
            .collect();
        if present != required_years {
            alarms.push(format!(
                "years {:?} != the catalogue's {:?}",
                present, required_years
            ));
        }
        if report.labels < 40 {
            alarms.push(format!("only {} distinct labels (floor 40)", report.labels));
        }
        let family = weights.family.as_ref().expect("v2 has a family block");
        if report.family_max_list_fraction > family.max_lists_fraction {
            alarms.push(format!(
                "largest family {:.1}% of lists (cap {:.1}%)",
                report.family_max_list_fraction * 100.0,
                family.max_lists_fraction * 100.0
            ));
        }
        if report.family_max_mass > family.mass_alarm {
            alarms.push(format!(
                "largest family {:.1}% of mass (alarm {:.1}%)",
                report.family_max_mass * 100.0,
                family.mass_alarm * 100.0
            ));
        }
        if let Some(coverage) = &report.coverage {
            if coverage.fill_median < 0.40 {
                alarms.push(format!(
                    "median best-list fill {:.3} < 0.40",
                    coverage.fill_median
                ));
            }
            if coverage.top20_median < 0.45 {
                alarms.push(format!(
                    "median top-20 coverage {:.3} < 0.45",
                    coverage.top20_median
                ));
            }
        }
        report.alarms = alarms;
    }

    let sources_json = SourceDocument {
        schema: "decklight.prior-sources/v1",
        unit: report.unit.clone(),
        as_of: report.as_of.clone(),
        lists_content_sha256: report.lists_content_sha256.clone(),
        weights_sha256: report.weights_sha256.clone(),
        catalog_content_sha256: report.catalog_content_sha256.clone(),
        excluded_sources: weights.sources_excluded.clone(),
        sources: report.sources.clone(),
        gauntlet_exact,
        gauntlet_max_overlap,
        files_sha256: files_sha256.clone(),
    };
    outputs.insert("SOURCES.json".into(), render_json(&sources_json)?);
    outputs.insert("selection.json".into(), render_json(&report)?);

    let identical = write_outputs(&options.out, &outputs)?;
    report.rebuild = if identical {
        "identical".to_string()
    } else {
        "written".to_string()
    };
    Ok(report)
}

fn distinct_codes(selected: &[&Candidate]) -> usize {
    let mut codes: BTreeSet<u32> = BTreeSet::new();
    for candidate in selected {
        for name in ["main", "extra"] {
            for (code, _) in &candidate.record.sections.get(name).expect("known section").cards {
                codes.insert(*code);
            }
        }
    }
    codes.len()
}

fn gauntlet_overlap(selected: &[&Candidate], gauntlet: &Path) -> Result<(usize, f64), PriorError> {
    if !gauntlet.is_dir() {
        return Ok((0, 0.0));
    }
    let files = ydk_files(gauntlet)?;
    let mut exact = 0usize;
    let mut max_overlap = 0.0f64;
    let selected_shas: BTreeSet<&str> = selected
        .iter()
        .map(|candidate| candidate.record.list_sha256.as_str())
        .collect();
    for file in files {
        let text = fs::read_to_string(&file)
            .map_err(|e| PriorError::Usage(format!("cannot read {}: {e}", file.display())))?;
        let sections = sections_from_text(&text, &file)?;
        let sha = list_sha256(&sections);
        if selected_shas.contains(sha.as_str()) {
            exact += 1;
        }
        let mut copies: HashMap<u32, u32> = HashMap::new();
        for name in ["main", "extra"] {
            for (code, count) in &sections.get(name).expect("known section").cards {
                *copies.entry(*code).or_default() += count;
            }
        }
        let total: u32 = copies.values().sum();
        for candidate in selected {
            let mut shared = 0u32;
            for name in ["main", "extra"] {
                for (code, count) in &candidate.record.sections.get(name).expect("known section").cards {
                    shared += (*count).min(copies.get(code).copied().unwrap_or(0));
                }
            }
            max_overlap = max_overlap.max(shared as f64 / total.max(1) as f64);
        }
    }
    Ok((exact, max_overlap))
}

fn make_catalog(
    records: Vec<Record>,
    inputs: &BuildInputs,
    v1: bool,
) -> Result<Catalog, PriorError> {
    let mut by_import: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
    let mut members: BTreeMap<String, usize> = BTreeMap::new();
    for record in &records {
        *by_import.entry(record.import.to_string()).or_default() += 1;
        *by_format
            .entry(
                record
                    .format
                    .map(|format| format.as_str().to_string())
                    .unwrap_or_else(|| "unknown".into()),
            )
            .or_default() += 1;
        if let Some(source_id) = &record.source_id {
            *members.entry(source_id.clone()).or_default() += 1;
        }
    }
    let mut sources = Vec::new();
    for group in &inputs.sources {
        if let Some(count) = members.get(&group.id) {
            let mut group = group.clone();
            group.records = *count;
            sources.push(group);
        }
    }
    sources.sort_by(|left, right| left.id.cmp(&right.id));
    let content = content_sha256(&records);
    let catalog = Catalog {
        schema: SCHEMA_V2.to_string(),
        catalog_version: if v1 { "prior-v1".into() } else { "tournament-v2".into() },
        notes: vec![
            "The shipped catalogue is the prior's own record set: every list the prior writes is here."
                .to_string(),
            "A provider record carries source_id, url and the feed's format tag; a ygo-zero record has no page."
                .to_string(),
            "list_sha256 is the state-sensitive list identity; rule D compares the state-insensitive key."
                .to_string(),
        ],
        sources,
        counts: CatalogCounts {
            records: records.len(),
            by_import,
            by_format,
        },
        records,
        content_sha256: content,
    };
    catalog.validate().map_err(PriorError::from)?;
    Ok(catalog)
}

#[derive(Serialize)]
struct SourceDocument {
    schema: &'static str,
    unit: String,
    as_of: String,
    lists_content_sha256: String,
    weights_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    catalog_content_sha256: Option<String>,
    excluded_sources: Vec<String>,
    sources: Vec<SourceRow>,
    gauntlet_exact: usize,
    gauntlet_max_overlap: f64,
    files_sha256: BTreeMap<String, String>,
}

// ---------------------------------------------------------------------------------------------
// Human output

pub fn print(report: &PriorReport) {
    println!(
        "prior {}: {} lists / {} stems, as_of {}, total weight {:.2}",
        report.unit, report.lists, report.distinct_stems, report.as_of, report.total_weight
    );
    let years: Vec<String> = report
        .years
        .iter()
        .map(|row| format!("{} {}", row.year, row.lists))
        .collect();
    println!("years: {}", years.join(" · "));
    let mass: Vec<String> = report
        .years
        .iter()
        .map(|row| format!("{:.1}%", row.mass * 100.0))
        .collect();
    println!("mass by year: {}", mass.join(" · "));
    println!("distinct labels: {}", report.labels);
    let groups: Vec<String> = report
        .groups
        .iter()
        .map(|row| {
            format!(
                "{} {} lists {:.1}% mass {:.3}-{:.3}",
                row.id,
                row.lists,
                row.mass * 100.0,
                row.weight_min,
                row.weight_max
            )
        })
        .collect();
    println!("groups: {}", groups.join(" · "));
    if let Some(largest) = report.families.first() {
        println!(
            "largest family: {} ({}, {} lists = {:.1}%, {:.1}% mass)",
            largest.name,
            largest.family,
            largest.lists,
            largest.list_fraction * 100.0,
            largest.mass * 100.0
        );
    }
    let contained: Vec<String> = report
        .families_by_contained_copies
        .iter()
        .take(5)
        .map(|row| format!("{} {} ({})", row.name, row.lists, row.family))
        .collect();
    println!("families by contained copies: {}", contained.join(" · "));
    println!(
        "distinct codes {} (all in the loader's table), scriptless {} {:?} in {} lists, naive {}",
        report.distinct_codes,
        report.scriptless_codes.len(),
        report.scriptless_codes,
        report.lists_with_scriptless,
        report.naive_unscripted_codes
    );
    println!(
        "dropped: {}; fetched fallbacks {}",
        serde_json::to_string(&report.dropped).unwrap_or_default(),
        report.fetched_fallbacks
    );
    if let Some(coverage) = &report.coverage {
        println!(
            "gauntlet best-list fill: >=0.8 {}, >=0.7 {}, >=0.6 {}, median {:.3}, min {:.3} (of {})",
            coverage.fill_at_least_0_8,
            coverage.fill_at_least_0_7,
            coverage.fill_at_least_0_6,
            coverage.fill_median,
            coverage.fill_min,
            coverage.gauntlet_lists
        );
        println!(
            "gauntlet top-20 coverage: >=0.7 {}, median {:.3}, min {:.3}",
            coverage.top20_at_least_0_7, coverage.top20_median, coverage.top20_min
        );
    }
    println!(
        "gauntlet identity: exact {}, max copy overlap {:.3}",
        report.gauntlet_exact, report.gauntlet_max_overlap
    );
    let sources: Vec<String> = report
        .sources
        .iter()
        .map(|row| format!("{} {} ({})", row.id, row.records, row.kind))
        .collect();
    println!("sources: {}", sources.join(" · "));
    println!(
        "catalog: {} records, content_sha256 {}",
        report.lists,
        report.catalog_content_sha256.as_deref().unwrap_or("none")
    );
    println!("weights_sha256: {}", report.weights_sha256);
    println!("lists_content_sha256: {}", report.lists_content_sha256);
    for definition in [DEFINITION_SCRIPTLESS, DEFINITION_FILL, DEFINITION_TOP20] {
        println!("definition: {definition}");
    }
    if !report.alarms.is_empty() {
        println!("alarms: {}", report.alarms.join("; "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_buckets_follow_the_rank() {
        let weights = PriorWeights {
            schema: SCHEMA_WEIGHTS_V2.into(),
            half_life_days: 180.0,
            floor: 0.25,
            placement: BTreeMap::from([
                ("1".to_string(), 1.0),
                ("2".to_string(), 0.9),
                ("top4".to_string(), 0.8),
                ("top8".to_string(), 0.65),
                ("top16".to_string(), 0.5),
                ("top32".to_string(), 0.4),
                ("other".to_string(), 0.3),
                ("unknown".to_string(), 0.5),
            ]),
            min_weight: None,
            max_lists: None,
            year_quota: None,
            fill: None,
            undated: None,
            sources_excluded: Vec::new(),
            family: None,
            label: None,
            as_of: None,
            undated_weight: None,
            directories: BTreeMap::new(),
        };
        assert_eq!(placement_bucket(&record(Some(1), Some("Winner")), &weights), "1");
        assert_eq!(placement_bucket(&record(Some(2), Some("Runner-Up")), &weights), "2");
        assert_eq!(placement_bucket(&record(Some(4), Some("Top 4")), &weights), "top4");
        assert_eq!(placement_bucket(&record(Some(8), Some("Top 8")), &weights), "top8");
        assert_eq!(placement_bucket(&record(Some(16), Some("Top 16")), &weights), "top16");
        assert_eq!(placement_bucket(&record(Some(32), Some("Top 32")), &weights), "top32");
        assert_eq!(placement_bucket(&record(Some(64), Some("Top 64")), &weights), "other");
        assert_eq!(placement_bucket(&record(None, None), &weights), "unknown");
    }

    #[test]
    fn age_is_clamped_at_zero() {
        assert_eq!(age_days("2026-11-08", "2026-11-08"), 0);
        assert_eq!(age_days("2026-11-09", "2026-11-08"), 0);
        assert_eq!(age_days("2026-09-27", "2026-11-08"), 42);
    }

    fn weights_v2(max_lists: usize, year_quota: usize, max_family: f64, max_label: usize) -> PriorWeights {
        PriorWeights {
            schema: SCHEMA_WEIGHTS_V2.into(),
            half_life_days: 180.0,
            floor: 0.25,
            placement: BTreeMap::from([
                ("1".to_string(), 1.0),
                ("2".to_string(), 0.9),
                ("top4".to_string(), 0.8),
                ("top8".to_string(), 0.65),
                ("top16".to_string(), 0.5),
                ("top32".to_string(), 0.4),
                ("other".to_string(), 0.3),
                ("unknown".to_string(), 0.5),
            ]),
            min_weight: Some(0.0),
            max_lists: Some(max_lists),
            year_quota: Some(year_quota),
            fill: Some("weight".into()),
            undated: Some("exclude".into()),
            sources_excluded: Vec::new(),
            family: Some(FamilyConfig {
                key: "dominant_setcode".into(),
                min_copies: 6,
                max_lists_fraction: max_family,
                mass_alarm: 1.0,
            }),
            label: Some(LabelConfig { max_lists_per_label: max_label }),
            as_of: None,
            undated_weight: None,
            directories: BTreeMap::new(),
        }
    }

    fn candidate(id: u32, year: &str, weight: f64, family: &str, label: &str) -> Candidate {
        let mut record = record(None, None);
        record.id = format!("ygoprodeck:{id}");
        record.archetype_label = label.into();
        record.archetype = slugify(label);
        Candidate {
            record,
            weight,
            year: year.into(),
            family: family.into(),
            families: Vec::new(),
        }
    }

    #[test]
    fn the_year_quota_takes_one_list_from_each_year_first() {
        let weights = weights_v2(4, 1, 1.0, 20);
        let candidates: Vec<Candidate> = ["2021", "2022", "2023", "2024"]
            .iter()
            .flat_map(|year| {
                [candidate(1, year, 0.5, "0x1", "One"), candidate(2, year, 0.4, "0x2", "Two")]
            })
            .enumerate()
            .map(|(index, mut candidate)| {
                candidate.record.id = format!("ygoprodeck:{index}");
                candidate
            })
            .collect();
        let chosen = choose(&candidates, &weights, false).unwrap();
        assert_eq!(chosen.len(), 4);
        let years: BTreeSet<&str> = chosen.iter().map(|i| candidates[*i].year.as_str()).collect();
        assert_eq!(years, BTreeSet::from(["2021", "2022", "2023", "2024"]));
    }

    #[test]
    fn the_family_cap_skips_a_second_list_of_one_family() {
        let weights = weights_v2(3, 1, 0.34, 20);
        let candidates = vec![
            candidate(1, "2021", 0.5, "0x100", "Alpha One"),
            candidate(2, "2021", 0.4, "0x200", "Beta"),
            candidate(3, "2022", 0.3, "0x100", "Alpha Two"),
            candidate(4, "2022", 0.2, "0x300", "Gamma"),
        ];
        let chosen = choose(&candidates, &weights, false).unwrap();
        let families: Vec<&str> = chosen.iter().map(|i| candidates[*i].family.as_str()).collect();
        assert_eq!(families.iter().filter(|f| **f == "0x100").count(), 1);
        assert_eq!(chosen.len(), 3);
    }

    #[test]
    fn the_label_cap_skips_a_second_list_with_the_same_label() {
        let weights = weights_v2(3, 2, 1.0, 1);
        let candidates = vec![
            candidate(1, "2021", 0.5, "0x100", "Same"),
            candidate(2, "2021", 0.4, "0x200", "Other"),
            candidate(3, "2021", 0.3, "0x300", "Same"),
            candidate(4, "2022", 0.2, "0x400", "Another"),
        ];
        let chosen = choose(&candidates, &weights, false).unwrap();
        let labels: Vec<&str> = chosen
            .iter()
            .map(|i| candidates[*i].record.archetype_label.as_str())
            .collect();
        assert_eq!(labels.iter().filter(|l| **l == "Same").count(), 1);
        assert_eq!(chosen.len(), 3);
    }

    fn record(rank: Option<u32>, placement: Option<&str>) -> Record {
        let sections = Sections {
            main: Section {
                state: decklight_deck::SectionState::Present,
                cards: vec![(1, 1)],
            },
            extra: Section {
                state: decklight_deck::SectionState::Absent,
                cards: Vec::new(),
            },
            side: Section {
                state: decklight_deck::SectionState::Absent,
                cards: Vec::new(),
            },
        };
        let counts = section_counts(&sections);
        Record {
            id: "ygoprodeck:1".into(),
            provider: "ygoprodeck".into(),
            url: Some("https://example.invalid/1".into()),
            event: "Test".into(),
            event_date: Some("2026-09-27".into()),
            date_source: DateSource::ProviderDescription,
            format: Some(Format::Tcg),
            format_source: FormatSource::ProviderCategory,
            archetype: "test".into(),
            archetype_label: "Test".into(),
            player: None,
            player_source: PlayerSource::Unknown,
            placement: placement.map(str::to_string),
            placement_rank: rank,
            import: ImportBasis::ProviderJson,
            source_path: String::new(),
            fetched: "2026-11-10".into(),
            list_sha256: list_sha256(&sections),
            sections,
            counts,
            record_sha256: String::new(),
            source_id: Some("ygoprodeck-tcg".into()),
            category_marker: None,
            player_count: None,
            archetype_source: None,
        }
    }
}
