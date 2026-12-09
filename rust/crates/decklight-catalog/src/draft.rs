//! Pure `deck draft` operations over the offline tournament catalogue.
//!
//! A draft starts from an empty list, a pinned catalogue record, a saved deck's exact bytes or a
//! local `.ydk` file, applies an explicit JSON list of `add`, `remove` and `move` operations with
//! counts, and returns the whole resulting list, its exact diff against the base, the base's
//! content identity and the source references that were used.  Nothing here writes a deck store,
//! consults a card database or claims current tournament legality; [`ValidationReport`] says
//! exactly what was and was not checked.
//!
//! Hard structural rules (all `DraftError`, no result emitted):
//!
//! - the base and every intermediate list must stay at or below the editor's 200-card bound,
//!   checked before allocating;
//! - an operation count is an integer in `1..=200`, a code is a positive `u32`;
//! - add/remove/move may not touch a section that is absent in the base, and a move may not name
//!   the same section twice;
//! - a remove or move may not take more copies than are present.
//!
//! Structural legality (40-60 Main, 0-15 Extra/Side, 3 copies) is reported in the result, never a
//! hard error: the editor deliberately allows saving a structurally illegal deck.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::{
    Catalog, CatalogError, Record, Section, SectionCounts, SectionPresence, SectionState, Sections,
    SECTIONS, deck_from_sections, list_sha256, sha256_bytes,
};
use decklight_deck::{Deck, Format, Problem};

pub const RESULT_SCHEMA: &str = "decklight.draft-result/v1";
/// The editor's import/storage bound: no draft base or intermediate may exceed it.
pub const MAX_CARDS: u32 = 200;

// ---------------------------------------------------------------------------------------------
// Errors

#[derive(Debug)]
pub enum DraftError {
    /// The changes file or one operation is invalid (exit 2).
    Changes(String),
    /// The base cannot be read or is structurally inconsistent (exit 2).
    Base(String),
    /// The base list hash does not match `--expect-list-sha256` (exit 4).
    Stale { expected: String, actual: String },
    /// An exported draft did not read back as written (exit 1).
    Export(String),
    Catalog(CatalogError),
}

impl fmt::Display for DraftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DraftError::Changes(message) => write!(f, "{message}"),
            DraftError::Base(message) => write!(f, "{message}"),
            DraftError::Stale { expected, actual } => write!(
                f,
                "base list_sha256 {actual} does not match --expect-list-sha256 {expected}; the base changed"
            ),
            DraftError::Export(message) => write!(f, "{message}"),
            DraftError::Catalog(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for DraftError {}

impl From<CatalogError> for DraftError {
    fn from(value: CatalogError) -> Self {
        DraftError::Catalog(value)
    }
}

impl From<decklight_deck::YdkError> for DraftError {
    fn from(value: decklight_deck::YdkError) -> Self {
        DraftError::Base(value.to_string())
    }
}

// ---------------------------------------------------------------------------------------------
// Operations

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    Add {
        section: String,
        code: u32,
        count: u32,
    },
    Remove {
        section: String,
        code: u32,
        count: u32,
    },
    Move {
        from: String,
        to: String,
        code: u32,
        count: u32,
    },
}

fn op_error(index: usize, message: impl Into<String>) -> DraftError {
    DraftError::Changes(format!("change {index}: {}", message.into()))
}

fn required<'a>(object: &'a Map<String, Value>, key: &str, index: usize) -> Result<&'a Value, DraftError> {
    object
        .get(key)
        .ok_or_else(|| op_error(index, format!("missing field {key:?}")))
}

fn string_field(object: &Map<String, Value>, key: &str, index: usize) -> Result<String, DraftError> {
    required(object, key, index)?
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| op_error(index, format!("field {key:?} must be a string")))
}

fn section_field(object: &Map<String, Value>, key: &str, index: usize) -> Result<String, DraftError> {
    let name = string_field(object, key, index)?;
    if !SECTIONS.contains(&name.as_str()) {
        return Err(op_error(
            index,
            format!("field {key:?} must be main, extra or side, got {name:?}"),
        ));
    }
    Ok(name)
}

fn integer_field(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
    max: u32,
) -> Result<u32, DraftError> {
    let value = required(object, key, index)?;
    let Some(n) = value.as_u64() else {
        return Err(op_error(
            index,
            format!("field {key:?} must be an integer, got {value}"),
        ));
    };
    if n == 0 || n > u64::from(max) {
        return Err(op_error(
            index,
            format!("field {key:?} must be between 1 and {max}, got {n}"),
        ));
    }
    Ok(n as u32)
}

fn check_keys(
    object: &Map<String, Value>,
    allowed: &[&str],
    index: usize,
) -> Result<(), DraftError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(op_error(index, format!("unknown field {key:?}")));
        }
    }
    Ok(())
}

impl Change {
    pub fn parse(value: &Value, index: usize) -> Result<Self, DraftError> {
        let Some(object) = value.as_object() else {
            return Err(op_error(index, "must be a JSON object"));
        };
        let op = string_field(object, "op", index)?;
        match op.as_str() {
            "add" | "remove" => {
                check_keys(object, &["op", "section", "code", "count"], index)?;
                let section = section_field(object, "section", index)?;
                let code = integer_field(object, "code", index, u32::MAX)?;
                let count = integer_field(object, "count", index, MAX_CARDS)?;
                if op == "add" {
                    Ok(Change::Add {
                        section,
                        code,
                        count,
                    })
                } else {
                    Ok(Change::Remove {
                        section,
                        code,
                        count,
                    })
                }
            }
            "move" => {
                check_keys(object, &["op", "from", "to", "code", "count"], index)?;
                let from = section_field(object, "from", index)?;
                let to = section_field(object, "to", index)?;
                if from == to {
                    return Err(op_error(
                        index,
                        format!("move from and to are both {from:?}; same-section moves are invalid"),
                    ));
                }
                let code = integer_field(object, "code", index, u32::MAX)?;
                let count = integer_field(object, "count", index, MAX_CARDS)?;
                Ok(Change::Move {
                    from,
                    to,
                    code,
                    count,
                })
            }
            other => Err(op_error(
                index,
                format!("unknown op {other:?}; expected add, remove or move"),
            )),
        }
    }

    pub fn parse_all(value: &Value) -> Result<Vec<Self>, DraftError> {
        let Some(array) = value.as_array() else {
            return Err(DraftError::Changes(
                "changes must be a JSON array of operations".into(),
            ));
        };
        array
            .iter()
            .enumerate()
            .map(|(index, value)| Self::parse(value, index))
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Base identity and source references

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum BaseIdentity {
    Empty {
        list_sha256: String,
    },
    Catalog {
        id: String,
        list_sha256: String,
        record_sha256: String,
        catalog_version: String,
        catalog_content_sha256: String,
    },
    /// A live tournament list fetched from the provider, read only: the provider's stable id and
    /// public URL, and `list_sha256` over the sections it returned. Fetch time is provenance on
    /// the reference, not part of this identity, so the same list has one identity across fetches.
    Live {
        id: String,
        name: String,
        url: String,
        list_sha256: String,
    },
    /// A deck in the user's saved store, read only: the exact file bytes and the sections they
    /// hold. Nothing here writes the store, and no filesystem path is part of the identity.
    Saved {
        id: String,
        name: String,
        source_sha256: String,
        list_sha256: String,
        presence: SectionPresence,
    },
    Ydk {
        path: String,
        source_sha256: String,
        list_sha256: String,
        presence: SectionPresence,
    },
}

impl BaseIdentity {
    pub fn list_sha256(&self) -> &str {
        match self {
            BaseIdentity::Empty { list_sha256 } => list_sha256,
            BaseIdentity::Catalog { list_sha256, .. } => list_sha256,
            BaseIdentity::Live { list_sha256, .. } => list_sha256,
            BaseIdentity::Saved { list_sha256, .. } => list_sha256,
            BaseIdentity::Ydk { list_sha256, .. } => list_sha256,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum SourceRef {
    Catalog {
        record_id: String,
        url: String,
        event: String,
        event_date: Option<String>,
        /// The event's TCG/OCG tag, exactly as recorded; not a legality statement.
        format: Option<String>,
        archetype: String,
        archetype_label: String,
        placement: Option<String>,
        player: Option<String>,
    },
    /// The user's saved deck the draft started from, by id and name only (never a path).
    Saved {
        id: String,
        name: String,
    },
    /// A live tournament list used as the draft base: the provider's id, name, public URL and the
    /// `list_sha256` the fetched sections produced. No event, date or format is invented here.
    Live {
        id: String,
        name: String,
        url: String,
        list_sha256: String,
    },
    Ydk {
        path: String,
    },
}

#[derive(Clone, Debug)]
pub struct BaseContent {
    pub sections: Sections,
    pub identity: BaseIdentity,
    pub source: Option<SourceRef>,
}

fn empty_section() -> Section {
    Section {
        state: SectionState::Empty,
        cards: Vec::new(),
    }
}

/// The empty base: three sections that are present but empty, so every edit is allowed.
pub fn empty_base() -> BaseContent {
    let sections = Sections {
        main: empty_section(),
        extra: empty_section(),
        side: empty_section(),
    };
    BaseContent {
        identity: BaseIdentity::Empty {
            list_sha256: list_sha256(&sections),
        },
        sections,
        source: None,
    }
}

impl Catalog {
    /// Base content and identity for a pinned catalogue record.
    pub fn base_content(&self, id: &str) -> Result<BaseContent, CatalogError> {
        let record: &Record = self.require(id)?;
        Ok(BaseContent {
            sections: record.sections.clone(),
            identity: BaseIdentity::Catalog {
                id: record.id.clone(),
                list_sha256: record.list_sha256.clone(),
                record_sha256: record.record_sha256.clone(),
                catalog_version: self.catalog_version.clone(),
                catalog_content_sha256: self.content_sha256.clone(),
            },
            source: Some(SourceRef::Catalog {
                record_id: record.id.clone(),
                url: record.url.clone().unwrap_or_default(),
                event: record.event.clone(),
                event_date: record.event_date.clone(),
                format: record.format.map(|format| format.as_str().to_string()),
                archetype: record.archetype.clone(),
                archetype_label: record.archetype_label.clone(),
                placement: record.placement.clone(),
                player: record.player.clone(),
            }),
        })
    }
}

fn sections_from_parsed(parsed: &decklight_deck::ParsedYdk) -> Result<Sections, DraftError> {
    let section = |name: &str, codes: &[u32], state: SectionState| -> Result<Section, DraftError> {
        let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
        for code in codes {
            *counts.entry(*code).or_default() += 1;
        }
        let state = match (state, codes.is_empty()) {
            (SectionState::Present, true) => {
                return Err(DraftError::Base(format!(
                    "{name} is present but the reader produced no cards"
                )));
            }
            (SectionState::Absent, false) => {
                return Err(DraftError::Base(format!(
                    "{name} is absent but the reader produced cards"
                )));
            }
            (SectionState::Empty, false) => SectionState::Present,
            (state, _) => state,
        };
        Ok(Section {
            state,
            cards: counts.into_iter().collect(),
        })
    };
    Ok(Sections {
        main: section("main", &parsed.deck.main, parsed.presence.main)?,
        extra: section("extra", &parsed.deck.extra, parsed.presence.extra)?,
        side: section("side", &parsed.deck.side, parsed.presence.side)?,
    })
}

/// Base content for a saved deck, from the exact bytes its store returned.
///
/// The caller resolves the id (or unique name) through the saved-deck store and passes the file
/// text; this function never reads or writes a store and the identity carries no path.  The strict
/// reader is used, so a corrupt saved file is a loud [`DraftError::Base`] rather than a shrinking
/// deck.
pub fn saved_base(id: &str, name: &str, text: &str) -> Result<BaseContent, DraftError> {
    let id = id.trim();
    if id.is_empty() {
        return Err(DraftError::Base("a saved deck needs its id".into()));
    }
    let parsed = decklight_deck::parse_ydk_strict(text)?;
    if parsed.deck.total() > MAX_CARDS as usize {
        return Err(DraftError::Base(format!(
            "saved deck {id:?} holds {} cards, above the {MAX_CARDS}-card supported bound",
            parsed.deck.total()
        )));
    }
    let sections = sections_from_parsed(&parsed)?;
    Ok(BaseContent {
        identity: BaseIdentity::Saved {
            id: id.to_string(),
            name: name.trim().to_string(),
            source_sha256: sha256_bytes(text.as_bytes()),
            list_sha256: list_sha256(&sections),
            presence: parsed.presence,
        },
        sections,
        source: Some(SourceRef::Saved {
            id: id.to_string(),
            name: name.trim().to_string(),
        }),
    })
}

/// Base content for a local `.ydk` file.  The file is read strictly and its bytes are hashed, so
/// the identity names the exact source even when the deck itself is unchanged and re-ordered.
pub fn ydk_base(path: &Path) -> Result<BaseContent, DraftError> {
    let bytes = std::fs::read(path)
        .map_err(|e| DraftError::Base(format!("{}: {e}", path.display())))?;
    let text = String::from_utf8(bytes.clone())
        .map_err(|_| DraftError::Base(format!("{}: not UTF-8 text", path.display())))?;
    let parsed = decklight_deck::parse_ydk_strict(&text)?;
    if parsed.deck.total() > MAX_CARDS as usize {
        return Err(DraftError::Base(format!(
            "{} holds {} cards, above the {MAX_CARDS}-card supported bound",
            path.display(),
            parsed.deck.total()
        )));
    }
    let sections = sections_from_parsed(&parsed)?;
    Ok(BaseContent {
        identity: BaseIdentity::Ydk {
            path: path.display().to_string(),
            source_sha256: sha256_bytes(&bytes),
            list_sha256: list_sha256(&sections),
            presence: parsed.presence,
        },
        sections,
        source: Some(SourceRef::Ydk {
            path: path.display().to_string(),
        }),
    })
}

// ---------------------------------------------------------------------------------------------
// Working list and edits

struct Working {
    states: [SectionState; 3],
    cards: [BTreeMap<u32, u32>; 3],
    total: u32,
}

fn section_index(name: &str, index: usize) -> Result<usize, DraftError> {
    SECTIONS
        .iter()
        .position(|known| *known == name)
        .ok_or_else(|| op_error(index, format!("unknown section {name:?}")))
}

fn map_of(section: &Section) -> BTreeMap<u32, u32> {
    section.cards.iter().copied().collect()
}

fn check_count(count: u32, op: usize) -> Result<(), DraftError> {
    if count == 0 || count > MAX_CARDS {
        return Err(op_error(
            op,
            format!("count must be between 1 and {MAX_CARDS}, got {count}"),
        ));
    }
    Ok(())
}

impl Working {
    fn from_sections(sections: &Sections) -> Result<Self, DraftError> {
        let mut states = [SectionState::Absent; 3];
        let mut cards = [
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
        ];
        let mut total = 0u32;
        for (index, name) in SECTIONS.iter().enumerate() {
            let section = sections.get(name).expect("known section");
            let count = section.count_checked().ok_or_else(|| {
                DraftError::Base(format!("{name} counts overflow the supported bound"))
            })?;
            match section.state {
                SectionState::Absent if !section.cards.is_empty() => {
                    return Err(DraftError::Base(format!(
                        "{name} is absent but holds cards"
                    )));
                }
                SectionState::Empty if !section.cards.is_empty() => {
                    return Err(DraftError::Base(format!(
                        "{name} is empty but holds cards"
                    )));
                }
                SectionState::Present if section.cards.is_empty() => {
                    return Err(DraftError::Base(format!(
                        "{name} is present but holds no cards"
                    )));
                }
                _ => {}
            }
            total = total.checked_add(count).ok_or_else(|| {
                DraftError::Base("base card total overflows the supported bound".into())
            })?;
            states[index] = section.state;
            cards[index] = map_of(section);
        }
        if total > MAX_CARDS {
            return Err(DraftError::Base(format!(
                "base holds {total} cards, above the {MAX_CARDS}-card supported bound"
            )));
        }
        Ok(Self {
            states,
            cards,
            total,
        })
    }

    fn editable(&self, name: &str, op: usize) -> Result<usize, DraftError> {
        let section = section_index(name, op)?;
        if self.states[section] == SectionState::Absent {
            return Err(op_error(
                op,
                format!("section {name:?} is absent in the base; absent sections refuse edits"),
            ));
        }
        Ok(section)
    }

    fn take(
        &mut self,
        section: usize,
        name: &str,
        code: u32,
        count: u32,
        op: usize,
    ) -> Result<(), DraftError> {
        check_count(count, op)?;
        let available = self.cards[section].get(&code).copied().unwrap_or(0);
        if available < count {
            return Err(op_error(
                op,
                format!(
                    "cannot remove {count} × {code} from {name}: only {available} present"
                ),
            ));
        }
        let entry = self.cards[section]
            .get_mut(&code)
            .expect("available entry exists");
        *entry -= count;
        if *entry == 0 {
            self.cards[section].remove(&code);
        }
        if self.cards[section].is_empty() {
            self.states[section] = SectionState::Empty;
        }
        self.total = self.total.saturating_sub(count);
        Ok(())
    }

    fn put(
        &mut self,
        section: usize,
        name: &str,
        code: u32,
        count: u32,
        op: usize,
    ) -> Result<(), DraftError> {
        check_count(count, op)?;
        let new_total = self.total.checked_add(count).ok_or_else(|| {
            op_error(
                op,
                format!("adding {count} × {code} to {name} overflows the supported bound"),
            )
        })?;
        if new_total > MAX_CARDS {
            return Err(op_error(
                op,
                format!(
                    "add {count} × {code} to {name} would exceed the {MAX_CARDS}-card supported bound ({} + {count})",
                    self.total
                ),
            ));
        }
        let entry = self.cards[section].entry(code).or_insert(0);
        *entry = entry.checked_add(count).ok_or_else(|| {
            op_error(
                op,
                format!("copies of {code} in {name} overflow the supported bound"),
            )
        })?;
        self.states[section] = SectionState::Present;
        self.total = new_total;
        Ok(())
    }

    fn apply(&mut self, change: &Change, op: usize) -> Result<(), DraftError> {
        match change {
            Change::Add {
                section,
                code,
                count,
            } => {
                let index = self.editable(section, op)?;
                self.put(index, section, *code, *count, op)
            }
            Change::Remove {
                section,
                code,
                count,
            } => {
                let index = self.editable(section, op)?;
                self.take(index, section, *code, *count, op)
            }
            Change::Move {
                from,
                to,
                code,
                count,
            } => {
                if from == to {
                    return Err(op_error(
                        op,
                        format!("move from and to are both {from:?}; same-section moves are invalid"),
                    ));
                }
                let from_index = self.editable(from, op)?;
                let to_index = self.editable(to, op)?;
                self.take(from_index, from, *code, *count, op)?;
                self.put(to_index, to, *code, *count, op)
            }
        }
    }

    fn sections(&self) -> Sections {
        let section = |index: usize| Section {
            state: self.states[index],
            cards: self.cards[index].iter().map(|(c, n)| (*c, *n)).collect(),
        };
        Sections {
            main: section(0),
            extra: section(1),
            side: section(2),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Diff and result

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DraftEntry {
    pub section: &'static str,
    pub code: u32,
    pub from: u32,
    pub to: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DraftSectionChange {
    pub section: &'static str,
    pub from: SectionState,
    pub to: SectionState,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DraftDiff {
    /// Net per-card changes keyed `(section, code)`, sorted by section order then code.
    pub cards: Vec<DraftEntry>,
    /// Section presence transitions, e.g. `present -> empty` when the last card leaves.
    pub sections: Vec<DraftSectionChange>,
}

fn diff_sections(before: &Sections, after: &Sections) -> DraftDiff {
    let mut cards = Vec::new();
    let mut sections = Vec::new();
    for name in SECTIONS {
        let from_section = before.get(name).expect("known section");
        let to_section = after.get(name).expect("known section");
        let from_cards = map_of(from_section);
        let to_cards = map_of(to_section);
        let keys: BTreeSet<u32> = from_cards.keys().chain(to_cards.keys()).copied().collect();
        for code in keys {
            let from = from_cards.get(&code).copied().unwrap_or(0);
            let to = to_cards.get(&code).copied().unwrap_or(0);
            if from != to {
                cards.push(DraftEntry {
                    section: name,
                    code,
                    from,
                    to,
                });
            }
        }
        if from_section.state != to_section.state {
            sections.push(DraftSectionChange {
                section: name,
                from: from_section.state,
                to: to_section.state,
            });
        }
    }
    DraftDiff { cards, sections }
}

fn counts_of(sections: &Sections) -> SectionCounts {
    let count = |section: &Section| match section.state {
        SectionState::Absent => None,
        SectionState::Empty => Some(0),
        SectionState::Present => Some(section.count()),
    };
    SectionCounts {
        main: count(&sections.main),
        extra: count(&sections.extra),
        side: count(&sections.side),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ValidationCoverage {
    /// Counts/ranges and copy limit are the editor's Standard rules.
    pub ruleset_source: &'static str,
    /// No banlist is pinned or consulted, so no forbidden/limited/semi problem is produced.
    pub banlist: &'static str,
    /// No card database is read: codes are printed numerically.
    pub names: &'static str,
    /// Alternate artworks are not resolved, so they count as separate cards.
    pub aliases: &'static str,
    /// No card database is read, so card types are unknown.
    pub card_types: &'static str,
    /// Extra-deck membership by card type is not checked.
    pub section_types: &'static str,
}

impl Default for ValidationCoverage {
    fn default() -> Self {
        Self {
            ruleset_source: "decklight-deck validate: Standard Main 40-60, Extra 0-15, Side 0-15, 3 copies",
            banlist: "unavailable: no banlist is pinned or consulted",
            names: "unavailable: card codes are numeric",
            aliases: "unavailable: alternate artworks count separately",
            card_types: "unavailable: no card database",
            section_types: "unavailable: Extra-deck card types are not checked",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ValidationReport {
    /// Always `standard-structural`: these are shape rules, not current tournament legality.
    pub ruleset: &'static str,
    pub ok: bool,
    pub problems: Vec<Problem>,
    pub coverage: ValidationCoverage,
}

impl ValidationReport {
    fn new(legality: decklight_deck::Legality) -> Self {
        Self {
            ruleset: "standard-structural",
            ok: legality.ok,
            problems: legality.problems,
            coverage: ValidationCoverage::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DraftExport {
    pub path: String,
    pub ydk_sha256: String,
    pub verified: bool,
    /// Sections that were absent in the base and therefore read back as empty in the `.ydk`.
    pub lossy_sections: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DraftResult {
    pub schema: String,
    /// The base's content identity, checked against `--expect-list-sha256` before any edit.
    pub base: BaseIdentity,
    pub base_list_sha256: String,
    pub list_sha256: String,
    pub sections: Sections,
    /// `null` exactly when the base section was absent; `0` when it was present and empty.
    pub counts: SectionCounts,
    pub diff: DraftDiff,
    pub source: Option<SourceRef>,
    pub validation: ValidationReport,
    pub export: Option<DraftExport>,
}

impl DraftResult {
    /// Canonical `.ydk` text of the drafted list (sorted counts, all three markers).
    pub fn ydk(&self) -> String {
        decklight_deck::to_ydk(&deck_from_sections(&self.sections))
    }

    pub fn ydk_sha256(&self) -> String {
        crate::sha256_hex(&self.ydk())
    }

    pub fn lossy_sections(&self) -> Vec<String> {
        SECTIONS
            .iter()
            .filter(|name| {
                self.sections
                    .get(name)
                    .is_some_and(|section| section.state == SectionState::Absent)
            })
            .map(|name| (*name).to_string())
            .collect()
    }

    /// Re-read an exported draft and prove the bytes and every card survived.  Returns the
    /// absent sections the `.ydk` had to write as empty.
    pub fn verify_draft_export(&self, text: &str) -> Result<Vec<String>, DraftError> {
        let canonical = self.ydk();
        if canonical != text {
            return Err(DraftError::Export(format!(
                "exported bytes are not canonical ({} vs {} bytes)",
                text.len(),
                canonical.len()
            )));
        }
        let parsed = decklight_deck::parse_ydk_strict(text)?;
        let sections = sections_from_parsed(&parsed)?;
        for name in SECTIONS {
            let expected = self.sections.get(name).expect("known section");
            let actual = sections.get(name).expect("known section");
            if expected.cards != actual.cards {
                return Err(DraftError::Export(format!(
                    "{name} round-trip cards differ"
                )));
            }
            let ok = match expected.state {
                SectionState::Present => actual.state == SectionState::Present,
                SectionState::Empty => actual.state == SectionState::Empty,
                // The `.ydk` cannot carry absence; an empty marker is the documented loss.
                SectionState::Absent => actual.state == SectionState::Empty,
            };
            if !ok {
                return Err(DraftError::Export(format!(
                    "{name} round-trip presence differs ({} -> {})",
                    expected.state.as_str(),
                    actual.state.as_str()
                )));
            }
        }
        Ok(self.lossy_sections())
    }
}

// ---------------------------------------------------------------------------------------------
// The operation

/// Apply `changes` to `base` and return the complete draft.
///
/// `expect` is the base identity the caller last saw; a mismatch is [`DraftError::Stale`] and no
/// result is produced.  The caller writes nothing until this function returns.
pub fn draft(
    base: &BaseContent,
    changes: &[Change],
    expect: Option<&str>,
) -> Result<DraftResult, DraftError> {
    let actual = base.identity.list_sha256();
    if let Some(expected) = expect
        && !expected.eq_ignore_ascii_case(actual)
    {
        return Err(DraftError::Stale {
            expected: expected.to_string(),
            actual: actual.to_string(),
        });
    }

    let mut working = Working::from_sections(&base.sections)?;
    for (index, change) in changes.iter().enumerate() {
        working.apply(change, index)?;
    }
    let sections = working.sections();
    let diff = diff_sections(&base.sections, &sections);
    let deck: Deck = deck_from_sections(&sections);
    let legality = decklight_deck::validate(&deck, &Format::default(), |code| code.to_string(), |code| code);
    Ok(DraftResult {
        schema: RESULT_SCHEMA.to_string(),
        base: base.identity.clone(),
        base_list_sha256: actual.to_string(),
        list_sha256: list_sha256(&sections),
        counts: counts_of(&sections),
        sections,
        diff,
        source: base.source.clone(),
        validation: ValidationReport::new(legality),
        export: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..")
    }

    fn committed() -> Catalog {
        Catalog::load(&root().join("rust/crates/decklight-catalog/tests/fixtures/v1.json"))
            .expect("v1 fixture loads")
    }

    #[test]
    fn zero_op_draft_preserves_every_catalog_record_identity() {
        let catalog = committed();
        assert_eq!(catalog.records().len(), 4);
        for record in catalog.records() {
            let base = catalog.base_content(&record.id).unwrap();
            let result = draft(&base, &[], None).unwrap();
            assert_eq!(result.list_sha256, record.list_sha256, "{}", record.id);
            assert_eq!(result.base_list_sha256, record.list_sha256, "{}", record.id);
            assert_eq!(result.sections, record.sections, "{}", record.id);
            assert!(result.diff.cards.is_empty(), "{}", record.id);
            assert!(result.diff.sections.is_empty(), "{}", record.id);
            assert_eq!(result.ydk(), catalog.ydk(record), "{}", record.id);
            assert_eq!(result.ydk_sha256(), crate::sha256_hex(&catalog.ydk(record)));
            assert_eq!(
                result.verify_draft_export(&result.ydk()).unwrap(),
                catalog
                    .lossy_sections(record)
                    .into_iter()
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
                "{}",
                record.id
            );
        }
    }

    #[test]
    fn tracked_ydk_base_matches_its_catalog_record() {
        let catalog = committed();
        let root = root();
        let mut checked = 0usize;
        for record in catalog.records() {
            let path = root.join(&record.source_path);
            if !path.is_file() {
                continue;
            }
            let base = ydk_base(&path).unwrap();
            assert_eq!(base.identity.list_sha256(), record.list_sha256, "{}", record.id);
            let result = draft(&base, &[], None).unwrap();
            assert_eq!(result.sections, record.sections, "{}", record.id);
            assert_eq!(result.ydk(), catalog.ydk(record), "{}", record.id);
            checked += 1;
        }
        assert!(checked > 0, "no tracked source .ydk was available");
    }

    #[test]
    fn empty_base_is_present_empty_and_allows_edits() {
        let base = empty_base();
        assert_eq!(
            base.sections.main.state,
            SectionState::Empty
        );
        let result = draft(
            &base,
            &[
                Change::Add {
                    section: "main".into(),
                    code: 111,
                    count: 4,
                },
                Change::Add {
                    section: "extra".into(),
                    code: 222,
                    count: 1,
                },
            ],
            None,
        )
        .unwrap();
        assert_eq!(result.sections.main.state, SectionState::Present);
        assert_eq!(result.counts.main, Some(4));
        assert_eq!(result.counts.extra, Some(1));
        assert_eq!(result.counts.side, Some(0));
        assert_eq!(result.diff.cards.len(), 2);
        assert_eq!(result.diff.sections.len(), 2);
        // Four copies and one Main card are structural problems, not edit errors.
        assert!(!result.validation.ok);
        let kinds: Vec<&str> = result
            .validation
            .problems
            .iter()
            .map(|problem| problem.kind)
            .collect();
        assert_eq!(kinds, vec!["main_count", "copies"]);
    }

    #[test]
    fn removing_the_last_card_makes_a_section_empty() {
        let sections = Sections {
            main: empty_section(),
            extra: empty_section(),
            side: Section {
                state: SectionState::Present,
                cards: vec![(333, 1)],
            },
        };
        let base = BaseContent {
            identity: BaseIdentity::Empty {
                list_sha256: list_sha256(&sections),
            },
            sections,
            source: None,
        };
        let result = draft(
            &base,
            &[Change::Remove {
                section: "side".into(),
                code: 333,
                count: 1,
            }],
            None,
        )
        .unwrap();
        assert_eq!(result.sections.side.state, SectionState::Empty);
        assert_eq!(result.counts.side, Some(0));
        assert_eq!(result.diff.cards.len(), 1);
        assert_eq!(result.diff.cards[0].from, 1);
        assert_eq!(result.diff.cards[0].to, 0);
        assert_eq!(result.diff.sections.len(), 1);
        assert_eq!(result.diff.sections[0].from, SectionState::Present);
        assert_eq!(result.diff.sections[0].to, SectionState::Empty);
    }

    #[test]
    fn add_and_remove_cancel_in_the_net_diff() {
        let base = empty_base();
        let result = draft(
            &base,
            &[
                Change::Add {
                    section: "side".into(),
                    code: 333,
                    count: 1,
                },
                Change::Remove {
                    section: "side".into(),
                    code: 333,
                    count: 1,
                },
            ],
            None,
        )
        .unwrap();
        assert_eq!(result.sections.side.state, SectionState::Empty);
        assert!(result.diff.cards.is_empty());
        assert!(result.diff.sections.is_empty());
    }

    #[test]
    fn hard_errors_are_typed_and_do_not_escape() {
        let base = empty_base();
        let cases: Vec<(Change, &str)> = vec![
            (
                Change::Add {
                    section: "side".into(),
                    code: 1,
                    count: 0,
                },
                "between 1 and 200",
            ),
            (
                Change::Remove {
                    section: "main".into(),
                    code: 1,
                    count: 1,
                },
                "only 0 present",
            ),
            (
                Change::Move {
                    from: "main".into(),
                    to: "main".into(),
                    code: 1,
                    count: 1,
                },
                "",
            ),
        ];
        for (change, needle) in cases {
            let error = draft(&base, &[change], None).unwrap_err().to_string();
            assert!(error.contains("change 0"), "{error}");
            if !needle.is_empty() {
                assert!(error.contains(needle), "{error}");
            }
        }

        let mut changes: Vec<Change> = (1..=MAX_CARDS as u32)
            .map(|code| Change::Add {
                section: "main".into(),
                code,
                count: 1,
            })
            .collect();
        changes.push(Change::Add {
            section: "main".into(),
            code: 999,
            count: 1,
        });
        let error = draft(&base, &changes, None).unwrap_err().to_string();
        assert!(error.contains("200-card"), "{error}");
    }

    #[test]
    fn stale_base_is_reported() {
        let base = empty_base();
        let error = draft(&base, &[], Some(&"0".repeat(64))).unwrap_err();
        assert!(matches!(error, DraftError::Stale { .. }));
        assert!(error.to_string().contains("does not match"));
        // The exact identity passes.
        assert!(draft(&base, &[], Some(base.identity.list_sha256())).is_ok());
    }

    #[test]
    fn validation_coverage_is_honest() {
        let base = empty_base();
        let result = draft(&base, &[], None).unwrap();
        assert_eq!(result.validation.ruleset, "standard-structural");
        let coverage = &result.validation.coverage;
        assert!(coverage.banlist.starts_with("unavailable"));
        assert!(coverage.aliases.starts_with("unavailable"));
        assert!(coverage.card_types.starts_with("unavailable"));
        assert!(coverage.section_types.starts_with("unavailable"));
        assert!(!result.validation.ok);
    }
}
