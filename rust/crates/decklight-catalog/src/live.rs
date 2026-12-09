//! The shared live tournament provider: a fixed, bounded YGOPRODeck lookup.
//!
//! This module is the only network code in the crate. It never reads the pinned catalogue and
//! never falls back to it: a failed lookup is an error with a user action, and an empty page is a
//! successful empty window. The CLI (`decklight catalog live ...`) and Ask both call
//! [`search`]/[`show`], so one query and one list have the same ids, counts and `list_sha256` in
//! both places.
//!
//! Bounds, chosen for an interactive phone lookup:
//!
//! - fixed HTTPS host and paths, a fixed category parameter, no caller-supplied URL or host;
//! - no redirects (a redirect is an error, not a second host), 3 s connect / 8 s per request,
//!   10 s overall, 256 KiB per search page and 1 MiB per search;
//! - at most 6 pages / 120 rows, one process-wide lookup at a time, cancellation checked between
//!   requests;
//! - no disk cache: a result says exactly which pages/rows it covered and when it was fetched.
//!
//! A row keeps the provider's sections and passcodes exactly. Description fields are parsed only
//! from explicit text: an absent date, placement, format or player stays missing rather than being
//! filled from `submit_date`, the fetch clock or a guess.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::{
    ArchetypeMatch, Format, Query, Section, SectionCounts, SectionState, Sections, SECTIONS,
    list_sha256, slugify,
};

/// The one provider this phase knows.
pub const PROVIDER: &str = "ygoprodeck";
/// The verified category endpoint. Query parameters are built only by [`search_url`].
pub const ENDPOINT: &str = "https://ygoprodeck.com/api/decks/getDecks.php";
/// The public deck route; [`show`] uses the numeric form and checks the page's own id.
pub const DECK_PAGE: &str = "https://ygoprodeck.com/deck/";
/// The verified TCG category.
pub const CATEGORY_TCG: &str = "Tournament Meta Decks";
/// The verified OCG category.
pub const CATEGORY_OCG: &str = "Tournament Meta Decks OCG";

const USER_AGENT: &str = "Decklight/0.1 tournament list lookup";
const MAX_PAGES: usize = 6;
const MAX_ROWS: usize = 120;
const MAX_PAGE_BYTES: usize = 256 * 1024;
const MAX_SEARCH_BYTES: usize = 1024 * 1024;
const MAX_DETAIL_BYTES: usize = 2 * 1024 * 1024;
const MAX_RESULT_ROWS: usize = 20;
const DEFAULT_LIMIT: usize = 5;
const MAX_PASSCODES: usize = 99;
const MAX_TERM: usize = 80;
const MAX_ERROR: usize = 300;
const TOTAL_DEADLINE: Duration = Duration::from_secs(10);

/// One list fetched from the provider. The first four fields are the identity the app and the
/// draft engine use; everything else is explicit provenance that is simply absent when the
/// provider did not record it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveDeck {
    /// `ygoprodeck:<deckNum>`.
    pub id: String,
    pub name: String,
    pub url: String,
    pub sections: Sections,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event_date: Option<String>,
    /// `provider_description` when `event_date` came from the deck description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub date_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<Format>,
    /// `provider_description` when `format` came from the category line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player: Option<String>,
    /// `provider_field` when `player` came from `tournamentPlayerName`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub player_source: Option<String>,
    /// The provider's category string for the row, e.g. `Tournament Meta Decks (TCG)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// The provider whose numeric id and page this record came from.
    pub provider: String,
    pub fetched_at: String,
    pub list_sha256: String,
}

impl Default for LiveDeck {
    fn default() -> Self {
        let sections = Sections {
            main: Section { state: SectionState::Absent, cards: Vec::new() },
            extra: Section { state: SectionState::Absent, cards: Vec::new() },
            side: Section { state: SectionState::Absent, cards: Vec::new() },
        };
        let list_sha256 = list_sha256(&sections);
        Self {
            id: String::new(),
            name: String::new(),
            url: String::new(),
            sections,
            event: None,
            event_date: None,
            date_source: None,
            format: None,
            format_source: None,
            placement: None,
            placement_rank: None,
            player: None,
            player_source: None,
            category: None,
            provider: PROVIDER.to_string(),
            fetched_at: String::new(),
            list_sha256,
        }
    }
}

impl LiveDeck {
    pub fn counts(&self) -> SectionCounts {
        section_counts(&self.sections)
    }
}

// ---------------------------------------------------------------------------------------------
// Public entry points

/// Search the fixed category (or both verified categories when `query.format` is absent).
///
/// `query.archetype` is the provider name term; the result is filtered locally against the
/// returned deck name, so `Toon` can include `Tri-Brigade Toon` and `Saskatoon` does not match.
/// No placement ceiling is applied unless `query.rank_max` is set.
pub fn search(query: &Query, cancel: &AtomicBool) -> Result<Value, String> {
    let _gate = Gate::enter()?;
    validate_query(query)?;
    let term = match query.archetype.as_deref().map(str::trim) {
        Some(text) if !text.is_empty() => {
            if text.chars().count() > MAX_TERM {
                return Err(format!(
                    "the deck name term is longer than {MAX_TERM} characters; give a shorter term"
                ));
            }
            if slugify(text).is_empty() {
                return Err(
                    "the deck name term needs at least one letter or digit; give a deck name or archetype"
                        .into(),
                );
            }
            Some(text.to_string())
        }
        _ => None,
    };
    let categories: Vec<&'static str> = match query.format {
        Some(Format::Tcg) => vec![CATEGORY_TCG],
        Some(Format::Ocg) => vec![CATEGORY_OCG],
        Some(Format::Genesys | Format::GenesysOcg) => {
            return Err(
                "the live provider has no Genesys category; use the pinned catalog".into(),
            );
        }
        None => vec![CATEGORY_TCG, CATEGORY_OCG],
    };
    run_search(get_search_page, query, term.as_deref(), &categories, cancel)
}

/// Fetch one list by `ygoprodeck:<digits>` (one optional `live:` prefix) from its numeric public
/// page. The page must identify itself as the requested deck through `deckid` and its canonical
/// link; a different or missing id is refused rather than shown under the wrong name.
pub fn show(id: &str, cancel: &AtomicBool) -> Result<LiveDeck, String> {
    let _gate = Gate::enter()?;
    run_show(get_detail_page, id, cancel)
}

/// The Ask envelope for one fetched list: every named Main/Extra/Side row, the provenance that
/// exists, unresolved passcodes and the stable `list_sha256`.
pub fn show_result(deck: &LiveDeck, names: &BTreeMap<u32, String>) -> Value {
    let list = list_sha256(&deck.sections);
    let counts = deck.counts();
    let mut sections = Map::new();
    for name in SECTIONS {
        let section = deck.sections.get(name).expect("known section");
        let cards: Vec<Value> = section
            .cards
            .iter()
            .map(|(code, count)| json!({"code": code, "name": names.get(code), "n": count}))
            .collect();
        sections.insert(
            name.to_string(),
            json!({
                "state": section.state,
                "count": counts.get(name),
                "unique": section.cards.len(),
                "cards": cards,
            }),
        );
    }
    let (unresolved_codes, unresolved_total) = unresolved(&deck.sections, names);
    // The card Ask draws (web/features/ask/deck-block.js): the same sections as flat named rows, the provenance a
    // reader needs, and the list hash the Save action pins. Search results stay text-only; one list gets one card.
    let card_sections: Map<String, Value> = SECTIONS
        .iter()
        .map(|name| {
            let cards = sections
                .get(*name)
                .and_then(|section| section.get("cards"))
                .cloned()
                .unwrap_or_else(|| json!([]));
            ((*name).to_string(), cards)
        })
        .collect();
    let summary = json!({
        "source": "live",
        "provider": "YGOPRODeck",
        "record": {
            "id": deck.id,
            "name": deck.name,
            "url": deck.url,
            "event": deck.event,
            "event_date": deck.event_date,
            "date_source": deck.date_source,
            "format": deck.format.map(|format| format.as_str()),
            "format_source": deck.format_source,
            "placement": deck.placement,
            "placement_rank": deck.placement_rank,
            "player": deck.player,
            "player_source": deck.player_source,
            "category": deck.category,
            "fetched_at": deck.fetched_at,
            "counts": counts,
            "list_sha256": list,
        },
        "sections": sections,
        "unresolved": unresolved_codes,
        "unresolved_total": unresolved_total,
        "note": "live YGOPRODeck page; event, date, format and player are shown only when the provider recorded them",
    });
    json!({
        "summary": summary,
        "ref": {"records": [deck.id], "list_sha256": list, "url": deck.url},
        "block": {
            "kind": "tournament_deck",
            "list_id": deck.id,
            "list_sha256": list,
            "name": deck.name,
            "event": deck.event,
            "placement": deck.placement,
            "placement_rank": deck.placement_rank,
            "player": deck.player,
            "event_date": deck.event_date,
            "url": deck.url,
            "provider": deck.provider,
            "sections": card_sections,
        },
    })
}

// ---------------------------------------------------------------------------------------------
// Search internals (pure apart from the injected fetch)

#[derive(Debug, Clone, Default, Serialize)]
struct Excluded {
    name_mismatch: usize,
    event_mismatch: usize,
    format_unknown: usize,
    format_mismatch: usize,
    date_unknown: usize,
    date_out_of_range: usize,
    placement_unknown: usize,
    placement_above_max: usize,
    rejected: usize,
    duplicates: usize,
}

fn validate_query(query: &Query) -> Result<(), String> {
    for (name, day) in [("from", &query.from), ("to", &query.to)] {
        if let Some(day) = day {
            crate::validate_day(day).map_err(|message| format!("`{name}` {message}"))?;
        }
    }
    if query.rank_max == Some(0) {
        return Err("`rank_max` must be at least 1".into());
    }
    if query.limit == Some(0) {
        return Err("`limit` must be at least 1".into());
    }
    if let Some(event) = &query.event
        && event.chars().count() > MAX_TERM * 2
    {
        return Err("the event filter is too long; give a shorter text".into());
    }
    Ok(())
}

fn run_search<F>(
    mut fetch: F,
    query: &Query,
    term: Option<&str>,
    categories: &[&'static str],
    cancel: &AtomicBool,
) -> Result<Value, String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let limit = query.limit.unwrap_or(DEFAULT_LIMIT).min(MAX_RESULT_ROWS);
    let rank_max = query.rank_max;
    let format_filter = query.format;
    let from = query.from.as_deref();
    let to = query.to.as_deref();
    let event_filter = query
        .event
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_lowercase);
    let match_mode = query.archetype_match.unwrap_or(ArchetypeMatch::Exact);
    let fetched_at = now_rfc3339();
    let started = Instant::now();
    let pages_per_category = if categories.len() > 1 {
        MAX_PAGES.div_ceil(categories.len())
    } else {
        MAX_PAGES
    };

    let mut excluded = Excluded::default();
    let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut matched: Vec<LiveDeck> = Vec::new();
    let mut pages_scanned = 0usize;
    let mut rows_seen = 0usize;
    let mut bytes_read = 0usize;
    let mut complete = true;
    let mut categories_scanned: Vec<&'static str> = Vec::new();

    'categories: for category in categories {
        categories_scanned.push(category);
        let mut offset = 0usize;
        let mut page_size: Option<usize> = None;
        let mut ended = false;
        for _ in 0..pages_per_category {
            check_cancel(cancel)?;
            if started.elapsed() > TOTAL_DEADLINE || rows_seen >= MAX_ROWS {
                complete = false;
                break 'categories;
            }
            let url = search_url(category, term, offset);
            let body = fetch(&url)?;
            bytes_read += body.len();
            if bytes_read > MAX_SEARCH_BYTES {
                complete = false;
                break 'categories;
            }
            pages_scanned += 1;
            let batch = parse_rows(&body)?;
            if batch.is_empty() {
                ended = true;
                break;
            }
            let received = batch.len();
            rows_seen += received;
            let expected = *page_size.get_or_insert(received);
            for entry in batch {
                let deck = match normalize_row(&entry, &fetched_at) {
                    Ok(deck) => deck,
                    Err(_) => {
                        excluded.rejected += 1;
                        continue;
                    }
                };
                if !seen.insert(deck.id.clone()) {
                    excluded.duplicates += 1;
                    continue;
                }
                let bucket = deck
                    .format
                    .map(|format| format.as_str().to_string())
                    .unwrap_or_else(|| "unknown".into());
                *by_format.entry(bucket).or_default() += 1;

                if !name_matches(&deck.name, term, match_mode) {
                    excluded.name_mismatch += 1;
                    continue;
                }
                if let Some(needle) = &event_filter {
                    let event = deck.event.as_deref().unwrap_or("").to_lowercase();
                    if !event.contains(needle.as_str()) {
                        excluded.event_mismatch += 1;
                        continue;
                    }
                }
                if let Some(wanted) = format_filter {
                    match deck.format {
                        None => {
                            excluded.format_unknown += 1;
                            continue;
                        }
                        Some(actual) if actual != wanted => {
                            excluded.format_mismatch += 1;
                            continue;
                        }
                        Some(_) => {}
                    }
                }
                if from.is_some() || to.is_some() {
                    let Some(date) = deck.event_date.as_deref() else {
                        excluded.date_unknown += 1;
                        continue;
                    };
                    let after = from.is_none_or(|day| date >= day);
                    let before = to.is_none_or(|day| date <= day);
                    if !(after && before) {
                        excluded.date_out_of_range += 1;
                        continue;
                    }
                }
                if let Some(max) = rank_max {
                    let Some(rank) = deck.placement_rank else {
                        excluded.placement_unknown += 1;
                        continue;
                    };
                    if rank > max {
                        excluded.placement_above_max += 1;
                        continue;
                    }
                }
                matched.push(deck);
            }
            offset += received;
            if received < expected {
                ended = true;
                break;
            }
        }
        if !ended {
            // The page cap stopped this category before the provider ran out.
            complete = false;
        }
    }

    matched.sort_by(|left, right| match (&left.event_date, &right.event_date) {
        (Some(a), Some(b)) => b.cmp(a).then_with(|| left.id.cmp(&right.id)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => left.id.cmp(&right.id),
    });
    let matched_count = matched.len();
    let truncated = matched_count > limit;
    matched.truncate(limit);

    let records: Vec<Value> = matched.iter().map(compact_record).collect();
    let ids: Vec<&str> = matched.iter().map(|deck| deck.id.as_str()).collect();
    let oldest_event_date = matched.iter().filter_map(|deck| deck.event_date.as_deref()).min();
    let newest_event_date = matched.iter().filter_map(|deck| deck.event_date.as_deref()).max();
    let category = if categories_scanned.len() == 1 {
        categories_scanned[0].to_string()
    } else {
        categories_scanned.join(" + ")
    };
    let mut summary = json!({
        "source": "live",
        "provider": "YGOPRODeck",
        "category": category,
        "categories": categories_scanned,
        "fetched_at": fetched_at,
        "query": {
            "archetype": term,
            "archetype_match": query.archetype_match.map(ArchetypeMatch::as_str),
            "format": query.format.map(Format::as_str),
            "from": query.from,
            "to": query.to,
            "rank_max": query.rank_max,
            "event": query.event,
            "limit": limit,
        },
        "pages_scanned": pages_scanned,
        "rows_seen": rows_seen,
        "matched": matched_count,
        "returned": matched.len(),
        "truncated": truncated,
        "complete": complete,
        "oldest_event_date": oldest_event_date,
        "newest_event_date": newest_event_date,
        "by_format": by_format,
        "excluded": excluded,
        "excluded_basis": "first failing filter, in the order name, event, format, date, placement",
        "records": records,
    });
    if matched_count == 0 {
        summary["note"] = json!(
            "no list in the scanned window matched these filters; this is not the provider's whole result set"
        );
    } else if truncated {
        summary["note"] = json!(
            "the scan matched more lists than the requested limit; narrow the filters for the rest"
        );
    } else if !complete {
        summary["note"] = json!(
            "the scan stopped at its page/row/time bound; this is a bounded window, not the whole provider"
        );
    }
    Ok(json!({
        "summary": summary,
        "ref": {"records": ids, "provider": "ygoprodeck"},
        "block": Value::Null,
    }))
}

fn compact_record(deck: &LiveDeck) -> Value {
    json!({
        "id": deck.id,
        "name": deck.name,
        "event": deck.event,
        "event_date": deck.event_date,
        "date_source": deck.date_source,
        "format": deck.format.map(|format| format.as_str()),
        "format_source": deck.format_source,
        "placement": deck.placement,
        "placement_rank": deck.placement_rank,
        "player": deck.player,
        "url": deck.url,
        "counts": deck.counts(),
        "list_sha256": list_sha256(&deck.sections),
    })
}

/// Consumer-facing name terms are matched on whole tokens: `Toon` matches `Tri-Brigade Toon`, not
/// `Saskatoon`. `prefix` lets the last term token complete a name token.
fn name_matches(name: &str, term: Option<&str>, mode: ArchetypeMatch) -> bool {
    let Some(term) = term else { return true };
    let wanted_slug = slugify(term);
    let wanted: Vec<&str> = wanted_slug.split('-').filter(|token| !token.is_empty()).collect();
    if wanted.is_empty() {
        return true;
    }
    let name_slug = slugify(name);
    let tokens: Vec<&str> = name_slug.split('-').filter(|token| !token.is_empty()).collect();
    if wanted.len() > tokens.len() {
        return false;
    }
    tokens.windows(wanted.len()).any(|window| {
        window
            .iter()
            .zip(&wanted)
            .enumerate()
            .all(|(index, (actual, wanted_token))| match mode {
                ArchetypeMatch::Exact => actual == wanted_token,
                ArchetypeMatch::Prefix => {
                    if index + 1 == wanted.len() {
                        actual.starts_with(*wanted_token)
                    } else {
                        actual == wanted_token
                    }
                }
            })
    })
}

// ---------------------------------------------------------------------------------------------
// Show internals

fn run_show<F>(mut fetch: F, id: &str, cancel: &AtomicBool) -> Result<LiveDeck, String>
where
    F: FnMut(&str) -> Result<String, String>,
{
    let digits = parse_id(id)?;
    check_cancel(cancel)?;
    let url = format!("{DECK_PAGE}{digits}");
    let html = fetch(&url)?;
    check_cancel(cancel)?;

    let page_id = assignment(&html, "deckid")
        .ok_or_else(|| "the YGOPRODeck page has no deck id; the page layout changed".to_string())?;
    let page_digits = leading_digits(page_id).ok_or_else(|| {
        "the YGOPRODeck page's deck id is not a number; the page layout changed".to_string()
    })?;
    if page_digits != digits {
        return Err(format!(
            "the YGOPRODeck page identifies deck {page_digits}, not {digits}; refusing to show a different list"
        ));
    }

    let canonical = canonical_href(&html).ok_or_else(|| {
        "the YGOPRODeck page has no canonical deck link; refusing an unverified list".to_string()
    })?;
    let canonical = canonical_deck_url(&canonical, &digits)?;
    let name = assignment(&html, "deckname")
        .map(js_string)
        .map(|text| html_unescape(text.trim()))
        .filter(|text| !text.is_empty())
        .ok_or_else(|| {
            "the YGOPRODeck page has no deck name; the page layout changed".to_string()
        })?;

    let main = page_section(&html, "maindeckjs")?;
    let extra = page_section(&html, "extradeckjs")?;
    let side = page_section(&html, "sidedeckjs")?;
    let sections = Sections { main, extra, side };
    let list_sha256 = list_sha256(&sections);
    Ok(LiveDeck {
        id: format!("{PROVIDER}:{digits}"),
        name,
        url: canonical,
        sections,
        event: None,
        event_date: None,
        date_source: None,
        format: None,
        format_source: None,
        placement: None,
        placement_rank: None,
        player: None,
        player_source: None,
        category: None,
        provider: PROVIDER.to_string(),
        fetched_at: now_rfc3339(),
        list_sha256,
    })
}

fn parse_id(id: &str) -> Result<String, String> {
    let id = id.trim();
    let id = id.strip_prefix("live:").unwrap_or(id).trim();
    let digits = id
        .strip_prefix("ygoprodeck:")
        .or_else(|| id.strip_prefix("deck:"))
        .unwrap_or(id)
        .trim();
    if digits.is_empty() || digits.len() > 20 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!(
            "{id:?} is not a tournament list id; use ygoprodeck:<number> from a search row"
        ));
    }
    if digits.trim_start_matches('0').is_empty() {
        return Err(format!("{id:?} is not a positive tournament list id"));
    }
    Ok(digits.to_string())
}

// ---------------------------------------------------------------------------------------------
// Provider row normalization

fn normalize_row(entry: &Value, fetched_at: &str) -> Result<LiveDeck, String> {
    let deck_num = entry
        .get("deckNum")
        .and_then(whole)
        .filter(|number| *number > 0)
        .ok_or_else(|| "row has no positive deckNum".to_string())?;
    let name = entry
        .get("deck_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| "row has no deck_name".to_string())?
        .to_string();
    let main = raw_section(entry.get("main_deck"))?;
    let extra = raw_section(entry.get("extra_deck"))?;
    let side = raw_section(entry.get("side_deck"))?;
    let sections = Sections { main, extra, side };
    let list_sha256 = list_sha256(&sections);

    let description = entry
        .get("deck_description")
        .and_then(Value::as_str)
        .map(parse_description)
        .unwrap_or_default();
    let event = entry
        .get("tournamentName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or_else(|| description.tournament.clone());
    let placement = entry
        .get("tournamentPlacement")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or_else(|| description.placement.clone());
    let placement_rank = placement.as_deref().and_then(placement_rank);
    let player = entry
        .get("tournamentPlayerName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string);
    let category = entry
        .get("format")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .or_else(|| description.category.clone());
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
    let url = match pretty {
        Some(slug) => format!("{DECK_PAGE}{slug}"),
        None => format!("{DECK_PAGE}-{deck_num}"),
    };

    Ok(LiveDeck {
        id: format!("{PROVIDER}:{deck_num}"),
        name,
        url,
        sections,
        event,
        event_date: description.date.clone(),
        date_source: description.date.as_ref().map(|_| "provider_description".to_string()),
        format: description.format,
        format_source: description
            .format
            .as_ref()
            .map(|_| "provider_description".to_string()),
        placement,
        placement_rank,
        player_source: player.as_ref().map(|_| "provider_field".to_string()),
        player,
        category,
        provider: PROVIDER.to_string(),
        fetched_at: fetched_at.to_string(),
        list_sha256,
    })
}

pub(crate) fn whole(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_str().and_then(|text| text.trim().parse().ok()))
        .or_else(|| {
            value
                .as_f64()
                .filter(|number| number.fract() == 0.0 && *number >= 0.0)
                .map(|number| number as u64)
        })
}

pub(crate) fn raw_section(raw: Option<&Value>) -> Result<Section, String> {
    let Some(raw) = raw else {
        return Ok(absent_section());
    };
    if raw.is_null() {
        return Ok(absent_section());
    }
    let value = match raw {
        Value::Array(_) => raw.clone(),
        Value::String(text) => serde_json::from_str::<Value>(text)
            .map_err(|_| "a section is not a JSON array of passcodes".to_string())?,
        _ => return Err("a section is not a JSON array of passcodes".to_string()),
    };
    section_from_value(&value)
}

fn section_from_value(value: &Value) -> Result<Section, String> {
    let items = value
        .as_array()
        .ok_or_else(|| "a section is not a JSON array of passcodes".to_string())?;
    if items.len() > MAX_PASSCODES {
        return Err(format!(
            "a section has {} passcodes, above the {MAX_PASSCODES} supported",
            items.len()
        ));
    }
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for item in items {
        let code = match item {
            Value::Number(number) => number.as_u64(),
            Value::String(text) => text.trim().parse::<u64>().ok(),
            _ => None,
        }
        .filter(|code| *code > 0 && *code <= u64::from(u32::MAX))
        .ok_or_else(|| "a section has a passcode that is not a positive u32".to_string())?;
        let code = u32::try_from(code).map_err(|_| "passcode above u32".to_string())?;
        *counts.entry(code).or_default() += 1;
    }
    Ok(if counts.is_empty() {
        Section { state: SectionState::Empty, cards: Vec::new() }
    } else {
        Section { state: SectionState::Present, cards: counts.into_iter().collect() }
    })
}

fn absent_section() -> Section {
    Section { state: SectionState::Absent, cards: Vec::new() }
}

fn section_counts(sections: &Sections) -> SectionCounts {
    let one = |name: &str| {
        let section = sections.get(name).expect("known section");
        match section.state {
            SectionState::Absent => None,
            _ => Some(section.count()),
        }
    };
    SectionCounts { main: one("main"), extra: one("extra"), side: one("side") }
}

fn unresolved(sections: &Sections, names: &BTreeMap<u32, String>) -> (Vec<u32>, usize) {
    let mut seen = BTreeSet::new();
    let mut codes = Vec::new();
    for name in SECTIONS {
        let section = sections.get(name).expect("known section");
        for (code, _) in &section.cards {
            if !names.contains_key(code) && seen.insert(*code) {
                codes.push(*code);
            }
        }
    }
    let total = codes.len();
    codes.truncate(MAX_RESULT_ROWS);
    (codes, total)
}

// ---------------------------------------------------------------------------------------------
// Description parsing (no clock, no remap, no section guessing)

#[derive(Debug, Default)]
struct Description {
    category: Option<String>,
    format: Option<Format>,
    tournament: Option<String>,
    placement: Option<String>,
    date: Option<String>,
}

fn parse_description(html: &str) -> Description {
    let text = strip_html(html);
    let mut out = Description::default();
    for line in text.lines() {
        let line = line.trim();
        let lower = line.to_lowercase();
        if let Some(value) = lower
            .starts_with("category:")
            .then(|| line["category:".len()..].trim())
            .filter(|value| !value.is_empty())
        {
            let format = if value.to_lowercase().contains("(tcg)") {
                Some(Format::Tcg)
            } else if value.to_lowercase().contains("(ocg)") {
                Some(Format::Ocg)
            } else {
                None
            };
            out.format = format;
            out.category = Some(value.to_string());
        } else if let Some(value) =
            lower.starts_with("tournament:").then(|| line["tournament:".len()..].trim())
        {
            if let Some((date, start)) = find_date(value) {
                out.date = Some(date);
                out.tournament = Some(
                    value[..start]
                        .trim()
                        .trim_end_matches(['-', '–', '—', ':', ' '])
                        .trim()
                        .to_string(),
                )
                .filter(|name| !name.is_empty());
            } else {
                out.tournament = Some(value.to_string()).filter(|name| !name.is_empty());
            }
        } else if let Some(value) =
            lower.starts_with("placement:").then(|| line["placement:".len()..].trim())
        {
            out.placement = Some(value.to_string()).filter(|text| !text.is_empty());
        }
    }
    out
}

pub(crate) fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push('\n');
            }
            '>' => {
                in_tag = false;
                out.push('\n');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    html_unescape(&out)
}

fn html_unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find('&') {
        out.push_str(&rest[..index]);
        let entity = &rest[index..];
        let Some(end) = entity.find(';').filter(|end| *end <= 10) else {
            out.push('&');
            rest = &rest[index + 1..];
            continue;
        };
        let name = &entity[1..end];
        let decoded = match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" => Some(' '),
            "ndash" | "mdash" => Some('-'),
            "hellip" => Some(' '),
            _ => numeric_entity(name),
        };
        if let Some(ch) = decoded {
            out.push(ch);
            rest = &entity[end + 1..];
        } else {
            out.push('&');
            rest = &rest[index + 1..];
        }
    }
    out.push_str(rest);
    out
}

fn numeric_entity(name: &str) -> Option<char> {
    let number = name.strip_prefix('#')?;
    let code = if let Some(hex) = number.strip_prefix('x').or_else(|| number.strip_prefix('X')) {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        number.parse().ok()?
    };
    char::from_u32(code)
}

pub(crate) fn find_date(text: &str) -> Option<(String, usize)> {
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_alphabetic() {
            index += 1;
            continue;
        }
        if index > 0 && bytes[index - 1].is_ascii_alphanumeric() {
            index += 1;
            continue;
        }
        if let Some((day, len)) = date_at(&text[index..]) {
            return Some((day, index + len));
        }
        index += 1;
    }
    None
}

/// Parse `September 27th 2026` (also `27 September 2026`) at the start of `text`.
fn date_at(text: &str) -> Option<(String, usize)> {
    let mut words: Vec<(usize, &str)> = Vec::new();
    let mut position = 0;
    for word in text.split_whitespace() {
        let offset = text[position..].find(word)? + position;
        words.push((offset, word));
        position = offset + word.len();
    }
    let (year_word, year_index) = words
        .iter()
        .enumerate()
        .find_map(|(index, (_, word))| {
            let digits = word.trim_end_matches(|ch: char| !ch.is_ascii_digit());
            (digits.len() == 4 && digits.parse::<u32>().ok().is_some_and(|year| (2000..=2100).contains(&year)))
                .then_some((*word, index))
        })?;
    let year: u32 = year_word.parse().ok()?;
    // The month/day pair is the two words before the year (month first) or after (day first).
    let candidates: [&str; 2] = if year_index >= 2 {
        [words[year_index - 2].1, words[year_index - 1].1]
    } else {
        [words.get(year_index + 1)?.1, words.get(year_index + 2)?.1]
    };
    let (month, day) = if month_number(candidates[0]).is_some() {
        (month_number(candidates[0])?, day_number(candidates[1])?)
    } else {
        (month_number(candidates[1])?, day_number(candidates[0])?)
    };
    if !(1..=12).contains(&month) || day == 0 || day > days_in_month(year, month) {
        return None;
    }
    let start = if year_index >= 2 {
        words[year_index - 2].0
    } else {
        words[year_index + 1].0
    };
    Some((format!("{year:04}-{month:02}-{day:02}"), start))
}

fn month_number(word: &str) -> Option<u32> {
    let word = word.to_lowercase();
    let word = word.trim_end_matches(|ch: char| !ch.is_ascii_alphabetic());
    const MONTHS: [&str; 12] = [
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
    ];
    MONTHS
        .iter()
        .position(|month| *month == word || (word.len() >= 3 && month.starts_with(word)))
        .map(|index| index as u32 + 1)
}

fn day_number(word: &str) -> Option<u32> {
    let digits: String = word.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => 29,
        2 => 28,
        _ => 0,
    }
}

pub(crate) fn placement_rank(text: &str) -> Option<u32> {
    let lower = text.to_lowercase();
    if lower.contains("winner") || lower.contains("champion") || lower.contains("first place") {
        return Some(1);
    }
    let tokens: Vec<&str> = lower
        .split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect();
    for (index, token) in tokens.iter().enumerate() {
        match *token {
            "1st" | "first" => return Some(1),
            "2nd" | "second" => return Some(2),
            "3rd" | "third" => return Some(3),
            "4th" | "fourth" => return Some(4),
            "runner" if tokens.get(index + 1) == Some(&"up") => return Some(2),
            "top" => {
                if let Some(next) = tokens.get(index + 1)
                    && let Ok(rank) = next.parse::<u32>()
                    && rank > 0
                {
                    return Some(rank);
                }
            }
            _ => {}
        }
    }
    None
}

// ---------------------------------------------------------------------------------------------
// HTML detail-page parsing

fn page_section(html: &str, key: &str) -> Result<Section, String> {
    let Some(raw) = assignment(html, key) else {
        return Ok(absent_section());
    };
    let mut text = js_string(raw);
    if let Some(inner) = text
        .trim()
        .strip_prefix("JSON.parse(")
        .and_then(|inner| inner.strip_suffix(')'))
    {
        text = inner.trim().to_string();
    }
    let value: Value = serde_json::from_str(&text)
        .map_err(|_| format!("the YGOPRODeck page's {key} is not a JSON array"))?;
    section_from_value(&value)
}

/// Read `key = value` up to `;` or a newline. The key must be a whole identifier.
fn assignment<'a>(html: &'a str, key: &str) -> Option<&'a str> {
    let bytes = html.as_bytes();
    let mut from = 0;
    while let Some(found) = html[from..].find(key) {
        let start = from + found;
        let end = start + key.len();
        let before_ok = start == 0
            || !(bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        let after_ok = end >= bytes.len()
            || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if before_ok && after_ok {
            let mut index = end;
            while index < bytes.len() && (bytes[index] == b' ' || bytes[index] == b'\t') {
                index += 1;
            }
            if index < bytes.len() && bytes[index] == b'=' {
                index += 1;
                if index < bytes.len() && bytes[index] == b'=' {
                    // `==` is not an assignment.
                } else {
                    let value_start = index;
                    while index < bytes.len()
                        && bytes[index] != b';'
                        && bytes[index] != b'\n'
                        && bytes[index] != b'\r'
                    {
                        index += 1;
                    }
                    return Some(html[value_start..index].trim());
                }
            }
        }
        from = end;
    }
    None
}

fn js_string(raw: &str) -> String {
    let text = raw.trim().trim_end_matches(';').trim();
    if text.len() >= 2
        && text.starts_with('"')
        && text.ends_with('"')
        && let Ok(value) = serde_json::from_str::<String>(text)
    {
        return value;
    }
    if text.len() >= 2 && text.starts_with('\'') && text.ends_with('\'') {
        return text[1..text.len() - 1]
            .replace("\\'", "'")
            .replace("\\\"", "\"")
            .replace("\\\\", "\\");
    }
    text.to_string()
}

fn leading_digits(text: &str) -> Option<String> {
    let text = js_string(text);
    let digits: String = text
        .trim()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    (!digits.is_empty()).then_some(digits)
}

fn canonical_href(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let mut from = 0;
    while let Some(found) = lower[from..].find("<link") {
        let start = from + found;
        let end = lower[start..].find('>').map(|offset| start + offset)?;
        let tag = &html[start..=end];
        if lower[start..=end].contains("canonical")
            && let Some(href) = attribute(tag, "href")
        {
            return Some(html_unescape(href.trim()));
        }
        from = end + 1;
    }
    None
}

fn attribute(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let mut from = 0;
    while let Some(found) = lower[from..].find(name) {
        let start = from + found;
        let end = start + name.len();
        let before_ok =
            start == 0 || !(lower.as_bytes()[start - 1].is_ascii_alphanumeric());
        let after_ok = end >= lower.len()
            || !(lower.as_bytes()[end].is_ascii_alphanumeric() || lower.as_bytes()[end] == b'_');
        if before_ok && after_ok {
            let mut index = end;
            while index < lower.len() && lower.as_bytes()[index].is_ascii_whitespace() {
                index += 1;
            }
            if index < lower.len() && lower.as_bytes()[index] == b'=' {
                index += 1;
                while index < lower.len() && lower.as_bytes()[index].is_ascii_whitespace() {
                    index += 1;
                }
                if index < lower.len() && (lower.as_bytes()[index] == b'"' || lower.as_bytes()[index] == b'\'')
                {
                    let quote = lower.as_bytes()[index];
                    index += 1;
                    if let Some(close) = lower[index..].find(quote as char) {
                        return Some(tag[index..index + close].to_string());
                    }
                }
            }
        }
        from = end;
    }
    None
}

fn canonical_deck_url(href: &str, digits: &str) -> Result<String, String> {
    let href = href.trim();
    let rest = href.strip_prefix(DECK_PAGE).ok_or_else(|| {
        "the YGOPRODeck canonical link is not a deck URL on the fixed host; refusing it".to_string()
    })?;
    let rest = rest.trim_end_matches('/');
    if rest.is_empty()
        || rest.contains('?')
        || rest.contains('#')
        || rest.contains("..")
        || rest.contains('/')
    {
        return Err("the YGOPRODeck canonical link has an unexpected path; refusing it".to_string());
    }
    let last = rest.rsplit('-').next().unwrap_or(rest);
    if last != digits {
        return Err(format!(
            "the YGOPRODeck canonical link names {last:?}, not deck {digits}; refusing it"
        ));
    }
    Ok(href.to_string())
}

// ---------------------------------------------------------------------------------------------
// Transport: fixed host, no redirects, capped reads, one lookup at a time

fn search_url(category: &str, term: Option<&str>, offset: usize) -> String {
    let mut url = format!("{ENDPOINT}?format={}", encode(category));
    if let Some(term) = term {
        url.push_str("&name=");
        url.push_str(&encode(term));
    }
    if offset > 0 {
        url.push_str("&offset=");
        url.push_str(&offset.to_string());
    }
    url
}

/// RFC 3986 unreserved characters stay; everything else is percent-encoded once.
fn encode(text: &str) -> String {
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

fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(3))
            .timeout(Duration::from_secs(8))
            .redirects(0)
            .user_agent(USER_AGENT)
            .build()
    })
}

fn get_search_page(url: &str) -> Result<String, String> {
    fetch_text(url, "application/json", MAX_PAGE_BYTES)
}

fn get_detail_page(url: &str) -> Result<String, String> {
    fetch_text(url, "text/html", MAX_DETAIL_BYTES)
}

fn fetch_text(url: &str, accept: &str, max_bytes: usize) -> Result<String, String> {
    let mut last: Option<HttpFailure> = None;
    for attempt in 0..2 {
        match get_once(url, accept, max_bytes) {
            Ok(body) => return Ok(body),
            Err(failure) => {
                let retry = failure.status.is_some_and(|status| (500..600).contains(&status));
                last = Some(failure);
                if !retry || attempt == 1 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(400));
            }
        }
    }
    Err(last.map(HttpFailure::message).unwrap_or_else(|| {
        "the YGOPRODeck lookup failed without a response; connect to Wi-Fi or mobile data and retry"
            .to_string()
    }))
}

struct HttpFailure {
    status: Option<u16>,
    text: String,
}

impl HttpFailure {
    fn message(self) -> String {
        sanitize(&self.text)
    }
}

fn get_once(url: &str, accept: &str, max_bytes: usize) -> Result<String, HttpFailure> {
    match agent().get(url).set("Accept", accept).call() {
        Ok(response) => read_body(response, accept, max_bytes),
        Err(ureq::Error::Status(status, response)) => {
            let retry_after = response
                .header("Retry-After")
                .and_then(|value| value.trim().parse::<u64>().ok())
                .map(|seconds| seconds.min(3600));
            let text = match status {
                403 | 429 => {
                    let wait = retry_after
                        .map(|seconds| format!("retry in {seconds} seconds"))
                        .unwrap_or_else(|| "try again later".into());
                    format!("YGOPRODeck is limiting or blocking tournament lookups (HTTP {status}); {wait}")
                }
                404 => "YGOPRODeck's tournament endpoint or route changed (HTTP 404); this needs an app update".to_string(),
                500..=599 => format!(
                    "YGOPRODeck is temporarily unavailable (HTTP {status}); retry in a minute"
                ),
                _ => format!("YGOPRODeck returned HTTP {status}; try again later"),
            };
            Err(HttpFailure { status: Some(status), text })
        }
        Err(ureq::Error::Transport(error)) => Err(HttpFailure {
            status: None,
            text: format!(
                "could not reach YGOPRODeck ({error}); connect to Wi-Fi or mobile data and retry"
            ),
        }),
    }
}

fn read_body(
    response: ureq::Response,
    accept: &str,
    max_bytes: usize,
) -> Result<String, HttpFailure> {
    let content_type = response
        .header("Content-Type")
        .unwrap_or("")
        .to_ascii_lowercase();
    if !content_type.contains(accept) {
        return Err(HttpFailure {
            status: None,
            text: format!(
                "YGOPRODeck answered with {content_type:?} instead of {accept}; refusing the body"
            ),
        });
    }
    let mut data = Vec::new();
    response
        .into_reader()
        .take((max_bytes + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|error| HttpFailure {
            status: None,
            text: format!("could not read YGOPRODeck's answer ({error}); retry later"),
        })?;
    if data.len() > max_bytes {
        return Err(HttpFailure {
            status: None,
            text: format!("YGOPRODeck's answer is larger than the {max_bytes}-byte cap; refusing it"),
        });
    }
    String::from_utf8(data).map_err(|_| HttpFailure {
        status: None,
        text: "YGOPRODeck's answer is not UTF-8; refusing it".into(),
    })
}

fn parse_rows(body: &str) -> Result<Vec<Value>, String> {
    let value: Value = serde_json::from_str(body).map_err(|_| {
        "YGOPRODeck returned a body that is not the expected JSON list; refusing it".to_string()
    })?;
    value.as_array().cloned().ok_or_else(|| {
        "YGOPRODeck returned JSON that is not a list of decks; refusing it".to_string()
    })
}

fn sanitize(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() <= MAX_ERROR {
        cleaned
    } else {
        let mut cut: String = cleaned.chars().take(MAX_ERROR).collect();
        cut.push('…');
        cut
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err("stopped".into())
    } else {
        Ok(())
    }
}

/// One lookup at a time per process, so a 32-call model turn cannot fan out to the provider.
static IN_FLIGHT: AtomicBool = AtomicBool::new(false);

struct Gate;

impl Gate {
    fn enter() -> Result<Gate, String> {
        if IN_FLIGHT.swap(true, Ordering::AcqRel) {
            Err("a live tournament lookup is already running; wait for it to finish".into())
        } else {
            Ok(Gate)
        }
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        IN_FLIGHT.store(false, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------------------------
// Clock (the only non-pure input in a fetched record; the normalizer takes it as a parameter)

fn now_rfc3339() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    rfc3339(seconds)
}

fn rfc3339(seconds: u64) -> String {
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01, proleptic Gregorian).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

// ---------------------------------------------------------------------------------------------
// Tests: pure normalization, filters, envelopes and the detail-page parser. No test fetches.

#[cfg(test)]
mod tests {
    use super::*;

    fn description(tournament: &str, placement: &str, day: &str) -> String {
        format!(
            "<p>Category: Tournament Meta Decks (TCG)</p>\
             <p>Tournament: {tournament} &ndash; {day}</p>\
             <p>Placement: {placement}</p>"
        )
    }

    fn row(
        deck_num: u64,
        name: &str,
        day: &str,
        placement: &str,
        main: &[u64],
        extra: &[u64],
        side: &[u64],
    ) -> Value {
        let codes = |items: &[u64]| {
            Value::String(
                serde_json::to_string(
                    &items.iter().map(|code| code.to_string()).collect::<Vec<_>>(),
                )
                .unwrap(),
            )
        };
        json!({
            "deckNum": deck_num,
            "deck_name": name,
            "pretty_url": format!("{}-{}", slugify(name), deck_num),
            "deck_description": description("Rende WCQ", placement, day),
            "tournamentName": "Rende WCQ",
            "tournamentPlacement": placement,
            "tournamentPlayerName": "Test Player",
            "format": "Tournament Meta Decks",
            "main_deck": codes(main),
            "extra_deck": codes(extra),
            "side_deck": if side.is_empty() { Value::Null } else { codes(side) },
        })
    }

    fn page(rows: &[Value]) -> String {
        serde_json::to_string(rows).unwrap()
    }

    fn query(term: &str) -> Query {
        Query { archetype: Some(term.into()), ..Default::default() }
    }

    fn cancel() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[test]
    fn a_term_matches_whole_name_tokens_and_keeps_a_composed_name() {
        assert!(name_matches("Tri-Brigade Toon", Some("Toon"), ArchetypeMatch::Exact));
        assert!(name_matches("Toon", Some("toon"), ArchetypeMatch::Exact));
        assert!(name_matches("Sky-Striker", Some("Sky Striker"), ArchetypeMatch::Exact));
        assert!(!name_matches("Saskatoon", Some("Toon"), ArchetypeMatch::Exact));
        assert!(!name_matches("Toon", Some("Tri-Brigade Toon"), ArchetypeMatch::Exact));
        assert!(name_matches("Toon Kingdom", Some("Toon Kin"), ArchetypeMatch::Prefix));
        assert!(!name_matches("Toon Kingdom", Some("Toon Kin"), ArchetypeMatch::Exact));
        assert!(name_matches("Anything", None, ArchetypeMatch::Exact));
    }

    #[test]
    fn a_row_keeps_sections_passcodes_and_only_explicit_provenance() {
        let deck = normalize_row(
            &row(
                746_747,
                "Tri-Brigade Toon",
                "September 27th 2026",
                "Top 16",
                &[100, 100, 200],
                &[300],
                &[],
            ),
            "2026-11-27T15:00:00Z",
        )
        .unwrap();
        assert_eq!(deck.id, "ygoprodeck:746747");
        assert_eq!(deck.name, "Tri-Brigade Toon");
        assert_eq!(deck.url, "https://ygoprodeck.com/deck/tri-brigade-toon-746747");
        assert_eq!(deck.event.as_deref(), Some("Rende WCQ"));
        assert_eq!(deck.event_date.as_deref(), Some("2026-09-27"));
        assert_eq!(deck.date_source.as_deref(), Some("provider_description"));
        assert_eq!(deck.format, Some(Format::Tcg));
        assert_eq!(deck.format_source.as_deref(), Some("provider_description"));
        assert_eq!(deck.placement.as_deref(), Some("Top 16"));
        assert_eq!(deck.placement_rank, Some(16), "Top 16 is kept when no ceiling was asked");
        assert_eq!(deck.player.as_deref(), Some("Test Player"));
        assert_eq!(deck.player_source.as_deref(), Some("provider_field"));
        assert_eq!(deck.sections.main.cards, vec![(100, 2), (200, 1)]);
        assert_eq!(deck.sections.extra.cards, vec![(300, 1)]);
        assert_eq!(deck.sections.side.state, SectionState::Absent);
        assert_eq!(deck.list_sha256, list_sha256(&deck.sections));
        assert_eq!(deck.counts().main, Some(3));
        assert_eq!(deck.counts().side, None, "an absent section is not 0 cards");
    }

    #[test]
    fn a_missing_date_or_category_stays_missing() {
        let mut entry = row(1, "Toon", "", "", &[100], &[], &[]);
        entry["deck_description"] = json!("<p>Tournament: Some Local</p>");
        entry["tournamentPlayerName"] = Value::Null;
        entry["tournamentPlacement"] = Value::Null;
        let deck = normalize_row(&entry, "2026-11-27T15:00:00Z").unwrap();
        assert_eq!(deck.event_date, None);
        assert_eq!(deck.date_source, None);
        assert_eq!(deck.format, None);
        assert_eq!(deck.format_source, None);
        assert_eq!(deck.placement, None);
        assert_eq!(deck.placement_rank, None);
        assert_eq!(deck.player, None);
    }

    #[test]
    fn an_invalid_passcode_rejects_the_row_and_empty_is_not_absent() {
        let mut bad = row(1, "Toon", "", "", &[0], &[], &[]);
        bad["main_deck"] = json!("[\"0\"]");
        assert!(normalize_row(&bad, "now").is_err());
        let empty = normalize_row(&row(2, "Toon", "", "", &[], &[], &[]), "now").unwrap();
        assert_eq!(empty.sections.main.state, SectionState::Empty);
        assert_eq!(empty.counts().main, Some(0));
    }

    #[test]
    fn search_matches_locally_bounds_the_window_and_reports_coverage() {
        let rows = vec![
            row(3, "Tri-Brigade Toon", "September 27th 2026", "Top 8", &[100], &[], &[]),
            row(2, "Saskatoon", "September 26th 2026", "Winner", &[101], &[], &[]),
            row(1, "Toon Kingdom", "September 25th 2026", "Top 16", &[102], &[], &[]),
        ];
        let body = page(&rows);
        let mut served = false;
        let out = run_search(
            |_| {
                if served {
                    Ok("[]".into())
                } else {
                    served = true;
                    Ok(body.clone())
                }
            },
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        let summary = &out["summary"];
        assert_eq!(summary["source"], "live");
        assert_eq!(summary["returned"], 2, "Tri-Brigade Toon and Toon Kingdom");
        assert_eq!(summary["matched"], 2);
        assert_eq!(summary["excluded"]["name_mismatch"], 1);
        assert_eq!(summary["pages_scanned"], 2);
        assert_eq!(summary["rows_seen"], 3);
        assert_eq!(summary["complete"], true);
        assert_eq!(summary["truncated"], false);
        assert_eq!(summary["oldest_event_date"], "2026-09-25");
        assert_eq!(summary["records"][0]["id"], "ygoprodeck:3");
        assert_eq!(summary["records"][1]["id"], "ygoprodeck:1");
        assert_eq!(summary["records"][0]["counts"]["side"], Value::Null);
        assert_eq!(out["block"], Value::Null);
        assert_eq!(out["ref"]["records"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn an_empty_page_is_an_empty_window_not_an_error() {
        let out = run_search(
            |_| Ok("[]".into()),
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(out["summary"]["returned"], 0);
        assert_eq!(out["summary"]["complete"], true);
        assert!(out["summary"]["note"].as_str().unwrap().contains("no list"));
    }

    #[test]
    fn provider_failures_are_distinct_and_never_fall_back() {
        let error = run_search(
            |_| Err("YGOPRODeck is limiting or blocking tournament lookups (HTTP 429); retry in 30 seconds".into()),
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap_err();
        assert!(error.contains("retry in 30 seconds"), "{error}");
    }

    #[test]
    fn no_rank_ceiling_keeps_top_16_and_range_filters_count_unknown_dates() {
        let mut undated = row(9, "Toon A", "", "Top 8", &[100], &[], &[]);
        undated["deck_description"] = json!("<p>Tournament: Somewhere</p>");
        let body = page(&[
            row(2, "Toon B", "September 26th 2026", "Top 16", &[101], &[], &[]),
            row(1, "Toon C", "September 25th 2026", "Winner", &[102], &[], &[]),
            undated,
        ]);
        let out = run_search(
            |_| Ok(body.clone()),
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(out["summary"]["returned"], 3, "no silent Top 8 ceiling");

        let mut ranged = query("Toon");
        ranged.from = Some("2026-09-26".into());
        let ranged = run_search(
            |_| Ok(body.clone()),
            &ranged,
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(ranged["summary"]["returned"], 1);
        assert_eq!(ranged["summary"]["excluded"]["date_unknown"], 1);
        assert_eq!(ranged["summary"]["excluded"]["date_out_of_range"], 1);

        let mut top8 = query("Toon");
        top8.rank_max = Some(8);
        let top8 = run_search(
            |_| Ok(body.clone()),
            &top8,
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(top8["summary"]["returned"], 2, "Top 8 and Winner; Top 16 is dropped");
        assert_eq!(top8["summary"]["excluded"]["placement_above_max"], 1);
    }

    #[test]
    fn a_format_filter_is_local_and_unknown_is_not_tcg() {
        let body = page(&[
            row(1, "Toon A", "September 26th 2026", "Top 8", &[100], &[], &[]),
            row(2, "Toon B", "September 26th 2026", "Top 8", &[101], &[], &[]),
        ]);
        let mut tcg = query("Toon");
        tcg.format = Some(Format::Tcg);
        let out = run_search(
            |_| Ok(body.clone()),
            &tcg,
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(out["summary"]["returned"], 2);
        // Strip the category line from one row: it must be excluded as unknown, never TCG.
        let mut unknown = row(3, "Toon C", "September 26th 2026", "Top 8", &[103], &[], &[]);
        unknown["deck_description"] = json!("<p>Tournament: Rende</p><p>Placement: Top 8</p>");
        let body = page(&[
            row(1, "Toon A", "September 26th 2026", "Top 8", &[100], &[], &[]),
            unknown,
        ]);
        let out = run_search(
            |_| Ok(body.clone()),
            &tcg,
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(out["summary"]["returned"], 1);
        assert_eq!(out["summary"]["excluded"]["format_unknown"], 1);
        assert_eq!(out["summary"]["by_format"]["unknown"], 1);
    }

    #[test]
    fn the_second_page_is_deduped_and_a_short_page_ends_the_window() {
        let first = page(&[
            row(2, "Toon A", "September 26th 2026", "Top 8", &[100], &[], &[]),
            row(1, "Toon B", "September 25th 2026", "Top 8", &[101], &[], &[]),
        ]);
        let second = page(&[row(2, "Toon A", "September 26th 2026", "Top 8", &[100], &[], &[])]);
        let mut pages = vec![first, second].into_iter();
        let out = run_search(
            |_| pages.next().ok_or_else(|| "no more pages".to_string()),
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancel(),
        )
        .unwrap();
        assert_eq!(out["summary"]["returned"], 2);
        assert_eq!(out["summary"]["excluded"]["duplicates"], 1);
        assert_eq!(out["summary"]["pages_scanned"], 2);
        assert_eq!(out["summary"]["complete"], true);
    }

    #[test]
    fn a_cancelled_search_does_not_fetch() {
        let cancelled = AtomicBool::new(true);
        let error = run_search(
            |_| panic!("must not fetch"),
            &query("Toon"),
            Some("Toon"),
            &[CATEGORY_TCG],
            &cancelled,
        )
        .unwrap_err();
        assert_eq!(error, "stopped");
    }

    const DETAIL: &str = r#"<!doctype html><html><head>
<link rel="canonical" href="https://ygoprodeck.com/deck/tri-brigade-toon-746747">
<script>
var deckid = 746747;
var deckname = "Tri-Brigade Toon";
var maindeckjs = ["100","100","200"];
var extradeckjs = ["300"];
var sidedeckjs = [];
</script></head><body></body></html>"#;

    #[test]
    fn show_parses_the_numeric_page_and_checks_its_own_id() {
        let deck = run_show(|_| Ok(DETAIL.to_string()), "ygoprodeck:746747", &cancel()).unwrap();
        assert_eq!(deck.id, "ygoprodeck:746747");
        assert_eq!(deck.name, "Tri-Brigade Toon");
        assert_eq!(deck.url, "https://ygoprodeck.com/deck/tri-brigade-toon-746747");
        assert_eq!(deck.sections.main.cards, vec![(100, 2), (200, 1)]);
        assert_eq!(deck.sections.extra.cards, vec![(300, 1)]);
        assert_eq!(deck.sections.side.state, SectionState::Empty);
        assert_eq!(deck.list_sha256, list_sha256(&deck.sections));
        assert_eq!(deck.event, None, "the detail page adds no invented metadata");
    }

    #[test]
    fn show_refuses_a_page_for_a_different_deck() {
        let error = run_show(|_| Ok(DETAIL.to_string()), "ygoprodeck:1", &cancel()).unwrap_err();
        assert!(error.contains("identifies deck 746747"), "{error}");
        let no_canonical = DETAIL.replace("canonical", "something");
        let error =
            run_show(|_| Ok(no_canonical.clone()), "ygoprodeck:746747", &cancel()).unwrap_err();
        assert!(error.contains("canonical"), "{error}");
    }

    #[test]
    fn show_result_names_every_row_and_carries_the_list_hash() {
        let deck = run_show(|_| Ok(DETAIL.to_string()), "746747", &cancel()).unwrap();
        let names = BTreeMap::from([(100, "Toon Card".to_string()), (300, "Extra Card".to_string())]);
        let out = show_result(&deck, &names);
        assert_eq!(out["summary"]["source"], "live");
        assert_eq!(out["summary"]["record"]["id"], "ygoprodeck:746747");
        assert_eq!(out["summary"]["record"]["list_sha256"], deck.list_sha256);
        assert_eq!(out["summary"]["sections"]["main"]["cards"][0]["name"], "Toon Card");
        assert_eq!(
            out["summary"]["sections"]["main"]["cards"][1]["name"],
            Value::Null,
            "an unresolved passcode is named as missing, not guessed"
        );
        assert_eq!(out["summary"]["unresolved"], json!([200]));
        assert_eq!(out["ref"]["records"], json!(["ygoprodeck:746747"]));
        // The card's block: same rows, the provenance, and the hash the Save action pins; never a second list.
        let block = &out["block"];
        assert_eq!(block["kind"], "tournament_deck");
        assert_eq!(block["list_id"], "ygoprodeck:746747");
        assert_eq!(block["list_sha256"], deck.list_sha256);
        assert_eq!(block["name"], "Tri-Brigade Toon");
        assert_eq!(block["url"], deck.url);
        assert_eq!(block["sections"]["main"][0], json!({"code": 100, "name": "Toon Card", "n": 2}));
        assert_eq!(
            block["sections"]["main"][1]["name"],
            Value::Null,
            "an unnamed passcode keeps its row, never a guessed name"
        );
        assert_eq!(block["sections"]["extra"].as_array().map(Vec::len), Some(1));
        assert_eq!(block["sections"]["side"], json!([]));
        assert_eq!(block["event"], Value::Null);
    }

    #[test]
    fn ids_and_urls_are_fixed_and_validated() {
        assert_eq!(parse_id("ygoprodeck:746747").unwrap(), "746747");
        assert_eq!(parse_id("live:ygoprodeck:746747").unwrap(), "746747");
        assert_eq!(parse_id("746747").unwrap(), "746747");
        for bad in ["", "catalog:1", "ygoprodeck:", "ygoprodeck:abc", "../746747", "https://x"] {
            assert!(parse_id(bad).is_err(), "{bad}");
        }
        assert_eq!(
            search_url(CATEGORY_TCG, Some("Tri-Brigade Toon"), 20),
            "https://ygoprodeck.com/api/decks/getDecks.php?format=Tournament%20Meta%20Decks&name=Tri-Brigade%20Toon&offset=20"
        );
        assert!(canonical_deck_url("https://example.com/deck/x-1", "1").is_err());
        assert!(canonical_deck_url("https://ygoprodeck.com/deck/x-2", "1").is_err());
        assert!(canonical_deck_url("https://ygoprodeck.com/deck/x-1?next=2", "1").is_err());
    }

    #[test]
    fn rfc3339_is_utc_and_stable() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    }
}
