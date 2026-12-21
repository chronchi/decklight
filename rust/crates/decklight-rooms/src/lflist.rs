//! Banlists: EDOPro's lflist parser and hash, plus the deck check a known list can make (§6.7).
//!
//! The hash is a direct port of `DeckManager::LoadLFListSingle` (`gframe/deck_manager.cpp:35-87`): seed
//! `0x7dfcee6a` at each `!name`, then per entry XOR
//! `((code << 18) | (code >> 14)) ^ ((code << (27 + count)) | (code >> (5 - count)))`, skipping empty and `#`
//! lines, `$whitelist` only setting a flag, and a line without a space skipped. EDOPro's shifts are defined for
//! `count` in `-26..=4` and undefined outside; [`parse_lflist`] refuses such a count instead of hashing it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use std::fmt;

/// EDOPro's lflist seed (`deck_manager.cpp:57`).
pub const LFLIST_SEED: u32 = 0x7dfc_ee6a;

/// No EDOPro lflist entry uses a count outside this range (`deck_manager.cpp:63-85`).
pub const MIN_COUNT: i64 = -26;
pub const MAX_COUNT: i64 = 4;

/// One banlist: the `!name` line, its hash, the whitelist flag and `code -> allowed copies`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Banlist {
    pub id: Option<&'static str>,
    pub name: String,
    pub hash: u32,
    pub whitelist: bool,
    pub content: BTreeMap<u32, i32>,
}

impl Banlist {
    pub(crate) fn empty() -> Self {
        Self {
            id: None,
            name: String::new(),
            hash: 0,
            whitelist: false,
            content: BTreeMap::new(),
        }
    }

    /// Look up the printed code first. Whitelists only fall back to nearby artwork passcodes.
    pub fn limit(&self, code: u32, meta: &CardMetadata) -> Option<i32> {
        let alias = family(code, meta);
        self.content.get(&code).copied().or_else(|| {
            if !self.whitelist || alias.wrapping_sub(code) < 10 || code.wrapping_sub(alias) < 10 {
                self.content.get(&alias).copied()
            } else {
                None
            }
        }).or_else(|| (!self.whitelist).then_some(3))
    }

    /// Check each printed code in its first main/extra/side appearance, with its total family count.
    pub fn problems(&self, deck: &Deck, meta: &CardMetadata) -> Vec<DeckViolation> {
        let mut counts = BTreeMap::<u32, i32>::new();
        for code in deck.codes() {
            *counts.entry(family(code, meta)).or_default() += 1;
        }
        let mut seen = BTreeSet::new();
        deck.codes().filter(|code| seen.insert(*code)).filter_map(|code| {
            let family = family(code, meta);
            let copies = counts[&family];
            let limit = if copies > 3 { Some(3) } else { self.limit(code, meta) };
            if limit.is_none_or(|limit| copies > limit) {
                Some(DeckViolation { code, family, copies, limit })
            } else {
                None
            }
        }).collect()
    }

    pub fn violation(&self, deck: &Deck, meta: &CardMetadata) -> Option<DeckViolation> {
        self.problems(deck, meta).into_iter().next()
    }
}

pub const SHIPPED_LISTS: [(&str, &str); 8] = [
    ("tcg", "0TCG.lflist.conf"),
    ("ocg", "OCG.lflist.conf"),
    ("goat", "GOAT.lflist.conf"),
    ("traditional", "Traditional.lflist.conf"),
    ("world", "World.lflist.conf"),
    ("speed", "Speed.lflist.conf"),
    ("rush", "Rush.lflist.conf"),
    ("rush-prerelease", "Rush-Prerelease.lflist.conf"),
];

#[derive(Clone, Debug, Default)]
pub struct CardMeta {
    pub alias: u32,
    pub skill: bool,
    pub name: Option<String>,
}

pub type CardMetadata = BTreeMap<u32, CardMeta>;

fn family(code: u32, meta: &CardMetadata) -> u32 {
    meta.get(&code).map(|m| m.alias).filter(|alias| *alias != 0).unwrap_or(code)
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct DeckViolation {
    pub code: u32,
    pub family: u32,
    pub copies: i32,
    /// `None` on a whitelist the code is absent from.
    pub limit: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq, Serialize)]
pub struct ProblemCounts {
    pub over: usize,
    pub absent: usize,
    pub forbidden: usize,
}

impl ProblemCounts {
    pub fn new(problems: &[DeckViolation], meta: &CardMetadata) -> Self {
        let distinct = |include: fn(&DeckViolation) -> bool| {
            problems.iter().filter(|p| include(p)).map(|p| {
                let name = meta.get(&p.code).and_then(|m| m.name.as_deref());
                name.map_or(Err(p.family), Ok)
            }).collect::<BTreeSet<_>>().len()
        };
        Self {
            over: distinct(|_| true),
            absent: distinct(|p| p.limit.is_none()),
            forbidden: distinct(|p| p.limit == Some(0)),
        }
    }
}

/// The submitted piles, with printed passcodes preserved.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Deck {
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub side: Vec<u32>,
}

/// A deck section outside the room's own sizes (`RawRoom::{main,extra,side}_{min,max}`).
#[derive(Clone, Debug, Deserialize, PartialEq, Eq, Serialize)]
pub struct DeckSizeViolation {
    pub section: String,
    pub count: usize,
    pub min: u16,
    pub max: u16,
}

impl Deck {
    pub fn codes(&self) -> impl Iterator<Item = u32> + '_ {
        self.main.iter().chain(&self.extra).chain(&self.side).copied()
    }

    pub fn size_violation(
        &self,
        [(main_min, main_max), (extra_min, extra_max), (side_min, side_max)]: [(u16, u16); 3],
        meta: &CardMetadata,
    ) -> Option<DeckSizeViolation> {
        let main_count = self.main.iter().filter(|code| !meta.get(code).is_some_and(|m| m.skill)).count();
        let checks = [
            ("main", main_count, main_min, main_max),
            ("extra", self.extra.len(), extra_min, extra_max),
            ("side", self.side.len(), side_min, side_max),
        ];
        for (section, count, min, max) in checks {
            if count < min as usize || count > max as usize {
                return Some(DeckSizeViolation {
                    section: section.into(),
                    count,
                    min,
                    max,
                });
            }
        }
        None
    }
}

/// A file the parser refused, with the 1-based line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LflistError {
    pub line: usize,
    pub reason: String,
}

impl fmt::Display for LflistError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.reason)
    }
}

impl std::error::Error for LflistError {}

/// Parse every list in an EDOPro `.conf` file, refusing a count outside `-26..=4`.
pub fn parse_lflist(text: &str) -> Result<Vec<Banlist>, LflistError> {
    parse_impl(text, true)
}

/// EDOPro's hash of the first list in `text`, exactly as `LoadLFListSingle` computes it.
///
/// A file whose first list has no entries hashes to `0`. Entries with a count outside `-26..=4` are skipped
/// here (the shifts are undefined there); callers that must not lose an entry validate with [`parse_lflist`]
/// first. Every shipped list is valid, so the two agree.
pub fn lflist_hash(text: &str) -> u32 {
    parse_impl(text, false)
        .ok()
        .and_then(|lists| lists.first().map(|list| list.hash))
        .unwrap_or(0)
}

fn without_cr(line: &str) -> &str {
    match line.find('\r') {
        Some(pos) => &line[..pos],
        None => line,
    }
}

fn parse_impl(text: &str, refuse_bad_count: bool) -> Result<Vec<Banlist>, LflistError> {
    let mut lists = Vec::new();
    let mut current = Banlist::empty();
    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        let line = without_cr(raw);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('!') {
            if current.hash != 0 {
                lists.push(std::mem::replace(&mut current, Banlist::empty()));
            }
            current.name = name.to_string();
            current.hash = LFLIST_SEED;
            current.whitelist = false;
            current.content.clear();
            continue;
        }
        if line.starts_with("$whitelist") {
            current.whitelist = true;
            continue;
        }
        if current.hash == 0 {
            continue;
        }
        let Some(space) = line.find(' ') else {
            continue;
        };
        let after = &line[space + 1..];
        let count_end = after
            .find(|c: char| !(c.is_ascii_digit() || c == '-'))
            .unwrap_or(after.len());
        let count_text = &after[..count_end];
        // EDOPro catches a `stoul`/`stol` throw and skips the line; mirror that for unparseable tokens.
        let Ok(code64) = line[..space].parse::<u64>() else {
            continue;
        };
        let Ok(count64) = count_text.parse::<i64>() else {
            continue;
        };
        let code = code64 as u32;
        if code == 0 {
            continue;
        }
        if !(MIN_COUNT..=MAX_COUNT).contains(&count64) {
            if refuse_bad_count {
                return Err(LflistError {
                    line: line_no,
                    reason: format!(
                        "count {count64} outside EDOPro's shift range {MIN_COUNT}..={MAX_COUNT}"
                    ),
                });
            }
            continue;
        }
        let count = count64 as i32;
        let left = code.wrapping_shl(18) | (code >> 14);
        let right = code.wrapping_shl((27 + count) as u32) | (code >> ((5 - count) as u32));
        current.hash ^= left ^ right;
        current.content.insert(code, count);
    }
    if current.hash != 0 {
        lists.push(current);
    }
    Ok(lists)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_names_whitelist_and_comments() {
        let text = "# comment\r\n!my list\r\n$whitelist\r\n100 1 --one\r\n\r\n200 0\r\n";
        let lists = parse_lflist(text).unwrap();
        assert_eq!(lists.len(), 1);
        assert_eq!(lists[0].name, "my list");
        assert!(lists[0].whitelist);
        assert_eq!(lists[0].content.get(&100), Some(&1));
        assert_eq!(lists[0].content.get(&200), Some(&0));
    }

    #[test]
    fn several_lists_and_lines_without_a_space() {
        let text = "!a\n100 1\n!b\nno-space-here\n200 2\n";
        let lists = parse_lflist(text).unwrap();
        assert_eq!(lists.len(), 2);
        assert_eq!(lists[0].name, "a");
        assert_eq!(lists[1].name, "b");
        assert_eq!(lists[1].content.len(), 1);
    }

    #[test]
    fn count_four_is_hashed_like_edopro() {
        // Independent Python port of deck_manager.cpp:80, for code 10000000 and count 4:
        // ((code<<18)|(code>>14)) ^ ((code<<31)|(code>>1)) XORed onto the seed.
        assert_eq!(lflist_hash("!four\n10000000 4\n"), 665_888_584);
    }

    #[test]
    fn counts_outside_the_shift_range_are_refused() {
        let err = parse_lflist("!x\n10000000 5\n").unwrap_err();
        assert!(err.reason.contains("outside"), "{}", err.reason);
        assert!(parse_lflist("!x\n10000000 -27\n").is_err());
        assert!(parse_lflist("!x\n10000000 -26\n").is_ok());
        assert_eq!(lflist_hash("!x\n10000000 -26\n"), 651_018_504);
    }

    #[test]
    fn known_list_limits_and_whitelist() {
        let limited = Banlist {
            id: None,
            name: "l".into(),
            hash: 1,
            whitelist: false,
            content: BTreeMap::from([(1, 1), (2, 0)]),
        };
        let deck = |main: &[u32]| Deck {
            main: main.to_vec(),
            ..Deck::default()
        };
        assert!(limited.violation(&deck(&[1]), &CardMetadata::new()).is_none());
        assert_eq!(
            limited.violation(&deck(&[1, 1]), &CardMetadata::new()).unwrap().limit,
            Some(1)
        );
        assert_eq!(limited.violation(&deck(&[2]), &CardMetadata::new()).unwrap().limit, Some(0));
        // Four copies are over the hard three-copy cap even where the list is silent.
        assert_eq!(
            limited.violation(&deck(&[9, 9, 9, 9]), &CardMetadata::new()).unwrap().limit,
            Some(3)
        );
        let whitelist = Banlist {
            id: None,
            name: "w".into(),
            hash: 2,
            whitelist: true,
            content: BTreeMap::from([(5, 3)]),
        };
        assert!(whitelist.violation(&deck(&[5]), &CardMetadata::new()).is_none());
        assert_eq!(whitelist.violation(&deck(&[6]), &CardMetadata::new()).unwrap().limit, None);
    }
}
