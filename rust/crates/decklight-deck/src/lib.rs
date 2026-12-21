//! Engine-free deck type, `.ydk`/`ydke://` encoding and the pure structural legality rules.
//!
//! This crate is the single home of the pieces the Decks editor, the web server and the offline
//! `decklight` CLI share.  It deliberately depends on no duel engine, card database or network:
//! `serde`, `serde_json`, `base64` and `chrono` are all it needs (the saved-deck store in
//! [`store`] uses the clock for `updated` and SHA-256 for operation fingerprints).
//! `decklight-server::userdecks` re-exports every public item here, so the server's import paths
//! and behaviour are unchanged.
//!
//! Two YDK readers share one implementation:
//!
//! - [`parse_ydk`] is the tolerant editor reader: it accepts `ydke://`, keeps every line it cannot
//!   use in [`ParsedYdk::unknown_lines`] and never fails;
//! - [`parse_ydk_strict`] is the canonical reader used by the catalogue export verifier and deck
//!   drafts: `ydke://`, zero codes and non-numeric lines are errors, and a section without a
//!   marker is `absent` unless it holds implicit pre-marker Main entries under the editor rule.
//!
//! Both readers report section presence ([`SectionPresence`]) with the catalogue's three states:
//! present, empty (a marker with no cards) and absent (no marker).  A `.ydk` file cannot carry
//! the absent state on export, which the catalogue reports as a lossy section.

use std::fmt;

use serde::{Deserialize, Serialize};

pub mod store;

pub const SECTIONS: [&str; 3] = ["main", "extra", "side"];

/// Whether a source carried a deck section.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SectionState {
    Present,
    Empty,
    Absent,
}

impl SectionState {
    pub fn as_str(self) -> &'static str {
        match self {
            SectionState::Present => "present",
            SectionState::Empty => "empty",
            SectionState::Absent => "absent",
        }
    }
}

/// Presence of the three sections in one source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionPresence {
    pub main: SectionState,
    pub extra: SectionState,
    pub side: SectionState,
}

impl Default for SectionPresence {
    fn default() -> Self {
        Self {
            main: SectionState::Absent,
            extra: SectionState::Absent,
            side: SectionState::Absent,
        }
    }
}

impl SectionPresence {
    pub fn get(&self, name: &str) -> Option<SectionState> {
        match name {
            "main" => Some(self.main),
            "extra" => Some(self.extra),
            "side" => Some(self.side),
            _ => None,
        }
    }

    pub fn states(&self) -> [SectionState; 3] {
        [self.main, self.extra, self.side]
    }

    fn from_markers(seen: [bool; 3], counts: [usize; 3]) -> Self {
        let state = |marker: bool, cards: usize| {
            if cards > 0 {
                SectionState::Present
            } else if marker {
                SectionState::Empty
            } else {
                SectionState::Absent
            }
        };
        Self {
            main: state(seen[0], counts[0]),
            extra: state(seen[1], counts[1]),
            side: state(seen[2], counts[2]),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Deck {
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub side: Vec<u32>,
}

impl Deck {
    pub fn total(&self) -> usize {
        self.main.len() + self.extra.len() + self.side.len()
    }
}

/// The tolerant editor parse plus the presence information the catalogue and drafts need.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedYdk {
    pub deck: Deck,
    pub presence: SectionPresence,
    pub name: Option<String>,
    pub unknown_lines: Vec<String>,
    pub comments: Vec<String>,
}

/// A strict YDK parse failure, naming the line when there is one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YdkError {
    pub line: Option<usize>,
    pub message: String,
}

impl YdkError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            line: Some(line),
            message: message.into(),
        }
    }

    fn plain(message: impl Into<String>) -> Self {
        Self {
            line: None,
            message: message.into(),
        }
    }
}

impl fmt::Display for YdkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "line {line}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for YdkError {}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    use base64::Engine as _;
    let mut s = text.replace('-', "+").replace('_', "/");
    while s.len() % 4 != 0 {
        s.push('=');
    }
    base64::engine::general_purpose::STANDARD.decode(s).ok()
}

fn encode_base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn decode_ydke(body: &str) -> ParsedYdk {
    let mut out = ParsedYdk::default();
    let parts: Vec<&str> = body.split('!').collect();
    let sections = [&mut out.deck.main, &mut out.deck.extra, &mut out.deck.side];
    for (i, section) in sections.into_iter().enumerate() {
        let Some(part) = parts.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(bytes) = decode_base64(part) else {
            out.unknown_lines.push(part.to_string());
            continue;
        };
        for chunk in bytes.chunks_exact(4) {
            section.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        if bytes.len() % 4 != 0 {
            out.unknown_lines.push(part.to_string());
        }
    }
    for part in parts.iter().skip(3) {
        if !part.trim().is_empty() {
            out.unknown_lines.push(part.trim().to_string());
        }
    }
    // A `ydke://` link always carries its three sections; an empty segment is an empty section,
    // never an absent one.
    let state = |codes: usize| {
        if codes > 0 {
            SectionState::Present
        } else {
            SectionState::Empty
        }
    };
    out.presence = SectionPresence {
        main: state(out.deck.main.len()),
        extra: state(out.deck.extra.len()),
        side: state(out.deck.side.len()),
    };
    out
}

fn keep_name(out: &mut ParsedYdk, line: &str) {
    if let Some(rest) = line.strip_prefix('#')
        && let Some((key, value)) = rest.trim_start().split_once(char::is_whitespace)
        && key.eq_ignore_ascii_case("name")
    {
        let value = value.trim();
        if !value.is_empty() {
            out.name = Some(value.to_string());
        }
    }
}

/// Parse `.ydk` text, or a `ydke://` URL, keeping every line that is not a section, comment or
/// positive code.  This is the editor's tolerant reader and it never fails.
pub fn parse_ydk(text: &str) -> ParsedYdk {
    let trimmed = text.trim();
    if let Some(body) = trimmed.strip_prefix("ydke://") {
        return decode_ydke(body);
    }
    let mut out = ParsedYdk::default();
    let mut current = 0usize;
    let mut seen = [false; 3];
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "#main" => {
                current = 0;
                seen[0] = true;
                continue;
            }
            "#extra" => {
                current = 1;
                seen[1] = true;
                continue;
            }
            "!side" => {
                current = 2;
                seen[2] = true;
                continue;
            }
            _ => {}
        }
        if line.starts_with('#') || line.starts_with('!') {
            keep_name(&mut out, line);
            out.comments.push(line.to_string());
            continue;
        }
        if let Ok(code) = line.parse::<u64>()
            && code > 0
            && code <= u32::MAX as u64
        {
            let code = code as u32;
            match current {
                0 => out.deck.main.push(code),
                1 => out.deck.extra.push(code),
                _ => out.deck.side.push(code),
            }
            continue;
        }
        out.unknown_lines.push(line.to_string());
    }
    out.presence = SectionPresence::from_markers(
        seen,
        [out.deck.main.len(), out.deck.extra.len(), out.deck.side.len()],
    );
    out
}

/// Parse canonical `.ydk` text strictly.
///
/// `ydke://` links, zero codes and every non-numeric line are errors.  Comments and section
/// markers are accepted; codes before the first marker are implicit Main entries (the editor's
/// rule), and a section with no marker and no cards is `absent`.
pub fn parse_ydk_strict(text: &str) -> Result<ParsedYdk, YdkError> {
    let trimmed = text.trim();
    if trimmed.starts_with("ydke://") {
        return Err(YdkError::plain("ydke links are not canonical YDK"));
    }
    let mut out = ParsedYdk::default();
    let mut current = 0usize;
    let mut seen = [false; 3];
    for (index, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "#main" => {
                current = 0;
                seen[0] = true;
                continue;
            }
            "#extra" => {
                current = 1;
                seen[1] = true;
                continue;
            }
            "!side" => {
                current = 2;
                seen[2] = true;
                continue;
            }
            _ => {}
        }
        if line.starts_with('#') || line.starts_with('!') {
            keep_name(&mut out, line);
            out.comments.push(line.to_string());
            continue;
        }
        let code: u32 = line
            .parse()
            .map_err(|_| YdkError::at(index + 1, format!("not a passcode: {line:?}")))?;
        if code == 0 {
            return Err(YdkError::at(index + 1, "zero passcode"));
        }
        match current {
            0 => out.deck.main.push(code),
            1 => out.deck.extra.push(code),
            _ => out.deck.side.push(code),
        }
    }
    out.presence = SectionPresence::from_markers(
        seen,
        [out.deck.main.len(), out.deck.extra.len(), out.deck.side.len()],
    );
    Ok(out)
}

/// Canonical `.ydk` text: `#created by decklight`, `#main`, `#extra`, `!side`, in that order.
pub fn to_ydk(deck: &Deck) -> String {
    let mut out = String::from("#created by decklight\n#main\n");
    for code in &deck.main {
        out.push_str(&format!("{code}\n"));
    }
    out.push_str("#extra\n");
    for code in &deck.extra {
        out.push_str(&format!("{code}\n"));
    }
    out.push_str("!side\n");
    for code in &deck.side {
        out.push_str(&format!("{code}\n"));
    }
    out
}

pub fn to_ydke(deck: &Deck) -> String {
    fn section(codes: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(codes.len() * 4);
        for code in codes {
            bytes.extend_from_slice(&code.to_le_bytes());
        }
        encode_base64(&bytes)
    }
    format!(
        "ydke://{}!{}!{}!",
        section(&deck.main),
        section(&deck.extra),
        section(&deck.side)
    )
}

// ------------------------------------------------------------------ legality

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Banlist {
    #[serde(default)]
    pub forbidden: Vec<u32>,
    #[serde(default)]
    pub limited: Vec<u32>,
    #[serde(default)]
    pub semi: Vec<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Format {
    #[serde(default)]
    pub name: Option<String>,
    pub main: [usize; 2],
    pub extra: [usize; 2],
    pub side: [usize; 2],
    pub copies: usize,
    #[serde(default)]
    pub banlist: Option<Banlist>,
}

impl Default for Format {
    fn default() -> Self {
        Format {
            name: Some("Standard".to_string()),
            main: [40, 60],
            extra: [0, 15],
            side: [0, 15],
            copies: 3,
            banlist: None,
        }
    }
}

/// The typed arguments of a key (§1.1): a JSON object.
///
/// `Eq` is promised by hand because `serde_json::Value` only carries `PartialEq` (it can hold floats, which this map
/// never does: every argument here is a count, a passcode, a label word or a `kind` token).
#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct MsgArgs(pub serde_json::Value);

impl PartialEq for MsgArgs {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for MsgArgs {}

/// A legality problem: the English `text` (unchanged) plus the i18n Phase 0 pair (schema S46/S26) so the client
/// renders the sentence from `msg` + `args` instead of parsing the English. `args.card` is a card passcode (§1.5);
/// the English `text` keeps the card's name, which is data.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Problem {
    pub kind: &'static str,
    pub text: String,
    pub codes: Vec<u32>,
    pub msg: &'static str,
    pub args: MsgArgs,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Legality {
    pub ok: bool,
    pub problems: Vec<Problem>,
}

fn count_problem(label: &str, kind: &'static str, n: usize, range: [usize; 2]) -> Option<Problem> {
    let [minimum, maximum] = range;
    if n < minimum {
        Some(Problem {
            kind,
            text: format!("{label} {n}/{minimum} · {} more", minimum - n),
            codes: Vec::new(),
            msg: "server.deck_size.more",
            args: MsgArgs(serde_json::json!({"label": label, "n": n, "min": minimum, "k": minimum - n})),
        })
    } else if n > maximum {
        Some(Problem {
            kind,
            text: format!("{label} {n}/{maximum} · {} too many", n - maximum),
            codes: Vec::new(),
            msg: "server.deck_size.over",
            args: MsgArgs(serde_json::json!({"label": label, "n": n, "max": maximum, "k": n - maximum})),
        })
    } else {
        None
    }
}

/// The same rules and texts as `validate` in `web/lib/deck.js`. Copies count across main+extra+side by alias.
pub fn validate<F, G>(deck: &Deck, format: &Format, name_of: F, alias_of: G) -> Legality
where
    F: Fn(u32) -> String,
    G: Fn(u32) -> u32,
{
    let mut problems = Vec::new();
    for (label, kind, n, range) in [
        ("Main", "main_count", deck.main.len(), format.main),
        ("Extra", "extra_count", deck.extra.len(), format.extra),
        ("Side", "side_count", deck.side.len(), format.side),
    ] {
        if let Some(p) = count_problem(label, kind, n, range) {
            problems.push(p);
        }
    }

    // alias -> (copies, lowest code in the group, which is the name shown)
    let mut groups: std::collections::BTreeMap<u32, (usize, u32)> =
        std::collections::BTreeMap::new();
    for code in deck.main.iter().chain(&deck.extra).chain(&deck.side) {
        let alias = alias_of(*code);
        let group = groups.entry(alias).or_insert((0, *code));
        group.0 += 1;
        group.1 = group.1.min(*code);
    }
    let mut ordered: Vec<(usize, u32)> = groups.values().copied().collect();
    ordered.sort_by_key(|(_, code)| *code);
    for (count, code) in ordered {
        if count > format.copies {
            problems.push(Problem {
                kind: "copies",
                text: format!("{} copies max: {} ×{count}", format.copies, name_of(code)),
                codes: vec![code],
                msg: "server.deck_size.copies_max",
                args: MsgArgs(serde_json::json!({"copies": format.copies, "card": code, "n": count})),
            });
        }
    }

    if let Some(banlist) = &format.banlist {
        for &code in &banlist.forbidden {
            if groups
                .get(&alias_of(code))
                .is_some_and(|(count, _)| *count > 0)
            {
                problems.push(Problem {
                    kind: "banlist",
                    text: format!("Forbidden: {}", name_of(code)),
                    codes: vec![code],
                    msg: "server.deck_size.forbidden",
                    args: MsgArgs(serde_json::json!({"card": code})),
                });
            }
        }
        for &code in &banlist.limited {
            let used = groups.get(&alias_of(code)).map_or(0, |(count, _)| *count);
            if used > 1 {
                problems.push(Problem {
                    kind: "banlist",
                    text: format!("Limited (1): {} ×{used}", name_of(code)),
                    codes: vec![code],
                    msg: "server.deck_size.limited",
                    args: MsgArgs(serde_json::json!({"card": code, "n": used})),
                });
            }
        }
        for &code in &banlist.semi {
            let used = groups.get(&alias_of(code)).map_or(0, |(count, _)| *count);
            if used > 2 {
                problems.push(Problem {
                    kind: "banlist",
                    text: format!("Semi-limited (2): {} ×{used}", name_of(code)),
                    codes: vec![code],
                    msg: "server.deck_size.semi_limited",
                    args: MsgArgs(serde_json::json!({"card": code, "n": used})),
                });
            }
        }
    }

    Legality {
        ok: problems.is_empty(),
        problems,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::collections::BTreeMap;

    fn names_and_aliases(case: &Value) -> (BTreeMap<u32, String>, BTreeMap<u32, u32>) {
        let mut names = BTreeMap::new();
        if let Some(obj) = case.get("names").and_then(Value::as_object) {
            for (k, v) in obj {
                names.insert(k.parse().unwrap(), v.as_str().unwrap().to_string());
            }
        }
        let mut aliases = BTreeMap::new();
        if let Some(obj) = case.get("aliases").and_then(Value::as_object) {
            for (k, v) in obj {
                aliases.insert(k.parse().unwrap(), v.as_u64().unwrap() as u32);
            }
        }
        (names, aliases)
    }

    fn deck_from_value(v: &Value) -> Deck {
        let codes = |key: &str| -> Vec<u32> {
            v.get(key)
                .and_then(Value::as_array)
                .map(|arr| arr.iter().map(|n| n.as_u64().unwrap() as u32).collect())
                .unwrap_or_default()
        };
        Deck {
            main: codes("main"),
            extra: codes("extra"),
            side: codes("side"),
        }
    }

    #[test]
    fn shared_legality_vectors_match_js() {
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../../../../tests/data/deck_legality_cases.json")).unwrap();
        assert!(cases.len() >= 10);
        for case in &cases {
            let name = case["name"].as_str().unwrap();
            let deck = deck_from_value(&case["deck"]);
            let format: Format = serde_json::from_value(case["format"].clone()).unwrap();
            let (names, aliases) = names_and_aliases(case);
            let got = validate(
                &deck,
                &format,
                |code| names.get(&code).cloned().unwrap_or_else(|| code.to_string()),
                |code| aliases.get(&code).copied().unwrap_or(code),
            );
            let expect = &case["expect"];
            assert_eq!(got.ok, expect["ok"].as_bool().unwrap(), "{name}");
            let kinds: Vec<&str> = got.problems.iter().map(|p| p.kind).collect();
            let want_kinds: Vec<&str> = expect["kinds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(kinds, want_kinds, "{name}");
            let texts: Vec<&str> = got.problems.iter().map(|p| p.text.as_str()).collect();
            let want_texts: Vec<&str> = expect["texts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();
            assert_eq!(texts, want_texts, "{name}");
        }
    }

    #[test]
    fn tolerant_parser_keeps_unknown_lines() {
        let parsed = parse_ydk("#created by x\n#main\n000123\nabc\n0\n#extra\n789\n!side\n1\n");
        assert_eq!(
            parsed.deck,
            Deck {
                main: vec![123],
                extra: vec![789],
                side: vec![1]
            }
        );
        assert_eq!(
            parsed.unknown_lines,
            vec!["abc".to_string(), "0".to_string()]
        );
        assert_eq!(parsed.presence.main, SectionState::Present);
        assert_eq!(parsed.presence.extra, SectionState::Present);
        assert_eq!(parsed.presence.side, SectionState::Present);
    }

    #[test]
    fn presence_distinguishes_present_empty_and_absent() {
        let parsed = parse_ydk("#main\n1\n#extra\n!side\n");
        assert_eq!(parsed.presence.main, SectionState::Present);
        assert_eq!(parsed.presence.extra, SectionState::Empty);
        assert_eq!(parsed.presence.side, SectionState::Empty);

        let parsed = parse_ydk("#extra\n1\n");
        assert_eq!(parsed.presence.main, SectionState::Absent);
        assert_eq!(parsed.presence.extra, SectionState::Present);
        assert_eq!(parsed.presence.side, SectionState::Absent);

        let parsed = parse_ydk("#created by decklight\n#main\n#extra\n!side\n");
        assert_eq!(parsed.presence.main, SectionState::Empty);
        assert_eq!(parsed.presence.extra, SectionState::Empty);
        assert_eq!(parsed.presence.side, SectionState::Empty);

        assert_eq!(parse_ydk("").presence, SectionPresence::default());
    }

    #[test]
    fn implicit_pre_marker_codes_are_main_and_present() {
        let parsed = parse_ydk("123\n456\n#extra\n789\n");
        assert_eq!(parsed.deck.main, vec![123, 456]);
        assert_eq!(parsed.deck.extra, vec![789]);
        assert_eq!(parsed.presence.main, SectionState::Present);
        assert_eq!(parsed.presence.extra, SectionState::Present);
        assert_eq!(parsed.presence.side, SectionState::Absent);

        let strict = parse_ydk_strict("123\n#extra\n789\n").unwrap();
        assert_eq!(strict.deck.main, vec![123]);
        assert_eq!(strict.presence.main, SectionState::Present);
        assert_eq!(strict.presence.side, SectionState::Absent);
    }

    #[test]
    fn strict_parser_rejects_invalid_lines() {
        assert!(parse_ydk_strict("ydke://AAAA!").is_err());
        assert!(parse_ydk_strict("#main\n0\n").unwrap_err().to_string().contains("zero"));
        assert!(parse_ydk_strict("#main\nabc\n").unwrap_err().to_string().contains("line 2"));
        assert!(parse_ydk_strict("#main\n-1\n").is_err());
        assert!(parse_ydk_strict("#main\n4294967296\n").is_err());
    }

    #[test]
    fn ydke_round_trip() {
        let deck = Deck {
            main: vec![1, 0x0102_0304],
            extra: vec![100],
            side: Vec::new(),
        };
        let url = to_ydke(&deck);
        assert!(url.starts_with("ydke://"));
        let parsed = parse_ydk(&url);
        assert_eq!(parsed.deck, deck);
        assert_eq!(parsed.presence.main, SectionState::Present);
        assert_eq!(parsed.presence.side, SectionState::Empty);
    }

    #[test]
    fn canonical_ydk_round_trips_cards() {
        let deck = Deck {
            main: vec![3, 1, 3],
            extra: vec![10],
            side: Vec::new(),
        };
        let text = to_ydk(&deck);
        assert_eq!(text, "#created by decklight\n#main\n3\n1\n3\n#extra\n10\n!side\n");
        let parsed = parse_ydk_strict(&text).unwrap();
        assert_eq!(parsed.deck, deck);
        assert_eq!(parsed.presence.side, SectionState::Empty);
    }
}
