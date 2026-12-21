//! `/api/getrooms` parsing (§6.2).
//!
//! The EDOPro kind's list is Multirole's JSON (`Multirole/src/Multirole/Endpoint/LobbyListing.cpp:90-135`);
//! EDOPro reads it at `gframe/server_lobby.cpp:183-249`. Types are the ones measured live (§6.2 U2):
//! `istart` is a string, `roomid` a number, `needpass`/`no_check`/`no_shuffle` booleans, `duel_flag` a u64,
//! `users[]` entries `{pos, name}`.
//!
//! One bad room must not hide the rest (§6.2 U2, ux6): the body is decoded as JSON structure only, each room is
//! isolated as raw JSON ([`serde_json::value::RawValue`]) and typed separately, and a room that cannot be read is
//! skipped and counted ([`ParsedRooms::skipped`]). Only a body that is not JSON or has no `rooms` array is a list
//! error. Strings are decoded lossily (invalid UTF-8 → U+FFFD) and a lone `\uD800-\uDFFF` escape is repaired to
//! U+FFFD first, because EDOPro writes fixed-length name buffers that can cut a surrogate pair in half.
//!
//! An empty body is an error: Multirole answers with zero bytes and EOF before its first serialization,
//! which the fetch layer classifies as the retryable "no rooms yet" case (§5.2). `{"rooms":[]}` is a real,
//! empty list and parses to an empty `Vec`.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::error::Category;
use serde_json::value::RawValue;

/// The largest body [`parse_getrooms`] accepts. The fetch layer caps reads at 2 MB (§6.2); this is the
/// parser's own backstop for callers that hand it bytes from anywhere.
pub const MAX_BODY_BYTES: usize = 3 * 1024 * 1024;

/// A room as the server sent it, with every field of the EDOPro list (`server_lobby.cpp:216-249`).
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct RawRoom {
    pub roomid: u32,
    #[serde(default)]
    pub roomname: String,
    #[serde(default)]
    pub roomnotes: String,
    pub needpass: bool,
    /// `"waiting"` or `"start"`; srvpro also sends `"Duel:2 Turn:5"`/`"Siding"` and is not this kind.
    pub istart: String,
    pub roommode: i32,
    pub team1: u32,
    pub team2: u32,
    pub best_of: u8,
    pub duel_flag: u64,
    pub forbidden_types: u32,
    pub extra_rules: u32,
    pub start_lp: u32,
    pub start_hand: u32,
    pub draw_count: u32,
    pub time_limit: u32,
    /// `DuelAllowedCards` (`deck_manager.h:32-38`): 0 OCG, 1 TCG, 2 OCG/TCG, 3 prerelease, 4 any.
    pub rule: u8,
    pub no_check: bool,
    pub no_shuffle: bool,
    pub banlist_hash: u32,
    pub main_min: u16,
    pub main_max: u16,
    pub extra_min: u16,
    pub extra_max: u16,
    pub side_min: u16,
    pub side_max: u16,
    pub users: Vec<RawUser>,
}

/// One `users[]` entry: the seat position and the player's display name.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct RawUser {
    pub pos: i32,
    pub name: String,
}

/// A body that parsed as a list, with the rooms it could and could not read.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParsedRooms {
    /// The rooms that decoded, in the server's order.
    pub rooms: Vec<RawRoom>,
    /// How many elements the server's `rooms` array held (`rooms.len() + skipped.len()`).
    pub listed: usize,
    /// The elements that could not be read, one entry per skipped room.
    pub skipped: Vec<SkippedRoom>,
}

impl ParsedRooms {
    pub fn unreadable(&self) -> usize {
        self.skipped.len()
    }

    /// The list was not empty and no room in it could be read.
    pub fn all_unreadable(&self) -> bool {
        self.listed > 0 && self.rooms.is_empty()
    }
}

/// One room that could not be read. Carries the index, a bounded field path and an error category only: never
/// the room's strings or a serde message, which can quote the offending value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkippedRoom {
    /// Zero-based index of the room in the server's `rooms` array.
    pub index: usize,
    /// The field path inside the room, e.g. `roomid` or `users[0].pos`.
    pub field: String,
    /// `data` (wrong type / out of range), `syntax`, `eof`, `io`, or `missing` for an absent required field.
    pub category: &'static str,
}

/// Why a body could not be read. The message names the fact and, for a field, its JSON path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub reason: String,
}

impl ParseError {
    fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for ParseError {}

#[derive(Deserialize)]
struct GetRoomsBody<'a> {
    #[serde(borrow)]
    rooms: Vec<&'a RawValue>,
}

/// Parse a `/api/getrooms` body.
///
/// Errors: a body over [`MAX_BODY_BYTES`], an empty body, or JSON that is not an object with a `rooms` array.
/// A room whose fields do not decode is skipped and counted, never a list error; unknown fields are tolerated.
pub fn parse_getrooms(body: &[u8]) -> Result<ParsedRooms, ParseError> {
    if body.len() > MAX_BODY_BYTES {
        return Err(ParseError::new(format!(
            "body is {} bytes, over the {} byte cap",
            body.len(),
            MAX_BODY_BYTES
        )));
    }
    if body.is_empty() {
        return Err(ParseError::new("empty body"));
    }
    let text = String::from_utf8_lossy(body);
    let repaired = repair_lone_surrogates(&text);
    let body: GetRoomsBody<'_> = serde_json::from_str(&repaired).map_err(|e| {
        ParseError::new(format!(
            "malformed JSON: {} at line {} column {}",
            category_name(&e),
            e.line(),
            e.column()
        ))
    })?;
    let mut parsed = ParsedRooms {
        rooms: Vec::with_capacity(body.rooms.len()),
        listed: body.rooms.len(),
        skipped: Vec::new(),
    };
    for (index, raw) in body.rooms.iter().enumerate() {
        match decode_room(raw.get()) {
            Ok(room) => parsed.rooms.push(room),
            Err((field, category)) => parsed.skipped.push(SkippedRoom {
                index,
                field,
                category,
            }),
        }
    }
    Ok(parsed)
}

fn category_name(error: &serde_json::Error) -> &'static str {
    match error.classify() {
        Category::Io => "io",
        Category::Syntax => "syntax",
        Category::Data => "data",
        Category::Eof => "eof",
    }
}

/// Decode one isolated room. `Err` is the field path and category, never a message (which can quote values).
fn decode_room(raw: &str) -> Result<RawRoom, (String, &'static str)> {
    let fields: BTreeMap<String, &RawValue> =
        serde_json::from_str(raw).map_err(|e| ("<room>".to_string(), category_name(&e)))?;
    Ok(RawRoom {
        roomid: typed(&fields, "roomid")?,
        roomname: text(&fields, "roomname")?,
        roomnotes: text(&fields, "roomnotes")?,
        needpass: typed(&fields, "needpass")?,
        istart: typed(&fields, "istart")?,
        roommode: typed(&fields, "roommode")?,
        team1: typed(&fields, "team1")?,
        team2: typed(&fields, "team2")?,
        best_of: typed(&fields, "best_of")?,
        duel_flag: typed(&fields, "duel_flag")?,
        forbidden_types: typed(&fields, "forbidden_types")?,
        extra_rules: typed(&fields, "extra_rules")?,
        start_lp: typed(&fields, "start_lp")?,
        start_hand: typed(&fields, "start_hand")?,
        draw_count: typed(&fields, "draw_count")?,
        time_limit: typed(&fields, "time_limit")?,
        rule: typed(&fields, "rule")?,
        no_check: typed(&fields, "no_check")?,
        no_shuffle: typed(&fields, "no_shuffle")?,
        banlist_hash: typed(&fields, "banlist_hash")?,
        main_min: typed(&fields, "main_min")?,
        main_max: typed(&fields, "main_max")?,
        extra_min: typed(&fields, "extra_min")?,
        extra_max: typed(&fields, "extra_max")?,
        side_min: typed(&fields, "side_min")?,
        side_max: typed(&fields, "side_max")?,
        users: users(&fields)?,
    })
}

fn field<'a>(
    fields: &'a BTreeMap<String, &'a RawValue>,
    key: &str,
) -> Result<&'a RawValue, (String, &'static str)> {
    fields
        .get(key)
        .copied()
        .ok_or_else(|| (key.to_string(), "missing"))
}

/// A required field of a room (`roomname`/`roomnotes` use [`text`], which defaults to empty).
fn typed<T: DeserializeOwned>(
    fields: &BTreeMap<String, &RawValue>,
    key: &str,
) -> Result<T, (String, &'static str)> {
    let raw = field(fields, key)?;
    serde_json::from_str(raw.get()).map_err(|e| (key.to_string(), category_name(&e)))
}

/// `roomname`/`roomnotes` are `#[serde(default)]`: absent is the empty string, present must be a string.
fn text(fields: &BTreeMap<String, &RawValue>, key: &str) -> Result<String, (String, &'static str)> {
    match fields.get(key) {
        Some(raw) => {
            serde_json::from_str(raw.get()).map_err(|e| (key.to_string(), category_name(&e)))
        }
        None => Ok(String::new()),
    }
}

fn users(fields: &BTreeMap<String, &RawValue>) -> Result<Vec<RawUser>, (String, &'static str)> {
    let raw = field(fields, "users")?;
    let entries: Vec<&RawValue> = serde_json::from_str(raw.get())
        .map_err(|e| ("users".to_string(), category_name(&e)))?;
    let mut users = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let at = format!("users[{index}]");
        let fields: BTreeMap<String, &RawValue> = serde_json::from_str(entry.get())
            .map_err(|e| (at.clone(), category_name(&e)))?;
        let pos: i32 = typed(&fields, "pos").map_err(|(key, category)| {
            (format!("{at}.{key}"), category)
        })?;
        let name: String = typed(&fields, "name").map_err(|(key, category)| {
            (format!("{at}.{key}"), category)
        })?;
        users.push(RawUser { pos, name });
    }
    Ok(users)
}

/// Replace every unpaired `\uD800-\uDFFF` escape inside a JSON string with `\uFFFD`; leave valid pairs and
/// escaped backslashes (`\\u...` is literal text) untouched. EDOPro copies a name into a fixed-length buffer,
/// so a cut emoji can leave a lone high or low surrogate escape that `serde_json` refuses to read.
fn repair_lone_surrogates(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if !in_string {
            if byte == b'"' {
                in_string = true;
            }
            out.push(byte);
            i += 1;
            continue;
        }
        if byte == b'"' {
            in_string = false;
            out.push(byte);
            i += 1;
            continue;
        }
        if byte != b'\\' {
            out.push(byte);
            i += 1;
            continue;
        }
        // An escape: `\\` and every other non-`u` escape are copied whole, so a literal `\u` cannot be repaired.
        let Some(&next) = bytes.get(i + 1) else {
            out.push(byte);
            i += 1;
            continue;
        };
        if next != b'u' {
            out.extend_from_slice(&bytes[i..i + 2]);
            i += 2;
            continue;
        }
        let Some(code) = hex4(bytes, i + 2) else {
            // Not a valid `\uXXXX`: copy what is there and let the JSON structure check reject it.
            out.extend_from_slice(&bytes[i..i + 2]);
            i += 2;
            continue;
        };
        if (0xD800..=0xDBFF).contains(&code) {
            let paired = i + 12 <= bytes.len()
                && bytes[i + 6] == b'\\'
                && bytes[i + 7] == b'u'
                && hex4(bytes, i + 8).is_some_and(|low| (0xDC00..=0xDFFF).contains(&low));
            if paired {
                out.extend_from_slice(&bytes[i..i + 12]);
                i += 12;
            } else {
                out.extend_from_slice(b"\\uFFFD");
                i += 6;
            }
            continue;
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            out.extend_from_slice(b"\\uFFFD");
            i += 6;
            continue;
        }
        out.extend_from_slice(&bytes[i..i + 6]);
        i += 6;
    }
    // Every replacement is ASCII and multibyte characters are copied whole, so the result is still UTF-8.
    String::from_utf8(out).expect("surrogate repair keeps UTF-8")
}

fn hex4(bytes: &[u8], at: usize) -> Option<u16> {
    let digits = bytes.get(at..at + 4)?;
    let mut value = 0u16;
    for &digit in digits {
        value = value.checked_mul(16)? + (digit as char).to_digit(16)? as u16;
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"{"roomid":7,"roomname":"","roomnotes":"","needpass":false,"istart":"waiting",
        "roommode":0,"team1":1,"team2":1,"best_of":1,"duel_flag":190464,"forbidden_types":0,
        "extra_rules":0,"start_lp":8000,"start_hand":5,"draw_count":1,"time_limit":0,"rule":0,
        "no_check":false,"no_shuffle":false,"banlist_hash":0,"main_min":40,"main_max":60,
        "extra_min":0,"extra_max":15,"side_min":0,"side_max":15,
        "users":[{"pos":0,"name":"host"}]}"#;

    fn replaced(needle: &str, with: &str) -> Vec<u8> {
        format!(r#"{{"rooms":[{}]}}"#, BASE.replace(needle, with)).into_bytes()
    }

    fn only_skip(body: &[u8]) -> SkippedRoom {
        let parsed = parse_getrooms(body).unwrap();
        assert_eq!(parsed.rooms.len(), 0, "{parsed:?}");
        assert_eq!(parsed.unreadable(), 1, "{parsed:?}");
        parsed.skipped.into_iter().next().unwrap()
    }

    #[test]
    fn accepts_a_well_typed_room() {
        let body = format!(r#"{{"rooms":[{BASE}]}}"#);
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.listed, 1);
        assert!(parsed.skipped.is_empty());
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.rooms[0].roomid, 7);
        assert_eq!(parsed.rooms[0].duel_flag, 190464);
        assert_eq!(parsed.rooms[0].users[0].pos, 0);
    }

    #[test]
    fn empty_body_is_an_error_but_empty_rooms_is_ok() {
        let e = parse_getrooms(b"").unwrap_err();
        assert!(e.reason.contains("empty"), "{}", e.reason);
        assert!(parse_getrooms(b"   ").is_err());
        let empty = parse_getrooms(br#"{"rooms":[]}"#).unwrap();
        assert!(empty.rooms.is_empty());
        assert!(!empty.all_unreadable());
    }

    #[test]
    fn oversized_body_is_rejected_before_parsing() {
        let body = vec![b' '; MAX_BODY_BYTES + 1];
        let e = parse_getrooms(&body).unwrap_err();
        assert!(e.reason.contains("cap"), "{}", e.reason);
        let at_cap = vec![b' '; MAX_BODY_BYTES];
        // At the cap it is no longer a size error; it is malformed JSON.
        let e = parse_getrooms(&at_cap).unwrap_err();
        assert!(e.reason.contains("malformed"), "{}", e.reason);
    }

    #[test]
    fn wrong_types_skip_the_one_room_and_name_the_field() {
        let cases = [
            (r#""istart":"waiting""#, r#""istart":1"#, "istart"),
            (r#""roomid":7"#, r#""roomid":"7""#, "roomid"),
            (r#""needpass":false"#, r#""needpass":1"#, "needpass"),
            (r#""duel_flag":190464"#, r#""duel_flag":-1"#, "duel_flag"),
            (r#""pos":0"#, r#""pos":"0""#, "users[0].pos"),
            (r#""name":"host""#, r#""name":9"#, "users[0].name"),
        ];
        for (needle, with, field) in cases {
            let body = replaced(needle, with);
            let skip = only_skip(&body);
            assert_eq!(skip.index, 0);
            assert_eq!(skip.field, field, "{with}");
            assert_eq!(skip.category, "data", "{with}");
        }
    }

    #[test]
    fn an_out_of_range_number_and_a_huge_exponent_skip_only_their_room() {
        for (needle, with) in [
            (r#""roomid":7"#, r#""roomid":4294967296"#),
            (r#""start_lp":8000"#, r#""start_lp":1e400"#),
        ] {
            let body = format!(
                r#"{{"rooms":[{},{},{}]}}"#,
                BASE.replace(needle, with),
                BASE,
                BASE
            );
            let parsed = parse_getrooms(body.as_bytes()).unwrap();
            assert_eq!(parsed.listed, 3);
            assert_eq!(parsed.rooms.len(), 2, "{with}");
            assert_eq!(parsed.skipped.len(), 1, "{with}");
            assert_eq!(parsed.skipped[0].index, 0, "{with}");
            // serde_json calls an out-of-range exponent `syntax`, an out-of-range u32 `data`; both are a skip.
            assert!(
                matches!(parsed.skipped[0].category, "data" | "syntax"),
                "{with}: {}",
                parsed.skipped[0].category
            );
        }
        // A huge number in a field this parser does not read is tolerated: unknown fields are not decoded.
        let body = format!(
            r#"{{"rooms":[{BASE}],"extra":1e400}}"#
        );
        assert_eq!(parse_getrooms(body.as_bytes()).unwrap().rooms.len(), 1);
    }

    #[test]
    fn a_missing_required_field_names_it_and_missing_notes_default_to_empty() {
        let skip = only_skip(br#"{"rooms":[{"roomid":1}]}"#);
        assert_eq!(skip.category, "missing");
        assert!(skip.field != "<room>");
        let mut without_notes = BASE.replace(r#""roomnotes":"","#, "");
        without_notes = without_notes.replace(r#""roomname":"","#, "");
        let body = format!(r#"{{"rooms":[{without_notes}]}}"#);
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.rooms[0].roomname, "");
        assert_eq!(parsed.rooms[0].roomnotes, "");
    }

    #[test]
    fn malformed_json_and_a_missing_rooms_array_stay_list_errors() {
        for body in [
            &br#"{"room":[]}"#[..],
            &br#"{"rooms":[{"roomid":1}"#[..],
            &b"not json"[..],
            &br#"{"rooms":5}"#[..],
        ] {
            assert!(parse_getrooms(body).is_err(), "{:?}", String::from_utf8_lossy(body));
        }
    }

    #[test]
    fn lone_surrogate_escapes_are_repaired_and_valid_ones_kept() {
        // A high half with no low half (EDOPro's fixed-length buffer), a lone low half, and a valid pair.
        let body = format!(
            r#"{{"rooms":[{},{},{}]}}"#,
            BASE.replace(r#""roomnotes":"""#, r#""roomnotes":"cut \ud83d""#),
            BASE.replace(r#""roomnotes":"""#, r#""roomnotes":"cut \udc00""#),
            BASE.replace(r#""roomnotes":"""#, r#""roomnotes":"ok \ud83d\ude00""#),
        );
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.listed, 3);
        assert_eq!(parsed.rooms.len(), 3, "{parsed:?}");
        assert_eq!(parsed.rooms[0].roomnotes, "cut \u{FFFD}");
        assert_eq!(parsed.rooms[1].roomnotes, "cut \u{FFFD}");
        assert_eq!(parsed.rooms[2].roomnotes, "ok \u{1F600}");
    }

    #[test]
    fn escaped_backslash_u_text_is_literal_not_an_escape() {
        // `\\ud83d` in the JSON string is the six characters backslash,u,d,8,3,d — not a surrogate escape.
        let body = format!(
            r#"{{"rooms":[{},{}]}}"#,
            BASE.replace(r#""roomnotes":"""#, r#""roomnotes":"\\ud83d""#),
            BASE.replace(r#""roomnotes":"""#, r#""roomnotes":"tail \\""#),
        );
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.rooms[0].roomnotes, r"\ud83d");
        assert_eq!(parsed.rooms[1].roomnotes, r"tail \");
    }

    #[test]
    fn invalid_utf8_in_a_note_is_replaced_not_a_failure() {
        let mut body = format!(r#"{{"rooms":[{BASE}]}}"#).into_bytes();
        let needle = br#""roomnotes":"""#;
        let inside = body
            .windows(needle.len())
            .position(|w| w == needle)
            .unwrap()
            + needle.len()
            - 1;
        // Insert raw invalid bytes inside the empty note string.
        body.splice(inside..inside, [0x80u8, 0xFF]);
        let parsed = parse_getrooms(&body).unwrap();
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.rooms[0].roomnotes, "\u{FFFD}\u{FFFD}");
    }

    #[test]
    fn ids_order_and_skip_count_survive_a_bad_room_in_the_middle() {
        let body = format!(
            r#"{{"rooms":[{},{},{}]}}"#,
            BASE.replace(r#""roomid":7"#, r#""roomid":1"#),
            BASE.replace(r#""roomid":7"#, r#""roomid":"bad""#),
            BASE.replace(r#""roomid":7"#, r#""roomid":3"#),
        );
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.listed, 3);
        assert_eq!(parsed.unreadable(), 1);
        assert_eq!(parsed.rooms.iter().map(|r| r.roomid).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(parsed.skipped[0].index, 1);
        assert_eq!(parsed.skipped[0].field, "roomid");
    }

    #[test]
    fn a_list_where_every_room_fails_is_all_unreadable() {
        let body = format!(
            r#"{{"rooms":[{},{}]}}"#,
            BASE.replace(r#""roomid":7"#, r#""roomid":"a""#),
            BASE.replace(r#""istart":"waiting""#, r#""istart":0"#),
        );
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.listed, 2);
        assert!(parsed.all_unreadable());
        assert_eq!(parsed.unreadable(), 2);
    }

    #[test]
    fn diagnostics_never_quote_a_room_string() {
        // Wrong type in a field next to sentinel strings: the skip names the field and category only.
        let body = replaced(
            r#""roomnotes":"""#,
            r#""roomnotes":"SENTINEL-NOTE""#,
        );
        let body = String::from_utf8(body)
            .unwrap()
            .replace(r#""istart":"waiting""#, r#""istart":{"name":"SENTINEL-VALUE"}"#);
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        let skip = format!("{:?}", parsed.skipped[0]);
        assert_eq!(parsed.skipped[0].field, "istart");
        assert!(!skip.contains("SENTINEL"), "{skip}");
        // A structural error's reason carries the category and position, never the text around it.
        let broken = format!(r#"{{"rooms":[{BASE}],"note":"SENTINEL-TAIL"#);
        let error = parse_getrooms(broken.as_bytes()).unwrap_err();
        assert!(!error.reason.contains("SENTINEL"), "{}", error.reason);
    }

    #[test]
    fn a_room_that_is_not_an_object_is_skipped() {
        let body = format!(r#"{{"rooms":[{},5,null,[]]}}"#, BASE);
        let parsed = parse_getrooms(body.as_bytes()).unwrap();
        assert_eq!(parsed.listed, 4);
        assert_eq!(parsed.rooms.len(), 1);
        assert_eq!(parsed.skipped.len(), 3);
        assert!(parsed.skipped.iter().all(|s| s.field == "<room>"));
    }
}
