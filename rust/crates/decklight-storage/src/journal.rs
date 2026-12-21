//! The slim stream keeps each journal line and replaces only the value of incoming game-message `hex`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::OpenOptions;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use flate2::{Compression, write::GzEncoder};
use serde::{Deserialize, Serialize};
use serde_json::{Value, value::RawValue};

use crate::fixture::{is_digest, is_journal_name};
use crate::{ClosedGzip, Exact, invalid, require_digest};

const ENVELOPE: &[u8] = b"{\"decklight_slim_journal\":1}\n";
const STOC_GAME_MSG: u8 = 1;
const MAX_ROW: u64 = 1024 * 1024;
const MAX_RECORD: u64 = 64 * 1024 * 1024;
const MAX_RECORD_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RecordPin {
    pub id: String,
    pub sha256: String,
    pub duel: usize,
    pub messages: usize,
}

impl RecordPin {
    pub fn path(&self, dir: &Path) -> PathBuf {
        dir.join(format!("{}.match.json.gz", self.id))
    }
}

#[derive(Deserialize)]
struct Provenance {
    file: String,
    duel: usize,
}

#[derive(Deserialize)]
struct SavedRecord {
    id: String,
    journal: Provenance,
    kind: String,
    messages: Vec<String>,
}

pub struct Records(Vec<SavedRecord>);

impl Records {
    /// Load the original seat messages using pins supplied by the caller, in session duel order.
    pub fn load(dir: &Path, journal_name: &str, pins: &[RecordPin]) -> io::Result<Self> {
        validate_pins(journal_name, pins)?;
        let mut records = Vec::new();
        let mut budget = MAX_RECORD_BYTES;
        let mut bytes = Vec::new();
        for pin in pins {
            let duel = pin.duel;
            let path = pin.path(dir);
            if path.metadata()?.len() > MAX_RECORD {
                return Err(invalid(format!("compressed record size limit for duel {duel}")));
            }
            require_digest(&path, &pin.sha256)?;
            let limit = budget.min(MAX_RECORD);
            bytes.clear();
            ClosedGzip::open(&path)?.take(limit + 1).read_to_end(&mut bytes)?;
            if bytes.len() as u64 > limit {
                return Err(invalid(format!("decompressed record size limit for duel {duel}")));
            }
            budget -= bytes.len() as u64;
            let saved: SavedRecord = serde_json::from_slice(&bytes)
                .map_err(|err| invalid(format!("malformed saved record for duel {duel}: {err}")))?;
            if saved.id != pin.id || saved.journal.file != journal_name || saved.journal.duel != duel
                || saved.kind != "seat" || saved.messages.len() != pin.messages
                || !saved.messages.iter().all(|msg| valid_hex(msg))
            {
                return Err(invalid(format!("saved record provenance or messages disagree with pin for duel {duel}")));
            }
            records.push(saved);
        }
        Ok(Self(records))
    }

    fn cursor(&self) -> Cursor<'_> {
        Cursor { records: &self.0, duel: 0, ordinal: 0 }
    }
}

pub(crate) fn validate_pins(journal_name: &str, pins: &[RecordPin]) -> io::Result<()> {
    if pins.is_empty() || !is_journal_name(journal_name) {
        return Err(invalid("missing record pins or invalid journal basename"));
    }
    let mut ids = BTreeSet::new();
    for (duel, pin) in pins.iter().enumerate() {
        if pin.duel != duel || !ids.insert(&pin.id) || !valid_id(&pin.id) || !is_digest(&pin.sha256)
            || pin.messages == 0
        {
            return Err(invalid(format!("invalid or ambiguous record pin for duel {duel}")));
        }
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    id.len() == 36 && id.bytes().enumerate().all(|(i, b)| {
        if matches!(i, 8 | 13 | 18 | 23) { b == b'-' } else { hex_digit(b) }
    })
}

fn hex_digit(b: u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
}

fn valid_hex(hex: &str) -> bool {
    hex.len() % 2 == 0 && hex.bytes().all(hex_digit)
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct MessageRef<'a> {
    record: &'a str,
    ordinal: usize,
}

struct Cursor<'a> {
    records: &'a [SavedRecord],
    duel: usize,
    ordinal: usize,
}

impl<'a> Cursor<'a> {
    fn next(&mut self) -> io::Result<(MessageRef<'a>, &'a str)> {
        let record = self.records.get(self.duel).ok_or_else(|| invalid("extra incoming game message"))?;
        let ordinal = self.ordinal;
        self.ordinal += 1;
        if self.ordinal == record.messages.len() {
            self.duel += 1;
            self.ordinal = 0;
        }
        Ok((MessageRef { record: &record.id, ordinal }, &record.messages[ordinal]))
    }

    fn finish(self) -> io::Result<()> {
        if self.duel != self.records.len() {
            return Err(invalid(format!("missing incoming game messages from duel {}, ordinal {}", self.duel, self.ordinal)));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct Head {
    v: u32,
}

#[derive(Deserialize)]
struct Row<'a> {
    ev: Option<Value>,
    dir: Option<Value>,
    proto: Option<Value>,
    #[serde(borrow)]
    hex: Option<&'a RawValue>,
}

fn require_object(line: &[u8]) -> io::Result<()> {
    if line.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{') {
        return Err(invalid("expected a JSON object in the journal"));
    }
    Ok(())
}

fn read_row(input: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    input.take(MAX_ROW + 1).read_until(b'\n', line)?;
    if line.len() as u64 > MAX_ROW {
        return Err(invalid("journal row exceeds size limit"));
    }
    Ok(!line.is_empty())
}

#[derive(Debug)]
pub struct SlimIndex {
    pub head: Value,
    pub records: Vec<(String, usize)>,
    pub receipts: BTreeMap<String, String>,
}

/// Read the typed envelope and verify reference ordering without requiring deleted payload files.
pub fn inspect_slim(path: &Path) -> io::Result<Option<SlimIndex>> {
    let mut input = BufReader::new(ClosedGzip::open(path)?);
    let mut line = Vec::new();
    if !read_row(&mut input, &mut line)? {
        return Err(invalid("missing journal head"));
    }
    if line != ENVELOPE {
        let head: Value = serde_json::from_slice(&line)?;
        if head.get("decklight_slim_journal").is_some() {
            return Err(invalid("unsupported slim journal envelope"));
        }
        return Ok(None);
    }
    if !read_row(&mut input, &mut line)? { return Err(invalid("missing journal head")); }
    let head: Value = serde_json::from_slice(&line)?;
    if head["v"] != 1 { return Err(invalid("expected a v1 journal head")); }
    let mut records: Vec<(String, usize)> = Vec::new();
    let mut seen = BTreeSet::new();
    let mut receipts = BTreeMap::new();
    while read_row(&mut input, &mut line)? {
        if line.iter().all(u8::is_ascii_whitespace) { continue; }
        require_object(&line)?;
        let row: Row<'_> = serde_json::from_slice(&line)?;
        if row.ev.as_ref().and_then(Value::as_str) == Some("saved") {
            let event: Value = serde_json::from_slice(&line)?;
            let duel = event["duel"].as_u64().ok_or_else(|| invalid("missing save receipt duel"))?;
            let id = event["id"].as_str().filter(|id| valid_id(id)).ok_or_else(|| invalid("invalid save receipt ID"))?;
            let digest = event["sha256"].as_str().filter(|digest| is_digest(digest)).ok_or_else(|| invalid("invalid save receipt digest"))?;
            if receipts.insert(duel, (id.to_owned(), digest.to_owned())).is_some() {
                return Err(invalid("duplicate save receipt"));
            }
        }
        if row.dir.as_ref().and_then(Value::as_str) != Some("in")
            || row.proto.as_ref().and_then(Value::as_u64) != Some(u64::from(STOC_GAME_MSG))
        { continue; }
        let token = row.hex.ok_or_else(|| invalid("missing slim reference"))?;
        let reference: MessageRef<'_> = serde_json::from_str(token.get())?;
        if let Some((id, count)) = records.last_mut()
            && id == reference.record && *count == reference.ordinal
        {
            *count += 1;
        } else if reference.ordinal == 0 && valid_id(reference.record) && seen.insert(reference.record.to_owned()) {
            records.push((reference.record.to_owned(), 1));
        } else {
            return Err(invalid("invalid slim reference sequence"));
        }
    }
    if records.is_empty() { return Err(invalid("slim journal has no references")); }
    let receipts = receipts.into_iter().map(|(duel, (id, digest))| {
        if records.get(duel as usize).is_none_or(|(expected, _)| expected != &id) {
            return Err(invalid("save receipt disagrees with slim references"));
        }
        Ok((id, digest))
    }).collect::<io::Result<_>>()?;
    Ok(Some(SlimIndex { head, records, receipts }))
}

enum Rewrite {
    Slim,
    Expand,
}

fn rewrite(mut input: impl BufRead, mut output: impl Write, records: &Records, mode: Rewrite) -> io::Result<()> {
    let mut line = Vec::new();
    if matches!(mode, Rewrite::Expand) && (!read_row(&mut input, &mut line)? || line != ENVELOPE) {
        return Err(invalid("unsupported slim journal envelope"));
    }
    if !read_row(&mut input, &mut line)? {
        return Err(invalid("missing journal head"));
    }
    require_object(&line)?;
    if serde_json::from_slice::<Head>(&line)?.v != 1 {
        return Err(invalid("expected a v1 journal head"));
    }
    if matches!(mode, Rewrite::Slim) {
        output.write_all(ENVELOPE)?;
    }
    output.write_all(&line)?;
    let mut cursor = records.cursor();
    let mut row_number = 1;
    while read_row(&mut input, &mut line)? {
        row_number += 1;
        rewrite_row(&line, &mut output, &mut cursor, &mode)
            .map_err(|err| invalid(format!("journal row {row_number}: {err}")))?;
    }
    cursor.finish()
}

fn rewrite_row(line: &[u8], output: &mut impl Write, cursor: &mut Cursor<'_>, mode: &Rewrite) -> io::Result<()> {
    if line.iter().all(u8::is_ascii_whitespace) {
        return output.write_all(line);
    }
    require_object(line)?;
    let row: Row<'_> = serde_json::from_slice(line)?;
    if row.dir.as_ref().and_then(Value::as_str) != Some("in")
        || row.proto.as_ref().and_then(Value::as_u64) != Some(u64::from(STOC_GAME_MSG))
    {
        return output.write_all(line);
    }
    let token = row.hex.ok_or_else(|| invalid("incoming game row has no hex value"))?.get();
    let (reference, message) = cursor.next()?;
    // RawValue borrows the exact token from this line, including its JSON delimiters.
    let start = token.as_ptr() as usize - line.as_ptr() as usize;
    output.write_all(&line[..start])?;
    match mode {
        Rewrite::Slim => {
            if token.strip_prefix('"').and_then(|s| s.strip_suffix('"')) != Some(message) {
                return Err(invalid(format!("message differs for record {} ordinal {}", reference.record, reference.ordinal)));
            }
            serde_json::to_writer(&mut *output, &reference)?;
        }
        Rewrite::Expand => {
            require_object(token.as_bytes())?;
            if serde_json::from_str::<MessageRef<'_>>(token)? != reference {
                return Err(invalid(format!("unexpected record reference, expected {} ordinal {}", reference.record, reference.ordinal)));
            }
            output.write_all(b"\"")?;
            output.write_all(message.as_bytes())?;
            output.write_all(b"\"")?;
        }
    }
    output.write_all(&line[start + token.len()..])
}

/// Produce a closed gzip candidate in a fresh scratch file. The caller can discard it on any failure.
pub fn build(full: &Path, candidate: &Path, records: &Records) -> io::Result<()> {
    let input = BufReader::new(ClosedGzip::open(full)?);
    let file = OpenOptions::new().write(true).create_new(true).open(candidate)?;
    let mut gzip = GzEncoder::new(file, Compression::default());
    rewrite(input, &mut gzip, records, Rewrite::Slim)?;
    gzip.finish()?;
    Ok(())
}

/// Expand a closed slim journal into an output stream, validating the exact reference sequence and gzip EOF.
pub fn expand(slim: &Path, records: &Records, output: impl Write) -> io::Result<()> {
    rewrite(BufReader::new(ClosedGzip::open(slim)?), output, records, Rewrite::Expand)
}

/// Stream the expansion of the closed candidate into a byte comparison against the closed full journal.
pub fn verify_trace(candidate: &Path, full: &Path, records: &Records) -> io::Result<u64> {
    let mut compare = Exact::new(BufReader::new(ClosedGzip::open(full)?));
    expand(candidate, records, &mut compare)?;
    compare.finish()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor as Bytes;

    const ID: &str = "00000000-0000-7000-8000-000000000000";
    const HEAD: &str = "{ \"v\":1, \"deck\":[] }\r\n";
    const FULL: &str = concat!(
        "{ \"v\":1, \"deck\":[] }\r\n",
        "{\"ev\":\"chat\", \"hex\":\"0400\"}\r\n",
        "{ \"hex\" : \"0400\",  \"t\":1.000,\"dir\":\"in\",\"proto\":1 }\r\n",
        "{ \"dir\":\"out\",\"proto\":1,\"hex\":\"0400\" }\n",
        "  {\"dir\":\"in\",\"proto\":1,\"hex\":\"0400\" }"
    );

    fn records() -> Records {
        Records(vec![SavedRecord {
            id: ID.into(),
            journal: Provenance { file: "fixture.journal.jsonl.gz".into(), duel: 0 },
            kind: "seat".into(),
            messages: vec!["0400".into(), "0400".into()],
        }])
    }

    fn slim() -> String {
        let mut encoded = Vec::new();
        rewrite(Bytes::new(FULL), &mut encoded, &records(), Rewrite::Slim).unwrap();
        String::from_utf8(encoded).unwrap()
    }

    #[test]
    pub(crate) fn preserves_head_and_literal_rows_and_payload_surroundings() {
        let encoded = slim();
        assert!(encoded.as_bytes().starts_with(ENVELOPE));
        assert!(encoded.lines().nth(1).unwrap().starts_with(HEAD.trim_end()));
        assert!(encoded.contains("{\"ev\":\"chat\", \"hex\":\"0400\"}\r\n"));
        assert!(encoded.contains("{ \"dir\":\"out\",\"proto\":1,\"hex\":\"0400\" }\n"));
        assert!(encoded.contains(&format!("{{ \"hex\" : {{\"record\":\"{ID}\",\"ordinal\":0}},  \"t\":1.000,")));
        let mut expanded = Vec::new();
        rewrite(Bytes::new(encoded), &mut expanded, &records(), Rewrite::Expand).unwrap();
        assert_eq!(expanded, FULL.as_bytes());
    }

    #[test]
    pub(crate) fn rejects_duplicate_payload_keys_and_wrong_or_missing_references() {
        let duplicate = FULL.replacen("\"hex\" : \"0400\"", "\"hex\":\"dead\",\"hex\":\"0400\"", 1);
        assert!(rewrite(Bytes::new(duplicate), io::sink(), &records(), Rewrite::Slim).is_err());
        let encoded = slim();
        // Both ordinals contain the same payload. An incorrect ordinal would otherwise expand to identical bytes.
        let changed = encoded.replacen("\"ordinal\":0", "\"ordinal\":1", 1);
        let err = rewrite(Bytes::new(changed), io::sink(), &records(), Rewrite::Expand).unwrap_err();
        assert!(err.to_string().contains("unexpected record reference"), "{err}");
        let clipped = encoded.rsplit_once('\n').unwrap().0;
        let err = rewrite(Bytes::new(clipped), io::sink(), &records(), Rewrite::Expand).unwrap_err();
        assert!(err.to_string().contains("missing incoming game messages"), "{err}");
    }

    #[test]
    pub(crate) fn compares_all_bytes_and_validates_both_gzip_ends() {
        fn gzip(input: &[u8]) -> Vec<u8> {
            let mut file = GzEncoder::new(Vec::new(), Compression::default());
            file.write_all(input).unwrap();
            file.finish().unwrap()
        }
        fn verify(slim: &[u8], full: &[u8]) -> io::Result<u64> {
            let mut compare = Exact::new(BufReader::with_capacity(7, ClosedGzip::new(full)));
            rewrite(BufReader::with_capacity(5, ClosedGzip::new(slim)), &mut compare, &records(), Rewrite::Expand)?;
            compare.finish()
        }
        let clean_slim = gzip(slim().as_bytes());
        let clean_full = gzip(FULL.as_bytes());
        assert_eq!(verify(&clean_slim, &clean_full).unwrap(), FULL.len() as u64);
        for is_slim in [true, false] {
            let source = if is_slim { &clean_slim } else { &clean_full };
            let mut corrupt = source.clone();
            corrupt[source.len() - 8] ^= 1;
            let mut trailing = source.clone();
            trailing.extend_from_slice(b"unexpected trailer");
            for bad in [&source[..source.len() - 1], &corrupt, &trailing] {
                let result = if is_slim { verify(bad, &clean_full) } else { verify(&clean_slim, bad) };
                assert!(result.is_err(), "accepted bad gzip with is_slim={is_slim}");
            }
        }
        let changed = gzip(FULL.replace("1.000", "1.001").as_bytes());
        assert!(verify(&clean_slim, &changed).unwrap_err().to_string().contains("byte mismatch"));
    }
}
