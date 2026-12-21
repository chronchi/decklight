//! Private G0 input. These pins are evidence for the fixture only, never live save receipts.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::{invalid, require_digest};
use crate::journal::{RecordPin, validate_pins};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fixture {
    version: u32,
    pub journal: FilePin,
    pub records: Vec<RecordPin>,
    pub index: FilePin,
    pub context: Context,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilePin {
    pub file: String,
    pub sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Context {
    pub app: String,
    pub cards: Value,
    pub engine: Value,
    pub ocgcore_version: String,
    pub cdb_commit: String,
    pub scripts_commit: String,
    pub core_commit: String,
    pub cdb_sha256: String,
    pub scripts_sha256: String,
    pub core_sha256: String,
    pub strings_sha256: String,
}

pub(crate) fn is_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(crate) fn is_journal_name(value: &str) -> bool {
    value.ends_with(".journal.jsonl.gz")
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

impl Fixture {
    pub fn load(dir: &Path) -> io::Result<Self> {
        const LIMIT: u64 = 64 * 1024;
        let mut text = Vec::new();
        File::open(dir.join("manifest.json"))?.take(LIMIT + 1).read_to_end(&mut text)?;
        if text.len() as u64 > LIMIT {
            return Err(invalid("fixture manifest exceeds size limit"));
        }
        let fixture: Self = serde_json::from_slice(&text)?;
        if fixture.version != 1 || fixture.index.file != "index.sqlite" || fixture.records.len() != 3
            || !is_digest(&fixture.index.sha256) || !is_digest(&fixture.journal.sha256)
        {
            return Err(invalid("invalid live4 fixture version, file pins or record count"));
        }
        validate_pins(&fixture.journal.file, &fixture.records)?;
        require_digest(&dir.join(&fixture.journal.file), &fixture.journal.sha256)?;
        require_digest(&dir.join(&fixture.index.file), &fixture.index.sha256)?;
        Ok(fixture)
    }
}
