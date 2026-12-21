//! Slim verification for an exclusively owned, closed journal. The caller owns publication and durability.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::Path;

use decklight_analysis::{Ctx, complete_v2};
use decklight_storage::{ClosedGzip, compare_gzip, journal as format};

use super::{DEFAULT_CAP, DeriveCtx, JournalData, derive_duel, read_journal};

/// Evidence from a clean, score-decided settlement whose handoff and marker binding the owner verified.
pub struct CleanSettlement<'a> {
    pub journal: &'a str,
    pub records: &'a [format::RecordPin],
}

/// A fixture manifest cannot substitute for live settlement and receipts in the capture.
pub fn require_live_eligibility(
    data: &JournalData,
    journal: &str,
    settlement: Option<CleanSettlement<'_>>,
) -> Result<(), String> {
    let settlement = settlement.ok_or("clean settlement is required for live slimming")?;
    if settlement.journal != journal || data.abrupt || data.duels() == 0
        || settlement.records.len() != data.duels()
        || data.lines.iter().any(|row| row["ev"] == "journal_capped")
    {
        return Err("clean settlement does not cover a complete capture".into());
    }
    require_score_completion(data)?;
    let mut receipts = BTreeMap::new();
    for row in data.lines.iter().filter(|row| row["ev"] == "saved") {
        let duel = row["duel"].as_u64().ok_or("save receipt has no duel ordinal")?;
        if receipts.insert(duel, row).is_some() {
            return Err(format!("duplicate save receipt for duel {duel}"));
        }
    }
    for (duel, expected) in settlement.records.iter().enumerate() {
        let receipt = receipts.remove(&(duel as u64)).ok_or("save receipts are unavailable")?;
        if expected.duel != duel || receipt["id"].as_str() != Some(&expected.id)
            || receipt["sha256"].as_str() != Some(&expected.sha256)
        {
            return Err(format!("save receipt does not match settlement for duel {duel}"));
        }
    }
    if !receipts.is_empty() {
        return Err("extra save receipts in the capture".into());
    }
    Ok(())
}

/// Score receipts are scoped to a match, while save receipts use session ordinals.
pub(super) fn require_score_completion(data: &JournalData) -> Result<(), String> {
    let mut armed = true;
    let mut starts = 0;
    let mut last = None;
    for row in &data.lines {
        if super::is_start(row)
        {
            if !armed { return Err("duel started after the score without a new match".into()); }
            starts += 1;
        }
        match row["ev"].as_str() {
            Some("match_armed") if !armed => { armed = true; }
            Some("match_over") if armed && starts > 0 && row["cause"] == "score"
                && row["duel"].as_u64() == Some(starts - 1) && last != Some(starts) =>
            {
                armed = false;
                last = Some(starts);
            }
            Some("match_over") => return Err("invalid match score receipt".into()),
            _ => {}
        }
    }
    if armed || starts == 0 || starts != data.duels() as u64 {
        return Err("match did not finish cleanly".into());
    }
    Ok(())
}

#[derive(Debug)]
pub struct Verified {
    pub full_bytes: u64,
    pub slim_bytes: u64,
    pub trace_bytes: u64,
}

fn bytes(path: &Path) -> Result<u64, String> {
    fs::metadata(path).map(|m| m.len()).map_err(|err| format!("cannot stat verification file: {err}"))
}

/// Run both checks before returning a closed candidate. All output goes to dedicated scratch.
/// The saved originals and full journal remain owned by the caller throughout this operation.
pub fn verify(
    full: &Path,
    originals: &Path,
    pins: &[format::RecordPin],
    ctx: &Ctx,
    derive: &DeriveCtx<'_>,
    scratch: &Path,
) -> Result<Verified, String> {
    const MAX_TRACE_BYTES: u64 = 512 * 1024 * 1024;
    let full_bytes = bytes(full)?;
    if full_bytes == 0 || full_bytes > DEFAULT_CAP {
        return Err(format!("full journal compressed size out of bounds: {full_bytes} bytes"));
    }
    let name = full.file_name().and_then(|s| s.to_str()).ok_or("journal basename is missing")?;
    if derive.journal_file != name {
        return Err("derivation must use the original journal basename".into());
    }
    let decoded = io::copy(
        &mut ClosedGzip::open(full).map_err(|err| format!("full journal gzip: {err}"))?.take(MAX_TRACE_BYTES + 1),
        &mut io::sink(),
    ).map_err(|err| format!("full journal gzip: {err}"))?;
    if decoded > MAX_TRACE_BYTES {
        return Err(format!("full journal exceeds decompressed size limit ({MAX_TRACE_BYTES} bytes)"));
    }
    let data = read_journal(full)?;
    if data.abrupt || data.duels() != pins.len() {
        return Err(format!("closed journal has {} duels, expected {}, abrupt={}", data.duels(), pins.len(), data.abrupt));
    }
    let records = format::Records::load(originals, name, pins).map_err(|err| format!("saved record pins: {err}"))?;
    // Claim a fresh directory so no scratch write can replace an existing file, even on retry.
    fs::create_dir(scratch).map_err(|err| format!("cannot create verification scratch: {err}"))?;
    for pin in pins {
        let mut record = derive_duel(&data, pin.duel, derive)?;
        if record["id"].as_str() != Some(&pin.id) {
            return Err(format!("re-derived record ID disagrees with the pin for duel {}", pin.duel));
        }
        complete_v2(&mut record, ctx).map_err(|err| format!("duel {} table completion: {err}", pin.duel))?;
        let rebuilt = pin.path(scratch);
        let saved = pin.path(originals);
        decklight_record::save_gz(&record, &rebuilt)?;
        let rebuilt_bytes = bytes(&rebuilt)?;
        let saved_bytes = bytes(&saved)?;
        let length = compare_gzip(&rebuilt, &saved).map_err(|err| {
            format!(
                "record re-derivation failed for duel {}: {err} (rebuilt {rebuilt_bytes} B, saved {saved_bytes} B gzip)",
                pin.duel
            )
        })?;
        println!("PROGRESS G0 duel {} equal: {length} B decoded, {saved_bytes} B saved gzip", pin.duel);
    }
    let candidate = scratch.join("slim.journal.jsonl.gz");
    format::build(full, &candidate, &records).map_err(|err| format!("cannot build slim candidate: {err}"))?;
    let slim_bytes = bytes(&candidate)?;
    let trace_bytes = format::verify_trace(&candidate, full, &records)
        .map_err(|err| format!("slim trace: {err} (full {full_bytes} B, slim {slim_bytes} B gzip)"))?;
    if slim_bytes >= full_bytes {
        return Err(format!("no space saved: full {full_bytes} B, slim {slim_bytes} B gzip"));
    }
    Ok(Verified { full_bytes, slim_bytes, trace_bytes })
}

#[cfg(test)]
#[path = "journal_slim_gate.rs"]
pub(super) mod gate;
