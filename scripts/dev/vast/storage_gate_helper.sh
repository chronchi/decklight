#!/usr/bin/env bash
# Generate the Vast-only example without changing checked-in Rust sources.
set -euo pipefail
out=${1:?set output directory}
example=rust/crates/decklight-storage/examples/storage_gate.rs
mkdir -p "$(dirname "$example")"
(set -o noclobber; : > "$example")
trap 'rm -f -- "$example"' EXIT
cat > "$example" <<'RS'
use std::{fs::File, path::Path};

use decklight_storage::{fixture::Fixture, journal, prep};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    match args.as_slice() {
        [_, mode, slim, full, records, pins] if mode == "expand" => {
            let slim = Path::new(slim);
            let pins: Vec<journal::RecordPin> = serde_json::from_reader(File::open(pins)?)?;
            let records = journal::Records::load(
                Path::new(records), slim.file_name().unwrap().to_str().unwrap(), &pins)?;
            let trace = journal::verify_trace(slim, Path::new(full), &records)?;
            assert!(trace > 0);
            println!("PROGRESS expanded {} duels and {trace} exact trace bytes", pins.len());
        }
        [_, mode, fixture, slim] if mode == "slim-fixture" => {
            let dir = Path::new(fixture);
            let fixture = Fixture::load(dir)?;
            let full = dir.join(&fixture.journal.file);
            let slim = Path::new(slim);
            let records = journal::Records::load(dir, &fixture.journal.file, &fixture.records)?;
            journal::build(&full, slim, &records)?;
            let trace = journal::verify_trace(slim, &full, &records)?;
            assert!(trace > 0);
            println!("PROGRESS built {} duels and verified {trace} exact trace bytes", fixture.records.len());
        }
        [_, mode, root, archive, phase] if mode == "prepare" => {
            let archive = std::fs::read(archive)?;
            let unit = prep::Unit {
                name: "primers", id: "storage-gate", phase: prep::Phase::Library,
                remove: &[prep::LIVE_PRIMERS],
                required: &["data/primers/studied/primers.json"], archive: &archive,
            };
            let report = prep::prepare(Path::new(root), &[unit], &prep::Options {
                selection: if phase == "cleanup" { prep::Selection::CleanupOnly } else { prep::Selection::All },
                migrated: phase == "legacy",
                assets_id: Some("storage-gate"), purge_trash: phase == "cleanup",
            }, |line| eprintln!("{line}"))?;
            println!("{report:?}");
        }
        _ => return Err("expected expand SLIM FULL RECORDS PINS, slim-fixture FIXTURE SLIM or prepare ROOT ARCHIVE PHASE".into()),
    }
    Ok(())
}
RS
cargo build --manifest-path rust/Cargo.toml --release -p decklight-storage --example storage_gate
install -m 755 rust/target/release/examples/storage_gate "$out/storage_gate"
cc -shared -fPIC -Wall -Wextra -Werror -o "$out/storage_gate_fault.so" scripts/dev/vast/storage_gate_fault.c -ldl
