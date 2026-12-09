use std::fs;
use std::io::{ErrorKind, Read};
use std::path::Path;

use decklight_analysis::{record, scoring};

use crate::{EXIT_NOT_FOUND, EXIT_REFUSED, Failure};

fn flag_value<'a>(flag: &str, value: Option<&'a str>) -> Result<&'a str, Failure> {
    value.filter(|s| !s.starts_with("--"))
        .ok_or_else(|| Failure::usage(format!("{flag} needs a value")))
}

pub fn run(args: &[String]) -> Result<(), Failure> {
    if args.first().is_some_and(|arg| arg == "aggregate") {
        return Err(Failure::usage("decklight score aggregate is unavailable in this scoring slice. Score a single v2 record."));
    }
    let mut path = None;
    let mut seat = None;
    let mut metric = None;
    let mut iter = args.iter().map(String::as_str);
    while let Some(arg) = iter.next() {
        match arg {
            "--json" => {}
            "--profile" => {
                let profile = flag_value(arg, iter.next())?;
                if profile != scoring::PROFILE {
                    return Err(Failure::usage(format!("unknown scoring profile {profile}")));
                }
            }
            "--metric" if metric.is_none() => metric = Some(flag_value(arg, iter.next())?),
            "--seat" if seat.is_none() => {
                seat = match flag_value(arg, iter.next())? {
                    "0" => Some(0),
                    "1" => Some(1),
                    _ => return Err(Failure::usage("--seat must be 0 or 1")),
                };
            }
            _ if !arg.starts_with("--") && path.is_none() => path = Some(Path::new(arg)),
            _ => return Err(Failure::usage(format!("unexpected score argument {arg}"))),
        }
    }
    let path = path.ok_or_else(|| Failure::usage("decklight score needs a v2 record path"))?;
    if let Some(id) = metric && !scoring::registry().iter().any(|e| e["id"] == id) {
        return Err(Failure::usage(format!("unknown scoring metric {id}")));
    }
    let raw = fs::read(path).map_err(|e| {
        let message = format!("cannot read {}: {e}", path.display());
        if e.kind() == ErrorKind::NotFound {
            Failure { code: EXIT_NOT_FOUND, message }
        } else {
            Failure::integrity(message)
        }
    })?;
    let bytes = if path.extension().is_some_and(|ext| ext == "gz") {
        let mut bytes = Vec::new();
        flate2::read::GzDecoder::new(raw.as_slice()).read_to_end(&mut bytes)
            .map_err(|e| Failure::integrity(format!("invalid compressed record {}: {e}", path.display())))?;
        bytes
    } else { raw };
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| Failure::integrity(format!("invalid JSON record {}: {e}", path.display())))?;
    if value["format"].as_str().is_some_and(|format| format != record::FORMAT) {
        return Err(Failure {
            code: EXIT_REFUSED,
            message: format!("unsupported record format {}; supply a {}", value["format"], record::FORMAT),
        });
    }
    let record = scoring::validate_record(value).map_err(Failure::integrity)?;
    let report = scoring::report(&record, &scoring::digest(&bytes), metric, seat);
    let unavailable = metric.is_some() && report["metrics"][0]["status"] == "unavailable";
    println!("{}", serde_json::to_string(&report).map_err(|e| Failure::integrity(e.to_string()))?);
    if unavailable {
        let entry = &report["metrics"][0];
        return Err(Failure {
            code: EXIT_REFUSED,
            message: format!("{}: {}. {}", entry["id"].as_str().unwrap(),
                entry["reason"].as_str().unwrap(), entry["action"].as_str().unwrap()),
        });
    }
    Ok(())
}
