//! Print the app's list names and hashes for the Multirole parity gate.

use std::{env, fs, io};

use decklight_rooms::{lflist_hash, parse_lflist};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args_os().nth(1).ok_or("usage: lflist_gate <file>")?;
    let text = fs::read_to_string(path)?;
    let lists = parse_lflist(&text)?;
    let first_hash = lflist_hash(&text);
    if lists.first().map(|list| list.hash) != Some(first_hash) {
        return Err("lflist_hash and parse_lflist must agree on the first list".into());
    }
    let values: Vec<_> = lists.iter().map(|list| (&list.name, list.hash)).collect();
    serde_json::to_writer(io::stdout().lock(), &values)?;
    Ok(())
}
