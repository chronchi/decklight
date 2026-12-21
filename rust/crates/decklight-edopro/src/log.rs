//! Packet log: one gzip-streamed JSONL line per frame sent or received, after framing.
//!
//! `{"dir":"s"|"r","p":proto,"x":"<payload hex>"}` (the same format `scripts/app/edopro_net_py.py` writes), so a
//! Rust process and a Python process can be compared line by line.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use serde::Serialize;

use crate::protocol::{CTOS_CREATE_GAME, CTOS_JOIN_GAME, HOSTINFO_SIZE};

#[derive(Serialize)]
struct Line<'a> {
    dir: &'a str,
    p: u8,
    x: String,
}

pub struct PacketLog {
    enc: Option<GzEncoder<BufWriter<File>>>,
    write_failed: bool,
}

impl PacketLog {
    /// No log (`--packet-log` not given).
    pub fn disabled() -> PacketLog {
        PacketLog { enc: None, write_failed: false }
    }

    pub fn open(path: &Path) -> Result<PacketLog, String> {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).map_err(|e| format!("{}: {e}", p.display()))?;
            }
        }
        let f = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(PacketLog { enc: Some(GzEncoder::new(BufWriter::new(f), Compression::new(6))), write_failed: false })
    }

    /// `dir` is "s" (sent) or "r" (received).
    pub fn log(&mut self, dir: &str, proto: u8, payload: &[u8]) {
        if self.write_failed {
            return;
        }
        let Some(enc) = self.enc.as_mut() else { return };
        let line = Line { dir, p: proto, x: hex(payload) };
        // Flush the gzip stream and the file buffer so the row is readable before the gzip footer is written.
        let written = serde_json::to_writer(&mut *enc, &line)
            .map_err(std::io::Error::other)
            .and_then(|()| enc.write_all(b"\n"))
            .and_then(|()| enc.flush());
        if let Err(e) = written {
            eprintln!("ALERT edopro: packet log write failed ({dir} {proto:#04x}): {e}");
            self.write_failed = true;
        }
    }

    pub fn finish(&mut self) -> Result<(), String> {
        match self.enc.take() {
            Some(enc) => {
                let mut w = enc.finish().map_err(|e| e.to_string())?;
                w.flush().map_err(|e| e.to_string())
            }
            None => Ok(()),
        }
    }
}

impl Drop for PacketLog {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub fn hex(b: &[u8]) -> String {
    let mut s = String::with_capacity(b.len() * 2);
    for x in b {
        s.push(char::from_digit((x >> 4) as u32, 16).unwrap());
        s.push(char::from_digit((x & 15) as u32, 16).unwrap());
    }
    s
}

/// The room password as a frame carries it, zeroed for a log line (plan §8.1: the journal and the client's
/// `.stream.jsonl.gz` never contain it). `CTOS_JOIN_GAME` keeps it in payload bytes `8..48`; `CTOS_CREATE_GAME`
/// in its `u16 pass[20]` field, after the 68-byte `HostInfo` and the 40-byte name. Returns the redacted payload
/// and the names of the fields that were cut; a frame that carries no password is returned unchanged.
pub fn redact(proto: u8, payload: &[u8]) -> (Vec<u8>, Vec<&'static str>) {
    let range = match proto {
        CTOS_JOIN_GAME if payload.len() >= 48 => 8..48,
        CTOS_CREATE_GAME if payload.len() >= HOSTINFO_SIZE + 80 => HOSTINFO_SIZE + 40..HOSTINFO_SIZE + 80,
        _ => return (payload.to_vec(), Vec::new()),
    };
    let mut out = payload.to_vec();
    out[range].fill(0);
    (out, vec!["password"])
}

/// [`redact`] then [`hex`]: the payload a JSONL frame line carries.
pub fn redacted_hex(proto: u8, payload: &[u8]) -> (String, Vec<&'static str>) {
    let (bytes, redacted) = redact(proto, payload);
    (hex(&bytes), redacted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn writes_one_gzip_line_per_packet() {
        let dir = std::env::temp_dir().join(format!("decklight-plog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("p.jsonl.gz");
        {
            let mut log = PacketLog::open(&path).unwrap();
            log.log("s", 1, &[0xAA, 0xBB]);
            let first_line = b"{\"dir\":\"s\",\"p\":1,\"x\":\"aabb\"}\n";
            let mut prefix = vec![0; first_line.len()];
            flate2::read::GzDecoder::new(File::open(&path).unwrap())
                .read_exact(&mut prefix)
                .unwrap();
            assert_eq!(prefix, first_line);
            log.log("r", 0x12, &[]);
            log.finish().unwrap();
        }
        let mut text = String::new();
        flate2::read::GzDecoder::new(std::fs::File::open(&path).unwrap())
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(
            text,
            "{\"dir\":\"s\",\"p\":1,\"x\":\"aabb\"}\n{\"dir\":\"r\",\"p\":18,\"x\":\"\"}\n"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_room_password_is_zeroed_in_a_logged_join() {
        let password = "hunter2-secret";
        let payload = crate::protocol::pack_join_game(0x1354, 7, [41, 0, 11, 0], password);
        let (line, redacted) = redacted_hex(crate::protocol::CTOS_JOIN_GAME, &payload);
        assert_eq!(redacted, vec!["password"]);
        assert_eq!(line.len(), payload.len() * 2, "the frame keeps its length");
        // Bytes 8..48 are 80 zero hex characters after the version/pad/gameid prefix (16 chars).
        assert!(line[16..96].chars().all(|c| c == '0'), "{}", &line[16..96]);
        let utf16 = hex(&crate::protocol::encode_name(password, 20));
        assert!(!line.contains(&utf16));
        assert!(!line.contains(&hex(password.as_bytes())));
        // The gameid and versions survive.
        assert_eq!(&line[8..16], "07000000");
        assert_eq!(&line[96..], "29000b00");
    }

    #[test]
    fn create_game_redacts_its_own_password_field() {
        let info = crate::protocol::HostInfo::default();
        let payload = crate::protocol::pack_create_game(&info, "host", "pw-create", "notes");
        let (line, redacted) = redacted_hex(crate::protocol::CTOS_CREATE_GAME, &payload);
        assert_eq!(redacted, vec!["password"]);
        assert!(!line.contains(&hex(&crate::protocol::encode_name("pw-create", 20))));
        // The host name in the same frame survives (it is not a password).
        assert!(line.contains(&hex(&crate::protocol::encode_name("host", 20))));
        assert!(line.len() == payload.len() * 2, "the frame keeps its length");
    }
}
