//! The standard (edo9300 C++ core) message formats, where tsoj's patched core differs
//! (shared-engine plan step 2, part E).
//!
//! `seat_items` parses a seat's stream, and a stream's bytes depend on the core that played the
//! duel: our product plays the C++ core (`third_party/ygopro-core`, the reference; EDOPro's server
//! sends the same bytes), while tsoj's Rust core carries his `oracle/ocgcore.patch` ("ocgext"),
//! which appends data a patched client knows. Differing messages (every other type parses
//! identically; see the module tests and the gate's per-type counts):
//!
//! | message | standard (C++) | patched (Rust) |
//! |---|---|---|
//! | `SHUFFLE_HAND` | `u8 player, u32 n, n*u32 code` | `code \| 0x80000000` on a face-up card, then `n*u8` prev position |
//! | `SHUFFLE_EXTRA` | `u8 player, u32 n, n*u32 code` | `code \| 0x80000000` on a face-up card |
//! | `SHUFFLE_SET_CARD` | `u8 loc, u8 n, n*loc_info old, n*loc_info overlay` | then `n*u8` the zone each card went to |
//!
//! (`field.cpp` `shuffle()` / `swap_deck_and_grave()`, `libduel.cpp` `ShuffleSetCard`,
//! `operations.cpp` set-group shuffle, versus `field2.rs` / `api/duel.rs` / `ops5.rs`; the diff is
//! `third_party/ygopro-core-rust/oracle/ocgcore.patch`. `SWAP_GRAVE_DECK` writes `u8 player,
//! u32 extra count, u32 mask length, mask` in **both** cores: its layout does not differ, and the
//! parser below accepts a message without the mask as well, since that is how older streams read.)
//!
//! The standard form carries less, never more: a seat's stream from the C++ core leaves `prev` /
//! `new` / the face-up flag unknown (`seat_track.rs` fills `prev` from the seat's own hand order
//! where that is unambiguous; the rest is reported by `seat_items` as unknown).

use serde_json::Value;
use ygo_arbiter::messages::{Loc, Msg, parse};
use ygo_core::constants::{MSG_SHUFFLE_EXTRA, MSG_SHUFFLE_HAND, MSG_SHUFFLE_SET_CARD, MSG_SWAP_GRAVE_DECK};

/// The core that produced a stream's message bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Core {
    /// tsoj's patched Rust core (`third_party/ygopro-core-rust`): this library's own engine.
    Rust,
    /// The standard edo9300 C++ core (`third_party/ygopro-core`) and EDOPro's server.
    Cpp,
}

impl Core {
    pub fn name(self) -> &'static str {
        match self {
            Core::Rust => "rust",
            Core::Cpp => "cpp",
        }
    }

    /// The request's optional `"core"` field (`"rust"` when absent, as before this existed).
    pub fn of_request(v: &Value) -> Result<Core, String> {
        match v.get("core").and_then(Value::as_str) {
            None | Some("rust") => Ok(Core::Rust),
            Some("cpp") => Ok(Core::Cpp),
            Some(other) => Err(format!(
                "unknown core {other:?}: a seat stream is \"rust\" (this library's core) or \"cpp\" (the \
                 standard edo9300 core / EDOPro's server)"
            )),
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Reader<'a> {
        Reader { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("message length overflow")?;
        let b = self.buf.get(self.pos..end).ok_or_else(|| {
            format!("standard message truncated: byte {} of {} (the stream is not from the standard core?)", self.pos, self.buf.len())
        })?;
        self.pos = end;
        Ok(b)
    }

    fn u8(&mut self) -> Result<u32, String> {
        Ok(self.take(1)?[0] as u32)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn loc(&mut self) -> Result<Loc, String> {
        let (con, loc, seq, pos) = (self.u8()?, self.u8()?, self.u32()?, self.u32()?);
        Ok(Loc { con, loc, seq, pos })
    }

    /// No byte may be left: a trailer here means the message came from the patched core.
    fn done(&self, m: Msg) -> Result<Msg, String> {
        if self.pos != self.buf.len() {
            return Err(format!(
                "{}: {} byte(s) after the standard fields: this message is from the patched Rust core, \
                 the stream is not the standard format",
                m.name(),
                self.buf.len() - self.pos
            ));
        }
        Ok(m)
    }
}

/// Parses one message of `core`'s format (its type byte, then the body).
pub fn parse_message(raw: &[u8], core: Core) -> Result<Msg, String> {
    match core {
        Core::Rust => parse(raw).map_err(|e| e.to_string()),
        Core::Cpp => parse_standard(raw),
    }
}

fn parse_standard(raw: &[u8]) -> Result<Msg, String> {
    let Some(&mtype) = raw.first() else { return Err("empty message".into()) };
    if !matches!(mtype as u32, MSG_SHUFFLE_HAND | MSG_SHUFFLE_EXTRA | MSG_SHUFFLE_SET_CARD | MSG_SWAP_GRAVE_DECK) {
        return parse(raw).map_err(|e| e.to_string()); // identical in both cores
    }
    let mut r = Reader::new(raw);
    r.pos = 1;
    let m = match mtype as u32 {
        MSG_SHUFFLE_HAND | MSG_SHUFFLE_EXTRA => {
            // (the standard core writes the bare code: a face-up card has no flag, so `public` is
            // false for every card)
            let player = r.u8()?;
            let n = r.u32()? as usize;
            let codes = (0..n).map(|_| r.u32()).collect::<Result<Vec<_>, _>>()?;
            let public = vec![false; codes.len()];
            if mtype as u32 == MSG_SHUFFLE_HAND {
                // `prev: None` (the serde default, absent from the item's JSON) is the sentinel for
                // "this seat cannot know it": the standard core never sends it, and `seat_track`
                // fills it from the owner's own hand order only when the copy mapping is unique.
                // The reconstruction's comparison accepts an unknown `prev` only for such a stream
                // (`bot/belief/replay/step.rs same_observed`); a known one must still match.
                Msg::ShuffleHand { player, codes, public, prev: None }
            } else {
                Msg::ShuffleExtra { player, codes, public }
            }
        }
        MSG_SHUFFLE_SET_CARD => {
            let location = r.u8()?;
            let n = r.u8()? as usize;
            let old = (0..n).map(|_| r.loc()).collect::<Result<Vec<_>, _>>()?;
            let overlay = (0..n).map(|_| r.loc()).collect::<Result<Vec<_>, _>>()?;
            // (which card went to which zone is tsoj's trailer: nobody but the controller knows it)
            Msg::ShuffleSetCard { location, old, overlay, new: None }
        }
        _ => {
            // SWAP_GRAVE_DECK: `u8 player, u32 main_count`, then (the standard core) `u32 n, n bytes`.
            let player = r.u8()?;
            let main_count = r.u32()?;
            let extra_mask = if r.pos == raw.len() {
                String::new() // a stream without the mask: the arbiter uses the player byte only
            } else {
                let n = r.u32()? as usize;
                let bits = r.take(n)?;
                bits.iter().map(|b| format!("{b:02x}")).collect()
            };
            Msg::SwapGraveDeck { player, main_count, extra_mask }
        }
    };
    r.done(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ygo_core::constants::LOCATION_MZONE;

    fn hand_std() -> Vec<u8> {
        let mut b = vec![MSG_SHUFFLE_HAND as u8, 0];
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&111u32.to_le_bytes());
        b.extend_from_slice(&222u32.to_le_bytes());
        b
    }

    fn loc(con: u8, loc: u8, seq: u32, pos: u32) -> Vec<u8> {
        let mut b = vec![con, loc];
        b.extend_from_slice(&seq.to_le_bytes());
        b.extend_from_slice(&pos.to_le_bytes());
        b
    }

    #[test]
    fn standard_shuffle_hand_has_no_prev() {
        let m = parse_message(&hand_std(), Core::Cpp).unwrap();
        match m {
            Msg::ShuffleHand { player, codes, public, prev } => {
                assert_eq!((player, codes, public, prev), (0, vec![111, 222], vec![false, false], None));
            }
            other => panic!("{other:?}"),
        }
        // the patched core's extra bytes are named, not silently swallowed
        let mut rust = hand_std();
        rust[0] = MSG_SHUFFLE_HAND as u8;
        rust.extend_from_slice(&[1, 0]);
        assert!(parse_message(&rust, Core::Cpp).unwrap_err().contains("patched Rust core"));
        // and the standard bytes are not valid for the patched parser
        assert!(parse_message(&hand_std(), Core::Rust).is_err());
    }

    #[test]
    fn standard_shuffle_set_card_has_no_new_zones() {
        let mut b = vec![MSG_SHUFFLE_SET_CARD as u8, LOCATION_MZONE as u8, 2];
        b.extend(loc(0, LOCATION_MZONE as u8, 0, 0x8));
        b.extend(loc(0, LOCATION_MZONE as u8, 1, 0x8));
        b.extend(loc(1, 0, 0, 0));
        b.extend(loc(1, 0, 0, 0));
        match parse_message(&b, Core::Cpp).unwrap() {
            Msg::ShuffleSetCard { location, old, overlay, new } => {
                assert_eq!(location, LOCATION_MZONE);
                assert_eq!(old.len(), 2);
                assert_eq!(overlay.len(), 2);
                assert_eq!(new, None);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn swap_grave_deck_reads_the_standard_mask() {
        let mut b = vec![MSG_SWAP_GRAVE_DECK as u8, 0];
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.push(0b01);
        match parse_message(&b, Core::Cpp).unwrap() {
            Msg::SwapGraveDeck { player, main_count, extra_mask } => {
                assert_eq!((player, main_count, extra_mask.as_str()), (0, 2, "01"));
            }
            other => panic!("{other:?}"),
        }
        // the same message with no mask at all (older readers) still parses
        let mut short = b[..6].to_vec();  // type, player, u32 main_count
        short[1] = 1;
        match parse_message(&short, Core::Cpp).unwrap() {
            Msg::SwapGraveDeck { player, main_count, extra_mask } => {
                assert_eq!((player, main_count, extra_mask.as_str()), (1, 2, ""));
            }
            other => panic!("{other:?}"),
        }
    }
}
