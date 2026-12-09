//! EDOPro response bytes to canonical env option-index sequences.

use decklight_core::constants as C;
use ygoenv_sys::{Decision, MAX_OPTIONS};

pub const NODE_BUDGET: usize = 200_000;
const MAX_DEPTH: usize = 64;

/// A card-list response (`SELECT_CARD` / `SELECT_TRIBUTE` / `SELECT_SUM`:
/// int32 type -1..3) as its sorted card indices; None when `resp` is not one. Type 3 is the bitfield
/// (`i32` 3, then bit `i` = card index `i`); types 0, 1 and 2 are index lists of u32/u16/u8 entries.
pub fn response_cards(resp: &[u8]) -> Option<Vec<u32>> {
    if resp.len() < 4 {
        return None;
    }
    let t = i32::from_le_bytes(resp[..4].try_into().ok()?);
    if t == 3 {
        let mask = &resp[4..];
        return Some(
            (0..8 * mask.len()).filter(|i| mask[i / 8] >> (i % 8) & 1 != 0).map(|i| i as u32).collect(),
        );
    }
    if !(0..=2).contains(&t) {
        return None;
    }
    if resp.len() < 8 {
        return None;
    }
    let n = u32::from_le_bytes(resp[4..8].try_into().ok()?) as usize;
    let w = [4usize, 2, 1][t as usize];
    if n.checked_mul(w)?.checked_add(8)? != resp.len() {
        return None;
    }
    let mut out: Vec<u32> = (0..n)
        .map(|i| {
            let p = 8 + i * w;
            match w {
                4 => u32::from_le_bytes(resp[p..p + 4].try_into().unwrap()),
                2 => u16::from_le_bytes(resp[p..p + 2].try_into().unwrap()) as u32,
                _ => resp[p] as u32,
            }
        })
        .collect();
    out.sort_unstable();
    if out.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    Some(out)
}

/// Interpret only messages whose core processor accepts the card-list encoding as card lists.
/// The generated reply supplies the canonical length for exact-byte messages.
pub fn same(msg: i32, generated: &[u8], original: &[u8]) -> bool {
    if !matches!(msg as u32, C::MSG_SELECT_CARD | C::MSG_SELECT_TRIBUTE | C::MSG_SELECT_SUM) {
        return generated == original;
    }
    if generated == (-1i32).to_le_bytes() {
        return generated == original;
    }
    response_cards(generated).is_some_and(|cards| response_cards(original) == Some(cards))
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub nodes: usize,
    pub bounded: bool,
    pub msg_type: i32,
}

pub fn choices_for_response(dec: &Decision, resp: &[u8], auto_single: bool) -> Option<Vec<usize>> {
    choices_for_response_stats(dec, resp, auto_single, None)
}

pub fn choices_for_response_stats(
    dec: &Decision, resp: &[u8], auto_single: bool, stats: Option<&mut Stats>,
) -> Option<Vec<usize>> {
    let mut budget = NODE_BUDGET as i64;
    let out = match_path(dec, resp, auto_single, MAX_DEPTH, &mut budget);
    if let Some(s) = stats {
        *s = Stats {
            nodes: (NODE_BUDGET as i64 - budget) as usize,
            bounded: budget == 0 || matches!(&out, Err(e) if e.starts_with("option search exceeded")),
            msg_type: dec.msg_type(),
        };
    }
    out.ok().flatten()
}

/// Shortest submitted path, then ascending lexicographic order. Iterative deepening bounds
/// live decision clones by depth. Each attempted option is charged to the shared work budget.
pub fn match_path(
    dec: &Decision, want: &[u8], auto_single: bool, max_depth: usize, budget: &mut i64,
) -> Result<Option<Vec<usize>>, String> {
    let mut path = Vec::new();
    for depth in 0..=max_depth.min(MAX_DEPTH) {
        let mut deeper = false;
        if search(dec, want, auto_single, depth, budget, &mut path, &mut deeper, 0)? {
            return Ok(Some(path));
        }
        if !deeper {
            return Ok(None);
        }
    }
    Err("option search exceeded its depth limit".into())
}

#[allow(clippy::too_many_arguments)]
fn search(
    dec: &Decision, want: &[u8], auto_single: bool, depth: usize, budget: &mut i64,
    path: &mut Vec<usize>, deeper: &mut bool, physical_depth: usize,
) -> Result<bool, String> {
    let n = dec.options().len().min(MAX_OPTIONS);
    let forced = auto_single && n == 1;
    if n == 0 {
        return Ok(false);
    }
    if !forced && depth == 0 {
        *deeper = true;
        return Ok(false);
    }
    if physical_depth == MAX_DEPTH {
        return Err("option search exceeded its depth limit".into());
    }
    for i in 0..n {
        if *budget <= 0 {
            return Err("option search exceeded its work budget".into());
        }
        *budget -= 1;
        let mut child = dec.clone_handle()?;
        if !forced {
            path.push(i);
        }
        let found = match child.choose(i as i32)? {
            Some(out) => same(dec.msg_type(), &out, want),
            None => search(
                &child, want, auto_single, depth - usize::from(!forced), budget,
                path, deeper, physical_depth + 1,
            )?,
        };
        if found {
            return Ok(true);
        }
        if !forced {
            path.pop();
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::engine;

    #[test]
    fn fixed_decision_inverts_its_response() {
        let e = engine();
        // MSG_SELECT_YESNO: type, player, desc u64 -> two options (YES=1, NO=0).
        let mut msg = vec![0x0D, 0];
        msg.extend_from_slice(&0u64.to_le_bytes());
        let d = Decision::new(&e, &msg, &[]).unwrap();
        assert_eq!(d.options().len(), 2);
        assert_eq!(choices_for_response(&d, &1i32.to_le_bytes(), false), Some(vec![0]));
        assert_eq!(choices_for_response(&d, &0i32.to_le_bytes(), false), Some(vec![1]));
        assert_eq!(choices_for_response(&d, &[9, 9], false), None);
    }

    /// A `SELECT_CARD` message (MSG_SELECT_CARD, 0x0F) with `n` cards in hand, `min`/`max` picks.
    fn select_card(n: u32, min: u32, max: u32) -> Vec<u8> {
        let mut msg = vec![0x0F, 0];
        msg.push(u8::from(min == 0)); // cancelable
        msg.extend_from_slice(&min.to_le_bytes());
        msg.extend_from_slice(&max.to_le_bytes());
        msg.extend_from_slice(&n.to_le_bytes());
        for i in 0..n {
            msg.extend_from_slice(&(1000 + i).to_le_bytes()); // code
            msg.extend_from_slice(&[0, 1]); // controller, location (deck)
            msg.extend_from_slice(&i.to_le_bytes()); // sequence
            msg.extend_from_slice(&0u32.to_le_bytes()); // position
        }
        msg
    }

    /// EDOPro clients pick cards as a bitfield (type 3), our env as an index list (type 2): the core reads them
    /// the same (`parse_response_cards`), so the inverse must too (an imported product6 replay picks this way).
    #[test]
    fn card_bitfield_and_index_list_invert_alike() {
        let e = engine();
        // One card out of three: the env takes option 1, whose response is type 2 [1].
        let d = Decision::new(&e, &select_card(3, 1, 1), &[]).unwrap();
        let index_list = [2u8, 0, 0, 0, 1, 0, 0, 0, 1];
        let bitfield = [3u8, 0, 0, 0, 0b010];
        assert_eq!(choices_for_response(&d, &index_list, false), Some(vec![1]));
        assert_eq!(choices_for_response(&d, &bitfield, false), Some(vec![1]));
        assert!(same(0xF, &index_list, &bitfield));
        assert!(!same(0xF, &bitfield, &[3, 0, 0, 0, 0b1000]), "bit 3 is no card of three");

        // min 0, max 2: one card then FINISH (option 2 once card 1 is picked: cards 0, 2, finish).
        let d = Decision::new(&e, &select_card(3, 0, 2), &[]).unwrap();
        assert_eq!(choices_for_response(&d, &[3, 0, 0, 0, 0b010], false), Some(vec![1, 2]));
        // Two cards auto-send at max: pick 0 then the (re-indexed) card 2.
        assert_eq!(choices_for_response(&d, &[3, 0, 0, 0, 0b101], false), Some(vec![0, 1]));
        assert_eq!(choices_for_response(&d, &[3, 0, 0, 0, 0b1000], false), None);
    }

    #[test]
    fn exact_scalar_bytes_and_supported_list_encodings() {
        let scalar = 3i32.to_le_bytes();
        let padded = [3, 0, 0, 0, 0];
        assert!(same(C::MSG_SELECT_OPTION as i32, &scalar, &scalar));
        assert!(!same(C::MSG_SELECT_OPTION as i32, &scalar, &padded));
        let types = [C::MSG_SELECT_CARD, C::MSG_SELECT_SUM, C::MSG_SELECT_TRIBUTE];
        let index8 = [2, 0, 0, 0, 2, 0, 0, 0, 1, 0];
        let index16 = [1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0];
        let index32 = [0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];
        let bitfield = [3, 0, 0, 0, 3];
        for msg in types {
            for reply in [index16.as_slice(), &index32, &bitfield] {
                assert!(same(msg as i32, &index8, reply));
            }
            for reply in [&[2, 0, 0, 0, 2, 0, 0, 0, 1, 1][..],
                          &[2, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0][..]] {
                assert!(!same(msg as i32, &index8, reply));
            }
        }
        assert!(!same(C::MSG_SELECT_UNSELECT_CARD as i32, &index8, &bitfield));
    }

    #[test]
    fn equivalent_compound_paths_choose_the_lexicographic_first() {
        let e = engine();
        let mut msg = select_card(3, 2, 2);
        let duplicate_code = msg[15..19].to_vec();
        msg[29..33].copy_from_slice(&duplicate_code);
        let d = Decision::new(&e, &msg, &[]).unwrap();
        let original = [3, 0, 0, 0, 0b011];
        for (a, b) in [(0, 0), (1, 0)] {
            let mut branch = d.clone_handle().unwrap();
            assert!(branch.choose(a).unwrap().is_none());
            let generated = branch.choose(b).unwrap().unwrap();
            assert_ne!(generated, original);
            assert!(same(d.msg_type(), &generated, &original));
        }
        assert_eq!(choices_for_response(&d, &original, false), Some(vec![0, 0]));
        let mut budget = 1;
        assert!(match_path(&d, &original, false, 8, &mut budget).is_err());
        assert_eq!(budget, 0);
    }

    /// Client mode builds decisions from a remote server's bytes: truncated or random select messages must be
    /// errors (the C++ reader is bounds-checked), never an over-read or a crash.
    #[test]
    fn malformed_select_messages_are_errors() {
        let e = engine();
        // MSG_SELECT_EFFECTYN: type, player, card info (code u32, con u8, loc u8, seq u32, pos u32), desc u64.
        let mut full = vec![0x0C, 0];
        full.extend_from_slice(&89631139u32.to_le_bytes());
        full.extend_from_slice(&[0, 4]);
        full.extend_from_slice(&0u32.to_le_bytes());
        full.extend_from_slice(&1u32.to_le_bytes());
        full.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(Decision::new(&e, &full, &[]).unwrap().options().len(), 2);
        for n in 1..full.len() {
            assert!(Decision::new(&e, &full[..n], &[]).is_err(), "truncated at {n} accepted");
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for t in 0..=255u8 {
            for _ in 0..200 {
                let len = 1 + (next() % 48) as usize;
                let mut m: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                m[0] = t;
                if let Ok(mut d) = Decision::new(&e, &m, &[89631139]) {
                    let n = d.options().len();
                    for i in 0..n.min(3) {
                        let _ = d.choose(i as i32);
                    }
                    let _ = d.choose(n as i32 + 5);
                }
            }
        }
    }
}
