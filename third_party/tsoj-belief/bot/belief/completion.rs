//! Guessing the unknown part of the opponent's deck list.
//!
//! [`Completion`] is the interface; [`VanillaCompletion`] fills with effect-less cards. (The
//! corpus completion of the original crate is not copied: it reads a numpy index through the
//! `zip` crate and the reconstruction path does not call it.)

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use ygo_core::constants::*;
use ygo_core::types::CardData;

use crate::belief::script_index::win_condition_codes;
use crate::belief::tracker::Need;
use ygo_arbiter::game::card_db;
use crate::paths::card_scripts_dir;
use ygo_arbiter::pyrandom::PyRandom;

/// Levels a monster Set (or Normal Summoned) with that many Tributes can have at all: effects
/// can lower the Tributes a monster needs, so only a lower bound.
pub fn tribute_levels_any(tributes: u32) -> std::ops::Range<u32> {
    match tributes {
        0 => 0..13,
        1 => 5..13,
        _ => 7..13,
    }
}

pub fn tribute_levels(tributes: u32) -> std::ops::Range<u32> {
    match tributes {
        0 => 0..5,
        1 => 5..7,
        _ => 7..13,
    }
}

/// Monsters that can be Set in the spell/trap zone (EFFECT_MONSTER_SSET, e.g. the "Artifact"
/// monsters), read from the card scripts.
pub fn monster_sset_codes() -> &'static HashSet<u32> {
    static S: OnceLock<HashSet<u32>> = OnceLock::new();
    S.get_or_init(|| {
        let mut out = HashSet::new();
        for sub in ["official", "pre-release", "unofficial"] {
            let Ok(rd) = std::fs::read_dir(card_scripts_dir().join(sub)) else { continue };
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(code) = name.strip_prefix('c').and_then(|n| n.strip_suffix(".lua")).and_then(|n| n.parse::<u32>().ok()) else {
                    continue;
                };
                if let Ok(b) = std::fs::read(e.path())
                    && String::from_utf8_lossy(&b).contains("EFFECT_MONSTER_SSET")
                {
                    out.insert(code);
                }
            }
        }
        out
    })
}

pub fn is_extra_deck(c: &CardData) -> bool {
    c.type_ & TYPE_MONSTER != 0 && c.type_ & (TYPE_FUSION | TYPE_SYNCHRO | TYPE_XYZ | TYPE_LINK) != 0
}

/// Whether a card can be the hidden card with requirement `need`: Set in a spell/trap zone, Set
/// in the field zone, Set in a monster zone (with that many Tributes), summoned face-down.
pub fn fits_need(card: Option<&CardData>, need: Need, usual: bool) -> bool {
    let Some(card) = card else { return false };
    match need {
        Need::St => {
            if card.type_ & TYPE_MONSTER != 0 {
                return monster_sset_codes().contains(&card.code);
            }
            card.type_ & (TYPE_SPELL | TYPE_TRAP) != 0 && card.type_ & TYPE_FIELD == 0
        }
        Need::Field => card.type_ & TYPE_SPELL != 0 && card.type_ & TYPE_FIELD != 0,
        Need::Mset(t) => {
            if card.type_ & TYPE_MONSTER == 0 || is_extra_deck(card) {
                return false;
            }
            (if usual { tribute_levels(t) } else { tribute_levels_any(t) }).contains(&card.level)
        }
        Need::Monster => card.type_ & TYPE_MONSTER != 0 && !is_extra_deck(card),
    }
}

/// The card data of a code, if the database knows it.
pub fn card(code: u32) -> Option<&'static CardData> {
    card_db().cards.get(&code)
}

fn is_alt_art(c: &CardData) -> bool {
    c.alias != 0 && (c.alias as i64 - c.code as i64).abs() < 10
}

/// Alternate artworks behave exactly like the original card: the original's code (decks.canonical_code).
pub fn canonical_code(code: u32) -> u32 {
    match card(code) {
        Some(c) if is_alt_art(c) && card_db().cards.contains_key(&c.alias) => c.alias,
        _ => code,
    }
}

/// Given the known cards of a deck, guess the missing ones.
pub trait Completion: Send + Sync {
    /// (main, extra) fills; `present`: the other known cards of the game (both players'). An error
    /// where the Python completion raises RuntimeError (e.g. a filler pool exhausted).
    fn complete(&self, known_main: &[u32], known_extra: &[u32], n_main: usize, n_extra: usize, present: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String>;

    /// Like `complete`, but a random draw from the completion's guesses (by default `complete`'s
    /// cards in a random order).
    fn sample(&self, known_main: &[u32], known_extra: &[u32], n_main: usize, n_extra: usize, present: &[u32], rng: &mut PyRandom) -> Result<(Vec<u32>, Vec<u32>), String> {
        let (mut main, mut extra) = self.complete(known_main, known_extra, n_main, n_extra, present)?;
        rng.shuffle(&mut main);
        rng.shuffle(&mut extra);
        Ok((main, extra))
    }

    /// Codes for a hidden card of a known kind that was never revealed, the likeliest first
    /// (`known`: the other known cards of its deck); by default effect-less ones.
    fn stand_ins(&self, need: Need, _known: &[u32]) -> Vec<u32> {
        VanillaCompletion::get().stand_ins(need, &[])
    }
}

fn fill(pool: &[u32], known: &[u32], n: usize) -> Result<Vec<u32>, String> {
    let mut counts: HashMap<u32, u32> = HashMap::new();
    for &c in known {
        let k = card(c).filter(|d| d.alias != 0).map_or(c, |d| d.alias);
        *counts.entry(k).or_default() += 1;
    }
    let mut out = Vec::new();
    while out.len() < n {
        let mut progressed = false;
        for &code in pool {
            if out.len() >= n {
                break;
            }
            let k = counts.entry(code).or_default();
            if *k < 3 {
                *k += 1;
                out.push(code);
                progressed = true;
            }
        }
        if !progressed {
            return Err("filler pool exhausted".into());
        }
    }
    Ok(out)
}

/// Fills unknown cards with effect-less cards (never interferes with the game).
pub struct VanillaCompletion {
    /// every Normal Monster of the pool (sorted by code)
    pub vanillas: Vec<u32>,
    pub main_pool: Vec<u32>,
    pub extra_pool: Vec<u32>,
    pub settable_monsters_all: Vec<u32>,
    pub settable_spells: Vec<u32>,
}

impl VanillaCompletion {
    pub fn get() -> &'static VanillaCompletion {
        static V: OnceLock<VanillaCompletion> = OnceLock::new();
        V.get_or_init(VanillaCompletion::new)
    }

    fn new() -> VanillaCompletion {
        let db = card_db();
        let wins = win_condition_codes(); // (never: e.g. Exodia pieces, a guessed hand would win)
        let ot = |c: u32| db.ots.get(&c).copied().unwrap_or(0);
        let sorted = |f: &dyn Fn(&CardData) -> bool| -> Vec<u32> {
            let mut v: Vec<u32> = db.cards.values().filter(|c| f(c)).map(|c| c.code).collect();
            v.sort();
            v
        };
        let vanillas = sorted(&|c| c.type_ == TYPE_MONSTER | TYPE_NORMAL && c.alias == 0 && ot(c.code) & 0x3 != 0 && !wins.contains(&c.code));
        let main_pool: Vec<u32> = vanillas.iter().copied().take(60).collect();
        let extra_pool: Vec<u32> = sorted(&|c| c.type_ == TYPE_MONSTER | TYPE_FUSION && c.alias == 0 && ot(c.code) & 0x3 != 0).into_iter().take(30).collect();
        let level = |c: u32| db.cards[&c].level;
        let mut settable_monsters_all = Vec::new();
        for levels in [1..5, 5..7, 7..13] {
            settable_monsters_all.extend(vanillas.iter().copied().filter(|&c| levels.contains(&level(c))).take(6));
        }
        // (then one of each race and Level band: a hidden monster's race can matter)
        for levels in [1..5, 5..7, 7..13] {
            let mut seen_races = HashSet::new();
            for &c in &vanillas {
                let d = &db.cards[&c];
                if levels.contains(&d.level) && !seen_races.contains(&d.race) && !settable_monsters_all.contains(&c) {
                    seen_races.insert(d.race);
                    settable_monsters_all.push(c);
                }
            }
        }
        let normal_st = sorted(&|c| (c.type_ == TYPE_SPELL || c.type_ == TYPE_TRAP) && c.alias == 0 && ot(c.code) & 0x3 != 0);
        // the lowest codes, plus some spread over the whole range
        let step = ((normal_st.len() as i64 - 10) / 30).max(1) as usize;
        let mut settable_spells: Vec<u32> = normal_st.iter().copied().take(10).collect();
        settable_spells.extend(normal_st.iter().copied().skip(10).step_by(step));
        settable_spells.extend(sorted(&|c| c.type_ == TYPE_SPELL | TYPE_FIELD && c.alias == 0 && ot(c.code) & 0x3 != 0).into_iter().take(5));
        VanillaCompletion { vanillas, main_pool, extra_pool, settable_monsters_all, settable_spells }
    }
}

impl Completion for VanillaCompletion {
    fn complete(&self, known_main: &[u32], known_extra: &[u32], n_main: usize, n_extra: usize, _present: &[u32]) -> Result<(Vec<u32>, Vec<u32>), String> {
        Ok((fill(&self.main_pool, known_main, n_main)?, fill(&self.extra_pool, known_extra, n_extra)?))
    }

    fn stand_ins(&self, need: Need, _known: &[u32]) -> Vec<u32> {
        let pool = match need {
            Need::St | Need::Field => &self.settable_spells,
            Need::Mset(_) => &self.settable_monsters_all,
            Need::Monster => &self.main_pool,
        };
        pool.iter().copied().filter(|&c| fits_need(card(c), need, true)).collect()
    }
}
