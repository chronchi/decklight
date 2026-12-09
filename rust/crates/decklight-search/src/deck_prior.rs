//! Port of `decklight.search.deck_prior`'s opponent-deck prior (`DeckPrior` and the one-sampler spec).
//!
//! The product search (`scripts/app/product.sh` -> `--opp-deck-prior data/cache/wsp_prior/public`)
//! builds `DeckPrior.from_dirs([...], known=engine.cards)`; every honest world then picks a candidate list with
//! `pick(rng, seen_codes, exclude, exclude_lists, sizes)` (`determinize._propose_prior`, `belief_world._completion`)
//! and fills the opponent's hidden slots from it (`fill_codes`). This module reproduces that path exactly:
//! the same sorted `.ydk` load, the same per-directory weight normalisation, the same `log_eps` miss cost, the same
//! `NEAR_DUP` exclusion, and the same `rng.random()` cumulative draw, so a seed picks the same deck as Python.
//!
//! Only the classes this spec reaches are ported: `GuesserPrior`, `ListPrior` and `MixPrior` are not (a sampler
//! spec that names `lists`/`guess` is rejected with an explicit error rather than silently approximated).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::pyrandom::Random;

/// One candidate list of the pool (`PriorDeck`).
#[derive(Clone, Debug, PartialEq)]
pub struct PriorDeck {
    pub name: String,
    pub main: Vec<u32>,
    pub extra: Vec<u32>,
    pub weight: f64,
    pub counts: HashMap<u32, i64>,
}

impl PriorDeck {
    pub fn new(name: impl Into<String>, main: Vec<u32>, extra: Vec<u32>, weight: f64) -> PriorDeck {
        let mut counts = HashMap::new();
        for &c in main.iter().chain(extra.iter()) {
            *counts.entry(c).or_insert(0) += 1;
        }
        PriorDeck { name: name.into(), main, extra, weight, counts }
    }
}

/// A near-duplicate of an excluded list is that list (`DeckPrior.NEAR_DUP`).
pub const NEAR_DUP: f64 = 0.9;

/// A weighted pool of decklists; `pick` draws one conditioned on the opponent's seen codes.
#[derive(Clone, Debug)]
pub struct DeckPrior {
    pub decks: Vec<PriorDeck>,
    pub cond: bool,
    pub log_eps: f64,
    pub picks: HashMap<String, u64>,
    pub dropped: Vec<String>,
    near_cache: HashMap<Vec<Vec<u32>>, Vec<usize>>,
}

impl DeckPrior {
    /// `DeckPrior.__init__`: empty pools and an `eps` outside (0, 1) are errors.
    pub fn new(decks: Vec<PriorDeck>, cond: bool, eps: f64) -> Result<DeckPrior, String> {
        if decks.is_empty() {
            return Err("DeckPrior: empty deck pool".into());
        }
        if !(0.0 < eps && eps < 1.0) {
            return Err(format!("DeckPrior: eps must be in (0, 1), got {eps}"));
        }
        Ok(DeckPrior {
            decks,
            cond,
            log_eps: eps.ln(),
            picks: HashMap::new(),
            dropped: Vec::new(),
            near_cache: HashMap::new(),
        })
    }

    /// `DeckPrior.from_dirs`: every `*.ydk` in `dirs`, sorted the way Python sorts them.
    ///
    /// Weights: `<dir>/weights.json` (`{stem: weight}`) when present, else 1 per deck; each directory's weights are
    /// normalised to sum 1 (equal total mass per directory). `known` mirrors the engine card table (`.get(code)`):
    /// a deck with a code the table lacks is dropped and its stem is recorded in `self.dropped`.
    pub fn from_dirs(
        dirs: &[PathBuf],
        known: Option<&dyn Fn(u32) -> bool>,
        cond: bool,
        eps: f64,
    ) -> Result<DeckPrior, String> {
        let mut decks: Vec<PriorDeck> = Vec::new();
        let mut dropped: Vec<String> = Vec::new();
        for d in dirs {
            let files = sorted_ydk_files(d);
            if files.is_empty() {
                return Err(format!("DeckPrior: no .ydk in {}", d.display()));
            }
            let wfile = d.join("weights.json");
            let wmap: BTreeMap<String, f64> = if wfile.exists() {
                let text = fs::read_to_string(&wfile).map_err(|e| format!("{}: {e}", wfile.display()))?;
                let v: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", wfile.display()))?;
                let obj = v.as_object().ok_or_else(|| format!("{}: not a JSON object", wfile.display()))?;
                obj.iter()
                    .map(|(k, w)| {
                        w.as_f64()
                            .map(|f| (k.clone(), f))
                            .ok_or_else(|| format!("{}: weight of {k} is not a number", wfile.display()))
                    })
                    .collect::<Result<_, _>>()?
            } else {
                BTreeMap::new()
            };
            let mut raw: Vec<(String, decklight_cards::Deck, f64)> = Vec::new();
            for f in files {
                let stem = match f.file_stem().and_then(|s| s.to_str()) {
                    Some(s) => s.to_string(),
                    None => continue,
                };
                let text = fs::read_to_string(&f).map_err(|e| format!("{}: {e}", f.display()))?;
                let y = decklight_cards::parse_ydk(&text);
                let bad = known.is_some_and(|k| y.main.iter().chain(y.extra.iter()).any(|&c| !k(c)));
                if bad {
                    dropped.push(stem);
                    continue;
                }
                let weight = wmap.get(&stem).copied().unwrap_or(1.0);
                raw.push((stem, y, weight));
            }
            // Python's `sum` over the (already filtered) raw list, left to right; the accumulator is a float here
            // because every weight was cast by `float(...)`.
            let mut tot = 0.0f64;
            for (_, _, w) in &raw {
                tot += *w;
            }
            for (stem, y, w) in raw {
                decks.push(PriorDeck::new(stem, y.main, y.extra, w / tot));
            }
        }
        let mut out = DeckPrior::new(decks, cond, eps)?;
        out.dropped = dropped;
        Ok(out)
    }

    /// Indices of stored decks that are an excluded list or a near-duplicate of one (cached per list set).
    fn near(&mut self, exclude_lists: &[Vec<u32>]) -> Vec<usize> {
        if exclude_lists.is_empty() {
            return Vec::new();
        }
        let mut key: Vec<Vec<u32>> = exclude_lists
            .iter()
            .map(|x| {
                let mut y = x.clone();
                y.sort_unstable();
                y
            })
            .collect();
        key.sort_unstable();
        if let Some(got) = self.near_cache.get(&key) {
            return got.clone();
        }
        let mut hit: Vec<usize> = Vec::new();
        for x in &key {
            let mut cx: HashMap<u32, i64> = HashMap::new();
            for &c in x {
                *cx.entry(c).or_insert(0) += 1;
            }
            let need = NEAR_DUP * (x.len().max(1) as f64);
            for (i, d) in self.decks.iter().enumerate() {
                let mut shared = 0i64;
                for (c, n) in &cx {
                    shared += (*n).min(d.counts.get(c).copied().unwrap_or(0));
                }
                if shared as f64 >= need {
                    hit.push(i);
                }
            }
        }
        hit.sort_unstable();
        hit.dedup();
        self.near_cache.insert(key, hit.clone());
        hit
    }

    /// Unnormalised log posterior per deck (`-inf` for excluded decks). A seen copy that `D` does not contain costs
    /// `log(eps)` (D can still explain it: side decks, tech, a different version of the list).
    pub fn log_weights(
        &mut self,
        seen_codes: &[u32],
        exclude: &HashSet<String>,
        exclude_lists: &[Vec<u32>],
    ) -> Vec<f64> {
        let mut seen: Vec<(u32, i64)> = Vec::new();
        let mut seen_idx: HashMap<u32, usize> = HashMap::new();
        for &c in seen_codes {
            if let Some(&i) = seen_idx.get(&c) {
                seen[i].1 += 1;
            } else {
                seen_idx.insert(c, seen.len());
                seen.push((c, 1));
            }
        }
        let near = self.near(exclude_lists);
        let near_set: HashSet<usize> = near.into_iter().collect();
        let mut out = Vec::with_capacity(self.decks.len());
        for (i, d) in self.decks.iter().enumerate() {
            if exclude.contains(&d.name) || near_set.contains(&i) {
                out.push(f64::NEG_INFINITY);
                continue;
            }
            let mut lw = d.weight.ln();
            if self.cond {
                let mut miss: i64 = 0;
                for &(c, n) in &seen {
                    miss += (n - d.counts.get(&c).copied().unwrap_or(0)).max(0);
                }
                lw += miss as f64 * self.log_eps;
            }
            out.push(lw);
        }
        out
    }

    /// `DeckPrior.pick`: draw one deck by `rng.random()` over the normalised posterior; returns its pool index.
    ///
    /// `sizes` is accepted for the interface and ignored, as in Python. `exclude_lists` are lists the world may not
    /// pick (the Determinizer's true list) and their near-duplicates; `exclude` holds deck names.
    pub fn pick_index(
        &mut self,
        rng: &mut Random,
        seen_codes: &[u32],
        exclude: &HashSet<String>,
        exclude_lists: &[Vec<u32>],
        _sizes: Option<(usize, usize)>,
    ) -> Result<usize, String> {
        let lw = self.log_weights(seen_codes, exclude, exclude_lists);
        let mut m = f64::NEG_INFINITY;
        for &x in &lw {
            if x > m {
                m = x;
            }
        }
        if m == f64::NEG_INFINITY {
            return Err("DeckPrior: every deck is excluded".into());
        }
        let ws: Vec<f64> = lw.iter().map(|&x| (x - m).exp()).collect();
        let mut total = 0.0f64;
        for &w in &ws {
            total += w;
        }
        let r = rng.random() * total;
        let mut acc = 0.0f64;
        for (i, &w) in ws.iter().enumerate() {
            acc += w;
            if r < acc {
                *self.picks.entry(self.decks[i].name.clone()).or_insert(0) += 1;
                return Ok(i);
            }
        }
        for i in (0..self.decks.len()).rev() {
            if ws[i] > 0.0 {
                *self.picks.entry(self.decks[i].name.clone()).or_insert(0) += 1;
                return Ok(i);
            }
        }
        Err("DeckPrior: every deck is excluded".into())
    }

    /// `DeckPrior.pick` returning the deck itself (borrowed from the pool).
    pub fn pick(
        &mut self,
        rng: &mut Random,
        seen_codes: &[u32],
        exclude: &HashSet<String>,
        exclude_lists: &[Vec<u32>],
        sizes: Option<(usize, usize)>,
    ) -> Result<&PriorDeck, String> {
        let i = self.pick_index(rng, seen_codes, exclude, exclude_lists, sizes)?;
        Ok(&self.decks[i])
    }
}

/// `fill_codes`: `n` codes, a shuffled draw without replacement from `pool`, padded by draws with replacement from
/// `fallback` (D's own list) when the pool is short. `None` when `n > 0` and both are empty.
pub fn fill_codes(rng: &mut Random, pool: &[u32], n: usize, fallback: &[u32]) -> Option<Vec<u32>> {
    let mut pool = pool.to_vec();
    rng.shuffle(&mut pool);
    let mut out: Vec<u32> = pool.into_iter().take(n).collect();
    if out.len() < n {
        if fallback.is_empty() {
            return None;
        }
        while out.len() < n {
            out.push(fallback[rng.randrange(fallback.len() as u128) as usize]);
        }
    }
    Some(out)
}

fn sorted_ydk_files(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == std::ffi::OsStr::new("ydk")))
            .collect(),
        Err(_) => Vec::new(),
    };
    out.sort();
    out
}

/// Keys `parse_sampler` accepts (`deck_prior.SAMPLER_KEYS`).
pub const SAMPLER_KEYS: [&str; 10] =
    ["prior", "guess", "temp", "knn", "mix", "mode", "lists", "weighted", "wpow", "share"];

/// `name:key=val,...` -> (name, kwargs); an unknown key is an error, so a typo fails before a launch.
pub fn parse_sampler(spec: &str) -> Result<(String, BTreeMap<String, String>), String> {
    let (name, rest) = match spec.split_once(':') {
        Some((n, r)) => (n, r),
        None => (spec, ""),
    };
    let mut kv: BTreeMap<String, String> = BTreeMap::new();
    for part in rest.split(',').filter(|x| !x.is_empty()) {
        let (k, v) = part.split_once('=').ok_or_else(|| {
            format!("sampler spec {spec:?} is not name:key=val,...: not enough values to unpack")
        })?;
        kv.insert(k.to_string(), v.to_string());
    }
    for k in kv.keys() {
        if !SAMPLER_KEYS.contains(&k.as_str()) {
            return Err(format!(
                "unknown sampler key {k:?} in {spec:?} (known: {})",
                SAMPLER_KEYS.join(", ")
            ));
        }
    }
    if name.is_empty() {
        return Err(format!("sampler spec {spec:?} has no name (e.g. 'either:lists=...,guess=...')"));
    }
    Ok((name.to_string(), kv))
}

/// The opponent prior a `name:key=val,...` spec names, or `None` when the spec is the true decklist.
///
/// Only the product path is ported: `prior` -> `DeckPrior.from_dirs` and a spec with no key -> the true decklist.
/// `lists`/`guess` need `ListPrior`/`GuesserPrior`, which this port deliberately does not carry: they are an error.
pub fn build_sampler(
    spec: &str,
    known: Option<&dyn Fn(u32) -> bool>,
) -> Result<Option<DeckPrior>, String> {
    let (_name, kv) = parse_sampler(spec)?;
    if kv.contains_key("lists") || kv.contains_key("guess") {
        return Err(format!(
            "sampler spec {spec:?} needs ListPrior/GuesserPrior, which the Rust port does not carry \
             (only 'prior' and the true decklist are ported)"
        ));
    }
    if let Some(dirs) = kv.get("prior") {
        let dirs: Vec<PathBuf> = dirs.split(';').map(PathBuf::from).collect();
        return DeckPrior::from_dirs(&dirs, known, true, 0.02).map(Some);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deck(name: &str, main: &[u32], extra: &[u32], weight: f64) -> PriorDeck {
        PriorDeck::new(name, main.to_vec(), extra.to_vec(), weight)
    }

    #[test]
    fn log_weights_miss_costs_log_eps() {
        let a = deck("a", &[1, 1, 2, 3], &[9], 0.75);
        let b = deck("b", &[1, 2, 3, 4], &[9], 0.25);
        let mut p = DeckPrior::new(vec![a, b], true, 0.02).unwrap();
        let lw = p.log_weights(&[1, 1, 2, 5], &HashSet::new(), &[]);
        // a: one copy of 5 missing; b: one 5 and one extra 1 missing
        assert_eq!(lw[0].to_bits(), (0.75f64.ln() + 1.0 * 0.02f64.ln()).to_bits());
        assert_eq!(lw[1].to_bits(), (0.25f64.ln() + 2.0 * 0.02f64.ln()).to_bits());
        // cond=False ignores what was seen
        let mut blind = DeckPrior::new(p.decks.clone(), false, 0.02).unwrap();
        assert_eq!(blind.log_weights(&[5], &HashSet::new(), &[])[0].to_bits(), 0.75f64.ln().to_bits());
    }

    #[test]
    fn pick_is_seeded_and_respects_excludes() {
        let p0 = deck("a", &[1, 2, 3], &[], 0.5);
        let p1 = deck("b", &[4, 5, 6], &[], 0.5);
        let mk = || DeckPrior::new(vec![p0.clone(), p1.clone()], true, 0.02).unwrap();
        let mut a = mk();
        let mut b = mk();
        let i = a.pick_index(&mut Random::from_i128(7), &[1], &HashSet::new(), &[], None).unwrap();
        let j = b.pick_index(&mut Random::from_i128(7), &[1], &HashSet::new(), &[], None).unwrap();
        assert_eq!(a.decks[i].name, b.decks[j].name);
        // excluding a name and its list never picks that deck
        let exclude: HashSet<String> = ["a".to_string()].into_iter().collect();
        for seed in 0..20 {
            let mut r = Random::from_i128(seed);
            let i = a.pick_index(&mut r, &[1], &exclude, &[], Some((40, 15))).unwrap();
            assert_eq!(a.decks[i].name, "b");
        }
        // a near-duplicate of an excluded list is excluded too
        let mut p = DeckPrior::new(
            vec![deck("a", &[1, 2, 3, 4], &[], 0.5), deck("a2", &[1, 2, 3, 5], &[], 0.5)],
            true,
            0.02,
        )
        .unwrap();
        let lw = p.log_weights(&[], &HashSet::new(), &[vec![1, 2, 3]]);
        assert_eq!(lw[0], f64::NEG_INFINITY); // 3 of 3 copies >= 0.9 * 3
        assert_eq!(lw[1], f64::NEG_INFINITY); // near duplicate of the same list
        let lw = p.log_weights(&[], &HashSet::new(), &[vec![1, 2, 3, 4]]);
        assert_eq!(lw[0], f64::NEG_INFINITY); // the exact list
        assert_eq!(lw[1].to_bits(), 0.5f64.ln().to_bits()); // 3 of 4 < 0.9 * 4
    }

    #[test]
    fn fill_codes_draws_and_pads() {
        let mut r = Random::from_i128(3);
        let got = fill_codes(&mut r, &[10, 11, 12], 2, &[1, 2]).unwrap();
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|c| [10, 11, 12].contains(c)));
        let mut r = Random::from_i128(3);
        let got = fill_codes(&mut r, &[10], 3, &[7]).unwrap();
        assert_eq!(got, vec![10, 7, 7]);
        let mut r = Random::from_i128(3);
        assert!(fill_codes(&mut r, &[], 1, &[]).is_none());
        assert_eq!(fill_codes(&mut Random::from_i128(3), &[], 0, &[]), Some(Vec::new()));
    }

    #[test]
    fn sampler_specs() {
        let (name, kv) = parse_sampler("prior:prior=a;b").unwrap();
        assert_eq!(name, "prior");
        assert_eq!(kv.get("prior").unwrap(), "a;b");
        assert!(parse_sampler("oops:wat=1").is_err());
        assert!(parse_sampler(":prior=a").is_err());
        assert!(parse_sampler("x:nokey").is_err());
        // a spec with no key is the true decklist
        assert!(build_sampler("true", None).unwrap().is_none());
        // lists/guess are out of scope and fail loud
        assert!(build_sampler("either:lists=x.npz,guess=y.pt", None).is_err());
    }
}
