//! Port of `decklight.search.s1`: the S1 play-time search trigger, bit-identical to the Python oracle.
//!
//! A served lookup table (`config/wsp/s1_lookup.json`) scores a decision that the conf skip already accepted
//! (`play.rs`: window or own turn, `softmax(z_g).max() < conf_skip`) by the mean of two shrunk override-rate cells:
//!
//! - `msg|kinds{n}`: the message type (`global[21]`) x the number of distinct option kinds among the candidates;
//! - `msg|cards{n}`: the message type x the number of distinct non-zero option codes among the candidates (capped 3).
//!
//! A cell the table does not hold takes the base override rate. A decision is searched iff its score is **strictly
//! above** `theta`; exactly at `theta` it is searched with probability `p_tie` from a `random.Random` seeded by
//! `"s1-tie:<game seed>:<decision index>"`, so a game replays identically; below `theta` it is skipped. Otherwise the
//! policy's own move is played.
//!
//! The candidate set comes from `WindowSearch::candidates`, so the score must be taken after it and before any world is
//! sampled (it is side-effect free: no RNG, no engine step), exactly as `play.py` does. The table must be refit if `k`,
//! the window rule or the policy changes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;
use ygoenv_sys::{Obs, ACTION_COLS, MAX_OPTIONS};

use crate::pyrandom::Random;

/// `global` column of the engine message type (which kind of selection the game asks for).
pub const G_MSG: usize = 21;
/// The cards table caps the distinct non-zero option codes at 3 (`lookup_rules.make_keys "msg,cc"`).
pub const CARDS_CAP: i64 = 3;
/// The two tables of the chosen rule, by name in the served JSON.
pub const TABLE_KINDS: &str = "msg,ckk";
pub const TABLE_CARDS: &str = "msg,cc";
pub const FORMAT: &str = "s1-lookup-1";

/// Engine message type -> cell prefix (the offline fit's name; unknown types keep an `m<n>` cell).
pub fn msg_name(msg: i32) -> String {
    let name = match msg {
        10 => "battle",
        11 => "idle",
        12 => "effectyn",
        13 => "yesno",
        14 => "option",
        15 => "select_card",
        16 => "select_chain",
        18 => "place",
        19 => "position",
        20 => "tribute",
        21 => "sort_chain",
        22 => "counter",
        23 => "sum",
        24 => "disfield",
        25 => "sort_card",
        26 => "unselect",
        140 => "announce_race",
        141 => "announce_attrib",
        142 => "announce_card",
        143 => "announce_number",
        _ => return format!("m{msg}"),
    };
    name.to_string()
}

/// The decision-time features of the S1 rule (`s1.decision_features`): the message type, the number of distinct
/// option kinds and the number of distinct non-zero option codes among the candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Features {
    pub msg: i32,
    pub kinds: i64,
    pub cards: i64,
}

/// `s1.decision_features`: same numbers as the offline `lookup_rules.features`, from the obs before the search.
pub fn decision_features(obs: &Obs, cands: &[i32]) -> Result<Features, String> {
    let mut kinds: BTreeSet<i32> = BTreeSet::new();
    let mut cards: BTreeSet<i32> = BTreeSet::new();
    for &c in cands {
        let i = usize::try_from(c)
            .ok()
            .filter(|&i| i < MAX_OPTIONS)
            .ok_or_else(|| format!("S1 features: candidate {c} is not an option index (0..{MAX_OPTIONS})"))?;
        kinds.insert(obs.actions[i * ACTION_COLS]);
        let code = obs.actions[i * ACTION_COLS + 2];
        if code != 0 {
            cards.insert(code);
        }
    }
    Ok(Features { msg: obs.global[G_MSG], kinds: kinds.len() as i64, cards: cards.len() as i64 })
}

/// A served S1 lookup rule: two cell tables, the base rate, the threshold, the tie probability and provenance.
#[derive(Clone, Debug, PartialEq)]
pub struct S1Rule {
    pub base: f64,
    pub theta: f64,
    pub kinds: BTreeMap<String, f64>,
    pub cards: BTreeMap<String, f64>,
    pub share: f64,
    pub population: i64,
    pub prior: f64,
    pub min_n: f64,
    pub rule: String,
    /// P(search | score == theta); 0.0 = the pre-tie behaviour (a tie block is skipped).
    pub p_tie: f64,
    pub git_sha: Option<String>,
    pub realised_share: Option<f64>,
    pub path: Option<String>,
}

fn err(path: Option<&Path>, msg: &str) -> String {
    match path {
        Some(p) => format!("S1 table {}: {msg}", p.display()),
        None => format!("S1 table: {msg}"),
    }
}

fn number(v: &Value) -> Option<f64> {
    // `serde_json` never maps a bool or a string to f64, so this matches Python's `isinstance(v, (int, float))`
    // (ints included, bools excluded).
    v.as_f64()
}

fn table(obj: &Value, name: &str, path: Option<&Path>) -> Result<BTreeMap<String, f64>, String> {
    let tab = obj.get("tables").and_then(|t| t.get(name)).and_then(Value::as_object).ok_or_else(|| {
        err(path, &format!("table {name:?} is missing or not an object (the chosen rule has two tables)"))
    })?;
    if tab.is_empty() {
        return Err(err(path, &format!("table {name:?} is empty (the chosen rule has two tables)")));
    }
    let mut out = BTreeMap::new();
    for (k, v) in tab {
        let x = number(v)
            .ok_or_else(|| err(path, &format!("cell {k:?} in table {name:?} is not a number (got {v})")))?;
        if !x.is_finite() {
            return Err(err(path, &format!("cell {k:?} in table {name:?} is not finite (got {v})")));
        }
        out.insert(k.clone(), x);
    }
    Ok(out)
}

impl S1Rule {
    /// Load and validate a served table. `Err` says what to fix (fail loud), like `S1Rule.load`.
    pub fn load(path: impl AsRef<Path>) -> Result<S1Rule, String> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p).map_err(|e| {
            format!(
                "S1 table {} is missing or unreadable ({e}): write it with `lookup_rules.py --serve-out {}`",
                p.display(),
                p.display()
            )
        })?;
        let obj: Value = serde_json::from_str(&text)
            .map_err(|e| format!("S1 table {} is not readable JSON: {e}", p.display()))?;
        S1Rule::from_json(&obj, Some(p))
    }

    /// Validate a served table already parsed as JSON (`path` only names it in error messages).
    pub fn from_json(obj: &Value, path: Option<&Path>) -> Result<S1Rule, String> {
        if !obj.is_object() {
            return Err(err(path, "top level is not an object"));
        }
        let fmt = obj.get("format").and_then(Value::as_str).unwrap_or(FORMAT);
        if fmt != FORMAT {
            return Err(err(path, &format!("format {fmt:?}, expected {FORMAT:?}")));
        }
        if !obj.get("tables").is_some_and(Value::is_object) {
            return Err(err(path, "'tables' is not an object of cell -> score"));
        }
        let kinds = table(obj, TABLE_KINDS, path)?;
        let cards = table(obj, TABLE_CARDS, path)?;
        let mut nums = [0f64; 3];
        for (slot, key) in nums.iter_mut().zip(["base", "theta", "share"]) {
            let v = obj.get(key).ok_or_else(|| err(path, &format!("{key:?} is missing")))?;
            let x = number(v).ok_or_else(|| err(path, &format!("{key:?} is not a number (got {v})")))?;
            if !x.is_finite() {
                return Err(err(path, &format!("{key:?} is not finite (got {v})")));
            }
            *slot = x;
        }
        let [base, theta, share] = nums;
        if !(0.0 < share && share < 1.0) {
            return Err(err(path, &format!("share {share} is not in (0, 1)")));
        }
        if !(0.0..=1.0).contains(&base) {
            return Err(err(path, &format!("base rate {base} is not in [0, 1]")));
        }
        let p_tie = match obj.get("p_tie") {
            // A table made before the tie rule keeps the strict cut (p_tie 0).
            None => 0.0,
            Some(v) => {
                let x = number(v).filter(|x| (0.0..=1.0).contains(x)).ok_or_else(|| {
                    err(
                        path,
                        &format!(
                            "p_tie {v} is not a number in [0, 1] (re-export it with `lookup_rules.py \
                             --serve-out ...`)"
                        ),
                    )
                })?;
                x
            }
        };
        let text = |key: &str| obj.get(key).and_then(Value::as_str).map(str::to_string);
        let num = |key: &str| obj.get(key).and_then(Value::as_f64);
        Ok(S1Rule {
            base,
            theta,
            kinds,
            cards,
            share,
            population: num("population").map(|x| x as i64).unwrap_or(0),
            prior: num("prior").unwrap_or(0.0),
            min_n: num("min_n").unwrap_or(0.0),
            rule: text("rule").unwrap_or_default(),
            p_tie,
            git_sha: text("git_sha"),
            realised_share: num("realised_share"),
            path: path.map(|p| p.display().to_string()),
        })
    }

    /// The two cell keys of one decision (`msg|kinds{n}`, `msg|cards{min(n, 3)}`).
    pub fn cell_keys(&self, feats: &Features) -> (String, String) {
        let msg = msg_name(feats.msg);
        (format!("{msg}|kinds{}", feats.kinds), format!("{msg}|cards{}", feats.cards.min(CARDS_CAP)))
    }

    /// Mean of the two shrunk cell rates; a missing cell takes the base override rate.
    pub fn score_features(&self, feats: &Features) -> f64 {
        let (k, c) = self.cell_keys(feats);
        (self.kinds.get(&k).copied().unwrap_or(self.base) + self.cards.get(&c).copied().unwrap_or(self.base)) / 2.0
    }

    /// The play-time score of a decision (before any world is sampled).
    pub fn score(&self, obs: &Obs, cands: &[i32]) -> Result<f64, String> {
        Ok(self.score_features(&decision_features(obs, cands)?))
    }

    /// The trigger for one score: `> theta` searches, `< theta` skips, `== theta` searches with probability `p_tie`.
    ///
    /// `tie_key` seeds the tie draw; the caller passes `tie_key(game_seed, decision)` (`"<game seed>:<decision
    /// index>"`), so a game replays identically and two decisions never share a draw. Required when `p_tie > 0`: a
    /// silent default would correlate every tie.
    pub fn takes(&self, score: f64, tie_key: Option<&str>) -> Result<bool, String> {
        if score > self.theta {
            return Ok(true);
        }
        if score < self.theta || self.p_tie <= 0.0 {
            return Ok(false);
        }
        if self.p_tie >= 1.0 {
            return Ok(true);
        }
        let key = tie_key.ok_or_else(|| {
            format!(
                "S1Rule.takes: a score at theta needs tie_key='<game seed>:<decision index>' when p_tie={} (a \
                 deterministic per-decision draw)",
                self.p_tie
            )
        })?;
        Ok(Random::from_str(&format!("s1-tie:{key}")).random() < self.p_tie)
    }

    /// The trigger of a decision (same rule as [`S1Rule::takes`]).
    pub fn search(&self, obs: &Obs, cands: &[i32], tie_key: Option<&str>) -> Result<bool, String> {
        self.takes(self.score(obs, cands)?, tie_key)
    }
}

/// The tie seed of one decision: `f"{game_seed}:{decision}"` (the `k` of `play.py` is the decision index).
pub fn tie_key(game_seed: u64, decision: usize) -> String {
    format!("{game_seed}:{decision}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny hand-made table: two kinds cells, two cards cells, one key of each table never present (base rate).
    fn rule() -> S1Rule {
        S1Rule {
            base: 0.1,
            theta: 0.2,
            kinds: BTreeMap::from([
                ("select_card|kinds2".to_string(), 0.3),
                ("idle|kinds2".to_string(), 0.05),
            ]),
            cards: BTreeMap::from([
                ("select_card|cards2".to_string(), 0.5),
                ("idle|cards0".to_string(), 0.1),
            ]),
            share: 0.6,
            population: 10,
            prior: 20.0,
            min_n: 20.0,
            rule: "hand-made".to_string(),
            p_tie: 0.5,
            git_sha: None,
            realised_share: None,
            path: None,
        }
    }

    fn obs_with(msg: i32, rows: &[(usize, i32, i32)]) -> Obs {
        let mut o = Obs::zeroed();
        o.global[G_MSG] = msg;
        for &(i, kind, code) in rows {
            o.actions[i * ACTION_COLS] = kind;
            o.actions[i * ACTION_COLS + 1] = 1;
            o.actions[i * ACTION_COLS + 2] = code;
            o.action_mask[i] = 1;
        }
        *o
    }

    #[test]
    fn features_count_distinct_kinds_and_nonzero_codes() {
        let o = obs_with(15, &[(0, 6, 123), (1, 6, 123), (2, 2, 0), (3, 11, 0)]);
        let f = decision_features(&o, &[0, 1, 2, 3]).unwrap();
        assert_eq!(f, Features { msg: 15, kinds: 3, cards: 1 });
        // option codes cap at 3 in the cell key, kinds do not
        let f = decision_features(&o, &[0, 1, 2, 3]).unwrap();
        assert_eq!(rule().cell_keys(&f), ("select_card|kinds3".to_string(), "select_card|cards1".to_string()));
    }

    #[test]
    fn score_is_the_mean_and_missing_cells_take_base() {
        let r = rule();
        let both = r.score_features(&Features { msg: 15, kinds: 2, cards: 2 });
        assert_eq!(both, (0.3 + 0.5) / 2.0);
        // an unknown message type: both keys are missing
        let none = r.score_features(&Features { msg: 99, kinds: 2, cards: 2 });
        assert_eq!(none, (0.1 + 0.1) / 2.0);
        assert_eq!(msg_name(99), "m99");
        // one cell missing
        let one = r.score_features(&Features { msg: 15, kinds: 4, cards: 2 });
        assert_eq!(one, (0.1 + 0.5) / 2.0);
    }

    #[test]
    fn trigger_above_below_and_at_theta() {
        let r = rule();
        assert!(r.takes(0.200001, None).unwrap());
        assert!(!r.takes(0.199999, None).unwrap());
        assert!(r.takes(0.2, Some("9000:39")).is_ok());
        assert!(r.takes(0.2, None).is_err(), "a tie without a tie key must fail loud");
        assert_eq!(r.takes(0.2, Some("9000:39")).unwrap(), 0.17830763730823485 < 0.5);
        assert_eq!(r.takes(0.2, Some("9000:4")).unwrap(), 0.6158899783344849 < 0.5);
        let mut strict = rule();
        strict.p_tie = 0.0;
        assert!(!strict.takes(0.2, None).unwrap());
        let mut always = rule();
        always.p_tie = 1.0;
        assert!(always.takes(0.2, None).unwrap());
    }

    #[test]
    fn search_goes_through_the_features() {
        let r = rule();
        let o = obs_with(15, &[(0, 6, 123), (1, 6, 456)]);
        assert_eq!(r.search(&o, &[0, 1], None).unwrap(), r.takes(0.4, None).unwrap());
        assert!(r.search(&o, &[0, 1], None).unwrap());
        assert!(r.search(&o, &[7, 64], None).is_err(), "an out-of-range candidate is an error");
    }

    #[test]
    fn load_rejects_a_missing_file_with_an_action() {
        let e = S1Rule::load("/nonexistent/s1_lookup.json").unwrap_err();
        assert!(e.contains("--serve-out"), "{e}");
    }

    #[test]
    fn load_reads_the_served_table() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../config/wsp/s1_lookup.json");
        if !p.is_file() {
            return;
        }
        let r = S1Rule::load(&p).unwrap();
        assert_eq!(r.share, 0.6);
        assert!(r.p_tie > 0.0 && r.p_tie < 1.0);
        assert!(!r.kinds.is_empty() && !r.cards.is_empty());
        assert_eq!(r.kinds.len() + r.cards.len(), 60);
    }
}
