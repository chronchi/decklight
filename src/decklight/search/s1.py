"""S1 play-time trigger: search a decision only when a served lookup table says it is likely worth it.

Offline analysis: `scripts/eval/wsp/lookup_rules.py` (docs/briefs/wsp-lookup-report.md, corrected by
docs/briefs/wsp-lookup-verify-report.md). The chosen rule ranks a decision that the search trigger already
accepted (`play.py`: response window or own turn, `softmax(z_g).max() < conf_skip`) by the mean of two shrunk
override-rate cells:

- `msg|kinds{n}`: the message type (global[21]) x the number of distinct option kinds among the candidates;
- `msg|cards{n}`: the message type x the number of distinct non-zero option codes among the candidates (capped 3).

A cell the fit never estimated (fewer than `min_n` train rows) takes the base override rate. A decision is
searched iff its score is **strictly above** `theta`; a decision **at** `theta` (the tie block the 60th percentile
lands in: 2,700 of 19,839 decisions, docs/briefs/wsp-s1-impl-report.md §2) is searched with the served probability
`p_tie`, so the train population's searched share is exactly the registered 0.60; below `theta` it is skipped. The
tie draw is a `random.Random` seeded by the game seed and the decision index, so a game replays identically.
Otherwise the policy's own move is played. Prereg: the internal note, §3.

The features are the ones the offline fit used — `decision_features` below is the single implementation and
`lookup_rules.features` calls it, so a served score and the offline score of the same decision agree. They
need the candidate set, so the table must be refit if `k`, the window rule or the policy changes (verify
report §4, caveat A).

The served JSON is written by `lookup_rules.py --serve-out` (committed as config/wsp/s1_lookup.json).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

# global columns (engine/obs.py global_array): the message type is what kind of selection the game asks for
G_MSG = 21
MSG_NAME = {10: "battle", 11: "idle", 12: "effectyn", 13: "yesno", 14: "option", 15: "select_card",
            16: "select_chain", 18: "place", 19: "position", 20: "tribute", 21: "sort_chain", 22: "counter",
            23: "sum", 24: "disfield", 25: "sort_card", 26: "unselect", 140: "announce_race",
            141: "announce_attrib", 142: "announce_card", 143: "announce_number"}  # fmt: skip
CARDS_CAP = 3  # option codes are capped at 3 on the cards table (lookup_rules.make_keys "msg,cc")
TABLE_KINDS = "msg,ckk"  # the two tables of the chosen rule, by name in lookup.json
TABLE_CARDS = "msg,cc"
FORMAT = "s1-lookup-1"


def msg_name(msg: int) -> str:
    """Engine message type -> cell prefix (the offline fit's name; unknown types keep an `m<n>` cell)."""
    return MSG_NAME.get(int(msg), f"m{int(msg)}")


def decision_features(obs, cands) -> dict:
    """The decision-time features of the S1 rule, from the obs the product has before it searches.

    `cands` is the search's candidate set (`WindowSearch._candidates`). Same numbers as the offline
    `lookup_rules.features`: msg = global[21], kinds = distinct option kinds, cards = distinct non-zero option
    codes. No engine step, no RNG, no search outcome.
    """
    g, a = obs["global"], obs["actions"]
    cands = [int(c) for c in cands]
    return {
        "msg": int(g[G_MSG]),
        "kinds": len({int(x) for x in a[cands, 0]}),
        "cards": len({int(x) for x in a[cands, 2] if x}),
    }


class S1Error(Exception):
    """A served table that cannot be used; the message says what to fix (fail loud)."""


@dataclass(frozen=True)
class S1Rule:
    """A served S1 lookup rule: two cell tables, the base rate, the threshold, the tie probability and provenance."""

    base: float
    theta: float
    kinds: dict[str, float]
    cards: dict[str, float]
    share: float
    population: int
    prior: float
    min_n: float
    rule: str
    p_tie: float = 0.0  # P(search | score == theta); 0.0 = the pre-tie behaviour (a tie block is skipped)
    git_sha: str | None = None
    realised_share: float | None = None
    path: str | None = None

    @classmethod
    def load(cls, path: str | Path) -> S1Rule:
        """Load and validate a served table. Raises S1Error with an action on a missing/malformed file."""
        p = Path(path)
        if not p.is_file():
            raise S1Error(f"S1 table {p} is missing: write it with `lookup_rules.py --serve-out {p}`")
        try:
            obj = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise S1Error(f"S1 table {p} is not readable JSON: {e}") from e
        if not isinstance(obj, dict):
            raise S1Error(f"S1 table {p}: top level is not an object")
        fmt = obj.get("format", FORMAT)
        if fmt != FORMAT:
            raise S1Error(f"S1 table {p}: format {fmt!r}, expected {FORMAT!r}")
        tables = obj.get("tables", {})
        if not isinstance(tables, dict):
            raise S1Error(f"S1 table {p}: 'tables' is not an object of cell -> score")
        for name in (TABLE_KINDS, TABLE_CARDS):
            tab = tables.get(name)
            if not isinstance(tab, dict) or not tab:
                raise S1Error(f"S1 table {p}: table {name!r} is missing or empty (the chosen rule has two tables)")
        nums = {}
        for key in ("base", "theta", "share"):
            v = obj.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise S1Error(f"S1 table {p}: {key!r} is not a number (got {v!r})")
            if not math.isfinite(float(v)):
                raise S1Error(f"S1 table {p}: {key!r} is not finite (got {v!r})")
            nums[key] = float(v)
        if not 0.0 < nums["share"] < 1.0:
            raise S1Error(f"S1 table {p}: share {nums['share']} is not in (0, 1)")
        if not 0.0 <= nums["base"] <= 1.0:
            raise S1Error(f"S1 table {p}: base rate {nums['base']} is not in [0, 1]")
        p_tie = obj.get("p_tie", 0.0)  # a table made before the tie rule keeps the strict cut (p_tie 0)
        if isinstance(p_tie, bool) or not isinstance(p_tie, (int, float)) or not 0.0 <= float(p_tie) <= 1.0:
            raise S1Error(f"S1 table {p}: p_tie {p_tie!r} is not a number in [0, 1] "
                          f"(re-export it with `lookup_rules.py --serve-out {p}`)")
        try:
            kinds = {str(k): float(v) for k, v in tables[TABLE_KINDS].items()}
            cards = {str(k): float(v) for k, v in tables[TABLE_CARDS].items()}
        except (TypeError, ValueError) as e:
            raise S1Error(f"S1 table {p}: a cell score is not a number: {e}") from e
        bad = [k for k, v in [*kinds.items(), *cards.items()] if not math.isfinite(v)]
        if bad:
            raise S1Error(f"S1 table {p}: {len(bad)} cell score(s) are not finite, e.g. {bad[:3]}")
        return cls(
            base=nums["base"], theta=nums["theta"], kinds=kinds, cards=cards, share=nums["share"],
            population=int(obj.get("population", 0)), prior=float(obj.get("prior", 0.0)),
            min_n=float(obj.get("min_n", 0.0)), rule=str(obj.get("rule", "")), p_tie=float(p_tie),
            git_sha=obj.get("git_sha"), realised_share=obj.get("realised_share"), path=str(p),
        )  # fmt: skip

    def cell_keys(self, feats: dict) -> tuple[str, str]:
        """The two cell keys of one decision (`msg|kinds{n}`, `msg|cards{min(n, 3)}`)."""
        msg = msg_name(feats["msg"])
        return f"{msg}|kinds{int(feats['kinds'])}", f"{msg}|cards{min(int(feats['cards']), CARDS_CAP)}"

    def score_features(self, feats: dict) -> float:
        """Mean of the two shrunk cell rates; a missing cell takes the base override rate."""
        k, c = self.cell_keys(feats)
        return (self.kinds.get(k, self.base) + self.cards.get(c, self.base)) / 2.0

    def score(self, obs, cands) -> float:
        """The play-time score of a decision (before any world is sampled)."""
        return self.score_features(decision_features(obs, cands))

    def takes(self, score: float, tie_key=None) -> bool:
        """The trigger for one score: > theta searches, < theta skips, == theta searches with probability p_tie.

        `tie_key` seeds the tie draw; play.py passes "<game seed>:<decision index>", so a game replays identically
        and two decisions never share a draw. Required when p_tie > 0: a silent default would correlate every tie.
        """
        if score > self.theta:
            return True
        if score < self.theta or self.p_tie <= 0.0:
            return False
        if self.p_tie >= 1.0:
            return True
        if tie_key is None:
            raise ValueError("S1Rule.takes: a score at theta needs tie_key='<game seed>:<decision index>' when "
                             f"p_tie={self.p_tie} (a deterministic per-decision draw)")
        return random.Random(f"s1-tie:{tie_key}").random() < self.p_tie

    def search(self, obs, cands, tie_key=None) -> bool:
        """The trigger of a decision (same rule as `takes`)."""
        return self.takes(self.score(obs, cands), tie_key=tie_key)
