"""S1 play-time trigger: the served table (search/s1.py), play.py's `s1_table` and lookup_rules' export.

Prereg: the internal note, §3. The served table is config/wsp/s1_lookup.json.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from test_search_play import _load, _play, _tiny_forward

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "wsp" / "s1_lookup.json"
E1 = ROOT / "data" / "cache" / "wsp_qdata" / "pub"
KEEP = ("global", "actions", "action_mask", "chain", "chain_mask")
G_MSG = 21


def _obs(msg: int, kinds: list[int], codes: list[int]) -> dict:
    """A minimal obs with only what s1.decision_features reads (global[21], option kinds/codes)."""
    a = np.zeros((8, 3), np.int32)
    for j, (kind, code) in enumerate(zip(kinds, codes, strict=True)):
        a[j, 0] = kind
        a[j, 2] = code
    g = np.zeros(32, np.int32)
    g[G_MSG] = msg
    return {"global": g, "actions": a}


def test_served_table_loads_and_holds_both_tables():
    from decklight.search.s1 import S1Rule

    rule = S1Rule.load(CONFIG)
    raw = json.loads(CONFIG.read_text())
    assert rule.kinds == raw["tables"]["msg,ckk"] and rule.cards == raw["tables"]["msg,cc"]
    assert rule.kinds and rule.cards
    assert rule.base == raw["base"] and rule.theta == raw["theta"] and rule.share == raw["share"]
    assert rule.population > 0 and 0.0 < rule.theta < 1.0 and 0.0 <= rule.base <= 1.0
    assert rule.p_tie == raw["p_tie"] and 0.0 <= rule.p_tie <= 1.0


def test_p_tie_makes_the_train_population_share_exactly_the_requested_one():
    """The served tie probability reproduces the registered share on the train population (G1 prereg §3)."""
    raw = json.loads(CONFIG.read_text())
    cb = raw["cut_block"]
    n_tr, n_above, n_at = cb["n_train"], cb["n_above_theta_train"], cb["n_at_theta_train"]
    want = (raw["share"] * n_tr - n_above) / n_at  # p_tie the export's definition implies
    assert abs(raw["p_tie"] - want) <= 1e-6, (raw["p_tie"], want)
    share = (n_above + raw["p_tie"] * n_at) / n_tr
    assert abs(share - 0.60) <= 0.01, share
    assert abs(raw["realised_share_tie_train"] - share) <= 1e-6
    # strict '>' alone lands below the requested share: the tie block is the difference (the facts of the impl report)
    assert n_at > 0 and cb["share_above_theta"] < raw["share"]
    assert 0.0 < raw["p_tie"] < 1.0


def test_a_score_at_theta_draws_with_p_tie_and_is_reproducible():
    """> theta searches, < theta skips, == theta searches with probability p_tie from (game seed, decision index)."""
    from decklight.search.s1 import S1Rule

    rule = dataclasses.replace(S1Rule.load(CONFIG), p_tie=0.25)
    assert rule.takes(rule.theta + 1e-9, tie_key=(0, 1)) is True
    assert rule.takes(rule.theta - 1e-9, tie_key=(0, 1)) is False
    # the same key always gives the same answer; two keys are independent draws (no shared RNG state)
    draws = [rule.takes(rule.theta, tie_key=(0, k)) for k in range(4000)]
    assert draws == [rule.takes(rule.theta, tie_key=(0, k)) for k in range(4000)]
    freq = sum(draws) / len(draws)
    assert abs(freq - 0.25) <= 0.025, freq
    with pytest.raises(ValueError, match="tie_key"):
        rule.takes(rule.theta)
    # p_tie 0 (a table made before the tie rule) skips the block deterministically, as the old rule did
    strict = dataclasses.replace(rule, p_tie=0.0)
    assert strict.takes(strict.theta, tie_key=(0, 1)) is False


def test_score_is_the_mean_of_the_two_cells_and_a_missing_cell_takes_the_base():
    from decklight.search.s1 import S1Rule

    rule = S1Rule.load(CONFIG)
    tab = json.loads(CONFIG.read_text())["tables"]
    # idle, options of 2 kinds, one non-zero code among the candidates
    obs = _obs(11, [1, 1, 2], [0, 0, 100])
    want = (tab["msg,ckk"]["idle|kinds2"] + tab["msg,cc"]["idle|cards1"]) / 2.0
    assert rule.score(obs, [0, 1, 2]) == want
    assert rule.search(obs, [0, 1, 2]) == (want > rule.theta)  # not a tie: this score is above theta
    # "sum" with 4 kinds and no non-zero code: neither cell was estimated -> both take the base rate
    miss = _obs(23, [1, 2, 3, 4], [0, 0, 0, 0])
    assert "sum|kinds4" not in tab["msg,ckk"] and "sum|cards0" not in tab["msg,cc"]
    assert rule.score(miss, [0, 1, 2, 3]) == rule.base


def test_below_theta_is_not_searched_and_plays_the_policy_move(engine):
    """A table whose theta no real score can beat: no search, every eligible decision counted, the policy's move."""
    from decklight.search.s1 import S1Rule

    fw = _tiny_forward()
    rule = dataclasses.replace(S1Rule.load(CONFIG), theta=1.0)  # every cell rate is < 1
    res, _ = _play(engine, fw, conf_skip=1.01, own_frac=1.0, s1_table=rule)
    assert res.n_searched == 0 and res.n_branches == 0
    assert res.n_s1_skipped > 0 and res.n_override == 0
    assert all(e["searched"] is False for e in res.log)
    assert all(0.0 <= e["s1_score"] <= 1.0 for e in res.log)
    # skipping every search is the raw policy game (same choices as conf_skip=0, which searches nothing)
    raw, _ = _play(engine, fw, conf_skip=0.0, own_frac=1.0)
    assert raw.n_searched == 0
    assert res.choices == raw.choices and res.winner == raw.winner


@pytest.mark.parametrize("game_seed", [0, 1])
def test_no_table_is_identical_to_a_never_skip_table(engine, game_seed):
    """s1_table=None leaves play untouched: the same two short seeded games as a table that never skips."""
    from decklight.search.s1 import S1Rule

    fw = _tiny_forward()
    base, _ = _play(engine, fw, conf_skip=1.01, own_frac=1.0, max_searches=6, game_seed=game_seed)
    rule = dataclasses.replace(S1Rule.load(CONFIG), theta=-1.0)  # every score passes the trigger
    got, _ = _play(engine, fw, conf_skip=1.01, own_frac=1.0, max_searches=6, game_seed=game_seed, s1_table=rule)
    assert base.n_searched > 0
    assert got.choices == base.choices
    assert (got.winner, got.n_searched, got.n_override) == (base.winner, base.n_searched, base.n_override)
    assert got.n_s1_skipped == 0 and all(e["searched"] is True for e in got.log)
    # without a table the log carries no S1 fields at all (game files stay byte-identical)
    assert all("s1_score" not in e and "searched" not in e for e in base.log)


def _load_wsp():
    """Load scripts/eval/wsp/lookup_rules.py as a module (its own `sys.path`/train_heads setup runs at import)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lookup_rules", ROOT / "scripts/eval/wsp/lookup_rules.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lookup_rules"] = mod
    spec.loader.exec_module(mod)
    return mod


def _logged_game() -> dict:
    """The first finished E1 pub game whose log holds >= 20 searched decisions (seed-9000 deals)."""
    for f in sorted(E1.glob("games-*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec["truncated"] and len(rec.get("search", [])) >= 20:
                return rec
    pytest.skip(f"no E1 game with >= 20 searched decisions in {E1}")


@pytest.mark.skipif(not E1.is_dir(), reason="E1 game logs (data/cache/wsp_qdata) are not on this machine")
def test_play_time_score_equals_the_offline_score_on_logged_e1_decisions(engine):
    """20 logged decisions replayed from an E1 game: s1.score == lookup_rules.features + the served tables."""
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.s1 import S1Rule

    lr = _load_wsp()
    rec = _logged_game()
    entries = {int(e["k"]): e for e in rec["search"]}
    decks = [load_ydk(ROOT / "decks" / "gauntlet" / f"{n}.ydk") for n in rec["decks"]]
    env = CppEnv(engine, DuelConfig(decks[0], decks[1], seed=int(rec["seed"])), True)
    obs = env.reset()
    seen: dict[int, dict] = {}
    for i, c in enumerate(rec["choices"]):
        assert obs is not None, f"replay ended before decision {i}"
        if i in entries:
            seen[i] = {k: np.array(obs[k], copy=True) for k in KEEP}
        obs = env.step(int(c))
    assert len(seen) == len(entries), f"replay reached {len(seen)} of {len(entries)} logged decisions"
    ks = sorted(entries)[:20]
    rows = [{"obs": seen[i], "deal": f"{rec['seed']}", "gid": ("e1", 0), "i": i,
             "deck_me": rec["decks"][int(rec["s_seat"])], "deck_opp": rec["decks"][1 - int(rec["s_seat"])],
             "b4": {"cands": [int(x) for x in entries[i]["cands"]], "played": int(entries[i]["played"]),
                    "kind": str(entries[i].get("kind", "?")), "ov": 0, "dec": 0}} for i in ks]  # fmt: skip
    F = lr.features(rows)  # the offline features (lookup_rules calls s1.decision_features)
    rule = S1Rule.load(CONFIG)
    offline = [rule.score_features({"msg": int(m), "kinds": int(k), "cards": int(c)})
               for m, k, c in zip(F["msg"], F["ckk"], F["cc"], strict=True)]
    live = [rule.score(r["obs"], r["b4"]["cands"]) for r in rows]
    assert live == offline  # exact float match, 20/20 decisions
    assert len({round(x, 12) for x in offline}) > 1, "all 20 decisions score the same cell: no coverage"


def test_log_entry_keeps_a_skipped_decision_and_its_score():
    """games-*.jsonl: an S1-skipped decision keeps cands/played/s1_score and searched=false; a searched one the old keys."""
    sm = _load("search_match")
    base = {"k": 7, "seat": 0, "kind": "own", "turn": 3, "cands": [2, 0], "played": 0,
            "samples": [[0.1], [0.2]], "chosen": 2, "best": 2, "scores": [0.1, 0.2]}
    searched = sm.search_log_entry({**base, "s1_score": 0.15, "searched": True}, 1)
    assert searched["seat"] == 0 and searched["chosen"] == 2 and searched["samples"] == [[0.1], [0.2]]
    assert searched["searched"] is True and searched["s1_score"] == 0.15
    skipped = sm.search_log_entry({"k": 8, "seat": 0, "kind": "window", "turn": 4, "cands": [1, 0],
                                   "played": 0, "s1_score": 0.06, "searched": False}, 1)
    assert skipped == {"k": 8, "seat": 0, "kind": "window", "turn": 4, "cands": [1, 0], "played": 0,
                       "s1_score": 0.06, "searched": False}
    # without a table the entry is exactly the old shape (no s1 fields, same key order)
    plain = sm.search_log_entry(base, 0)
    assert list(plain) == ["k", "seat", "kind", "turn", "cands", "samples", "chosen", "played", "scores"]
    assert "searched" not in plain and "s1_score" not in plain


def test_malformed_or_missing_table_fails_loud(tmp_path):
    from decklight.search.s1 import S1Error, S1Rule

    with pytest.raises(S1Error, match="missing"):
        S1Rule.load(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"base": 0.1, "theta": 0.2, "share": 0.6, "tables": {"msg,ckk": {"idle|kinds1": 0.2}}}))
    with pytest.raises(S1Error, match="msg,cc"):
        S1Rule.load(bad)
    bad.write_text("not json")
    with pytest.raises(S1Error, match="not readable JSON"):
        S1Rule.load(bad)


def test_summarize_reports_the_s1_share_and_alerts_outside_the_band(tmp_path):
    """--summarize: the realised searched share of the S1 trigger, and one ALERT outside [0.55, 0.65] (G1 prereg §6)."""
    sm = _load("search_match")

    def fake(path: Path, s1_skipped: int, n_searched: int) -> None:
        path.mkdir()
        recs = [{"decks": ["a", "b"], "seed": 9000 + i, "s_seat": i % 2, "game_idx": i, "winner": 0,
                 "truncated": False, "turns": 6, "choices": [0, 1], "actors": [0, 1],
                 "n_searched": n_searched, "n_override": 0, "search_s": 0.1, "n_branches": 2, "n_capped": 0,
                 "n_s1_skipped": s1_skipped,
                 "search": [{"k": 3, "seat": 0, "kind": "own", "turn": 2, "cands": [0, 1],
                             "samples": [[0.1], [0.2]], "chosen": 0, "played": 0,
                             "s1_score": 0.2, "searched": True}]} for i in range(4)]  # fmt: skip
        (path / "games-0.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    inside = tmp_path / "inside"
    fake(inside, s1_skipped=2, n_searched=3)  # 3 / (3 + 2) = 0.6, the registered share
    summ = sm.summarize(inside)
    assert summ["s1_skipped"] == 8 and summ["s1_searched_share"] == 0.6
    assert not (inside / "ALERT").exists()
    outside = tmp_path / "outside"
    fake(outside, s1_skipped=9, n_searched=1)  # 0.1: mis-wired trigger
    summ2 = sm.summarize(outside)
    assert summ2["s1_searched_share"] == 0.1
    assert "outside [0.55, 0.65]" in (outside / "ALERT").read_text()


def test_cli_exits_3_on_a_missing_table(tmp_path):
    """scripts/eval/search_match.py --s1-table <missing>: exit 3 with an ALERT line (fail loud, prereg §3 item 6)."""
    from decklight.engine.resources import CORE_LIB

    if not CORE_LIB.exists():
        pytest.skip("core not built: run scripts/dev/build_core.sh")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    p = subprocess.run([sys.executable, str(ROOT / "scripts/eval/search_match.py"),
                        "--s1-table", str(tmp_path / "nope.json")],
                       capture_output=True, text=True, cwd=ROOT, env=env, check=False)  # fmt: skip
    assert p.returncode == 3, p.stdout + p.stderr
    assert "ALERT search_match: S1 table" in p.stdout
