#!/usr/bin/env python3
"""S1 offline: a small lookup table for "which searched decisions are worth searching"
(docs/plans/2026-11-21-belief-heads.md §2, step S1; brief data/cache/briefs/wsp-lookup.md).

Searching one decision costs ~36 s and changes the move on ~10% of them. Given the ~19.8k decisions the product
searched in the 915 logged E1 games, this ranks them so that searching only the top x% keeps as many of the
search's **decisive** overrides (override and z >= 3, `search/budget.run_rule`) as possible.

Labels (verbatim from train_heads.py, reused, not reimplemented):
- `search` entries of data/cache/wsp_qdata/{pub,pubv,guessv,guessx}/games-*.jsonl;
- pick = index of `played` in `cands`; run_rule(samples, pick, 4, 4, 8) -> override when status == "override";
  decisive = override and z >= 3.

Features (decision time only: the obs the product has before it searches; no model forward pass):
- message type (global[21]: 10 BATTLECMD, 11 IDLECMD, 12 EFFECTYN, 13 YESNO, 14 OPTION, 15 SELECT_CARD,
  16 SELECT_CHAIN, 18 SELECT_PLACE, 19 SELECT_POSITION, 26 UNSELECT_CARD);
- message type x number of distinct option kinds among the candidates (1..4);
- message type x number of distinct cards on offer (distinct non-zero codes among the candidates, capped 3);
- metadata cells of the baseline: kind own/window x turn bucket t1-2 / t3-4 / t5+ x min(candidates, 4).
All of them are cells; a rule is one cell table or the mean of two tables' shrunk rates (a few dozen numbers).
Each cell's rate is shrunk to the fit slice's base rate with 20 pseudo-counts and a cell with fewer than 20 rows in
the fit slice is not estimated at all (it takes the base rate): no cell rests on a handful of decisive overrides.

Splits (identical to train_heads.py, so the numbers compare): test = rows whose own or opponent deck family has
crc32(family) % 5 == 0; val = 12% of the other deals (seed|decks|s_seat, random.Random(0)); train = the rest.
Every table is fit on train only. Test is read once, at the end, for 3 rules: the metadata baseline (the check
that this script reproduces 0.795), the selected rule and the runner-up.

Selection happens on train, never on val or test: each candidate is scored twice on train, by deal-grouped
5-fold CV and by leave-one-family-out CV (the family holdout is the same kind of extrapolation the test split
measures), and the rule with the highest **worst case** of the two rec@0.6 wins; within 0.005 the one with
fewer numbers wins, then the higher mean rec over 0.3/0.5/0.6/0.8. Val is reported for every rule.

Report: docs/briefs/wsp-lookup-report.md. Exit 2: no games/rows, a replay desync, an empty split, < 30 decisive
on test. Exit 3: the metadata table does not reproduce its 0.795 test rec@0.6 (the split or the labels are not
the ones the heads job used), or the selected rule scores a constant.

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/eval/wsp/lookup_rules.py --out runs/wsp-lookup/lookup.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from decklight.search import s1  # the serving module: ONE implementation of the features and the cell names

# train_heads.py is imported as a module (like tests/unit/test_train_heads.py) to reuse replay/recall_at/share_for/
# family/deal_key; it must be in sys.modules, otherwise Pool cannot pickle its replay().
_spec = importlib.util.spec_from_file_location("train_heads", ROOT / "scripts/eval/wsp/belief/train_heads.py")
th = importlib.util.module_from_spec(_spec)
sys.modules["train_heads"] = th
_spec.loader.exec_module(th)

# global columns (engine/obs.py global_array)
G_LP_ME, G_LP_OPP, G_TURN, G_PHASE, G_FIRST, G_MY_TURN, G_CHAIN, G_MSG = 0, 1, 2, 3, 4, 5, 20, 21
FRACS = th.FRACS
KEEP = ("global", "actions", "action_mask", "chain", "chain_mask")  # what replay() stores per searched decision
ARMS = ("pub", "pubv", "guessv", "guessx")
msg_name = s1.msg_name  # the serving module's names: a served cell and a fit cell must be the same string
# option kinds (docs/design/action_spec.md) merged into groups, for the "what did the policy move do" table
PK_GROUP = {1: "summon", 2: "summon", 4: "summon", 5: "summon", 3: "repos", 6: "activate", 12: "activate",
            13: "activate", 7: "attack", 8: "end", 9: "end", 10: "end", 11: "end", 15: "pick", 16: "pick",
            17: "pick", 18: "pick", 19: "zone", 20: "other", 14: "other", 21: "other", 22: "other",
            23: "other", 24: "other", 25: "other", 26: "other", 27: "other"}  # fmt: skip
META_REC60 = 0.795  # the metadata table's test rec@0.6 in the heads job (NOTEBOOK 2026-11-21 12:24)


def fail(out: Path, msg: str, code: int) -> None:
    print(f"ALERT lookup_rules: {msg}", flush=True)
    with open(out.parent / "ALERT", "a") as f:
        f.write(f"lookup_rules: {msg}\n")
    raise SystemExit(code)


def load_games(dirs: list[Path]) -> tuple[dict, dict]:
    """Games and their searched decisions with the run_rule labels (the loop of train_heads.main())."""
    games, searched = {}, {}
    for d in dirs:
        for f in sorted(d.glob("games-*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                gid = (d.name, int(r["game_idx"]))
                games[gid] = r
                ss = {}
                for e in r.get("search", []):
                    if "samples" not in e or len(e["cands"]) < 2:
                        continue
                    pick = e["cands"].index(e["played"]) if e["played"] in e["cands"] else 0
                    from decklight.search.budget import run_rule

                    ch, _, st, zz = run_rule(e["samples"], pick, 4, 4, 8)
                    ss[int(e["k"])] = {"cands": [int(c) for c in e["cands"]], "ov": int(st == "override"),
                                       "dec": int(st == "override" and zz >= 3), "played": int(e["played"]),
                                       "kind": str(e.get("kind", "?")), "turn": int(e.get("turn", 0)),
                                       "logged_ok": e["cands"][ch] == e["chosen"]}  # fmt: skip
                searched[gid] = ss
    return games, searched


def features(rows: list[dict]) -> dict:
    """Per searched decision, the decision-time features (from the obs the product has before searching)."""
    out = {k: [] for k in ("msg", "phase", "turn", "chain", "nlegal", "ncand", "ckk", "cc", "pkind", "kind",
                           "lpme", "lpopp", "myturn", "deal", "deck_me", "deck_opp", "ov", "dec", "gid", "i")}
    for r in rows:
        ob, s = r["obs"], r["b4"]
        g, a, m = ob["global"], ob["actions"], ob["action_mask"]
        cands = s["cands"]
        f = s1.decision_features(ob, cands)  # the same numbers the serving module computes at play time
        out["msg"].append(f["msg"])
        out["phase"].append(int(g[G_PHASE]))
        out["turn"].append(int(g[G_TURN]))
        out["chain"].append(int(g[G_CHAIN]))
        out["nlegal"].append(int(m.sum()))
        out["ncand"].append(len(cands))
        out["ckk"].append(f["kinds"])
        out["cc"].append(f["cards"])
        out["pkind"].append(int(a[s["played"], 0]))
        out["kind"].append(s["kind"])
        out["lpme"].append(int(g[G_LP_ME]))
        out["lpopp"].append(int(g[G_LP_OPP]))
        out["myturn"].append(int(g[G_MY_TURN]))
        out["deal"].append(r["deal"])
        out["deck_me"].append(r["deck_me"])
        out["deck_opp"].append(r["deck_opp"])
        out["ov"].append(int(s["ov"]))
        out["dec"].append(int(s["dec"]))
        out["gid"].append(f"{r['gid'][0]}:{r['gid'][1]}")
        out["i"].append(int(r["i"]))
    strs = ("kind", "deal", "deck_me", "deck_opp", "gid")
    return {k: (v if k in strs else np.array(v)) for k, v in out.items()}


def tb(turn: int) -> str:
    return "t1-2" if turn <= 2 else "t3-4" if turn <= 4 else "t5+"


def make_keys(F: dict, spec: str) -> list:
    """Cell key (a string) per row for a named cell definition."""
    n = len(F["msg"])
    if spec == "meta":
        return [f"{F['kind'][i]}|{tb(int(F['turn'][i]))}|{min(int(F['ncand'][i]), 4)}" for i in range(n)]
    if spec == "msg":
        return [msg_name(F["msg"][i]) for i in range(n)]
    if spec == "msg,nc":
        return [f"{msg_name(F['msg'][i])}|nc{min(int(F['ncand'][i]), 4)}" for i in range(n)]
    if spec == "msg,ckk":
        return [f"{msg_name(F['msg'][i])}|kinds{int(F['ckk'][i])}" for i in range(n)]
    if spec == "msg,cc":
        return [f"{msg_name(F['msg'][i])}|cards{min(int(F['cc'][i]), 3)}" for i in range(n)]
    if spec == "msg,pk":
        return [f"{msg_name(F['msg'][i])}|move{PK_GROUP.get(int(F['pkind'][i]), 'other')}" for i in range(n)]
    if spec == "msg,nlegal":
        return [f"{msg_name(F['msg'][i])}|legal{'2-3' if F['nlegal'][i] <= 3 else '4-6' if F['nlegal'][i] <= 6 else '7+'}"
                for i in range(n)]  # fmt: skip
    raise KeyError(spec)


def table_scores(keys: list, y: np.ndarray, fit_idx: np.ndarray, prior: float,
                 min_n: float = 20.0) -> tuple[np.ndarray, int]:
    """Shrunk cell rate of label y, fit on fit_idx. Cells with fewer than min_n rows in the fit slice, and cells
    never seen there, get the fit-slice base rate (a minimum cell size, so no cell is estimated from a handful of
    decisive overrides). Returns (scores, number of cells that are estimated, i.e. the size of the table)."""
    base = float(y[fit_idx].mean())
    uk, inv = np.unique([keys[i] for i in fit_idx], return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uk)).astype(np.float64)
    pos = np.bincount(inv, weights=y[fit_idx].astype(np.float64), minlength=len(uk))
    rate = (pos + base * prior) / (cnt + prior)
    rate[cnt < min_n] = base
    lut = dict(zip(uk, rate, strict=True))
    return np.array([lut.get(k, base) for k in keys]), int((cnt >= min_n).sum())


def logit_scores(F: dict, groups: tuple, y: np.ndarray, fit_idx: np.ndarray, lam: float) -> tuple:
    """Additive log-score: one number per feature level (a table in log space), fit by ridge logistic regression."""
    import torch

    torch.set_num_threads(1)
    cols, X = [], []
    levels = {g: sorted({g_level(F, g, i) for i in fit_idx}, key=str) for g in groups}
    for g in groups:
        for lv in levels[g]:
            cols.append(f"{g}={lv}")
            X.append(np.array([1.0 if g_level(F, g, i) == lv else 0.0 for i in range(len(F["msg"]))], np.float32))
    X = np.stack(X, 1)
    xt = torch.from_numpy(X[fit_idx])
    yt = torch.from_numpy(y[fit_idx]).float()
    w = torch.zeros(X.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w[:-1] + w[-1], yt)
        loss = loss + lam * (w[:-1] ** 2).sum() / len(fit_idx)
        loss.backward()
        return loss

    opt.step(closure)
    w_ = w.detach().numpy()
    return X @ w_[:-1] + w_[-1], len(cols)


def g_level(F: dict, g: str, i: int) -> str:
    if g == "msg":
        return msg_name(F["msg"][i])
    if g == "nc":
        return str(min(int(F["ncand"][i]), 4))
    if g == "ckk":
        return str(int(F["ckk"][i]))
    if g == "pk":
        return PK_GROUP.get(int(F["pkind"][i]), "other")
    raise KeyError(g)


def fit_rule(F: dict, rule: dict, y: np.ndarray, fit_idx: np.ndarray) -> tuple[np.ndarray, int]:
    """Score every row with a rule fit on fit_idx; returns (scores, number of numbers in the rule)."""
    if rule.get("logit"):
        return logit_scores(F, tuple(rule["logit"]), y, fit_idx, rule.get("lam", 1.0))
    tables = rule["tables"]
    sc, nnum = [], 0
    for spec in tables:
        keys = rule.setdefault("_keys", {}).setdefault(spec, make_keys(F, spec))
        s, nk = table_scores(keys, y, fit_idx, rule.get("prior", 20.0), rule.get("min_n", 20.0))
        sc.append(s)
        nnum += nk
    return np.mean(sc, 0), nnum


def rec_of(score: np.ndarray, dec: np.ndarray) -> tuple[dict, np.ndarray]:
    return th.recall_at(score, dec)


def deal_folds(F: dict, idx: np.ndarray, k: int = 5, seed: int = 1) -> list[np.ndarray]:
    deals = sorted({F["deal"][i] for i in idx})
    random.Random(seed).shuffle(deals)
    part = {d: j % k for j, d in enumerate(deals)}
    f = np.array([part[F["deal"][i]] for i in idx])
    return [idx[f != j] for j in range(k)]


def cv_deal(F: dict, rule: dict, y: np.ndarray, idx: np.ndarray, dec: np.ndarray, k: int = 5) -> dict:
    sc = np.zeros(len(F["msg"]))
    for hold in deal_folds(F, idx, k):
        fit = np.setdiff1d(idx, hold)
        s, _ = fit_rule(F, rule, y, fit)
        sc[hold] = s[hold]
    return rec_of(sc[idx], dec[idx])[0]


def cv_family(F: dict, rule: dict, y: np.ndarray, idx: np.ndarray, dec: np.ndarray) -> dict:
    fam = [th.family(x) for x in F["deck_me"]]
    fam2 = [th.family(x) for x in F["deck_opp"]]
    sc = np.zeros(len(F["msg"]))
    for f in sorted({fam[i] for i in idx} | {fam2[i] for i in idx}):
        hold = np.array([i for i in idx if fam[i] == f or fam2[i] == f])
        fit = np.setdiff1d(idx, hold)
        if len(hold) == 0:
            continue
        s, _ = fit_rule(F, rule, y, fit)
        sc[hold] = s[hold]
    return rec_of(sc[idx], dec[idx])[0]


def fmt(rec: dict) -> str:
    return " ".join(f"{v:.3f}" for v in (rec[f"rec@{f}"] for f in FRACS))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", action="append", default=None,
                    help="arm=dir of search_match games-*.jsonl (default: the four wsp_qdata arms)")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--limit-games", type=int, default=0, help="smoke: first N games")
    ap.add_argument("--serve-out", type=Path, default=None,
                    help="also write the S1 serving table (config/wsp/s1_lookup.json): the chosen rule's two tables, "
                         "the base rate, prior/min_n, theta for --serve-share over the study population, p_tie (the "
                         "tie-block probability that makes the train population's searched share exactly the "
                         "requested one), git sha")
    ap.add_argument("--serve-share", type=float, default=0.6,
                    help="--serve-out: requested searched share (theta = the score at this quantile from the best; "
                         "> theta searches, == theta searches with p_tie, so the train share is exactly this)")
    a = ap.parse_args()
    if a.serve_out is not None and not 0.0 < a.serve_share < 1.0:
        fail(a.serve_out, f"--serve-share {a.serve_share} is not in (0, 1)", 3)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # games + labels
    if a.games:
        dirs = [Path(s.split("=", 1)[1]) for s in a.games]
    else:
        dirs = [ROOT / "data/cache/wsp_qdata" / arm for arm in ARMS]
    games, searched = load_games(dirs)
    if a.limit_games:
        games = {g: games[g] for g in sorted(games)[: a.limit_games]}
    if not games:
        fail(a.out, f"no games in {[str(d) for d in dirs]}", 2)
    n_s = sum(len(searched[g]) for g in games)
    ok = sum(s["logged_ok"] for g in games for s in searched[g].values())
    print(f"games {len(games)}; searched decisions {n_s}; run_rule reproduces the logged choice on "
          f"{ok / max(1, n_s):.4f}", flush=True)
    if n_s and ok / n_s < 0.99:
        fail(a.out, f"run_rule reproduces only {ok / n_s:.4f} of the logged choices", 2)

    # replay (stride 1e9: only the searched decisions are kept)
    jobs = [(g, games[g], str(a.deck_dir), KEEP, searched[g], 10**9) for g in sorted(games)]
    print(f"replay start: {len(jobs)} games on {a.workers} workers", flush=True)
    rows: list[dict] = []
    with Pool(a.workers) as pool:
        for n, (gid, got) in enumerate(pool.imap_unordered(th.replay, jobs, chunksize=2), 1):
            if isinstance(got, str):
                fail(a.out, f"replay {gid}: {got}", 2)
            r = games[gid]
            for row in got:
                row["deal"] = th.deal_key(r)
                row["gid"] = gid
                row["b4"] = searched[gid][row["i"]]
            rows.extend(got)
            if n == 1 or n % max(1, len(jobs) // 10) == 0 or n == len(jobs):
                print(f"replay {n}/{len(jobs)} games, {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
    if not rows:
        fail(a.out, "replay produced no rows", 2)
    rows.sort(key=lambda r: (r["gid"], r["i"]))  # deterministic row order: Pool completion order must not decide ties
    F = features(rows)
    del rows
    F["deal"] = np.array(F["deal"])  # indexable by arrays (the deal bootstrap needs it)
    N = len(F["msg"])
    dec, ov = F["dec"].astype(int), F["ov"].astype(int)
    print(f"rows {N}: decisive {dec.sum()} ({dec.mean():.3f}), overrides {ov.sum()} ({ov.mean():.3f}) "
          f"({time.time() - t0:.0f} s)", flush=True)

    # splits, identical to train_heads.py
    fam = [th.family(x) for x in F["deck_me"]]
    fam2 = [th.family(x) for x in F["deck_opp"]]
    allf = sorted(set(fam) | set(fam2))
    held = {f for f in allf if zlib.crc32(f.encode()) % 5 == 0}
    is_te = np.array([a_ in held or b_ in held for a_, b_ in zip(fam, fam2, strict=True)])
    deals = sorted({F["deal"][i] for i in np.flatnonzero(~is_te)})
    random.Random(a.seed).shuffle(deals)
    val_deals = set(deals[: max(1, int(len(deals) * a.val_frac))])
    is_va = np.array([d in val_deals for d in F["deal"]]) & ~is_te
    TR, VA, TE = np.flatnonzero(~is_te & ~is_va), np.flatnonzero(is_va), np.flatnonzero(is_te)
    print(f"held-out families {sorted(held)}; deals train/val {len(deals) - len(val_deals)}/{len(val_deals)}; "
          f"rows train {len(TR)} val {len(VA)} test {len(TE)}; decisive test {dec[TE].sum()}", flush=True)
    if min(len(TR), len(VA), len(TE)) == 0 or dec[TE].sum() < 30:
        fail(a.out, f"split too small: train {len(TR)} val {len(VA)} test {len(TE)} decisive {dec[TE].sum()}", 2)
    # the same deal must not straddle two splits (deals are disjoint by construction; check anyway)
    if {F["deal"][i] for i in VA} & {F["deal"][i] for i in TE}:
        fail(a.out, "a deal is in both val and test", 2)

    # candidate rules: one table or the mean of two tables, fit on train only
    RULES = [
        {"name": "meta(kind,turn,ncand) ov", "tables": ["meta"], "target": "ov", "prior": 5.0},
        {"name": "meta(kind,turn,ncand) dec", "tables": ["meta"], "target": "dec", "prior": 5.0},
        {"name": "msg ov", "tables": ["msg"], "target": "ov", "prior": 20.0},
        {"name": "msg dec", "tables": ["msg"], "target": "dec", "prior": 20.0},
        {"name": "msg,ncand ov", "tables": ["msg,nc"], "target": "ov", "prior": 20.0},
        {"name": "msg,ncand dec", "tables": ["msg,nc"], "target": "dec", "prior": 20.0},
        {"name": "msg,ckinds ov", "tables": ["msg,ckk"], "target": "ov", "prior": 20.0},
        {"name": "msg,ckinds dec", "tables": ["msg,ckk"], "target": "dec", "prior": 20.0},
        {"name": "msg,ccards ov", "tables": ["msg,cc"], "target": "ov", "prior": 20.0},
        {"name": "msg,ccards dec", "tables": ["msg,cc"], "target": "dec", "prior": 20.0},
        {"name": "msg,pk move ov", "tables": ["msg,pk"], "target": "ov", "prior": 20.0},
        {"name": "msg,pk move dec", "tables": ["msg,pk"], "target": "dec", "prior": 20.0},
        {"name": "msg,nlegal ov", "tables": ["msg,nlegal"], "target": "ov", "prior": 20.0},
        {"name": "mean(msg,ckinds; msg,ccards) ov", "tables": ["msg,ckk", "msg,cc"], "target": "ov", "prior": 20.0},
        {"name": "mean(msg,ckinds; msg,ccards) dec", "tables": ["msg,ckk", "msg,cc"], "target": "dec", "prior": 20.0},
        {"name": "mean(msg,ckinds; msg,ncand) ov", "tables": ["msg,ckk", "msg,nc"], "target": "ov", "prior": 20.0},
        {"name": "mean(msg,ckinds; msg,ncand) dec", "tables": ["msg,ckk", "msg,nc"], "target": "dec", "prior": 20.0},
        {"name": "mean(msg,ckinds; msg,pk move) ov", "tables": ["msg,ckk", "msg,pk"], "target": "ov", "prior": 20.0},
        {"name": "logit(msg,ncand,pk move) dec", "logit": ["msg", "nc", "pk"], "target": "dec", "lam": 1.0},
        {"name": "logit(msg,ncand,pk move) ov", "logit": ["msg", "nc", "pk"], "target": "ov", "lam": 1.0},
    ]
    YA = {"ov": ov, "dec": dec}
    for r in RULES:
        r["y"] = YA[r["target"]]

    # train-only selection: deal-grouped CV and leave-one-family-out CV
    print("\ntrain CV (fit on train only; rec@0.3/0.5/0.6/0.8, decisive overrides kept):", flush=True)
    print(f"{'rule':40s} {'params':>6s} | {'deal-cv':28s} | {'family-out':28s}", flush=True)
    for r in RULES:
        r["cv_deal"] = cv_deal(F, r, r["y"], TR, dec)
        r["cv_fam"] = cv_family(F, r, r["y"], TR, dec)
        r["params"] = fit_rule(F, r, r["y"], TR)[1]
        print(f"{r['name']:40s} {r['params']:6d} | {fmt(r['cv_deal'])} | {fmt(r['cv_fam'])}", flush=True)
    for r in RULES:
        r["worst"] = min(r["cv_deal"]["rec@0.6"], r["cv_fam"]["rec@0.6"])
        r["mean4"] = float(np.mean([r["cv_deal"][f"rec@{f}"] + r["cv_fam"][f"rec@{f}"] for f in FRACS])) / 2
    print(f"train CV done ({time.time() - t0:.0f} s)", flush=True)
    ranked = sorted([r for r in RULES if not r["name"].startswith("meta")],
                    key=lambda r: (-round(r["worst"], 3), r["params"], -r["mean4"]))
    best = ranked[0]
    near = [r for r in ranked if r["worst"] >= best["worst"] - 0.005]
    chosen = min(near, key=lambda r: (r["params"], -r["mean4"]))
    runner = ranked[0] if chosen is not ranked[0] else ranked[1]
    meta = RULES[0]
    print(f"\nselection (max of min(deal-cv, family-out) rec@0.6, ties -> fewer numbers): {chosen['name']} "
          f"(worst {chosen['worst']:.3f}, {chosen['params']} numbers)", flush=True)
    print(f"runner-up: {runner['name']} (worst {runner['worst']:.3f})", flush=True)

    # scores on every row from the train fit, then val (reported for every rule) and test (3 rules only)
    val_table = []
    for r in RULES:
        sc, _ = fit_rule(F, r, r["y"], TR)
        rec, cum = rec_of(sc[VA], dec[VA])
        r["val"] = rec
        r["val_cum"] = cum
        val_table.append((r["name"], fmt(rec)))
        print(f"VAL  {r['name']:40s} {fmt(rec)}", flush=True)
    print(f"VAL rows {len(VA)}, decisive {dec[VA].sum()}, base rate {dec[VA].mean():.3f} "
          f"({time.time() - t0:.0f} s)", flush=True)

    test = {}
    for r in (meta, chosen, runner):
        if r is None:
            continue
        sc, _ = fit_rule(F, r, r["y"], TR)
        rec, cum = rec_of(sc[TE], dec[TE])
        r["score_test"] = sc[TE]
        r["cum"] = cum
        test[r["name"]] = {**{k: round(v, 4) for k, v in rec.items()},
                           "share_for_meta@0.6": round(th.share_for(cum, META_REC60), 4),
                           "share_for_0.9": round(th.share_for(cum, 0.9), 4)}
        print(f"TEST {r['name']:40s} {fmt(rec)} | keeps {META_REC60:.3f} of the decisive overrides with "
              f"{th.share_for(cum, META_REC60):.3f} of the searches", flush=True)
    if abs(test[meta["name"]]["rec@0.6"] - META_REC60) > 0.01:
        fail(a.out, f"the metadata table gives rec@0.6 {test[meta['name']]['rec@0.6']} on test, not ~{META_REC60}: "
                    "the split or the labels are not the ones the heads job used", 3)

    # deal bootstrap of (rule - metadata) at 0.6 on test (like heads_ci.py)
    te_deal = F["deal"][TE]
    uniq = sorted(set(te_deal))
    by = defaultdict(list)
    for j, d in enumerate(te_deal):
        by[d].append(j)
    rng = np.random.default_rng(a.seed)
    y_te = dec[TE]
    tested = [r for r in (chosen, runner) if r is not None]
    boots = {r["name"]: [] for r in tested}
    boot_rec = {r["name"]: [] for r in tested}
    for _ in range(a.boot):
        dd = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([by[d] for d in dd])
        m = th.recall_at(meta["score_test"][idx], y_te[idx])[0]["rec@0.6"]
        for r in tested:
            b = th.recall_at(r["score_test"][idx], y_te[idx])[0]["rec@0.6"]
            boots[r["name"]].append(b - m)
            boot_rec[r["name"]].append(b)
    ci = {}
    for r in tested:
        n = r["name"]
        v = np.array(boots[n])
        lo, hi = np.percentile(v, [2.5, 97.5])
        ro, rh = np.percentile(boot_rec[n], [2.5, 97.5])
        ci[n] = {"diff_vs_meta": [round(float(lo), 4), round(float(hi), 4)],
                 "rec60": [round(float(ro), 4), round(float(rh), 4)], "p_better": round(float(np.mean(v > 0)), 4)}
        print(f"CI   {n}: rec@0.6 {test[n]['rec@0.6']:.3f} [{ci[n]['rec60'][0]:+.3f}, {ci[n]['rec60'][1]:+.3f}], "
              f"minus metadata {float(v.mean()):+.3f} [{lo:+.3f}, {hi:+.3f}], P(better) {ci[n]['p_better']:.3f}",
              flush=True)

    # the winning rule's table(s), in full (fit on train, i.e. the counts and the rates below)
    prior = chosen.get("prior", 20.0)
    min_n = chosen.get("min_n", 20.0)
    table = []
    for spec in chosen.get("tables", []):
        keys = make_keys(F, spec)
        cells = defaultdict(lambda: [0, 0, 0])
        for i in TR:
            c = cells[keys[i]]
            c[0] += 1
            c[1] += dec[i]
            c[2] += ov[i]
        base = ov[TR].mean() if chosen["target"] == "ov" else dec[TR].mean()
        col = 2 if chosen["target"] == "ov" else 1
        rows_t = []
        for k, v in sorted(cells.items(), key=lambda kv: -kv[1][col] / kv[1][0]):
            kept = v[0] >= min_n
            rows_t.append({"table": spec, "cell": k, "n_train": v[0], "estimated": bool(kept),
                           "decisive_rate": round(v[1] / v[0], 4), "override_rate": round(v[2] / v[0], 4),
                           "score": round((v[col] + base * prior) / (v[0] + prior) if kept else base, 4)})
        table += rows_t
        print(f"\ntable {spec} (train; score = shrunk {chosen['target']} rate, prior {prior:.0f}, "
              f"cells with n < {min_n:.0f} fall back to the base rate):", flush=True)
        for row in rows_t:
            print(f"  {row['cell']:28s} n {row['n_train']:5d}  decisive {row['decisive_rate']:.3f}  "
                  f"override {row['override_rate']:.3f}  score {row['score']:.3f}"
                  f"{'' if row['estimated'] else '  (base rate)'}", flush=True)

    # Serving table for the S1 play-time trigger (prereg §3): the chosen rule's two tables, the base rate, the
    # shrink constants and theta. theta is the score at `--serve-share` counted from the best (the
    # (1 - share) quantile), because the trigger searches iff score > theta: a tie block at the cut is skipped,
    # so the realised share is the block's lower edge (<= share, the conservative side).
    served = None
    if a.serve_out is not None:
        specs = list(chosen.get("tables") or [])
        if len(specs) != 2:
            fail(a.serve_out, f"the chosen rule {chosen['name']!r} does not have exactly two tables: {specs}", 3)
        tabs = {sp: {r["cell"]: float(r["score"]) for r in table if r["table"] == sp} for sp in specs}
        base_ov = float(ov[TR].mean())
        keys = [make_keys(F, sp) for sp in specs]
        sc_serve = np.array([(tabs[specs[0]].get(keys[0][i], base_ov) + tabs[specs[1]].get(keys[1][i], base_ov)) / 2.0
                             for i in range(N)])
        theta = float(np.quantile(sc_serve, 1.0 - a.serve_share))
        realised = float((sc_serve > theta).mean())
        theta_tr = float(np.quantile(sc_serve[TR], 1.0 - a.serve_share))
        realised_tr = float((sc_serve[TR] > theta_tr).mean())
        distinct = int(np.unique(sc_serve).size)
        # Tie block at the cut (wsp-s1-impl-report §2: 2,700 decisions at theta, strict '>' searches 0.4947). The
        # served rule searches a decision at theta with probability p_tie, chosen so the TRAIN population's searched
        # share is exactly --serve-share: p_tie = (share*N_tr - n_above_tr) / n_at_theta_tr.
        sc_tr = sc_serve[TR]
        n_tr = len(TR)
        n_above_tr = int((sc_tr > theta).sum())
        n_at_tr = int((sc_tr == theta).sum())
        above = a.serve_share * n_tr - n_above_tr
        if n_at_tr == 0 or above > n_at_tr + 1e-9:
            fail(a.serve_out, f"p_tie undefined on the train population: {n_above_tr} rows > theta, {n_at_tr} at "
                              f"theta, target {a.serve_share:.2f} of {n_tr} rows", 3)
        p_tie = max(0.0, above) / n_at_tr
        share_tr_tie = (n_above_tr + p_tie * n_at_tr) / n_tr
        # expected share over the whole study population with the tie draw on (diagnostic, not the registered cut)
        realised_tie = float(((sc_serve > theta).astype(float) + p_tie * (sc_serve == theta)).mean())
        if abs(share_tr_tie - a.serve_share) > 1e-9:
            fail(a.serve_out, f"the served cut cannot reach a train share of {a.serve_share}: {n_above_tr}/{n_tr} "
                              f"rows are above theta and the {n_at_tr}-row tie block at p_tie {p_tie:.6f} gives "
                              f"{share_tr_tie:.6f}", 3)
        git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                 cwd=ROOT, check=False).stdout.strip() or None
        served = {"format": s1.FORMAT, "rule": chosen["name"], "target": chosen["target"],
                  "base": round(base_ov, 4), "prior": prior, "min_n": min_n,
                  "share": a.serve_share, "theta": theta, "realised_share": round(realised, 6),
                  "p_tie": round(p_tie, 6), "realised_share_tie": round(realised_tie, 6),
                  "theta_train": theta_tr, "realised_share_train": round(realised_tr, 6),
                  "realised_share_tie_train": round(float(share_tr_tie), 6),
                  "population": int(N), "rows": {"all": N, "train": len(TR), "val": len(VA), "test": len(TE)},
                  "distinct_scores": distinct, "tables": tabs, "source": str(a.out), "git_sha": git_sha,
                  # the cut's tie block, so the realised share is auditable (prereg §3: a decision at theta is
                  # searched with probability p_tie; `share_above_theta` is the strict-cut share, kept as the record
                  # of what the pre-tie rule would have searched)
                  "cut_block": {"n_at_theta": int((sc_serve == theta).sum()),
                                "share_above_theta": round(realised, 6),
                                "share_at_or_above_theta": round(float((sc_serve >= theta).mean()), 6),
                                "n_train": n_tr, "n_above_theta_train": n_above_tr,
                                "n_at_theta_train": n_at_tr},
                  "score_quantiles": {f"p{int(q * 100)}": round(float(np.quantile(sc_serve, q)), 6)
                                      for q in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)},
                  "theta_note": f"score at the {1 - a.serve_share:.0%} quantile from the worst; > theta searches, "
                                "== theta searches with p_tie"}
        if distinct < 2:
            fail(a.serve_out, "the chosen rule's served scores are constant", 3)
        if realised > a.serve_share + 1e-9:
            fail(a.serve_out, f"realised searched share {realised:.4f} exceeds {a.serve_share} (wrong theta)", 3)
        a.serve_out.parent.mkdir(parents=True, exist_ok=True)
        a.serve_out.write_text(json.dumps(served, indent=1) + "\n")
        print(f"\nserve {a.serve_out}: rule {chosen['name']}, base {base_ov:.4f}, theta {theta:.6f} "
              f"(share {a.serve_share}, realised {realised:.4f} over {N} decisions, {distinct} distinct scores; "
              f"train rows: theta {theta_tr:.6f}, realised {realised_tr:.4f}, p_tie {p_tie:.6f} at the "
              f"{n_at_tr}-row tie block -> train share {share_tr_tie:.4f})", flush=True)

    out = {"args": {k: str(v) for k, v in vars(a).items()},
           "rows": {"all": N, "train": len(TR), "val": len(VA), "test": len(TE),
                    "decisive": {"all": int(dec.sum()), "train": int(dec[TR].sum()),
                                 "val": int(dec[VA].sum()), "test": int(dec[TE].sum())}},
           "held_families": sorted(held), "deals": {"train": len(deals) - len(val_deals), "val": len(val_deals),
                                                    "test": len(uniq)},
           "rules": [{"name": r["name"], "target": r["target"], "tables": r["tables"] if "tables" in r else r["logit"],
                      "prior": r.get("prior"), "min_n": r.get("min_n", 20.0), "numbers": r["params"],
                      "cv_deal": {k: round(v, 4) for k, v in r["cv_deal"].items()},
                      "cv_family": {k: round(v, 4) for k, v in r["cv_fam"].items()},
                      "val": {k: round(v, 4) for k, v in r["val"].items()}}
                     for r in RULES],
           "chosen": chosen["name"], "runner_up": runner["name"] if runner else None,
           "test": test, "ci": ci, "table": table,
           "val_base_rate": round(float(dec[VA].mean()), 4),
           **({"served": str(a.serve_out)} if served is not None else {}),
           "notes": "scores rank decisions; rec@x = share of decisive overrides kept when the top x of the "
                    "searched decisions are searched (train_heads.recall_at)"}
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {a.out}; done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
