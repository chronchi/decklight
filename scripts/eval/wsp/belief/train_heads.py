#!/usr/bin/env python3
"""Belief heads B2, B3, B4 on one shared trunk (docs/plans/2026-11-21-belief-heads.md §1; pre-registration
the internal preregistration). Labels are free: the logged E1 games are replayed (their choices,
verbatim; observations regenerated) and every label comes from the true game.

Rows = every decision with >= 2 options, both seats, from the acting seat's view:
- B2 "where the unseen cards are": for each distinct card of the opponent's list, is a copy among its hidden cards
  (hand, face-down field, not remembered). BeliefNet residual on the hypergeometric baseline (zero-init: an untrained
  head reproduces it exactly). Rows with >= 1 hidden opponent card.
- B3 "an interruption is live": on the actor's own turn, does the opponent activate a card effect (ACTIVATE, or YES at
  an effect prompt) at a decision of its own before this turn ends. Rows where the actor is the turn player.
  Baseline: logistic regression on counts (opponent hand, set, monsters, turn, chain length).
- B4 "this decision is worth searching": on the decisions the product searched, does the reference rule
  (search/budget.run_rule, s0 4 up to 8; reproduces the logged choice) override the policy. Inputs: the trunk's global
  token + the frozen tw40 policy's confidence (top-1, top-1 minus top-2, entropy over legal options).
  Metric: recall of the decisive overrides (z >= 3) when only the top x% of searched decisions are searched. Baselines:
  policy confidence alone (lowest top-1 first) and metadata cells (kind, turn bucket, candidates; rates fit on train).

Splits: test = rows whose own or opponent deck is in a held-out deck family (crc32 of the family % 5 == 0; families
merge variants such as SnakeEyeFire / SnakeEyeFire2); val = 12% of the other deals (seed, decks, seat); train = rest.
Each head keeps its own best step by its val metric; test is read once per head with that snapshot (TEST lines).

    PYTHONUNBUFFERED=1 python -u scripts/eval/wsp/belief/train_heads.py --games pub=data/cache/wsp_qdata/pub ... \\
        --ckpt data/cache/wsp_tw40/best.pt --out runs/<name>/heads --steps 4000

Exit 2: no games / rows, a replay desync, an empty split, < 30 decisive overrides on test. Exit 3: NaN loss, an
untrained B2 not equal to its baseline, a head unchanged after training. First eval: ALERT when a head has not moved
past its baseline. Writes metrics.jsonl, heads.pt (fp16: one snapshot per head, the trunk's sha256), PROGRESS.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import random
import re
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

# global columns (engine/obs.py global_array): 2 turn, 5 actor is turn player, opp counts 13..19 by QUERY_LOCATIONS
# (deck, hand, mzone, szone, grave, removed, extra), 20 chain length
G_TURN, G_MY_TURN, G_OPP_HAND, G_OPP_MZONE, G_OPP_SZONE, G_CHAIN = 2, 5, 14, 15, 16, 20
K_ACTIVATE, K_YES = 6, 12
FRACS = (0.3, 0.5, 0.6, 0.8)


def fail(out: Path, msg: str, code: int) -> None:
    print(f"ALERT train_heads: {msg}", flush=True)
    with open(out.parent / "ALERT", "a") as f:
        f.write(f"train_heads: {msg}\n")
    raise SystemExit(code)


def family(deck: str) -> str:
    if deck.startswith("SnakeEye"):
        return "SnakeEye"
    return re.sub(r"(\d+|F|Kash)$", "", deck)


def deal_key(r: dict) -> str:
    return f"{r['seed']}|{','.join(r['decks'])}|{r['s_seat']}"


def b3_labels(players: list[int], turns: list[int], my_turn: list[bool], act: list[bool]) -> list[int]:
    """Per decision i: -1 if the actor is not the turn player; else 1 if a later decision j of the other player in the
    same turn chose an activation (act[j]), 0 otherwise."""
    n = len(players)
    out = [-1] * n
    # scan backwards per turn: seen[p] = an activation by player p later in this turn
    seen = {0: False, 1: False}
    cur = None
    for i in range(n - 1, -1, -1):
        if turns[i] != cur:
            cur, seen = turns[i], {0: False, 1: False}
        if my_turn[i]:
            out[i] = int(seen[1 - players[i]])
        if act[i]:
            seen[players[i]] = True
    return out


def replay(job: tuple) -> tuple:
    """One game -> (gid, arrays) or (gid, error str)."""
    gid, rec, deck_dir, keep, searched, stride = job
    off = zlib.crc32(repr(gid).encode()) % max(1, stride)
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.belief_labels import belief_target, hidden_rows

    eng = _engine()
    names = rec["decks"]
    decks = [load_ydk(Path(deck_dir) / f"{n}.ydk") for n in names]
    env = CppEnv(eng, DuelConfig(decks[0], decks[1], seed=int(rec["seed"])), True)
    obs = env.reset()
    rows, players, turns, my_turn, act = [], [], [], [], []
    for i, c in enumerate(rec["choices"]):
        if obs is None:
            break
        me = int(env.player)
        c = int(c)
        if not obs["action_mask"][c]:
            return gid, f"decision {i}: logged choice {c} is illegal (desync)"
        nopt = int(obs["action_mask"].sum())
        g = obs["global"]
        kind, code = int(obs["actions"][c, 0]), int(obs["actions"][c, 2])
        players.append(me)
        turns.append(int(g[G_TURN]))
        my_turn.append(bool(g[G_MY_TURN]))
        act.append(nopt >= 2 and (kind == K_ACTIVATE or (kind == K_YES and code > 0)))
        if nopt >= 2 and ((i + off) % stride == 0 or i in searched):
            row = {"i": i, "me": me, "obs": {k: np.array(obs[k], copy=True) for k in keep}}
            if hidden_rows(obs).any():
                cand, cand_n, y, base, _, _ = belief_target(obs, list(decks[1 - me].main))
                row["b2"] = (cand, cand_n, y, base)
            s = searched.get(i)
            if s is not None:
                if me != int(rec["s_seat"]):
                    return gid, f"decision {i}: actor {me} is not the searcher {rec['s_seat']}"
                if not obs["action_mask"][s["cands"]].all():
                    return gid, f"decision {i}: a logged candidate is illegal (desync)"
            rows.append(row)
        obs = env.step(c)
    got = {r["i"] for r in rows}
    if not set(searched) <= got:
        return gid, f"reached {len(set(searched) & got)} of {len(searched)} searched decisions"
    lab3 = b3_labels(players, turns, my_turn, act)
    for r in rows:
        r["b3"] = lab3[r["i"]]
        r["deck_me"], r["deck_opp"] = names[r["me"]], names[1 - r["me"]]
    return gid, rows


_ENG = None


def _engine():
    global _ENG
    if _ENG is None:
        from decklight.engine.duel import Engine

        _ENG = Engine()
    return _ENG


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC with average ranks for ties (Mann-Whitney U); nan when one class is absent."""
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return float("nan")
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]
    n1 = pos.sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * neg.sum()))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in itertools.pairwise(edges):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def recall_at(score: np.ndarray, dec: np.ndarray) -> tuple[dict, np.ndarray]:
    """Recall of decisive overrides when the top x of decisions by score are searched; and the share of searches
    needed to reach a recall of r."""
    order = np.argsort(-score, kind="stable")
    cum = np.cumsum(dec[order]) / max(1, dec.sum())
    out = {f"rec@{f}": float(cum[max(0, int(f * len(score)) - 1)]) for f in FRACS}
    return out, cum


def share_for(cum: np.ndarray, r: float) -> float:
    hit = np.flatnonzero(cum >= r - 1e-12)
    return float((hit[0] + 1) / len(cum)) if len(hit) else 1.0


def meta_cell(kind: str, turn: int, ncand: int) -> tuple:
    return (kind, "t1-2" if turn <= 2 else "t3-4" if turn <= 4 else "t5+", min(ncand, 4))


class Heads(nn.Module):
    def __init__(self, trunk: nn.Module):
        super().__init__()
        from decklight.model.belief import BeliefNet

        self.b2 = BeliefNet(trunk)  # owns the trunk: its parameters are named b2.trunk.*
        d = trunk.glob_tok.shape[0]
        self.b3 = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.b4 = nn.Sequential(nn.Linear(d + 3, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, obs, cand, cand_n, base_p, conf):
        _, enc, keep, _ = self.b2.trunk.encode(obs)
        g = enc[:, 0]
        return (self.b2.from_enc(enc, keep, cand, cand_n, base_p), self.b3(g).squeeze(-1),
                self.b4(torch.cat([g, conf], -1)).squeeze(-1))  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", action="append", required=True, help="arm=dir of search_match games-*.jsonl")
    ap.add_argument("--ckpt", type=Path, required=True, help="policy checkpoint: the trunk (copied, fine-tuned)")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="heads; the trunk uses lr x 0.1")
    ap.add_argument("--w4", type=float, default=1.0, help="B4 loss weight")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-games", type=int, default=0, help="smoke: first N games")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every stride-th decision per game (seeded offset; searched decisions always kept): "
                         "fewer near-duplicate states and less RAM")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()

    from decklight.eval.bc_policy import _run_args
    from decklight.model.bc_data import OBS_HISTORY_KEYS, OBS_KEYS
    from decklight.model.belief import baseline_bce, bce, scored
    from decklight.model.ckpt import load_state
    from decklight.model.policy_v3 import make_policy
    from decklight.search.budget import run_rule

    # games + B4 labels from the logged per-world scores
    games, searched = {}, {}
    for spec in a.games:
        arm, d = spec.split("=", 1)
        for f in sorted(Path(d).glob("games-*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                gid = (arm, int(r["game_idx"]))
                games[gid] = r
                ss = {}
                for e in r.get("search", []):
                    if "samples" not in e or len(e["cands"]) < 2:
                        continue
                    pick = e["cands"].index(e["played"]) if e["played"] in e["cands"] else 0
                    ch, _, st, zz = run_rule(e["samples"], pick, 4, 4, 8)
                    ss[int(e["k"])] = {"cands": [int(c) for c in e["cands"]], "ov": int(st == "override"),
                                       "dec": int(st == "override" and zz >= 3), "kind": str(e.get("kind", "?")),
                                       "turn": int(e.get("turn", 0)), "logged_ok": e["cands"][ch] == e["chosen"]}
                searched[gid] = ss
    if a.limit_games:
        keep_g = sorted(games)[: a.limit_games]
        games = {g: games[g] for g in keep_g}
    if not games:
        fail(a.out, "no games", 2)
    n_s = sum(len(searched[g]) for g in games)
    ok = sum(s["logged_ok"] for g in games for s in searched[g].values())
    print(f"games {len(games)}; searched decisions {n_s}; reference reproduces the logged choice on "
          f"{ok / max(1, n_s):.4f}", flush=True)
    if n_s and ok / n_s < 0.99:
        fail(a.out, f"run_rule reproduces only {ok / n_s:.4f} of the logged choices", 2)

    args_ = _run_args(a.ckpt)
    net = make_policy(a.emb, args_)
    state = load_state(a.ckpt)
    missing, unexpected = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False)
    if unexpected or missing:
        fail(a.out, f"checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}", 2)
    keep = tuple(OBS_KEYS) + (tuple(OBS_HISTORY_KEYS) if getattr(net, "observable", False) else ())

    # replay
    jobs = [(g, games[g], str(a.deck_dir), keep, searched[g], a.stride) for g in sorted(games)]
    rows: list[dict] = []
    print(f"replay start: {len(jobs)} games on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for n, (gid, got) in enumerate(pool.imap_unordered(replay, jobs, chunksize=2), 1):
            if isinstance(got, str):
                fail(a.out, f"replay {gid}: {got}", 2)
            r = games[gid]
            for row in got:
                row["deal"] = deal_key(r)
                s = searched[gid].get(row["i"])
                row["b4"] = s
            rows.extend(got)
            if n == 1 or n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                print(f"replay {n}/{len(jobs)} games, {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
    N = len(rows)
    n2 = sum("b2" in r for r in rows)
    n3 = sum(r["b3"] >= 0 for r in rows)
    n4 = sum(r["b4"] is not None for r in rows)
    pos3 = sum(r["b3"] == 1 for r in rows)
    print(f"rows {N}: B2 {n2}, B3 {n3} (positive {pos3 / max(1, n3):.3f}), B4 {n4}", flush=True)
    if not (n2 and n3 and n4) or pos3 in (0, n3):
        fail(a.out, f"a head has no rows or one class only (B2 {n2}, B3 {n3} pos {pos3}, B4 {n4})", 2)

    # arrays
    obs_np = {k: np.stack([r["obs"][k] for r in rows]) for k in keep}
    for r in rows:
        del r["obs"]
    K = 64
    cand = np.zeros((N, K), np.int32)
    cand_n = np.zeros((N, K), np.int8)
    yb2 = np.zeros((N, K), np.uint8)
    base = np.zeros((N, K), np.float32)
    for j, r in enumerate(rows):
        if "b2" in r:
            cand[j], cand_n[j], yb2[j], base[j] = r["b2"]
    y3 = np.array([r["b3"] for r in rows], np.int64)
    y4 = np.array([-1 if r["b4"] is None else r["b4"]["ov"] for r in rows], np.int64)
    d4 = np.array([0 if r["b4"] is None else r["b4"]["dec"] for r in rows], np.int64)
    g_ = obs_np["global"]
    cnt = np.stack([g_[:, G_OPP_HAND], g_[:, G_OPP_SZONE], g_[:, G_OPP_MZONE], g_[:, G_TURN].clip(0, 20),
                    g_[:, G_CHAIN]], 1).astype(np.float32)  # fmt: skip

    # splits
    fams = sorted({family(x) for r in rows for x in (r["deck_me"], r["deck_opp"])})
    held = {f for f in fams if zlib.crc32(f.encode()) % 5 == 0}
    is_te = np.array([family(r["deck_me"]) in held or family(r["deck_opp"]) in held for r in rows])
    deals = sorted({r["deal"] for r, t in zip(rows, is_te, strict=True) if not t})
    random.Random(a.seed).shuffle(deals)
    val_deals = set(deals[: max(1, int(len(deals) * a.val_frac))])
    is_va = np.array([r["deal"] in val_deals for r in rows]) & ~is_te
    sp = {"train": np.flatnonzero(~is_te & ~is_va), "val": np.flatnonzero(is_va), "test": np.flatnonzero(is_te)}
    sizes = {k: {"rows": len(v), "b2": int(scored(torch.from_numpy(cand[v]), torch.from_numpy(base[v])).any(1).sum()),
                 "b3": int((y3[v] >= 0).sum()), "b4": int((y4[v] >= 0).sum()), "b4_decisive": int(d4[v].sum())}
             for k, v in sp.items()}  # fmt: skip
    print(f"held-out families {sorted(held)}; splits {json.dumps(sizes)}", flush=True)
    if min(s["rows"] for s in sizes.values()) == 0 or sizes["test"]["b4_decisive"] < 30:
        fail(a.out, f"split too small: {sizes}", 2)

    # frozen policy confidence (top-1, top-1 minus top-2, entropy over legal options)
    dev = torch.device(a.device)
    net.to(dev).eval()
    conf = np.zeros((N, 3), np.float32)
    with torch.no_grad():
        for s in range(0, N, 512):
            ob = {k: torch.from_numpy(v[s : s + 512]).to(dev) for k, v in obs_np.items()}
            lg = net(ob).float()
            m = ob["action_mask"][:, : lg.shape[1]]
            p = torch.softmax(lg.masked_fill(~m, -1e9), -1)
            top = p.topk(2, -1).values
            ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
            conf[s : s + 512] = torch.stack([top[:, 0], top[:, 0] - top[:, 1], ent], -1).cpu().numpy()
    print(f"policy confidence computed ({time.time() - t0:.0f} s)", flush=True)

    # count baseline for B3: logistic regression on train
    tr3 = sp["train"][y3[sp["train"]] >= 0]
    mu, sd = cnt[tr3].mean(0), cnt[tr3].std(0) + 1e-6
    lr_w = torch.zeros(cnt.shape[1] + 1, requires_grad=True)
    X = torch.from_numpy((cnt[tr3] - mu) / sd)
    Y = torch.from_numpy(y3[tr3]).float()
    opt_lr = torch.optim.LBFGS([lr_w], max_iter=200)

    def closure():
        opt_lr.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ lr_w[:-1] + lr_w[-1], Y)
        loss.backward()
        return loss

    opt_lr.step(closure)
    count_score = ((torch.from_numpy((cnt - mu) / sd) @ lr_w[:-1] + lr_w[-1]).detach().numpy())

    # metadata cells for B4 (rates fit on train)
    cells = defaultdict(lambda: [0, 0])
    tr4 = sp["train"][y4[sp["train"]] >= 0]
    base4 = y4[tr4].mean()
    for j in tr4:
        b = rows[j]["b4"]
        c = cells[meta_cell(b["kind"], b["turn"], len(b["cands"]))]
        c[0] += 1
        c[1] += y4[j]
    meta_score = np.zeros(N, np.float32)
    for j in np.flatnonzero(y4 >= 0):
        b = rows[j]["b4"]
        c = cells.get(meta_cell(b["kind"], b["turn"], len(b["cands"])), [0, 0])
        meta_score[j] = (c[1] + base4 * 5) / (c[0] + 5)

    # model: a copy of the policy trunk + heads
    trunk = copy.deepcopy(net).train()
    model = Heads(trunk).to(dev)
    head_p = [p for n, p in model.named_parameters() if not n.startswith("b2.trunk.")]
    trunk_p = list(model.b2.trunk.parameters())
    opt = torch.optim.AdamW([{"params": head_p, "lr": a.lr}, {"params": trunk_p, "lr": a.lr * 0.1}],
                            weight_decay=1e-4)  # fmt: skip
    init_heads = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("b2.trunk.")}
    amp = dev.type == "cuda"

    def tb(idx):
        ob = {k: torch.from_numpy(v[idx]).to(dev) for k, v in obs_np.items()}
        return (ob, torch.from_numpy(cand[idx]).to(dev), torch.from_numpy(cand_n[idx]).to(dev),
                torch.from_numpy(base[idx]).to(dev), torch.from_numpy(conf[idx]).to(dev))  # fmt: skip

    @torch.no_grad()
    def predict(idx):
        model.eval()
        p2b = p2n = 0.0
        o3, o4 = np.zeros(len(idx), np.float32), np.zeros(len(idx), np.float32)
        for s in range(0, len(idx), 512):
            ch = idx[s : s + 512]
            ob, c, cn, bp, cf = tb(ch)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                l2, l3, l4 = model(ob, c, cn, bp, cf)
            yy = torch.from_numpy(yb2[ch]).to(dev)
            m = scored(c, bp)
            p2b += bce(l2.float(), yy, m).item()
            p2n += baseline_bce(yy, bp, m).item()
            o3[s : s + len(ch)] = torch.sigmoid(l3.float()).cpu().numpy()
            o4[s : s + len(ch)] = l4.float().cpu().numpy()
        model.train()
        return p2b / max(p2n, 1e-9), o3, o4

    def metrics(idx) -> dict:
        r2, o3, o4 = predict(idx)
        m3 = y3[idx] >= 0
        m4 = y4[idx] >= 0
        out = {"b2_ratio": round(r2, 4),
               "b3_auc": round(auc(o3[m3], y3[idx][m3]), 4), "b3_auc_count": round(auc(count_score[idx][m3],
                                                                                       y3[idx][m3]), 4),
               "b3_ece": round(ece(o3[m3], y3[idx][m3]), 4)}  # fmt: skip
        dec = d4[idx][m4]
        for name, sc in (("b4", o4[m4]), ("conf", -conf[idx][m4][:, 0]), ("meta", meta_score[idx][m4])):
            rec, cum = recall_at(sc, dec)
            out.update({f"{name}_{k}": round(v, 4) for k, v in rec.items()})
            out[f"{name}_cum"] = cum
        out["b4_share_for_meta@0.6"] = round(share_for(out["b4_cum"], out["meta_rec@0.6"]), 4)
        out["b4_share_for_conf@0.6"] = round(share_for(out["b4_cum"], out["conf_rec@0.6"]), 4)
        for name in ("b4", "conf", "meta"):
            del out[f"{name}_cum"]
        out["b4_auc_ov"] = round(auc(o4[m4], y4[idx][m4]), 4)
        return out

    r0 = metrics(sp["val"])
    print("EVAL " + json.dumps({"step": 0, **r0}), flush=True)
    if abs(r0["b2_ratio"] - 1.0) > 2e-3:
        fail(a.out, f"untrained B2 ratio {r0['b2_ratio']} != 1.0: the residual is not a no-op", 3)
    mf = open(a.out / "metrics.jsonl", "w")  # noqa: SIM115 (closed at the end)
    mf.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "splits": sizes,
                         "held_families": sorted(held)}) + "\n" + json.dumps({"step": 0, **r0}) + "\n")  # fmt: skip

    sel = {"b2": ("b2_ratio", -1), "b3": ("b3_auc", 1), "b4": ("b4_rec@0.6", 1)}
    best: dict = {}
    rng = np.random.default_rng(a.seed)
    tr = sp["train"]
    run = []
    for step in range(1, a.steps + 1):
        idx = np.sort(rng.choice(tr, size=min(a.batch, len(tr)), replace=False))
        ob, c, cn, bp, cf = tb(idx)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            l2, l3, l4 = model(ob, c, cn, bp, cf)
        m2 = scored(c, bp)
        yy = torch.from_numpy(yb2[idx]).to(dev)
        loss2 = bce(l2.float(), yy, m2) / max(1, int(m2.sum()))
        t3 = torch.from_numpy(y3[idx]).to(dev)
        m3 = t3 >= 0
        loss3 = F.binary_cross_entropy_with_logits(l3.float()[m3], t3[m3].float()) if m3.any() else l3.sum() * 0
        t4 = torch.from_numpy(y4[idx]).to(dev)
        m4 = t4 >= 0
        loss4 = F.binary_cross_entropy_with_logits(l4.float()[m4], t4[m4].float()) if m4.any() else l4.sum() * 0
        loss = loss2 + loss3 + a.w4 * loss4
        if not torch.isfinite(loss):
            fail(a.out, f"step {step}: loss {loss.item()}", 3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append((loss2.item(), loss3.item(), loss4.item()))
        if step % 100 == 0:
            m = np.mean(run, 0)
            print(f"step {step}/{a.steps} loss b2 {m[0]:.4f} b3 {m[1]:.4f} b4 {m[2]:.4f} ({time.time() - t0:.0f} s)",
                  flush=True)
            run = []
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, **metrics(sp["val"])}
            print("EVAL " + json.dumps(row), flush=True)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            with open(a.out.parent / "PROGRESS", "a") as f:
                f.write(f"{a.out.name} step {step}/{a.steps} val b2 ratio {row['b2_ratio']} | b3 auc {row['b3_auc']} "
                        f"(count {row['b3_auc_count']}) | b4 rec@0.6 {row['b4_rec@0.6']} (conf {row['conf_rec@0.6']},"
                        f" meta {row['meta_rec@0.6']})\n")
            if step == a.eval_every:  # first milestone
                bad = []
                if row["b2_ratio"] >= 1.0:
                    bad.append(f"B2 val ratio {row['b2_ratio']} >= 1")
                if row["b3_auc"] <= 0.5:
                    bad.append(f"B3 val AUC {row['b3_auc']} <= 0.5")
                if row["b4_auc_ov"] <= 0.5:
                    bad.append(f"B4 val AUC {row['b4_auc_ov']} <= 0.5")
                for b in bad:
                    with open(a.out.parent / "ALERT", "a") as f:
                        f.write(f"train_heads first milestone: {b}\n")
                    print(f"ALERT train_heads first milestone: {b}", flush=True)
            for h, (k, sgn) in sel.items():
                v = row[k]
                if not math.isnan(v) and (h not in best or sgn * v > sgn * best[h][0]):
                    best[h] = (v, step, {n: t.detach().half().cpu().clone() for n, t in model.state_dict().items()})
    # test, once per head with its own snapshot
    live = {k: v.detach().clone() for k, v in model.state_dict().items()}
    final, preds = {}, {}
    for h, (v, st, snap) in best.items():
        model.load_state_dict({k: t.float() if t.is_floating_point() else t for k, t in snap.items()})
        rt = metrics(sp["test"])
        keys = {"b2": ("b2_ratio",), "b3": ("b3_auc", "b3_auc_count", "b3_ece"),
                "b4": tuple(k for k in rt if k.startswith(("b4_", "conf_", "meta_")))}[h]  # fmt: skip
        final[h] = {"step": st, "val": v, **{k: rt[k] for k in keys}}
        print("TEST " + json.dumps({"head": h, **final[h]}), flush=True)
        mf.write(json.dumps({"split": "test", "head": h, **final[h]}) + "\n")
        _, o3t, o4t = predict(sp["test"])
        if h != "b2":  # B2's scores are per card (not saved); b3/b4 rows are its own snapshot's
            preds[h] = o3t if h == "b3" else o4t
    mf.close()
    if set(best) != set(sel):  # review 2026-11-21: a head with a NaN val curve must not vanish silently
        fail(a.out, f"no valid val metric (never selected) for heads {sorted(set(sel) - set(best))}", 3)
    te = sp["test"]
    np.savez_compressed(a.out / "test_preds.npz", b3=preds.get("b3"), b4=preds.get("b4"), y3=y3[te], y4=y4[te],
                        d4=d4[te], conf_top1=conf[te, 0], meta=meta_score[te], count=count_score[te],
                        deal=np.array([rows[j]["deal"] for j in te]))  # for deal-bootstrap CIs (prereg)
    model.load_state_dict(live)
    if all(torch.equal(v.to(dev), model.state_dict()[k]) for k, v in init_heads.items()):
        fail(a.out, "heads unchanged after training", 3)
    sha = hashlib.sha256(a.ckpt.read_bytes()).hexdigest()
    torch.save({"trunk": str(a.ckpt), "trunk_sha256": sha, "args": args_,
                "heads": {h: {"step": st, "state": snap} for h, (v, st, snap) in best.items()},
                "count_lr": {"w": lr_w.detach().numpy().tolist(), "mu": mu.tolist(), "sd": sd.tolist()}},
               a.out / "heads.pt")  # fmt: skip
    with open(a.out.parent / "PROGRESS", "a") as f:
        f.write(f"{a.out.name} TEST {json.dumps(final)}\n")
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
