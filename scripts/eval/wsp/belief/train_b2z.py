#!/usr/bin/env python3
"""B2 v2: per-zone belief on the client-faithful memory (prereg: the internal note).

Same games, rows, splits and trunk as train_heads.py (B2 there), with three changes:
- the engine's hand memory is client-faithful (engine/knowledge.py, 2026-11-21): after a hand shuffle the actor knows
  that a revealed card is in the opponent's hand, not which one, so no opponent hand row carries it;
- labels per zone (search/belief_labels.zone_target): "a copy of X is among the hidden hand cards" and "among the
  face-down field cards", each with its own uniform-determinizer baseline (floating codes count as seen and fill hand
  slots; face-down monster / spell-trap zones draw from the matching kind);
- the head (model/belief.ZoneBeliefNet) also reads maybe_n, the copies of X the client saw float in the hand before a
  card left it unseen.

Metric per zone: BCE ratio = head BCE / baseline BCE over scored entries (0 < base < 1, a real candidate), on val
every --eval-every steps; the snapshot with the lowest val mean of the two ratios is read once on test (held-out
families). Writes metrics.jsonl, b2z.pt, test_preds.npz (per-entry probabilities + labels + deal, for deal-bootstrap
CIs) and PROGRESS / ALERT lines in the run dir.

    python -u scripts/eval/wsp/belief/train_b2z.py --games pub=data/cache/wsp_qdata/pub ... --games raw=<dir> \\
        --ckpt data/cache/wsp_tw40/best.pt --out runs/<name>/b2z --steps 6000 --stride 4 --workers 30

Exit 2: no games / no scored entries / a split too small / a replay desync. Exit 3: NaN loss, the untrained head is
not the baseline (ratio != 1), a zone's val ratio was never < 1 over the whole run (checked per zone, not just the
mean), or weights unchanged after training.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.wsp.belief.train_heads import _engine, deal_key, family

_KIND: dict[int, str] = {}


def fail(out: Path, msg: str, code: int) -> None:
    print(f"ALERT train_b2z: {msg}", flush=True)
    with open(out.parent / "ALERT", "a") as f:
        f.write(f"train_b2z: {msg}\n")
    raise SystemExit(code)


def kind_of(code: int) -> str:
    k = _KIND.get(code)
    if k is None:
        from decklight.engine import constants as C

        cd = _engine().cards.get(code)
        t = 0 if cd is None else cd.type
        k = "monster" if t & C.TYPE_MONSTER else "spell" if t & (C.TYPE_SPELL | C.TYPE_TRAP) else "other"
        _KIND[code] = k
    return k


def replay(job: tuple) -> tuple:
    """One game -> (gid, rows) or (gid, error str). A row: decision index, actor, obs (kept keys), zone labels."""
    gid, rec, deck_dir, keep, stride = job
    off = zlib.crc32(repr(gid).encode()) % max(1, stride)
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig
    from decklight.search.belief_labels import hidden_rows, zone_target

    names = rec["decks"]
    decks = [load_ydk(Path(deck_dir) / f"{n}.ydk") for n in names]
    env = CppEnv(_engine(), DuelConfig(decks[0], decks[1], seed=int(rec["seed"])), True)
    obs = env.reset()
    rows = []
    n_float = n_maybe = 0
    for i, c in enumerate(rec["choices"]):
        if obs is None:
            break
        me, c = int(env.player), int(c)
        if not obs["action_mask"][c]:
            return gid, f"decision {i}: logged choice {c} is illegal (desync)"
        if int(obs["action_mask"].sum()) >= 2 and (i + off) % stride == 0 and hidden_rows(obs).any():
            fl, mb = list(env.hand_floating(1 - me)), list(env.hand_maybe(1 - me))
            n_float += len(fl)
            n_maybe += len(mb)
            cand, cand_n, maybe_n, y, base, _ = zone_target(obs, list(decks[1 - me].main), fl, mb, kind_of)
            rows.append({"i": i, "me": me, "obs": {k: np.array(obs[k], copy=True) for k in keep},
                         "z": (cand, cand_n, maybe_n, y, base), "deck_me": names[me], "deck_opp": names[1 - me]})
        obs = env.step(c)
    if env.knowledge_resyncs:
        return gid, f"knowledge resyncs {env.knowledge_resyncs}"
    return gid, (rows, n_float, n_maybe)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", action="append", required=True, help="arm=dir of search_match games-*.jsonl")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="head; the trunk uses lr x 0.1")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-games", type=int, default=0, help="smoke: first N games")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()

    from decklight.eval.bc_policy import _run_args
    from decklight.model.bc_data import OBS_HISTORY_KEYS, OBS_KEYS
    from decklight.model.belief import EPS, ZoneBeliefNet
    from decklight.model.ckpt import load_state
    from decklight.model.policy_v3 import make_policy

    games = {}
    for spec in a.games:
        arm, d = spec.split("=", 1)
        for f in sorted(Path(d).glob("games-*.jsonl")):
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    games[(arm, int(r["game_idx"]))] = r
    if a.limit_games:
        games = {g: games[g] for g in sorted(games)[: a.limit_games]}
    if not games:
        fail(a.out, "no games", 2)
    args_ = _run_args(a.ckpt)
    net = make_policy(a.emb, args_)
    state = load_state(a.ckpt)
    missing, unexpected = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False)
    if unexpected or missing:
        fail(a.out, f"checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}", 2)
    keep = tuple(OBS_KEYS) + (tuple(OBS_HISTORY_KEYS) if getattr(net, "observable", False) else ())

    jobs = [(g, games[g], str(a.deck_dir), keep, a.stride) for g in sorted(games)]
    rows: list[dict] = []
    n_float = n_maybe = 0
    print(f"replay start: {len(jobs)} games on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for n, (gid, got) in enumerate(pool.imap_unordered(replay, jobs, chunksize=2), 1):
            if isinstance(got, str):
                fail(a.out, f"replay {gid}: {got}", 2)
            got_rows, nf, nm = got
            n_float += nf
            n_maybe += nm
            for row in got_rows:
                row["deal"] = deal_key(games[gid])
            rows.extend(got_rows)
            if n == 1 or n % max(1, len(jobs) // 20) == 0 or n == len(jobs):
                print(f"replay {n}/{len(jobs)} games, {len(rows)} rows ({time.time() - t0:.0f} s)", flush=True)
    N = len(rows)
    print(f"rows {N}; floating codes summed over rows {n_float}, maybe {n_maybe}", flush=True)
    if not N or not n_float:
        fail(a.out, f"no rows ({N}) or no floating code anywhere ({n_float}): memory not client-faithful?", 2)

    obs_np = {k: np.stack([r["obs"][k] for r in rows]) for k in keep}
    for r in rows:
        del r["obs"]
    K = 64
    cand = np.zeros((N, K), np.int32)
    cand_n = np.zeros((N, K), np.int8)
    maybe_n = np.zeros((N, K), np.int8)
    yz = np.zeros((N, K, 2), np.uint8)
    base = np.zeros((N, K, 2), np.float32)
    for j, r in enumerate(rows):
        cand[j], cand_n[j], maybe_n[j], yz[j], base[j] = r["z"]
        del r["z"]
    sc_all = (cand[..., None] > 0) & (base > 0) & (base < 1)

    # splits as train_heads.py
    fams = sorted({family(x) for r in rows for x in (r["deck_me"], r["deck_opp"])})
    held = {f for f in fams if zlib.crc32(f.encode()) % 5 == 0}
    is_te = np.array([family(r["deck_me"]) in held or family(r["deck_opp"]) in held for r in rows])
    deals = sorted({r["deal"] for r, t in zip(rows, is_te, strict=True) if not t})
    random.Random(a.seed).shuffle(deals)
    val_deals = set(deals[: max(1, int(len(deals) * a.val_frac))])
    is_va = np.array([r["deal"] in val_deals for r in rows]) & ~is_te
    sp = {"train": np.flatnonzero(~is_te & ~is_va), "val": np.flatnonzero(is_va), "test": np.flatnonzero(is_te)}
    sizes = {k: {"rows": len(v), "scored_hand": int(sc_all[v, :, 0].sum()), "scored_fd": int(sc_all[v, :, 1].sum()),
                 "pos_hand": int((yz[v, :, 0] * sc_all[v, :, 0]).sum()), "pos_fd": int((yz[v, :, 1] * sc_all[v, :, 1]).sum())}
             for k, v in sp.items()}  # fmt: skip
    print(f"held-out families {sorted(held)}; splits {json.dumps(sizes)}", flush=True)
    if min(min(s.values()) for s in sizes.values()) == 0:
        fail(a.out, f"split too small: {sizes}", 2)

    dev = torch.device(a.device)
    model = ZoneBeliefNet(copy.deepcopy(net).train()).to(dev)
    head_p = [p for n, p in model.named_parameters() if not n.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": head_p, "lr": a.lr}, {"params": list(model.trunk.parameters()),
                                                                "lr": a.lr * 0.1}], weight_decay=1e-4)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    amp = dev.type == "cuda"

    def tb(idx):
        ob = {k: torch.from_numpy(v[idx]).to(dev) for k, v in obs_np.items()}
        return ob, *(torch.from_numpy(x[idx]).to(dev) for x in (cand, cand_n, maybe_n, base, yz))

    @torch.no_grad()
    def predict(idx, keep_probs=False):
        model.eval()
        num, den = np.zeros(2), np.zeros(2)
        probs = []
        for s in range(0, len(idx), 512):
            ch = idx[s : s + 512]
            ob, c, cn, mn, bp, y = tb(ch)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lg = model(ob, c, cn, mn, bp)
            lg = lg.float()
            m = (c[..., None] > 0) & (bp > 0) & (bp < 1)
            yf = y.float()
            lb = torch.logit(bp.clamp(EPS, 1 - EPS))
            for z in range(2):
                mz = m[..., z]
                num[z] += F.binary_cross_entropy_with_logits(lg[..., z][mz], yf[..., z][mz], reduction="sum").item()
                den[z] += F.binary_cross_entropy_with_logits(lb[..., z][mz], yf[..., z][mz], reduction="sum").item()
            if keep_probs:
                # float32: fp16 spacing near 1 (4.9e-4) would clip a confident y=0 entry to 1.0 and make b2z_ci's CI
                # disagree with the TEST ratio computed here (review F7)
                probs.append(torch.sigmoid(lg).float().cpu().numpy())
        model.train()
        r = num / np.maximum(den, 1e-9)
        return r, (np.concatenate(probs) if keep_probs else None)

    def metrics(idx):
        r, _ = predict(idx)
        return {"ratio_hand": round(float(r[0]), 4), "ratio_fd": round(float(r[1]), 4),
                "ratio_mean": round(float(r.mean()), 4)}

    r0 = metrics(sp["val"])
    print("EVAL " + json.dumps({"step": 0, **r0}), flush=True)
    if abs(r0["ratio_hand"] - 1) > 2e-3 or abs(r0["ratio_fd"] - 1) > 2e-3:
        fail(a.out, f"untrained ratios {r0} != 1: the residual is not a no-op", 3)
    mf = open(a.out / "metrics.jsonl", "w")  # noqa: SIM115 (closed at the end)
    mf.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "splits": sizes, "held_families":
                         sorted(held), "floating": n_float, "maybe": n_maybe}) + "\n" + json.dumps({"step": 0, **r0}) + "\n")
    best = None
    rng = np.random.default_rng(a.seed)
    tr = sp["train"]
    run = []
    # per-zone guard (review F6): the selection metric is the mean ratio, so a zone that learned nothing
    # (ratio == 1 at every step) could ride on the other zone; each zone must beat its baseline at least once
    below = {"ratio_hand": False, "ratio_fd": False}
    for step in range(1, a.steps + 1):
        idx = np.sort(rng.choice(tr, size=min(a.batch, len(tr)), replace=False))
        ob, c, cn, mn, bp, y = tb(idx)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lg = model(ob, c, cn, mn, bp)
        m = (c[..., None] > 0) & (bp > 0) & (bp < 1)
        loss = F.binary_cross_entropy_with_logits(lg.float()[m], y.float()[m], reduction="sum") / max(1, int(m.sum()))
        if not torch.isfinite(loss):
            fail(a.out, f"step {step}: loss {loss.item()}", 3)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run.append(loss.item())
        if step % 100 == 0:
            print(f"step {step}/{a.steps} loss {np.mean(run):.4f} ({time.time() - t0:.0f} s)", flush=True)
            run = []
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, **metrics(sp["val"])}
            print("EVAL " + json.dumps(row), flush=True)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            with open(a.out.parent / "PROGRESS", "a") as f:
                f.write(f"{a.out.name} step {step}/{a.steps} val ratio hand {row['ratio_hand']} | face-down "
                        f"{row['ratio_fd']}\n")
            for zone, key in (("hand", "ratio_hand"), ("fd", "ratio_fd")):
                below[key] |= row[key] < 1.0
                if step == a.eval_every and row[key] >= 1.0:
                    msg = f"train_b2z first milestone: val {zone} ratio {row[key]} >= 1"
                    with open(a.out.parent / "ALERT", "a") as f:
                        f.write(msg + "\n")
                    print(f"ALERT {msg}", flush=True)
            v = row["ratio_mean"]
            if not math.isnan(v) and (best is None or v < best[0]):
                best = (v, step, {n: t.detach().half().cpu().clone() for n, t in model.state_dict().items()})
    never = sorted(k for k, ok in below.items() if not ok)
    if never:
        mf.close()
        fail(a.out, f"zone(s) never below baseline over every val eval: {never}", 3)
    if best is None:
        mf.close()
        fail(a.out, "no valid val ratio (never selected)", 3)
    live = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if all(torch.equal(v, live[k]) for k, v in init.items()):
        mf.close()
        fail(a.out, "weights unchanged after training", 3)
    model.load_state_dict({k: t.float() if t.is_floating_point() else t for k, t in best[2].items()})
    te = sp["test"]
    rt, probs = predict(te, keep_probs=True)
    final = {"step": best[1], "val_mean": best[0], "ratio_hand": round(float(rt[0]), 4),
             "ratio_fd": round(float(rt[1]), 4)}
    print("TEST " + json.dumps(final), flush=True)
    mf.write(json.dumps({"split": "test", **final}) + "\n")
    mf.close()
    np.savez_compressed(a.out / "test_preds.npz", p=probs, y=yz[te], base=base[te], cand=cand[te],
                        deal=np.array([rows[j]["deal"] for j in te]))
    sha = hashlib.sha256(a.ckpt.read_bytes()).hexdigest()
    torch.save({"trunk": str(a.ckpt), "trunk_sha256": sha, "args": args_, "step": best[1], "state": best[2]},
               a.out / "b2z.pt")
    with open(a.out.parent / "PROGRESS", "a") as f:
        f.write(f"{a.out.name} TEST {json.dumps(final)}\n")
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
