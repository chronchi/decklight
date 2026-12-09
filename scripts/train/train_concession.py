#!/usr/bin/env python3
"""Concession model v2 (docs/plans/2026-11-19-concession-v2.md; labels, head and loader in decklight.model.concession).

Fine-tunes the human value (--init: its encoder, a new 6-logit head) with BCE on the six concession labels of every row
of `build_human_shards.py --concession` shards (each decision twice: the decider's view and the waiting seat's).
The train dir streams: worker processes read shuffled units and shuffle rows across --buffer units. val = the human
value's own 10% val games (train_value.split_games hash, seed 0), a --val-units subsample scored every --evals of an
epoch; --heldout (the 1,500 held-out games) scored in full at each eval; best.pt by val log loss.

Baselines on held-out, per head: `turn_rate` (train base rate per turn bucket and role) and `value_lr` (the frozen human
value: v of the decider's view, -v for the waiting row; logistic fit of v, v^2, turn bucket, role on --lr-units train
units). "When": within-game AUC of each `now` head over the conceding (self_now) or winning (other_now) seat's rows of
conceded games, last NOW decisions vs earlier, against the same AUC of -v (self) / v (other).

Gate (pre-registered, plan + NOTEBOOK 2026-11-19), printed last as GATE lines:
1. self_turn and other_turn: held-out Brier below both baselines, ECE <= 0.05;
2. self_now within-game AUC >= 0.75 and above the human value's.
Curves: per-decision probabilities of both seats over --curves held-out games ending in a turn-2 concession -> curves.json.

    uv run python scripts/train/train_concession.py --shards runs/<n>/conc_shards/train --heldout runs/<n>/conc_shards/heldout \\
        --emb data/cards/emb/qwen3-0.6b-d512.npz --init runs/<n>/value/best.pt --out runs/<n>/conc --device cuda
Exit 3: no positive label for a head, a checkpoint that is not a value net, a non-finite loss, or no row in a split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from decklight.model.concession import (
    HEADS,
    NOW,
    add_heads,
    concession_labels,
    concession_logits,
    encoder_batch,
)
from decklight.model.policy_v3 import make_policy

_spec = importlib.util.spec_from_file_location("train_value", Path(__file__).parents[0] / "train_value.py")
tv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tv)

ENC = ("cards", "card_mask", "global", "chain", "chain_mask", "history", "history_mask")
META = ("seat", "role", "k", "K", "turn", "last_turn", "game", "z", "src")


def is_val(games: np.ndarray, frac: float = 0.1, seed: int = 0) -> np.ndarray:
    """train_value.split_games's val hash (the human value's own val games)."""
    cache: dict[int, bool] = {}
    for g in np.unique(games).tolist():
        cache[g] = int(hashlib.md5(f"{seed}:{g}".encode()).hexdigest()[:8], 16) % 1000 < int(frac * 1000)
    return np.array([cache[g] for g in games.tolist()], dtype=bool)


def load_unit(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as d:
        return {k: d[k] for k in (*ENC, *META)}


def bucket_ids(turns: np.ndarray) -> np.ndarray:
    return np.array([tv.TURN_BUCKETS.index(tv.turn_bucket(int(t))) for t in turns.tolist()], dtype=np.int64)


class Stream(torch.utils.data.IterableDataset):
    """Train rows (val games dropped) of shuffled units, `buffer` units at a time shuffled together, in batches."""

    def __init__(self, units: list[Path], batch: int, buffer: int, seed: int) -> None:
        self.units, self.batch, self.buffer, self.seed = units, batch, buffer, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = np.random.default_rng(self.seed * 1000 + wid)
        mine = [u for i, u in enumerate(self.units) if i % nw == wid]
        rng.shuffle(mine)
        for i in range(0, len(mine), self.buffer):
            parts = [load_unit(u) for u in mine[i : i + self.buffer]]
            d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            y = concession_labels({k: d[k] for k in META})
            keep = rng.permutation(np.flatnonzero(~is_val(d["game"])))
            for j in range(0, len(keep) - self.batch + 1, self.batch):
                r = keep[j : j + self.batch]
                yield (
                    {k: torch.from_numpy(np.ascontiguousarray(d[k][r])) for k in ENC},
                    torch.from_numpy(y[r]),
                )


def to_dev(obs: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in obs.items()}


@torch.no_grad()
def predict(model, d: dict, bs: int, device, value: bool = False) -> np.ndarray:
    """[N, 6] probabilities, or [N] value v of each row's own view with value=True (encoder + value_head)."""
    model.eval()
    out = []
    for i in range(0, len(d["k"]), bs):
        obs = to_dev({k: torch.from_numpy(np.ascontiguousarray(d[k][i : i + bs])) for k in ENC}, device)
        if value:
            _, enc, _, _ = model.encode(encoder_batch(obs))
            out.append(model.value_head(enc[:, 0]).squeeze(-1).float().cpu().numpy())
        else:
            out.append(torch.sigmoid(concession_logits(model, obs)).float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def decider_value(v: np.ndarray, d: dict) -> np.ndarray:
    """Each row's v from its own seat, taken from the decider's view (the waiting row = -v of the decider row before it;
    the human value never saw waiting views)."""
    role, k = d["role"], d["k"]
    if len(role) % 2 or not (
        (role[0::2] == 0).all() and (role[1::2] == 1).all() and (k[0::2] == k[1::2]).all()
    ):
        raise SystemExit("ALERT train_concession: rows are not (decider, waiting) pairs")
    out = v.copy()
    out[1::2] = -v[0::2]
    return out


def features(v: np.ndarray, d: dict) -> np.ndarray:
    b = bucket_ids(d["turn"])
    return np.concatenate([v[:, None], v[:, None] ** 2, np.eye(len(tv.TURN_BUCKETS))[b], d["role"][:, None]],
                          axis=1).astype(np.float32)  # fmt: skip


def fit_logistic(x: np.ndarray, y: np.ndarray, steps: int = 500) -> torch.nn.Linear:
    """One logistic regression per label column (LBFGS on the full set: a few features)."""
    lin = torch.nn.Linear(x.shape[1], y.shape[1])
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(xt), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return lin


def scores(p: np.ndarray, y: np.ndarray, d: dict) -> dict:
    """Brier, log loss, ECE (10 bins), Brier by turn bucket and by role, for one head."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    b, role = bucket_ids(d["turn"]), d["role"]
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum(
        abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean()
        for k in range(10)
        if (bins == k).any()
    )
    return {"n": len(y), "rate": round(float(y.mean()), 4), "brier": float(((p - y) ** 2).mean()),
            "logloss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), "ece": float(ece),
            "brier_turn": {tv.TURN_BUCKETS[k]: round(float(((p[b == k] - y[b == k]) ** 2).mean()), 4)
                           for k in range(len(tv.TURN_BUCKETS)) if (b == k).any()},
            "brier_role": {r: round(float(((p[role == i] - y[role == i]) ** 2).mean()), 4)
                           for i, r in enumerate(("decider", "waiting")) if (role == i).any()}}  # fmt: skip


def within_game_auc(score: np.ndarray, d: dict, side: str) -> float:
    """Mean per-game AUC of `score` over one seat's rows of conceded games: the conceding seat (side "self") or the
    winner (side "other"); positives = the game's last NOW decisions, negatives = its earlier ones."""
    sel = (d["src"] == "surrender") & ((d["z"] < 0) if side == "self" else (d["z"] > 0))
    pos = d["K"] - 1 - d["k"] < NOW
    idx = np.flatnonzero(sel)
    order = np.argsort(d["game"][idx], kind="stable")
    idx = idx[order]
    aucs = []
    for m in np.split(idx, np.flatnonzero(np.diff(d["game"][idx])) + 1):
        sp, sn = score[m[pos[m]]], score[m[~pos[m]]]
        if len(sp) and len(sn):
            aucs.append((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())
    return float(np.mean(aucs)) if aucs else float("nan")


def evaluate(model, d: dict, y: np.ndarray, bs: int, device) -> dict:
    p = predict(model, d, bs, device)
    rec = {h: scores(p[:, i], y[:, i], d) for i, h in enumerate(HEADS)}
    rec["auc_self_now"] = within_game_auc(p[:, HEADS.index("self_now")], d, "self")
    rec["auc_other_now"] = within_game_auc(p[:, HEADS.index("other_now")], d, "other")
    return rec


def curves(model, d: dict, bs: int, device, n: int) -> list[dict]:
    """Per-decision probabilities of both seats over the first n games that end in a turn-2 concession."""
    games = [g for g in dict.fromkeys(d["game"].tolist())
             if (d["src"][(m := d["game"] == g)] == "surrender").all() and d["last_turn"][m][0] == 2][:n]  # fmt: skip
    out = []
    for g in games:
        m = np.flatnonzero(d["game"] == g)
        sub = {k: v[m] for k, v in d.items()}
        p = predict(model, sub, bs, device)
        steps = []
        for i in range(0, len(m), 2):  # (decider, waiting) pairs
            row = {"k": int(sub["k"][i]), "turn": int(sub["turn"][i]), "decider": int(sub["seat"][i]),
                   "lp": [int(sub["global"][i][0]), int(sub["global"][i][1])]}  # fmt: skip
            for j in (i, i + 1):
                row[f"seat{int(sub['seat'][j])}"] = {h: round(float(p[j, x]), 3) for x, h in enumerate(HEADS)}
            steps.append(row)
        loser = int(sub["seat"][0]) if sub["z"][0] < 0 else 1 - int(sub["seat"][0])
        out.append({"game": int(g), "conceded_by": loser, "K": int(sub["K"][0]), "steps": steps})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument(
        "--init", type=Path, required=True, help="the human value checkpoint (metrics.jsonl beside it)"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--evals", type=int, default=4, help="evaluations (and best.pt candidates) per epoch")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--buffer", type=int, default=4, help="units shuffled together per worker")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-units", type=int, default=30, help="train units whose val games are scored")
    ap.add_argument("--lr-units", type=int, default=10, help="train units for the value_lr fit")
    ap.add_argument("--curves", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    units = sorted(a.shards.glob("*.npz"))
    hold_units = sorted(a.heldout.glob("*.npz"))
    if not units or not hold_units:
        print(f"ALERT train_concession: {len(units)} train / {len(hold_units)} held-out units", flush=True)
        return 3

    def cat(parts: list[dict]) -> dict:
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def rows(p: dict, m: np.ndarray) -> dict:
        return {k: v[m] for k, v in p.items()}

    hold = cat([load_unit(u) for u in hold_units])
    vparts = [load_unit(u) for u in units[: a.val_units]]
    val = cat([rows(p, is_val(p["game"])) for p in vparts])
    fitd = cat([rows(p, ~is_val(p["game"])) for p in vparts[: a.lr_units]])
    del vparts
    sets = {"val": val, "heldout": hold, "fit": fitd}
    y = {s: concession_labels(dd) for s, dd in sets.items()}
    for s, ys in y.items():
        rate = dict(zip(HEADS, ys.mean(0).round(4).tolist(), strict=True)) if len(ys) else {}
        print(f"{s}: {len(ys)} rows, {len(np.unique(sets[s]['game']))} games, rate {rate}", flush=True)
        if not len(ys) or (ys.sum(0) == 0).any():
            print(f"ALERT train_concession: {s} has no row or no positive label for some head", flush=True)
            return 3
    n_train = 0
    for u in units:
        with np.load(u) as z:
            n_train += int((~is_val(z["game"])).sum())
    print(f"train rows {n_train} in {len(units)} units ({time.time() - t0:.0f} s)", flush=True)

    args = tv._run_args(a.init)
    d = args.get("d", 256)
    v3 = {k: args[k] for k in ("v3", "desc_strings", "desc_lua") if k in args}
    arch = {"d": d, "layers": args.get("layers", 4), "heads": args.get("heads", 4), **v3}
    model = add_heads(make_policy(a.emb, arch, dropout=a.dropout, value=True), d).to(device)
    st = torch.load(a.init, map_location="cpu")
    st = st.get("model", st)
    missing, unexpected = model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()},
                                                strict=False)  # fmt: skip
    if unexpected or not all(k.startswith("conc_head.") for k in missing):
        print(
            f"ALERT train_concession: {a.init} is not a value net: {missing[:3]} {unexpected[:3]}", flush=True
        )
        return 3

    # baselines from the frozen init value and the train base rates
    bt = bucket_ids(fitd["turn"])
    rates = {(k, r): y["fit"][(bt == k) & (fitd["role"] == r)].mean(0)
             for k in range(len(tv.TURN_BUCKETS)) for r in (0, 1) if ((bt == k) & (fitd["role"] == r)).any()}  # fmt: skip
    v_fit = decider_value(predict(model, fitd, a.batch * 4, device, value=True), fitd)
    lr = fit_logistic(features(v_fit, fitd), y["fit"])
    base: dict = {}
    for s in ("val", "heldout"):
        dd = sets[s]
        v = decider_value(predict(model, dd, a.batch * 4, device, value=True), dd)
        with torch.no_grad():
            p_lr = torch.sigmoid(lr(torch.from_numpy(features(v, dd)))).numpy()
        bb = bucket_ids(dd["turn"])
        p_tr = np.stack(
            [
                rates.get((k, r), y["fit"].mean(0))
                for k, r in zip(bb.tolist(), dd["role"].tolist(), strict=True)
            ]
        )
        base[s] = {"turn_rate": {h: scores(p_tr[:, i], y[s][:, i], dd) for i, h in enumerate(HEADS)},
                   "value_lr": {h: scores(p_lr[:, i], y[s][:, i], dd) for i, h in enumerate(HEADS)},
                   "auc_self_now_value": within_game_auc(-v, dd, "self"),
                   "auc_other_now_value": within_game_auc(v, dd, "other")}  # fmt: skip
    print(json.dumps({"baselines": base, "time": round(time.time() - t0, 1)}), flush=True)

    steps_ep = n_train // a.batch
    steps = a.epochs * steps_ep
    every = max(steps_ep // a.evals, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1), pct_start=0.05)
    log = (a.out / "metrics.jsonl").open("w")
    rec_args = (
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        | arch
        | {"value": True, "concession": 2}
    )
    log.write(json.dumps({"epoch": -1, "args": rec_args, "baselines": base}) + "\n")
    log.flush()
    best, best_at, step, held = float("inf"), None, 0, {}
    run, n, last_eval = 0.0, 0, 0

    def do_eval(ep: int) -> None:
        nonlocal run, n, best, best_at, last_eval
        rec = {"step": step, "epoch": ep, "time": round(time.time() - t0, 1), "train_loss": run / max(n, 1),
               "val": evaluate(model, val, y["val"], a.batch * 4, device),
               "heldout": evaluate(model, hold, y["heldout"], a.batch * 4, device)}  # fmt: skip
        run, n, last_eval = 0.0, 0, step
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        held[step] = rec["heldout"]
        val_ll = sum(rec["val"][h]["logloss"] for h in HEADS)
        if val_ll < best:
            best, best_at = val_ll, step
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       a.out / "best.pt")  # fmt: skip

    for ep in range(a.epochs):
        loader = torch.utils.data.DataLoader(Stream(units, a.batch, a.buffer, a.seed + ep), batch_size=None,
                                             num_workers=a.workers, pin_memory=device.type == "cuda")  # fmt: skip
        for obs, yt in loader:
            if step >= (ep + 1) * steps_ep:
                break
            logit = concession_logits(model, to_dev(obs, device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yt.to(device))
            if not torch.isfinite(loss):
                print(f"ALERT train_concession: non-finite loss at step {step}", flush=True)
                return 3
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run, n, step = run + loss.item() * len(yt), n + len(yt), step + 1
            if step % 500 == 0:
                print(f"step {step}/{steps} loss {run / n:.4f} {time.time() - t0:.0f} s", flush=True)
            if step % every == 0:
                do_eval(ep)
        if step > last_eval:  # the epoch's tail (partial buffers end it a little before steps_ep)
            do_eval(ep)
    if best_at is None:
        print("ALERT train_concession: no evaluation ran", flush=True)
        return 3
    log.write(json.dumps({"best_step": best_at}) + "\n")
    log.close()
    print(f"done in {time.time() - t0:.0f} s, best step {best_at} (val logloss sum {best:.4f})", flush=True)

    st = torch.load(a.out / "best.pt", map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()})
    (a.out / "curves.json").write_text(json.dumps(curves(model, hold, a.batch * 4, device, a.curves)))
    h, bh = held[best_at], base["heldout"]
    for head in ("self_turn", "other_turn"):
        m, tr, vl = h[head], bh["turn_rate"][head], bh["value_lr"][head]
        ok = m["brier"] < tr["brier"] and m["brier"] < vl["brier"] and m["ece"] <= 0.05
        print(f"GATE {head}: held-out brier {m['brier']:.4f} (turn_rate {tr['brier']:.4f}, value_lr {vl['brier']:.4f}) "
              f"ece {m['ece']:.3f} by turn {m['brier_turn']} vs value_lr {vl['brier_turn']} -> {'PASS' if ok else 'FAIL'}",
              flush=True)  # fmt: skip
    auc, auc_v = h["auc_self_now"], bh["auc_self_now_value"]
    print(f"GATE self_now: within-game AUC {auc:.3f} (human value {auc_v:.3f}; other_now {h['auc_other_now']:.3f} vs "
          f"{bh['auc_other_now_value']:.3f}) -> {'PASS' if auc >= 0.75 and auc > auc_v else 'FAIL'}", flush=True)  # fmt: skip
    for head in ("self_now", "other_now", "self_ever", "other_ever"):
        m, vl = h[head], bh["value_lr"][head]
        print(f"REPORT {head}: held-out brier {m['brier']:.4f} (turn_rate {bh['turn_rate'][head]['brier']:.4f}, "
              f"value_lr {vl['brier']:.4f}) ece {m['ece']:.3f} by role {m['brier_role']}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
