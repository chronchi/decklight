"""Behaviour cloning on the demo records (PLAN Phase 4, ADR 0003 data).

uv run python scripts/train/train_bc.py --shards data/cache/bc_shards --emb data/cards/emb/qwen3-0.6b-d512.npz \
    --out runs/bc-smoke --epochs 1 --limit 2000 --threads 2          # laptop smoke (CPU, <= 2 threads)
On vast: scripts/train/vast/vast_bc.sh builds shards + embeddings and calls this with --device cuda.

Metrics per epoch (runs/<name>/metrics.jsonl): loss, top-1 accuracy over legal options (all / stated-only) on train,
val (unseen lines of trained decks) and holdout (unseen decks); with --set-target (default) the loss is
-log(sum of softmax over the equiv set) and acc counts argmax in the equiv set (acc_exact = old definition).
Checkpoints: last.pt (with optimizer), best.pt (fp16 weights, by val accuracy).
Mixing: --kind-frac line_expanded=0.2 game_plan=3 redraws each kind's train share every epoch (<1 subsample, >1 repeat).
Merging: --merge-last K also evaluates the uniform average of the last K epochs' weights (Kolibri tech report §2.2:
checkpoint merges add points); saved as merged.pt when it beats best.pt on --select-on.
Fine-tuning: --init runs/<run>/bc/best.pt starts from those weights (architecture args are read from its metrics.jsonl)
and logs an "epoch": -1 record (the starting point's metrics) first; --epochs 0 --init = evaluate only.
--val-frac-kind gold=0.25 gold_pass=0.25 keeps a larger share of a scarce kind's lines in val;
--select-on val:gold picks best.pt by one kind's val accuracy.
--gold-games N (saturation curves): train only on the gold games among the first N by game number (g1, g2, m3 ... u103);
val/holdout stay the same for every N, so points of a curve share one evaluation set.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from decklight.engine.obs_semantics import (
    ALL as OBS_SEMANTICS,
)
from decklight.engine.obs_semantics import (
    V1 as OBS_SEMANTICS_V1,
)
from decklight.engine.obs_semantics import (
    ObsSemanticsError,
    require_semantics,
)
from decklight.engine.obs_semantics import (
    canonical as canonical_semantics,
)
from decklight.model.bc_data import (
    KNOWN_KEYS,
    OBS_HISTORY_KEYS,
    OBS_KEYS,
    SEMANTICS_KEY,
    check_eval_decks,
    eval_only_decks,
    history_window,
    load_shards,
    reject_unlabelled_v2_rows,
    row_semantics,
    split_masks,
)
from decklight.model.ckpt import load_state
from decklight.model.policy_v3 import make_policy


def batches(data, idx, bs, device, shuffle, rng, hist=0, hist_salient=True, known=False,
            semantics: str = OBS_SEMANTICS_V1):
    sem = canonical_semantics(semantics, "batches")
    if SEMANTICS_KEY in data:  # explicitly tagged shards: metadata and every row tag must agree
        declared = sorted({str(v) for v in np.asarray(data[SEMANTICS_KEY]).reshape(-1)})
        if len(declared) != 1:
            raise ObsSemanticsError(f"batches: mixed obs semantics in one dataset: {declared}")
        sem = require_semantics(declared[0], sem, "batches metadata")
        row_semantics(data.get("global"), sem, "batches rows")
    elif sem != OBS_SEMANTICS_V1:  # metadata-free data is legacy v1: nothing can evidence a v2 batch
        raise ObsSemanticsError(
            f"batches: metadata-free data is {OBS_SEMANTICS_V1} (legacy); it cannot evidence {sem!r} rows"
        )
    else:  # no metadata: unrelated legacy tags stay v1, but a v2 row (or mixture) must not slip through
        reject_unlabelled_v2_rows(data.get("global"), "batches rows")
    if shuffle:
        idx = rng.permutation(idx)
    has_equiv = "equiv" in data
    if hist > 0 and "hlog" not in data:
        raise ValueError("--hist needs shards built with history logs (hlog): rebuild the shards")
    if known and not all(k in data for k in KNOWN_KEYS):
        raise ValueError("--known needs shards built with card knowledge (card_known/known_code): rebuild the shards")
    has_soft = "soft_idx" in data and "soft_q" in data
    for i in range(0, len(idx), bs):
        j = idx[i : i + bs]
        obs = {k: torch.from_numpy(data[k][j]).to(device, non_blocking=True)
               for k in OBS_KEYS + OBS_HISTORY_KEYS if k in data}  # fmt: skip
        if known:
            for k in KNOWN_KEYS:
                obs[k] = torch.from_numpy(data[k][j]).to(device, non_blocking=True)
        if hist > 0:
            h, m = history_window(
                data["hlog"], data["hlog_start"][j], data["hlog_end"][j],
                data["me"][j], data["turn"][j], hist, salient=hist_salient,
            )
            obs["history"] = torch.from_numpy(h).to(device, non_blocking=True)
            obs["history_mask"] = torch.from_numpy(m).to(device, non_blocking=True)
        act = torch.from_numpy(data["action"][j]).to(device)
        if has_equiv:
            eq = torch.from_numpy(data["equiv"][j]).to(device, non_blocking=True)
        else:  # old shards: equiv = one-hot of the action
            eq = torch.zeros(len(j), obs["actions"].shape[1], dtype=torch.bool, device=device)
            eq[torch.arange(len(j), device=device), act] = True
        if has_soft:
            si = torch.from_numpy(data["soft_idx"][j]).to(device, non_blocking=True)
            sq = torch.from_numpy(data["soft_q"][j]).to(device, non_blocking=True)
        else:
            si, sq = None, None
        yield (
            obs,
            act,
            torch.from_numpy(data["weight"][j]).to(device),
            eq,
            si,
            sq,
            j,
        )


def set_loss(logits: torch.Tensor, equiv: torch.Tensor) -> torch.Tensor:
    """Per-sample -log(sum of softmax over the equiv set): lse(all) - lse(equiv)."""
    return torch.logsumexp(logits, -1) - torch.logsumexp(
        logits.masked_fill(~equiv, float("-inf")), -1
    )


def kl_to_init(logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample KL(pi_init || pi) over legal options only: sum_legal p_ref * (logp_ref - logp).

    All inputs are [B, A]; mask is bool. Computed in float32; illegal entries are masked out of
    the sum so 0 * -inf never produces NaN.
    """
    logp = torch.log_softmax(logits.float().masked_fill(~mask, float("-inf")), dim=-1)
    logp_ref = torch.log_softmax(ref_logits.float().masked_fill(~mask, float("-inf")), dim=-1)
    p_ref = logp_ref.exp()
    diff = torch.where(mask, logp_ref - logp, torch.zeros((), device=logp.device, dtype=logp.dtype))
    return torch.where(mask, p_ref * diff, torch.zeros((), device=logp.device, dtype=logp.dtype)).sum(-1)


def batch_teacher_kl(student_logits: torch.Tensor, obs: dict, batch_teacher: np.ndarray,
                     teachers: list, amp: bool = False) -> torch.Tensor:
    """Per-sample KL(pi_teacher || pi_student) with a per-row teacher, over legal options.

    `batch_teacher` holds one teacher index per row; each distinct teacher runs one forward
    on its own rows (no gradients). Matches kl_to_init row for row.
    """
    kl = torch.empty(student_logits.shape[0], dtype=torch.float32, device=student_logits.device)
    mask = obs["action_mask"]
    for t in np.unique(batch_teacher):
        rows = torch.from_numpy(np.flatnonzero(batch_teacher == int(t))).to(student_logits.device)
        with torch.no_grad(), torch.autocast(student_logits.device.type, dtype=torch.bfloat16, enabled=amp):
            ref_logits = teachers[int(t)]({k: v[rows] for k, v in obs.items()})
        kl[rows] = kl_to_init(student_logits[rows].float(), ref_logits.float(), mask[rows])
    return kl


def mixed_loss(hard_per: torch.Tensor, w: torch.Tensor, kl: torch.Tensor,
               kl_coef: float, ce_coef: float) -> torch.Tensor:
    """Distillation loss: ce_coef * mean(hard targets) + kl_coef * mean(KL).

    ce_coef == 1.0 is exactly today's loss (the hard term is not rescaled).
    ce_coef == 0 is pure distillation (kl_coef * KL only).
    """
    hard = (hard_per * w).sum() / w.sum()
    if ce_coef == 1.0:
        return hard + kl_coef * kl.mean()
    return ce_coef * hard + kl_coef * kl.mean()


def load_kl_ref_map(path: Path) -> dict:
    """Parse a --kl-ref-map file: {"default": "<ckpt>", "decks": {"<stem>": "<ckpt>", ...}}."""
    try:
        m = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        print(f"ALERT train_bc: --kl-ref-map {path}: cannot read: {e}", flush=True)
        raise SystemExit(2)
    if not isinstance(m, dict) or not isinstance(m.get("decks"), dict) or "default" not in m:
        print(f"ALERT train_bc: --kl-ref-map {path}: want "
              f'{{"default": "<ckpt>", "decks": {{<stem>: "<ckpt>"}}}}', flush=True)
        raise SystemExit(2)
    if len(m["decks"]) == 0:
        print(f"ALERT train_bc: --kl-ref-map {path} has 0 deck entries", flush=True)
        raise SystemExit(2)
    return m


def gumbel_soft_target(
    ref_logits: torch.Tensor, mask: torch.Tensor, soft_idx: torch.Tensor | None,
    soft_q: torch.Tensor | None, scale: float, norm: str = "minmax",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gumbel-MuZero-style improved policy pi' = softmax(prior + c * q_hat) over legal options.

    ref_logits/mask are [B, A] (mask bool, legal options); soft_idx [B, K] holds searched option
    indices (-1 padded) with selection scores soft_q [B, K] aligned to them. The completed Q is the
    search score on searched candidates and v_mix (the prior-weighted mean candidate score) on
    unsearched legal options; q_hat is the min-max normalised Q (all zeros when max == min, so the
    target is then just the prior). Returns (pi_prime [B, A], has_soft [B]): rows without (legal)
    search info carry the prior and False. Illegal entries are exactly 0.
    """
    B, A = ref_logits.shape
    device = ref_logits.device
    logp_prior = torch.log_softmax(ref_logits.float().masked_fill(~mask, float("-inf")), dim=-1)
    prior = logp_prior.exp()
    if soft_idx is None or soft_q is None:
        return prior, torch.zeros(B, dtype=torch.bool, device=device)
    idx = soft_idx.long().clamp(min=0)
    valid = (soft_idx >= 0) & (soft_idx < A)
    # padded slots point at a scratch column (dropped below): scatter_ with duplicate indices is
    # unordered, so pads must never share a column with a real candidate
    idx_safe = torch.where(valid, idx, torch.full((), A, device=device))
    is_cand = torch.zeros((B, A + 1), dtype=torch.bool, device=device)
    is_cand.scatter_(1, idx_safe, valid)
    is_cand = is_cand[:, :A]
    searched = is_cand & mask
    has = searched.any(-1)
    qvals = torch.zeros((B, A + 1), dtype=torch.float32, device=device)
    qvals.scatter_(1, idx_safe, torch.where(valid, soft_q.float(), torch.zeros((), device=device)))
    qvals = qvals[:, :A]
    w = torch.where(searched, prior, torch.zeros((), device=device, dtype=prior.dtype))
    v_mix = (w * torch.where(searched, qvals, torch.zeros((), device=device))).sum(-1, keepdim=True) / w.sum(
        -1, keepdim=True
    ).clamp(min=1e-12)
    q_full = torch.where(searched, qvals, v_mix)
    mn = torch.where(mask, q_full, torch.full((), float("inf"), device=device)).amin(-1, keepdim=True)
    mx = torch.where(mask, q_full, torch.full((), float("-inf"), device=device)).amax(-1, keepdim=True)
    if norm == "minmax":
        q_hat = torch.where(mask, (q_full - mn) / ((mx - mn) + 1e-6), torch.zeros((), device=device))
    else:  # "none": raw value scores (in [-1, 1]); a near-tie stays a near-tie instead of being stretched to c
        q_hat = torch.where(mask, q_full, torch.zeros((), device=device))
    improved = logp_prior + scale * q_hat
    improved = improved.masked_fill(~mask, float("-inf"))
    return torch.softmax(improved.float(), -1), has


def _dump_window(data, j: np.ndarray, pred: np.ndarray, probs: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-sample window fields from the obs (decklight.engine.obs): the picker's seat (global col 4: went first) and
    turn (col 5), chain length (col 20), message type (col 21); whether PASS (Kind 11) is legal and whether an
    ACTIVATE (Kind 6) of a card in the picker's own hand is; the kind and card location (LOC_ID; 0 = no card) of the
    human's pick and of the model's argmax; with probs (the model's softmax over legal options), the probability it
    puts on activating a card from its own hand (p_hand_act) and on passing (p_pass); the card code (actions col 2) of
    the human's pick, the model's argmax and the legal hand activation the model rates highest (hand_code)."""
    g, acts, mask, cards = data["global"][j], data["actions"][j], data["action_mask"][j], data["cards"][j]
    kinds, rows = acts[:, :, 0], acts[:, :, 1].clip(0, cards.shape[1] - 1)
    r = np.arange(len(j))[:, None]
    loc, mine = np.where(acts[:, :, 1] < 0, 0, cards[r, rows, 1]), cards[r, rows, 3] == 0  # row -1: no card
    act = data["action"][j]
    i = np.arange(len(j))
    hand_act = (kinds == 6) & mask & (loc == 2) & mine
    codes = acts[:, :, 2]
    extra = {}
    if probs is not None:
        top = np.where(hand_act, probs, -1.0).argmax(1)
        extra = {"p_hand_act": (probs * hand_act).sum(1).astype(np.float16),
                 "p_pass": (probs * ((kinds == 11) & mask)).sum(1).astype(np.float16),
                 "hand_code": np.where(hand_act.any(1), codes[i, top], 0).astype(np.int32)}
    return {**extra, "first": g[:, 4].astype(np.int8), "my_turn": g[:, 5].astype(np.int8), "chain": g[:, 20].astype(np.int16),
            "msg": g[:, 21].astype(np.int16), "has_pass": ((kinds == 11) & mask).any(1),
            "hand_activate": hand_act.any(1),
            "act": act.astype(np.int16), "pred": pred.astype(np.int16),
            "act_kind": kinds[i, act].astype(np.int8), "pred_kind": kinds[i, pred].astype(np.int8),
            "act_loc": loc[i, act].astype(np.int8), "pred_loc": loc[i, pred].astype(np.int8),
            "act_code": codes[i, act].astype(np.int32), "pred_code": codes[i, pred].astype(np.int32)}


def evaluate(model, data, idx, bs, device, amp, set_target=True, hist=0, hist_salient=True, known=False,
             ref=None, semantics: str = OBS_SEMANTICS_V1, dump: Path | None = None):
    """dump: also write one row per sample (index, set hit, exact hit) to this .npz, with the sample's line/kind/turn,
    for paired game-clustered comparisons of two checkpoints on the same samples (scripts/eval/audit/paired_agreement.py),
    and the window fields of `_dump_window` for fixed-window response tests (the internal window-rates audit)."""
    model.eval()
    rows_j, rows_hit, rows_exact, rows_win = [], [], [], []
    tot = {
        "n": 0, "loss": 0.0, "acc": 0.0, "acc_exact": 0.0,
        "n_stated": 0, "acc_stated": 0.0, "chance": 0.0,
    }
    per_deck: dict[str, list[int]] = {}
    per_kind: dict[str, list[int]] = {}
    per_turn: dict[str, list[int]] = {}
    has_kind = "kind" in data
    has_turn = "turn" in data
    with torch.no_grad():
        kl_sum = 0.0
        for obs, act, w, eq, _si, _sq, j in batches(data, idx, bs, device, False, None, hist, hist_salient, known,
                                                    semantics):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(obs)
            logits = logits.float()
            if set_target:
                loss = set_loss(logits, eq)
            else:
                loss = F.cross_entropy(logits, act, reduction="none")
            pred = logits.argmax(-1)
            hit = eq[torch.arange(len(j), device=logits.device), pred].float()
            exact = (pred == act).float()
            if dump is not None:
                rows_j.append(np.asarray(j)), rows_hit.append(hit.cpu().numpy()), rows_exact.append(exact.cpu().numpy())
                probs = torch.softmax(logits.masked_fill(~obs["action_mask"], float("-inf")), -1)
                rows_win.append(_dump_window(data, np.asarray(j), pred.cpu().numpy(), probs.cpu().numpy()))
            tot["chance"] += (1.0 / obs["action_mask"].sum(-1).clamp(min=1).float()).sum().item()
            stated = w >= 1.0
            tot["n"] += len(j)
            tot["loss"] += loss.sum().item()
            tot["acc"] += hit.sum().item()
            tot["acc_exact"] += exact.sum().item()
            tot["n_stated"] += stated.sum().item()
            tot["acc_stated"] += hit[stated].sum().item()
            if ref is not None:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    ref_logits = ref(obs)
                kl_sum += kl_to_init(logits, ref_logits, obs["action_mask"]).sum().item()
            for d, h in zip(data["deck"][j], hit.tolist(), strict=True):
                per_deck.setdefault(str(d), [0, 0])
                per_deck[str(d)][0] += 1
                per_deck[str(d)][1] += int(h)
            if has_kind:
                for kd, h in zip(data["kind"][j], hit.tolist(), strict=True):
                    per_kind.setdefault(str(kd), [0, 0])
                    per_kind[str(kd)][0] += 1
                    per_kind[str(kd)][1] += int(h)
            if has_turn:
                for t, h in zip(data["turn"][j], hit.tolist(), strict=True):
                    bkt = "t1" if int(t) <= 1 else ("t2-3" if int(t) <= 3 else "t4+")
                    per_turn.setdefault(bkt, [0, 0])
                    per_turn[bkt][0] += 1
                    per_turn[bkt][1] += int(h)
    model.train()
    if dump is not None:
        jj = np.concatenate(rows_j)
        win = {k: np.concatenate([w[k] for w in rows_win]) for k in rows_win[0]}
        np.savez_compressed(dump, idx=jj, hit=np.concatenate(rows_hit).astype(bool),
                            exact=np.concatenate(rows_exact).astype(bool), **win,
                            **{k: data[k][jj] for k in ("line", "kind", "turn") if k in data})
    n = max(tot["n"], 1)
    rec = {
        "n": tot["n"],
        "loss": tot["loss"] / n,
        "acc": tot["acc"] / n,
        "acc_exact": tot["acc_exact"] / n,
        "acc_stated": tot["acc_stated"] / max(tot["n_stated"], 1),
        "chance": tot["chance"] / n,  # expected accuracy of a uniform pick among the legal options
        "per_deck": {d: round(h / c, 4) for d, (c, h) in sorted(per_deck.items())},
        "per_kind": {k: round(h / c, 4) for k, (c, h) in sorted(per_kind.items())},
    }
    if has_turn:
        rec["per_turn"] = {k: round(per_turn[k][1] / per_turn[k][0], 4) for k in ("t1", "t2-3", "t4+") if k in per_turn}
    if ref is not None:
        rec["kl_init"] = kl_sum / n
    return rec


def select_train_idx(data, masks, kinds):
    """Index sets with optional --kinds filtering: train keeps only those kinds, val/holdout keep all."""
    idx = {k: np.flatnonzero(m) for k, m in masks.items()}
    if kinds is not None:
        kind_arr = data["kind"] if "kind" in data else np.array(["unknown"] * len(data["action"]))
        keep = np.isin(kind_arr, list(kinds))
        idx["train"] = idx["train"][keep[idx["train"]]]
    return idx


def parse_kind_frac(items: list[str] | None) -> dict[str, float]:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = float(v)
    return out


def epoch_train_idx(data, train_idx: np.ndarray, kind_frac: dict[str, float], rng) -> np.ndarray:
    """Per-epoch training indices: each kind in kind_frac keeps frac x its samples (fresh draw every epoch; frac > 1
    repeats the kind floor(frac) times plus a random remainder). Kinds not listed keep all their samples once."""
    if not kind_frac or "kind" not in data:
        return train_idx
    kinds = data["kind"][train_idx]
    parts = [train_idx[~np.isin(kinds, list(kind_frac))]]
    for k, f in kind_frac.items():
        pool = train_idx[kinds == k]
        if not len(pool) or f <= 0:
            continue
        reps, rem = int(f), f - int(f)
        parts += [pool] * reps
        if rem > 0:
            parts.append(rng.choice(pool, size=round(rem * len(pool)), replace=False))
    return np.concatenate(parts)


def gold_game_number(line: str) -> int:
    """Game number of a gold line id ("<d0>-vs-<d1>/gold-u24" -> 24, "gold-g1" -> 1); -1 when it has none."""
    m = re.search(r"gold-[a-z]*(\d+)$", line)
    return int(m.group(1)) if m else -1


def limit_gold_games(data, train_idx: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Drop training samples of gold kinds whose game is not among the first n gold games (by game number, counted
    over every split so the cut is the same whatever the val/holdout membership). Returns (indices, games kept in
    train)."""
    kind = data["kind"]
    gold = np.isin(kind, ["gold", "gold_pass"])
    nums = sorted({gold_game_number(str(x)) for x in np.unique(data["line"][gold])} - {-1})
    allowed = set(nums[:n])
    tr_gold = gold[train_idx]
    keep_gold = np.array([gold_game_number(str(x)) in allowed for x in data["line"][train_idx[tr_gold]]], bool)
    keep = np.ones(len(train_idx), bool)
    keep[np.flatnonzero(tr_gold)] = keep_gold
    kept_games = {gold_game_number(str(x)) for x in data["line"][train_idx[tr_gold][keep_gold]]}
    return train_idx[keep], len(kept_games)


def limit_train_frac(data, train_idx: np.ndarray, frac: float) -> tuple[np.ndarray, int, int]:
    """Keep the train samples of a fixed share of games (line ids): crc32(line) % 10000 < frac * 10000, so a smaller
    share is a subset of a larger one and val/holdout are untouched (learning curves share one evaluation set).
    Returns (indices, games kept, games in train)."""
    lines = data["line"][train_idx]
    uniq = np.unique(lines)
    keep_lines = {str(x) for x in uniq if zlib.crc32(str(x).encode()) % 10000 < frac * 10000}
    keep = np.array([str(x) in keep_lines for x in lines], bool)
    return train_idx[keep], len(keep_lines), len(uniq)


def select_score(rec: dict, select_on: str, default: float) -> float:
    """--select-on value of a metrics record: "<split>" -> its acc, "<split>:<kind>" -> that kind's acc in the split,
    "last" -> the epoch number (best.pt = the final epoch; never the --init weights)."""
    if select_on == "last":
        return float(rec.get("epoch", -1)) if "epoch" in rec else default
    split, _, kind = select_on.partition(":")
    m = rec.get(split, {})
    v = m.get("per_kind", {}).get(kind) if kind else m.get("acc")
    return default if v is None else float(v)


def _run_args(ckpt: Path) -> dict:
    """Training args of a checkpoint (first metrics.jsonl record with "args" next to it)."""
    m = ckpt.parent / "metrics.jsonl"
    for raw in m.read_text().splitlines() if m.is_file() else []:
        rec = json.loads(raw)
        if "args" in rec:
            return rec["args"]
    return {}


def average_states(states: list[dict]) -> dict:
    return {k: (sum(s[k].float() for s in states) / len(states)) if states[0][k].is_floating_point() else states[-1][k]
            for k in states[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument(
        "--set-target", dest="set_target", action=argparse.BooleanOptionalAction, default=True,
        help="loss = -log(sum of softmax over equiv options); off = plain CE on the action",
    )
    ap.add_argument("--select-on", default="val", help="val | holdout | <split>:<kind> (e.g. val:gold)")
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--card-dropout", type=float, default=0.0)
    ap.add_argument("--holdout", nargs="*", default=None,
                    help="decks never trained on (default: decks/pool/HOLDOUT + kewl-tune; any holdout deck present in "
                    "the data but not listed stops the run)")
    ap.add_argument("--kinds", nargs="*", default=None, help="train only on these sample kinds (default: all)")
    ap.add_argument("--require-kinds", nargs="*", default=None,
                    help="exit 4 with an ALERT when any of these kinds has 0 train samples (the variant's new data)")
    ap.add_argument("--kind-frac", nargs="*", default=None, metavar="KIND=FRAC",
                    help="per-epoch share of each kind's train samples (<1 subsample, >1 repeat)")
    ap.add_argument("--merge-last", type=int, default=0, help="also evaluate the average of the last K epochs")
    ap.add_argument("--init", type=Path, default=None, help="start from this checkpoint (fine-tune)")
    ap.add_argument("--kl-init", type=float, default=0.0,
                    help="KL(pi_init || pi) anchor coef to the --init weights (0 = off)")
    ap.add_argument("--kl-ref", type=Path, default=None,
                    help="distillation teacher: + --kl-ref-coef * KL(pi_ref || pi) to this checkpoint's policy, "
                    "computed on the fly (plan-v4 pilot: the student of P). Without --init the student takes the "
                    "ref's architecture with fresh weights")
    ap.add_argument("--kl-ref-coef", type=float, default=1.0)
    ap.add_argument("--kl-ref-map", type=Path, default=None,
                    help="per-deck distillation teachers: a JSON file "
                    '{"default": "<ckpt>", "decks": {"<deck stem>": "<ckpt>", ...}}; every train '
                    "sample is distilled from its acting deck's teacher (data[\"deck\"]), else "
                    "default (mutually exclusive with --kl-ref)")
    ap.add_argument("--ce-coef", type=float, default=1.0,
                    help="weight of the hard-target term (1.0 = today's loss, bit-identical; "
                    "0 = pure distillation, KL only; < 1 needs --kl-ref or --kl-ref-map)")
    ap.add_argument("--soft-targets", choices=["off", "gumbel"], default="off",
                    help="off = hard targets (default, unchanged); gumbel = distill the search improved "
                    "policy softmax(prior + c*q_hat) on samples with search info (requires --init)")
    ap.add_argument("--soft-scale", type=float, default=5.0,
                    help="c in softmax(prior + c*q_hat) for --soft-targets gumbel")
    ap.add_argument("--soft-norm", choices=["none", "minmax"], default="none",
                    help="q_hat = raw value score in [-1, 1] (none) or min-max over the legal options (minmax, "
                    "Gumbel MuZero; stretches near-ties to the full scale c)")
    ap.add_argument("--gold-games", type=int, default=None, help="train on the first N gold games only (by number)")
    ap.add_argument("--val-frac-kind", nargs="*", default=None, metavar="KIND=FRAC",
                    help="val share for these kinds' lines (default 0.1 for every kind)")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="train on a fixed share of the train games (crc32 of line id; nested across shares)")
    ap.add_argument("--train-lines", type=Path, default=None,
                    help="train only on samples whose line id is listed in this file (one per line; val/holdout "
                    "untouched); exit 3 if none match")
    ap.add_argument("--dump-preds", type=Path, default=None,
                    help="with --epochs 0: write the holdout split's per-sample hits to this .npz (evaluate's dump)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N samples (smoke)")
    ap.add_argument("--hist", type=int, default=0, help="long salient history window H (0 = v1 stored history)")
    ap.add_argument("--hist-all", action="store_true", help="with --hist: use all entries, not just salient ones")
    ap.add_argument("--v3", action="store_true", help="PolicyNetV3 (model/policy_v3.py: effect keys, sentences, counts)")
    ap.add_argument("--desc-strings", default=None, help="v3 effect-string table (default data/cards/emb/strings-*.npz)")
    ap.add_argument("--desc-lua", default=None, help="v3 Lua per-description table (default data/cards/lua_desc.npz)")
    ap.add_argument("--observable-history", action="store_true",
                    help="the student sees only the history a client sees (opponent's hidden decisions dropped; "
                    "train = deploy, NOTEBOOK 2026-11-10 12:45); teachers keep the full history")
    ap.add_argument("--known", action="store_true", help="card-knowledge memory: feed card_known/known_code (model + shards need them)")
    ap.add_argument("--obs-semantics", choices=OBS_SEMANTICS, default=OBS_SEMANTICS_V1,
                    help="observation semantics of the shard dir (ADR 0013 §4.3.1): v1 (default) or "
                    "player_view.v2; a v2 dir needs this flag and a v1 dir refuses it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (laptop: <= 2)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.obs_semantics = canonical_semantics(args.obs_semantics, "--obs-semantics")
    if args.observable_history and args.obs_semantics != OBS_SEMANTICS_V1:
        print("error: player_view.v2 cannot use the v1 observable-history window "
              "(ADR 0013 player-view-v2 review B4)", flush=True)
        raise SystemExit(2)
    if args.set_target and args.label_smoothing:
        ap.error("--set-target and --label-smoothing are mutually exclusive")
    if args.kl_init and not args.init:
        print("error: --kl-init requires --init", flush=True)
        raise SystemExit(2)
    if args.kl_ref and (args.kl_init or args.soft_targets != "off"):
        print("error: --kl-ref excludes --kl-init and --soft-targets", flush=True)
        raise SystemExit(2)
    if args.kl_ref_map is not None and args.kl_ref is not None:
        print("error: --kl-ref-map and --kl-ref are mutually exclusive", flush=True)
        raise SystemExit(2)
    if args.kl_ref_map is not None and (args.kl_init or args.soft_targets != "off"):
        print("error: --kl-ref-map excludes --kl-init and --soft-targets", flush=True)
        raise SystemExit(2)
    if args.ce_coef < 1.0 and args.kl_ref is None and args.kl_ref_map is None:
        print("error: --ce-coef < 1 without --kl-ref or --kl-ref-map", flush=True)
        raise SystemExit(2)
    kl_map = load_kl_ref_map(args.kl_ref_map) if args.kl_ref_map is not None else None
    if kl_map is not None:
        for ckpt in [kl_map["default"], *kl_map["decks"].values()]:
            if not Path(ckpt).is_file():
                print(f"ALERT train_bc: --kl-ref-map teacher checkpoint missing: {ckpt}", flush=True)
                raise SystemExit(2)
    if args.soft_targets == "gumbel" and not args.init:
        print("error: --soft-targets gumbel requires --init (the search prior)", flush=True)
        raise SystemExit(2)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    args.out.mkdir(parents=True, exist_ok=True)

    data = load_shards(args.shards, semantics=args.obs_semantics)
    if args.limit:
        data = {k: v[: args.limit] for k, v in data.items()}
    if args.holdout is None:
        args.holdout = sorted(eval_only_decks()[0])
    problems = check_eval_decks(data["deck"], args.holdout)
    if problems:
        for msg in problems:
            print(f"ALERT train_bc: {msg}", flush=True)
        sys.exit(3)
    masks = split_masks(data, holdout_decks=tuple(args.holdout), kind_val_frac=parse_kind_frac(args.val_frac_kind))
    idx = select_train_idx(data, masks, args.kinds)
    if args.dump_preds is not None and (args.epochs != 0 or not args.init or len(idx["holdout"]) == 0):
        print("ALERT train_bc: --dump-preds needs --epochs 0, --init and a non-empty holdout split", flush=True)
        sys.exit(3)
    if args.train_lines is not None:
        want = {ln.strip() for ln in args.train_lines.read_text().splitlines() if ln.strip()}
        before = len(idx["train"])
        idx["train"] = idx["train"][np.isin(data["line"][idx["train"]].astype(str), list(want))]
        games = len(np.unique(data["line"][idx["train"]]))
        print(f"--train-lines {args.train_lines}: {len(want)} listed, {games} games and {len(idx['train'])}/{before} "
              "train samples kept", flush=True)
        if len(idx["train"]) == 0:
            print("ALERT train_bc: --train-lines matched 0 train samples (line ids are mycard/<file>)", flush=True)
            sys.exit(3)
    if args.gold_games is not None:
        idx["train"], kept = limit_gold_games(data, idx["train"], args.gold_games)
        print(f"--gold-games {args.gold_games}: training on {kept} gold games (their train split)", flush=True)
    if args.train_frac < 1.0:
        idx["train"], kg, ng = limit_train_frac(data, idx["train"], args.train_frac)
        print(f"--train-frac {args.train_frac}: training on {kg}/{ng} games ({len(idx['train'])} samples)", flush=True)
        if len(idx["train"]) == 0:
            print("ALERT train_bc: --train-frac left 0 train samples", flush=True)
            sys.exit(3)
    print({k: len(v) for k, v in idx.items()}, "decks:", sorted(set(map(str, data["deck"]))), flush=True)
    sel_split = args.select_on.split(":")[0]
    if args.epochs > 0 and sel_split in idx and len(idx[sel_split]) == 0:  # MyCard human BC ran with val 0 (2026-11-17)
        print(f"ALERT train_bc: --select-on {args.select_on} but the {sel_split} split is empty", flush=True)
        sys.exit(3)

    arch_src = args.init or args.kl_ref or (Path(kl_map["default"]) if kl_map is not None else None)
    if arch_src:  # the starting checkpoint (or the distillation teacher) fixes the architecture
        src_args = _run_args(arch_src)
        args.d, args.layers, args.heads = src_args.get("d", args.d), src_args.get("layers", args.layers), src_args.get("heads", args.heads)
        args.hist = src_args.get("hist", args.hist or 0)
        args.known = src_args.get("known", args.known or False)
        args.v3 = src_args.get("v3", args.v3 or False)
        args.desc_strings = src_args.get("desc_strings", args.desc_strings)
        args.desc_lua = src_args.get("desc_lua", args.desc_lua)
        args.observable_history = bool(src_args.get("observable_history", False) or args.observable_history)
    if args.observable_history and not all(k in data for k in OBS_HISTORY_KEYS):
        raise SystemExit(f"--observable-history needs shards with {OBS_HISTORY_KEYS}: rebuild them (engine with events)")
    model = make_policy(args.emb, vars(args), dropout=args.dropout, card_dropout=args.card_dropout).to(device)
    if args.init:
        state = load_state(args.init)
        if args.observable_history:  # a full-history start (X): same weights, the filter is the only change
            state.setdefault("hist_observable", torch.ones((), dtype=torch.uint8))
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    ref = None
    if args.kl_init or args.soft_targets == "gumbel":
        import copy

        ref = copy.deepcopy(model).eval().requires_grad_(False)
    kl_coef = args.kl_init
    if args.kl_ref:
        ref = make_policy(args.emb, vars(args), dropout=0.0, card_dropout=0.0, observable=False).to(device)
        rstate = load_state(args.kl_ref)
        ref.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in rstate.items()})
        ref.eval().requires_grad_(False)
        kl_coef = args.kl_ref_coef
        print(f"distillation teacher {args.kl_ref} (KL coef {kl_coef})", flush=True)
    teachers: list = []
    teacher_of: dict[str, int] = {}
    teacher_labels: list[str] = []
    sample_teacher: np.ndarray | None = None
    if kl_map is not None:
        # every train sample gets its acting deck's teacher (data["deck"]), else the default
        have = set(map(str, np.unique(data["deck"][idx["train"]]).tolist()))
        empty = [d for d in kl_map["decks"] if d not in have]
        if empty:
            print(f"ALERT train_bc: --kl-ref-map decks with 0 train samples: {empty}", flush=True)
            raise SystemExit(2)
        order: list[str] = []
        for ckpt in [kl_map["default"], *kl_map["decks"].values()]:
            if ckpt not in order:
                order.append(ckpt)
        for ckpt in order:
            t = make_policy(args.emb, vars(args), dropout=0.0, card_dropout=0.0, observable=False).to(device)
            tstate = load_state(ckpt)
            t.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in tstate.items()})
            t.eval().requires_grad_(False)
            teachers.append(t)
            # label = the checkpoint's dir; a pack's policy/weights.safetensors is labelled by the pack dir
            d = Path(ckpt).parent
            teacher_labels.append(d.parent.name if d.name == "policy" else d.name)
        default_pos = order.index(kl_map["default"])
        teacher_of = {d: order.index(c) for d, c in kl_map["decks"].items()}
        sample_teacher = np.array([teacher_of.get(str(d), default_pos) for d in data["deck"]],
                                  dtype=np.int64)
        kl_coef = args.kl_ref_coef
        print(f"per-deck distillation teachers: {len(order)} distinct ckpts "
              f"({len(kl_map['decks'])} decks, KL coef {kl_coef}, CE coef {args.ce_coef})", flush=True)
    eval_ref = ref if ref is not None else (teachers[default_pos] if teachers else None)
    soft = args.soft_targets == "gumbel"
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params {n_params / 1e6:.2f}M device {device} amp {amp}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.wd)
    kind_frac = parse_kind_frac(args.kind_frac)
    n_epoch = len(epoch_train_idx(data, idx["train"], kind_frac, np.random.default_rng(0)))
    print(f"train samples per epoch {n_epoch} (kind_frac {kind_frac or 'none'})", flush=True)
    if args.require_kinds and "kind" in data:
        # fail loud: a kind this variant exists for with 0 train samples means its data never reached the shards;
        # the variant would silently train as another one
        have = set(np.unique(data["kind"][idx["train"]]).tolist())
        empty = [k for k in args.require_kinds if k not in have]
        if empty:
            print(f"ALERT {args.out.name}: --require-kinds with 0 train samples: {empty}", flush=True)
            raise SystemExit(4)
    steps = args.epochs * math.ceil(n_epoch / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.05
    )
    best = -1.0
    bad = 0
    log = (args.out / "metrics.jsonl").open("a")
    t0 = time.time()
    args_rec = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    recent: list[dict] = []
    best_epoch = None  # epoch of best.pt; -1 = the --init weights
    if args.init:
        rec = {"epoch": -1, "init": str(args.init), "args": args_rec}
        for split in ("val", "holdout"):
            if len(idx[split]):
                rec[split] = evaluate(model, data, idx[split], args.batch * 2, device, amp, args.set_target,
                                      args.hist, not args.hist_all, args.known, ref=eval_ref,
                                      semantics=args.obs_semantics,
                                      dump=args.dump_preds if split == "holdout" and args.epochs == 0 else None)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        best = select_score(rec, args.select_on, -1.0)
        best_epoch = -1
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, args.out / "best.pt")
    for ep in range(args.epochs):
        run = {"loss": 0.0, "n": 0, "kl": 0.0, "soft_n": 0, "soft_ent": 0.0, "soft_agree": 0.0}
        lab_sum: dict[str, float] = {}
        lab_n: dict[str, int] = {}
        ep_idx = epoch_train_idx(data, idx["train"], kind_frac, rng)
        for obs, act, w, eq, si, sq, j in batches(data, ep_idx, args.batch, device, True, rng,
                                            args.hist, not args.hist_all, args.known):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(obs)
            if args.set_target:
                per = set_loss(logits.float(), eq)
            else:
                per = F.cross_entropy(
                    logits.float(), act, reduction="none", label_smoothing=args.label_smoothing
                )
            if teachers:
                assert sample_teacher is not None
                bt = sample_teacher[np.asarray(j)]
                kl = batch_teacher_kl(logits, obs, bt, teachers, amp)
                loss = mixed_loss(per, w, kl, kl_coef, args.ce_coef)
                kl_det = kl.detach()
                for t in np.unique(bt):
                    lab = teacher_labels[int(t)]
                    lab_sum[lab] = lab_sum.get(lab, 0.0) + float(kl_det[bt == int(t)].sum())
                    lab_n[lab] = lab_n.get(lab, 0) + int((bt == int(t)).sum())
            elif ref is not None:
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    ref_logits = ref(obs)
                if soft:
                    mask = obs["action_mask"]
                    pi_prime, has_soft = gumbel_soft_target(
                        ref_logits.float(), mask, si, sq, args.soft_scale, args.soft_norm)
                    if not torch.isfinite(pi_prime).all():
                        print(f"ALERT {args.out.name}: non-finite soft target in epoch {ep}", flush=True)
                        raise SystemExit(3)
                    if has_soft.any():
                        # CE(pi', p): legal options only, via zero-filled factors so 0 * -inf never forms
                        logp = torch.log_softmax(logits.float().masked_fill(~mask, float("-inf")), dim=-1)
                        pp = torch.where(mask, pi_prime, torch.zeros((), device=logits.device))
                        lp = torch.where(mask, logp, torch.zeros((), device=logits.device))
                        per = torch.where(has_soft, -(pp * lp).sum(-1), per)
                        ent = -(pp * torch.where(mask, pi_prime.clamp_min(1e-30).log(),
                                                torch.zeros((), device=logits.device))).sum(-1)
                        run["soft_n"] += int(has_soft.sum())
                        run["soft_ent"] += ent[has_soft].sum().item()
                        run["soft_agree"] += (pi_prime.argmax(-1) == act)[has_soft].sum().item()
                kl = kl_to_init(logits.float(), ref_logits.float(), obs["action_mask"])
                loss = (per * w).sum() / w.sum() + kl_coef * kl.mean()
            elif not teachers:
                loss = (per * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run["loss"] += loss.item() * len(j)
            run["n"] += len(j)
            if ref is not None or teachers:
                run["kl"] += kl.detach().sum().item()
        if ref is not None or teachers:
            train_kl = run["kl"] / max(run["n"], 1)
            if not math.isfinite(train_kl):
                print(f"ALERT {args.out.name}: KL is NaN", flush=True)
                raise SystemExit(2 if teachers else 3)
        if soft and run["soft_n"] == 0:
            print(f"ALERT {args.out.name}: --soft-targets gumbel with 0 soft samples in epoch {ep}",
                  flush=True)
            raise SystemExit(3)
        if args.merge_last > 1:
            recent = (recent + [{k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}])[-args.merge_last:]
        rec = {"epoch": ep, "time": round(time.time() - t0, 1), "n_train": len(ep_idx), "train_loss": run["loss"] / max(run["n"], 1)}
        if soft:
            rec["soft_n"] = run["soft_n"]
            rec["soft_ent"] = run["soft_ent"] / run["soft_n"]
            rec["soft_argmax_agree"] = run["soft_agree"] / run["soft_n"]
        if ref is not None or teachers:
            rec["train_kl"] = train_kl
        if teachers:
            rec["kl_teacher"] = {lab: lab_sum[lab] / lab_n[lab] for lab in sorted(lab_n)}
            rec["teacher_rows"] = {lab: lab_n[lab] for lab in sorted(lab_n)}
        if ep == 0:
            rec["args"] = args_rec
        for split in ("val", "holdout"):
            if len(idx[split]):
                rec[split] = evaluate(
                    model, data, idx[split], args.batch * 2, device, amp, args.set_target,
                    args.hist, not args.hist_all, args.known, ref=eval_ref,
                    semantics=args.obs_semantics,
                )
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        torch.save(
            {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "args": vars(args)},
            args.out / "last.pt",
        )
        if args.select_on == "last":
            # every epoch is a candidate for the report card (fp16, ~9 MB): a later epoch can regress
            torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                       args.out / f"ep{ep}.pt")
        score = select_score(rec, args.select_on, -rec["train_loss"])
        if score > best:
            best = score
            best_epoch = ep
            bad = 0
            torch.save(
                {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                args.out / "best.pt",
            )
        else:
            bad += 1
            if args.patience > 0 and bad >= args.patience:
                print(f"early stop at epoch {ep} (no {args.select_on} improvement for {bad} epochs)", flush=True)
                break
    if args.merge_last > 1 and len(recent) > 1:
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(average_states(recent))
        rec = {"merged_last": len(recent)}
        for split in ("val", "holdout"):
            if len(idx[split]):
                rec[split] = evaluate(model, data, idx[split], args.batch * 2, device, amp, args.set_target,
                                      args.hist, not args.hist_all, args.known, ref=eval_ref,
                                      semantics=args.obs_semantics)
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        score = select_score(rec, args.select_on, -1.0)
        if score > best:
            print(f"merge of last {len(recent)} beats best ({score:.4f} > {best:.4f}): merged.pt + best.pt", flush=True)
            best = score
            best_epoch = "merged"
            half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            torch.save(half, args.out / "merged.pt")
            torch.save(half, args.out / "best.pt")
        model.load_state_dict(live)
    # final weights always kept (fp16, small): best.pt may be an earlier epoch, and jobs delete last.pt
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, args.out / "final.pt")
    print(f"done in {time.time() - t0:.0f}s, best {args.select_on} acc {best:.4f}", flush=True)
    if args.init and args.epochs > 0 and best_epoch == -1:
        # fail loud (mix-20261005-1738): a fine-tune whose best.pt is still the --init weights would be playtested as
        # a copy of its base and waste the whole report card
        msg = (f"ALERT {args.out.name}: best.pt is the --init weights: --select-on {args.select_on} never beat the "
               f"starting point ({best:.4f}); trained weights are in final.pt")
        print(msg, flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
