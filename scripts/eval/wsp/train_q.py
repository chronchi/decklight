#!/usr/bin/env python3
"""Q head distilled from the honest h1 search (wsp plan §11.5): the phone path amortizes the rollouts.

Every searched decision that `search_match.py` logged holds per-candidate `value@h1` scores; the target is the mean
over all of the decision's worlds (`samples`, which include the hold-out confirm's extra worlds), else `scores`.
This script replays the logged games to those decisions (the logged choices, verbatim; observations are regenerated,
never stored), and trains `PolicyNet(q=True)`'s per-option `q_head` on the policy checkpoint's (frozen) trunk to
predict the centered scores: Q(s, c) - mean_c Q(s, c) ~ score_c - mean_c score_c. Only the ranking matters for play.

Play rule it is scored for (no search at play time): the policy's argmax a0, unless the best candidate by Q beats a0 by
more than a margin m. Validation (decisions of held-out deals; a deal = seed, decks, seat, so one deal's games in
different arms stay on one side):
- `recover@m`: share of the policy's regret the rule recovers, regret = score(search's best) - score(pick) in the
  search's own scores. 0 = the policy, 1 = the search. Reported with the false-override rate (the rule deviates where
  the search did not) and the agreement with the search's chosen action.
- `rank_acc`: share of candidate pairs (score gap >= 0.05) that Q orders like the search.

    python -u scripts/eval/wsp/train_q.py --games pub=runs/<e1>/wsp/ga-pub --games pubv=... \\
        --ckpt data/cache/wsp_tw40/best.pt --out runs/<name>/q --steps 3000

The best step by val recover@0.05 is kept (q_head.pt) and read once on the test deals (TEST line).
Exit 2: no decisions, a replay that misses a logged decision (desync). Exit 3: NaN loss, or a q_head still equal to its
init after training. Writes `q_head.pt` (fp16 q_head, the trunk checkpoint's sha256, and with --unfreeze the whole Q
copy as `q_net`), `metrics.jsonl`. `z2_*` metrics: the decisions the hold-out confirm resolved (|gap|/SE >= 2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

KEEP = None  # obs keys the policy reads (set in main from the model)
MARGINS = (0.0, 0.02, 0.05, 0.1, 0.2)


def fail(out: Path | None, msg: str, code: int) -> None:
    print(f"ALERT train_q: {msg}", flush=True)
    if out is not None:
        with open(out / "ALERT", "a") as f:
            f.write(f"train_q: {msg}\n")
    raise SystemExit(code)


def deal_key(r: dict) -> str:
    return f"{r['seed']}|{','.join(r['decks'])}|{r['s_seat']}"


def load_items(specs: list[str]) -> tuple[dict, list[dict]]:
    """(games by (arm, game_idx), decision items with >= 2 scored candidates)."""
    games, items = {}, []
    for spec in specs:
        arm, d = spec.split("=", 1)
        for f in sorted(Path(d).glob("games-*.jsonl")):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                gid = (arm, int(r["game_idx"]))
                games[gid] = r
                for e in r.get("search", []):
                    sc = e.get("scores_all", {}).get("value@h1") or e.get("scores")
                    if sc is None or len(e["cands"]) < 2 or len(sc) != len(e["cands"]):
                        continue
                    sm = e.get("samples") or []
                    if len(sm) == len(sc) and all(sm):  # every world, the hold-out confirm's extra ones included
                        sc = [float(np.mean(x)) for x in sm]
                    items.append({"gid": gid, "k": int(e["k"]), "cands": [int(c) for c in e["cands"]],
                                  "scores": [float(x) for x in sc], "chosen": int(e["chosen"]),
                                  "played": int(e["played"]), "deal": deal_key(r), "z": _z(e)})
    return games, items


def _z(e: dict) -> float:
    """|gap| / SE of the hold-out confirm (0 when the decision had none): how resolved the search's choice was."""
    h = e.get("ho") or {}
    se, gap = h.get("se"), h.get("gap")
    return abs(gap) / se if se and gap is not None and se > 0 else 0.0


def replay(job: tuple) -> tuple:
    """Replay one game to its listed decisions; returns (gid, {k: obs}) or (gid, error)."""
    gid, rec, ks, deck_dir, keep = job
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig

    eng = _engine()
    names = rec["decks"]
    cfg = DuelConfig(load_ydk(Path(deck_dir) / f"{names[0]}.ydk"), load_ydk(Path(deck_dir) / f"{names[1]}.ydk"),
                     seed=int(rec["seed"]))
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    want, got = set(ks), {}
    for i, c in enumerate(rec["choices"]):
        if obs is None:
            break
        if i in want:
            if int(env.player) != int(rec["s_seat"]):
                return gid, f"decision {i}: actor {int(env.player)} is not the searcher {rec['s_seat']}"
            got[i] = {k: np.array(obs[k], copy=True) for k in keep}
        if len(got) == len(want):
            break
        obs = env.step(int(c))
    if len(got) != len(want):
        return gid, f"reached {len(got)} of {len(want)} decisions"
    return gid, got


_ENG = None


def _engine():
    global _ENG
    if _ENG is None:
        from decklight.engine.duel import Engine

        _ENG = Engine()
    return _ENG


def evaluate(qs: list[np.ndarray], items: list[dict], pol_pick: list[int]) -> dict:
    """qs[i]: Q per candidate of items[i]; pol_pick[i]: index (into cands) of the policy's argmax."""
    out = {}
    reg_pol = []
    for it, p in zip(items, pol_pick, strict=True):
        s = np.array(it["scores"])
        reg_pol.append(s.max() - s[p])
    reg_pol = np.array(reg_pol)
    srch_over = np.array([it["chosen"] != it["played"] for it in items])
    for m in MARGINS:
        reg, over, agree = [], [], []
        for it, q, p in zip(items, qs, pol_pick, strict=True):
            s = np.array(it["scores"])
            b = int(np.argmax(q))
            pick = b if q[b] - q[p] > m else p
            reg.append(s.max() - s[pick])
            over.append(pick != p)
            agree.append(it["cands"][pick] == it["chosen"])
        reg, over = np.array(reg), np.array(over)
        out[f"recover@{m}"] = float(1 - reg.sum() / max(reg_pol.sum(), 1e-9))
        out[f"override@{m}"] = float(over.mean())
        out[f"false_override@{m}"] = float((over & ~srch_over).sum() / max((~srch_over).sum(), 1))
        out[f"agree@{m}"] = float(np.mean(agree))
    ok = tot = 0
    for it, q in zip(items, qs, strict=True):
        s = it["scores"]
        for a in range(len(s)):
            for b in range(a + 1, len(s)):
                if abs(s[a] - s[b]) >= 0.05:
                    tot += 1
                    ok += (q[a] - q[b]) * (s[a] - s[b]) > 0
    out["rank_acc"] = ok / max(tot, 1)
    out["policy_agree"] = float(np.mean([it["played"] == it["chosen"] for it in items]))
    out["policy_regret"] = float(reg_pol.mean())
    return out


def main() -> int:
    global KEEP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", action="append", required=True, help="arm=dir of search_match games-*.jsonl")
    ap.add_argument("--ckpt", type=Path, required=True, help="policy checkpoint (trunk, frozen)")
    ap.add_argument("--emb", type=Path, default=ROOT / "data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--deck-dir", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15, help="share of deals for val (selection) and test each")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N decisions only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-z", type=float, default=0.0,
                    help="train only on decisions whose hold-out confirm reached |gap|/SE >= this (0 = all)")
    ap.add_argument("--unfreeze", type=int, default=0, choices=(0, 1),
                    help="1: fine-tune the whole network (a separate Q copy of the trunk; the policy is untouched, "
                         "the play rule uses the logged policy move) with the trunk at lr x 0.1")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()

    games, items = load_items(a.games)
    if a.limit:
        items = items[: a.limit]
    if not items:
        fail(a.out, "no searched decisions with >= 2 scored candidates", 2)
    deals = sorted({it["deal"] for it in items})
    random.Random(a.seed).shuffle(deals)
    nv = max(1, int(len(deals) * a.val_frac))
    val_deals, test_deals = set(deals[:nv]), set(deals[nv : 2 * nv])
    print(f"items {len(items)} from {len(games)} games, {len(deals)} deals ({len(val_deals)} val, "
          f"{len(test_deals)} test)", flush=True)

    from decklight.eval.bc_policy import _run_args
    from decklight.model.bc_data import OBS_HISTORY_KEYS, OBS_KEYS
    from decklight.model.ckpt import load_state
    from decklight.model.policy_v3 import make_policy

    args_ = _run_args(a.ckpt)
    if int(args_.get("hist", 0) or 0) or args_.get("known"):
        fail(a.out, "hist/known checkpoints are not supported", 2)
    net = make_policy(a.emb, args_, q=True)
    state = load_state(a.ckpt)
    missing, unexpected = net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()},
                                              strict=False)
    if unexpected or not all(k.startswith("q_head.") for k in missing):
        fail(a.out, f"checkpoint mismatch: missing {missing[:5]} unexpected {unexpected[:5]}", 2)
    KEEP = tuple(OBS_KEYS) + (tuple(OBS_HISTORY_KEYS) if getattr(net, "observable", False) else ())
    dev = torch.device(a.device)
    net.to(dev)
    for n, p in net.named_parameters():
        p.requires_grad = bool(a.unfreeze) or n.startswith("q_head.")
    init_q = {k: v.detach().clone() for k, v in net.q_head.state_dict().items()}

    # replay (CPU workers), progress every 10%
    by_game: dict = {}
    for i, it in enumerate(items):
        by_game.setdefault(it["gid"], []).append(i)
    jobs = [(gid, games[gid], sorted({items[i]["k"] for i in idx}), str(a.deck_dir), KEEP)
            for gid, idx in by_game.items()]
    obs_of: dict = {}
    print(f"replay start: {len(jobs)} games on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for n, (gid, got) in enumerate(pool.imap_unordered(replay, jobs, chunksize=4), 1):
            if isinstance(got, str):
                fail(a.out, f"replay {gid}: {got}", 2)
            for k, o in got.items():
                obs_of[(gid, k)] = o
            if n % max(1, len(jobs) // 10) == 0 or n == len(jobs):
                print(f"replay {n}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    for it in items:
        o = obs_of[(it["gid"], it["k"])]
        if not o["action_mask"][it["cands"]].all():
            fail(a.out, f"{it['gid']} k {it['k']}: a logged candidate is illegal in the replayed obs (desync)", 2)
    tr = [i for i, it in enumerate(items) if it["deal"] not in val_deals | test_deals and it["z"] >= a.min_z]
    va = [i for i, it in enumerate(items) if it["deal"] in val_deals]
    te = [i for i, it in enumerate(items) if it["deal"] in test_deals]
    if not tr or not va or not te:
        fail(a.out, f"empty split (train {len(tr)}, val {len(va)}, test {len(te)})", 2)

    def batch(idx: list[int]):
        ob = {k: torch.from_numpy(np.stack([obs_of[(items[i]["gid"], items[i]["k"])][k] for i in idx])).to(dev)
              for k in KEEP}
        return ob

    @torch.no_grad()
    def predict(idx: list[int]) -> tuple[list[np.ndarray], list[int]]:
        net.eval()
        qs, pp = [], []
        for s in range(0, len(idx), 256):
            ch = idx[s : s + 256]
            logits, q = net.forward_q(batch(ch))
            logits, q = logits.float().cpu().numpy(), q.float().cpu().numpy()
            for j, i in enumerate(ch):
                c = items[i]["cands"]
                qs.append(q[j, c])
                # the policy's pick among the candidates = the logged played action (argmax play)
                pp.append(c.index(items[i]["played"]) if items[i]["played"] in c else int(np.argmax(logits[j, c])))
        return qs, pp

    groups = [{"params": list(net.q_head.parameters()), "lr": a.lr}]
    if a.unfreeze:
        groups.append({"params": [p for n, p in net.named_parameters() if not n.startswith("q_head.")],
                       "lr": a.lr * 0.1})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    print(f"train {len(tr)} decisions (min z {a.min_z}), val {len(va)}, test {len(te)}; unfreeze {a.unfreeze}",
          flush=True)
    if not tr:
        fail(a.out, f"no train decisions with z >= {a.min_z}", 2)
    snap_mod = net if a.unfreeze else net.q_head  # what the best step keeps (the whole Q copy when unfrozen)

    def ev(idx: list[int]) -> dict:
        """Metrics on all decisions, and (z2_ prefix) on those the confirm resolved (|gap|/SE >= 2)."""
        qs, pp = predict(idx)
        its = [items[i] for i in idx]
        out = evaluate(qs, its, pp)
        sel = [j for j, it in enumerate(its) if it["z"] >= 2]
        if sel:
            out.update({f"z2_{k}": v for k, v in evaluate([qs[j] for j in sel], [its[j] for j in sel],
                                                          [pp[j] for j in sel]).items()})
        return out

    rng = np.random.default_rng(a.seed)
    mf = open(a.out / "metrics.jsonl", "w")  # noqa: SIM115 (closed after the test read)
    row = {"step": 0, **ev(va)}
    print("EVAL " + json.dumps(row), flush=True)
    mf.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n" + json.dumps(row) + "\n")
    best = None
    for step in range(1, a.steps + 1):
        net.train()
        idx = rng.choice(tr, size=min(a.batch, len(tr)), replace=False).tolist()
        _, q = net.forward_q(batch(idx))
        loss = 0.0
        for j, i in enumerate(idx):
            c = items[i]["cands"]
            s = torch.tensor(items[i]["scores"], device=dev)
            qc = q[j, c]
            loss = loss + ((qc - qc.mean()) - (s - s.mean())).pow(2).sum()
        loss = loss / len(idx)
        if not torch.isfinite(loss):
            fail(a.out, f"step {step}: loss {loss.item()}", 3)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "loss": round(loss.item(), 5), **ev(va)}
            print("EVAL " + json.dumps(row), flush=True)
            mf.write(json.dumps(row) + "\n")
            mf.flush()
            if best is None or row["recover@0.05"] > best[0]:
                best = (row["recover@0.05"], step, {k: v.detach().half().cpu() for k, v in snap_mod.state_dict().items()})
    snap_mod.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in best[2].items()})
    row = {"split": "test", "step": best[1], **ev(te)}
    print("TEST " + json.dumps(row), flush=True)  # the reported number: deals never used for selection
    mf.write(json.dumps(row) + "\n")
    mf.close()
    if all(torch.equal(v.to(dev), net.q_head.state_dict()[k]) for k, v in init_q.items()):
        fail(a.out, "q_head unchanged after training", 3)
    sha = hashlib.sha256(a.ckpt.read_bytes()).hexdigest()
    qh = {k: v.detach().half().cpu() for k, v in net.q_head.state_dict().items()}
    torch.save({"q_head": qh, "trunk": str(a.ckpt), "trunk_sha256": sha, "step": best[1],
                **({"q_net": best[2]} if a.unfreeze else {})}, a.out / "q_head.pt")
    print(f"done in {time.time() - t0:.0f} s; best recover@0.05 {best[0]:.3f} at step {best[1]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
