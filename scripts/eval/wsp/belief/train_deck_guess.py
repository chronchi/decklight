#!/usr/bin/env python3
"""Train and evaluate the unknown-deck guesser (src/decklight/model/deck_guess.py) on the MyCard deck corpus.

Task: a deck D, k of its cards revealed at random (k = 1..25 copies) -> for every card of the table, does D hold an
unseen copy? (+ how many). That is the hidden-card distribution a search world needs when the opponent's list is
unknown.

Splits (fixed by md5, no list to lose):
- `arch`: every list of 15% of the labelled archetypes (md5(key) % 100 < 15) is never trained on. This is the
  "obscure / never-seen deck" test the user asked for (2026-11-21: "even obscure decks cannot stun us").
- `val`: 3% of the remaining lists (md5 of the sorted list).
- `gauntlet`: decks/gauntlet (our own 31 lists, partly not in MyCard's meta at all).
- train: the rest, minus every list that is a near-duplicate of an `arch` or `gauntlet` list (`--purge`, default
  0.3: it holds >= 30% of the held-out list's distinct non-staple cards; staples = cards in >= 3% of the corpus
  lists). Review F10 (2026-11-21): without it 93.5% of `arch` lists had a >= 39-card twin in train (mostly unlabelled
  corpus lists of the same archetype), so `arch` measured memorisation. Exact duplicates across splits are dropped.
  `val` stays in-distribution (early stopping only, never quoted as generalisation).

Metrics per split and k in {3, 6, 10, 20} (fixed eval reveals, seed 0):
- `bce`: mean per-card BCE summed over the table (nats per deck; lower is better);
- `rprec`: R-precision: of the true hidden distinct codes (R of them), the share found in the model's top R;
- `mass`: expected share of a world's hidden slots that hold a card D really has (sampling slots by
  P(present) x expected hidden copies: sum over D's hidden codes of their weight / total weight). This is the
  world-quality number. Every arm's copies are hidden copies (review F12);
- `mass1`: the same with copies = 1 for every arm (presence only, identical footing for all arms).
Baselines on the same reveals: `freq` (training-deck presence rate per card, ignores what is seen) and `knn` (the
corpus approach: training lists weighted by exp(-misses * 4) for seen copies they lack, top 64, presence =
weighted share; tsoj's CorpusCompletion idea).

Invariants (exit 3, ALERT line): 0 train decks, NaN loss, an untrained model beating the trained one on val, eval
splits empty. Progress: one line per 200 steps, eval every --eval-every steps.

    python -u scripts/eval/wsp/belief/train_deck_guess.py --corpus data/cache/wsp_prior/corpus.json.gz \\
        --emb data/cards/emb/qwen3-0.6b-d512.npz --out runs/<job>/guess --steps 20000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from decklight.decks import load_ydk  # noqa: E402
from decklight.model.deck_guess import (  # noqa: E402
    DeckGuesser,
    GuessConfig,
    ListKnn,
    load_card_embeddings,
    make_canon,
    sample_hidden,
)

KS = (3, 6, 10, 20)
TEMPS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
FILL_ITEMS = 100  # items per split and k for the world-fill metric (real sampled worlds)


def h100(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 100


def alert(out: Path, msg: str) -> None:
    print(f"ALERT train_deck_guess: {msg}", flush=True)
    with open(out / "ALERT", "a") as f:
        f.write(f"train_deck_guess: {msg}\n")


def reveal(rng: np.random.Generator, deck: list[int], k: int) -> Counter:
    k = min(k, len(deck) - 1)
    return Counter(deck[i] for i in rng.choice(len(deck), size=k, replace=False).tolist())


def batch_tensors(decks, reveals, index, V, device, max_copies=3):
    """ids/cnt (B, L) of the seen cards, slots (B,), y (B, V) hidden presence, yc (B, V) hidden copies (0..).
    Built with numpy and moved in one copy per tensor (the per-element torch loop starved the GPU: 19% util)."""
    B = len(decks)
    L = max(1, max(len(r) for r in reveals))
    ids = np.zeros((B, L), np.int64)
    cnt = np.zeros((B, L), np.int64)
    rows, cols, left = [], [], []
    for b, (d, r) in enumerate(zip(decks, reveals, strict=True)):
        if r:
            ids[b, : len(r)] = [index[c] for c in r]
            cnt[b, : len(r)] = list(r.values())
        for c, n in Counter(d).items():
            k = n - r.get(c, 0)
            if k > 0:
                rows.append(b), cols.append(index[c]), left.append(min(k, max_copies))
    y = torch.zeros(B, V, device=device)
    yc = torch.zeros(B, V, dtype=torch.long, device=device)
    r_t = torch.as_tensor(rows, device=device)
    c_t = torch.as_tensor(cols, device=device)
    y[r_t, c_t] = 1.0
    yc[r_t, c_t] = torch.as_tensor(left, device=device)
    slots = torch.as_tensor([len(d) for d in decks], device=device)
    return torch.as_tensor(ids, device=device), torch.as_tensor(cnt, device=device), slots, y, yc


def mass_and_rprec(p: np.ndarray, ec: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(mass with the arm's expected hidden copies, rprec, mass1 = presence-only mass)."""
    w = p * np.maximum(ec, 1.0)
    mass = float((w * (y > 0)).sum() / max(w.sum(), 1e-12))
    mass1 = float((p * (y > 0)).sum() / max(p.sum(), 1e-12))
    R = int((y > 0).sum())
    if R == 0:
        return mass, float("nan"), mass1
    top = np.argpartition(-p, R - 1)[:R]
    return mass, float((y[top] > 0).mean()), mass1


def purge_near_duplicates(train: list[list[int]], held: list[list[int]], index: dict[int, int], V: int,
                          staple: np.ndarray, thr: float) -> tuple[list[list[int]], int]:
    """Drop train lists holding >= thr of some held-out list's distinct non-staple cards (review F10)."""
    from scipy.sparse import csr_matrix

    def binm(ds):
        r, c = [], []
        for i, d in enumerate(ds):
            for x in set(d):
                j = index[x]
                if not staple[j]:
                    r.append(i), c.append(j)
        return csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(ds), V))

    H = binm(held)
    hl = np.maximum(np.asarray(H.sum(1)).ravel(), 1.0)
    Ht = (H.multiply(1.0 / hl[:, None])).T.tocsc().astype(np.float32)
    Tm = binm(train)
    keep = np.ones(len(train), bool)
    step = 2048
    for s0 in range(0, len(train), step):
        ov = (Tm[s0:s0 + step] @ Ht).max(axis=1).toarray().ravel()
        keep[s0:s0 + step] = ov < thr
        if (s0 // step) % 10 == 0:
            print(f"purge {min(s0 + step, len(train))}/{len(train)}", flush=True)
    return [d for d, k in zip(train, keep, strict=True) if k], int((~keep).sum())


def max_overlap_report(train: list[list[int]], probe: list[list[int]], index: dict[int, int], V: int) -> str:
    """Largest multiset overlap (copies shared) of each probe list with any train list: p50/p90/max, the
    reviewer's check (F10), after the purge."""
    from scipy.sparse import csr_matrix

    def cnt(ds):
        r, c, v = [], [], []
        for i, d in enumerate(ds):
            for x, n in Counter(d).items():
                r.append(i), c.append(index[x]), v.append(n)
        return csr_matrix((np.asarray(v, np.float32), (r, c)), shape=(len(ds), V))

    T, P = cnt(train), cnt(probe)
    Tk = [(T >= k).astype(np.float32).T.tocsr() for k in (1, 2, 3)]  # sum_c min(a_c, b_c) = sum_k [a>=k][b>=k]
    Pk = [(P >= k).astype(np.float32) for k in (1, 2, 3)]
    ov = np.zeros(len(probe))
    for s0 in range(0, len(probe), 16):
        tot = sum((Pk[k][s0:s0 + 16] @ Tk[k]).toarray() for k in range(3))
        ov[s0:s0 + 16] = tot.max(axis=1)
    frac = ov / np.array([len(d) for d in probe])
    return (f"max overlap with train: copies p50 {np.median(ov):.0f} p90 {np.percentile(ov, 90):.0f} max {ov.max():.0f}"
            f"; share of the list p50 {np.median(frac):.2f} p90 {np.percentile(frac, 90):.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--gauntlet", type=Path, default=ROOT / "decks/gauntlet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--resid-min", type=int, default=0)
    ap.add_argument("--eval-only", type=Path, default=None,
                    help="a trained final.pt/best.pt: skip training, run the sampling-temperature eval + gate only")
    ap.add_argument("--struct", type=int, default=0, help="1: + structural features (setcodes, text mentions)")
    ap.add_argument("--kmax", type=int, default=25)
    ap.add_argument("--purge", type=float, default=0.3, help="near-duplicate purge threshold (1.01 = off)")
    ap.add_argument("--d-hidden", type=int, default=256)
    ap.add_argument("--dump-knn", type=Path, default=None,
                    help="write the (purged) train lists as the in-game kNN pool (.npz) and exit")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=400, help="decks per split per k")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    t0 = time.time()

    codes, emb = load_card_embeddings(a.emb)
    order = np.argsort(codes)
    codes, emb = codes[order], emb[order]
    index = {int(c): i for i, c in enumerate(codes.tolist())}
    V = len(codes)
    corpus = json.load(gzip.open(a.corpus, "rt"))["decks"]
    from decklight.engine.resources import load_cards
    canon = make_canon(index, load_cards())
    splits: dict[str, list[list[int]]] = {"train": [], "val": [], "arch": []}
    arch_held: set[str] = set()
    dropped = 0  # copies without an embedding, even through their alias (dropped from the list)
    for e in corpus:
        d0 = [canon(int(c)) for c in e["main"] + e["extra"]]
        d = [c for c in d0 if c is not None]
        dropped += len(d0) - len(d)
        if len(d) < 40:
            continue
        k = e.get("arch")
        if k not in (None, "misc") and h100(k) < 15:
            splits["arch"].append(d)
            arch_held.add(k)
        elif h100(",".join(map(str, d))) < 3:
            splits["val"].append(d)
        else:
            splits["train"].append(d)
    gl = []
    for f in sorted(a.gauntlet.glob("*.ydk")):
        y = load_ydk(f)
        d = [c for c in (canon(int(x)) for x in list(y.main) + list(y.extra)) if c is not None]
        gl.append(d)
    splits["gauntlet"] = gl
    # exact duplicates across splits (two corpus entries can canonicalise to one list): held-out wins (review F11)
    sig = lambda d: tuple(sorted(d))  # noqa: E731
    held_sig = {sig(d) for sp in ("arch", "gauntlet") for d in splits[sp]}
    splits["val"] = [d for d in splits["val"] if sig(d) not in held_sig]
    held_sig |= {sig(d) for d in splits["val"]}
    n0 = len(splits["train"])
    splits["train"] = [d for d in splits["train"] if sig(d) not in held_sig]
    n_exact = n0 - len(splits["train"])
    pres = np.zeros(V)
    for d in (x for sp in splits.values() for x in sp):
        for c in set(d):
            pres[index[c]] += 1
    staple = pres >= 0.03 * sum(len(v) for v in splits.values())
    n_purged = 0
    if a.purge <= 1.0:
        splits["train"], n_purged = purge_near_duplicates(splits["train"], splits["arch"] + splits["gauntlet"], index,
                                                          V, staple, a.purge)
    print(f"split hygiene: {n_exact} exact duplicates and {n_purged} near-duplicates (>= {a.purge} of a held-out "
          f"list's {int(staple.sum())}-staple-free cards) dropped from train", flush=True)
    prng = np.random.default_rng(7)
    probe = [splits["arch"][i] for i in prng.choice(len(splits["arch"]), size=min(300, len(splits["arch"])),
                                                     replace=False)]
    print("arch " + max_overlap_report(splits["train"], probe, index, V), flush=True)
    print("gauntlet " + max_overlap_report(splits["train"], splits["gauntlet"], index, V), flush=True)
    print(f"table {V} cards; corpus {len(corpus)} lists, {dropped} copies dropped (no embedding, alias included); "
          + ", ".join(f"{k} {len(v)}" for k, v in splits.items()) + f"; held-out archetypes {len(arch_held)}", flush=True)
    for k in ("train", "val", "arch", "gauntlet"):
        if not splits[k]:
            alert(a.out, f"split {k} is empty")
            return 3
    train = splits["train"]
    if a.dump_knn:  # the in-game mixture prior's kNN pool: the same honest (purged) train lists
        flat = np.array([c for d in train for c in d], dtype=np.int64)
        offs = np.cumsum([0] + [len(d) for d in train]).astype(np.int64)
        np.savez_compressed(a.dump_knn, codes=flat, offsets=offs, purge=np.float64(a.purge))
        print(f"kNN pool: {len(train)} lists, {len(flat)} copies -> {a.dump_knn}", flush=True)
        return 0
    freq_n = np.zeros(V)
    for d in train:
        for c in set(d):
            freq_n[index[c]] += 1
    freq_p = (freq_n + 0.5) / (len(train) + 1.0)

    # fixed eval reveals
    erng = np.random.default_rng(1234)
    evals = {}
    for sp in ("val", "arch", "gauntlet"):
        ds = splits[sp]
        pick = [ds[i] for i in erng.choice(len(ds), size=min(a.eval_n, len(ds)), replace=len(ds) < a.eval_n)] \
            if sp != "gauntlet" else ds * max(1, a.eval_n // max(len(ds), 1) // 4)  # 31 lists x 3 reveals each
        evals[sp] = {k: [(d, reveal(erng, d, k)) for d in pick] for k in KS}

    # knn baseline: training lists (model/deck_guess.ListKnn, the same code as the in-game mixture prior)
    knn = ListKnn(train, index, V)
    knn_neighbours, knn_coverage = knn.neighbours, knn.coverage

    def knn_predict(r: Counter):
        if not r:
            return freq_p, np.ones(V)
        return knn.predict(r)

    def y_of(d, r):
        y = np.zeros(V)
        for c, n in Counter(d).items():
            if n - r.get(c, 0) > 0:
                y[index[c]] = 1
        return y

    def bce_np(p, y):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())

    base_rows = []
    for sp, byk in evals.items():
        for k, items in byk.items():
            for name, fn in (("freq", lambda r: (freq_p, np.ones(V))), ("knn", knn_predict)):
                m = [(bce_np(p, y),) + mass_and_rprec(p, ec, y) for d, r in items
                     for p, ec in [fn(r)] for y in [y_of(d, r)]]
                row = {"split": sp, "k": k, "model": name, "bce": float(np.mean([x[0] for x in m])),
                       "mass": float(np.mean([x[1] for x in m])), "rprec": float(np.nanmean([x[2] for x in m])),
                       "mass1": float(np.mean([x[3] for x in m]))}
                base_rows.append(row)
                print(json.dumps(row), flush=True)
    (a.out / "baselines.jsonl").write_text("".join(json.dumps(r) + "\n" for r in base_rows))
    print(f"baselines done in {time.time() - t0:.0f} s", flush=True)

    @torch.no_grad()
    def temp_eval(model) -> int:
        """Sampling temperature (worlds draw cards by p^t x copies): t picked per arm on `val` by mean mass1 over
        k, then the prereg gate (mass1 >= kNN's at its own val-picked t, rprec >= kNN's - 0.02, k 6 and 10, arch and
        gauntlet). rprec does not depend on t. Rows go to temps.jsonl; GATE lines to stdout."""
        model.eval()
        keys = model.keys()
        bias = model.bias(model.emb).squeeze(1)
        acc: dict = {}
        for sp, byk in evals.items():
            for k, items in byk.items():
                if k not in (6, 10):
                    continue
                for n_i, (d, r) in enumerate(items):
                    ids, cnt, slots, y, _ = batch_tensors([d], [r], index, V, a.device)
                    q = model.query(ids, cnt, slots)
                    pm = torch.sigmoid(q @ keys.T + bias + model.struct_logit(ids, cnt))[0].cpu().numpy()
                    pk, _ = knn_predict(r)
                    yy = y[0].cpu().numpy()
                    for name, p in (("guess", pm), ("knn", pk), ("mix0.5", 0.5 * pm + 0.5 * pk)):
                        for t in TEMPS:
                            _, rp, m1 = mass_and_rprec(p ** t, np.ones(V), yy)
                            acc.setdefault((name, t, sp, k), []).append((m1, rp))
                print(f"temp eval {sp} k {k}: {len(items)} items", flush=True)
        # world fill: real worlds, share of the hidden slots holding a card the deck really has (prereg's definition)
        frng = np.random.default_rng(99)
        fill: dict = {}

        def fill_prec(drawn: list[int], d: list[int], r: Counter) -> float:
            hid = Counter(d)
            hid.subtract(r)
            got = Counter(drawn)
            return sum(min(n, max(0, hid[c])) for c, n in got.items()) / max(1, len(drawn))

        for sp, byk in evals.items():
            for k, items in byk.items():
                if k not in (6, 10):
                    continue
                its = items[:FILL_ITEMS]
                for d, r in its:
                    n = len(d) - sum(r.values())
                    seen = dict(r)
                    ids, cnt, slots, _, _ = batch_tensors([d], [r], index, V, a.device)
                    q = model.query(ids, cnt, slots)
                    pm = torch.sigmoid(q @ keys.T + bias + model.struct_logit(ids, cnt))[0].cpu().numpy()
                    ecm = (F.softmax(model.copy_logits(q[0], keys), -1) * torch.arange(1, 4, device=a.device)
                           ).sum(-1).cpu().numpy()
                    pk, eck = knn_predict(r)
                    # gated mixture: trust kNN as far as its best neighbour covers the revealed copies (a known
                    # archetype), the guesser otherwise (an obscure or new deck the corpus does not hold)
                    cov = knn_coverage(r)
                    mixes = (("mix0.5", 0.5 * pm + 0.5 * pk, 0.5 * ecm + 0.5 * eck),
                             ("mixcov", cov * pk + (1 - cov) * pm, cov * eck + (1 - cov) * ecm),
                             ("mixcov2", cov**2 * pk + (1 - cov**2) * pm, cov**2 * eck + (1 - cov**2) * ecm))
                    for t in TEMPS:
                        for name, p, ec in (("guess", pm, ecm), ("knn", pk, eck)) + mixes:
                            dr = sample_hidden(frng, p, ec, codes, n, seen, temp=t)
                            fill.setdefault((name, t, sp, k), []).append(fill_prec(dr, d, r))
                    nb = knn_neighbours(r)  # kNN's natural world: one neighbour list, minus the revealed copies
                    if nb is not None:
                        j = int(frng.choice(nb[0], p=nb[1]))
                        lst = Counter(train[j])
                        lst.subtract(r)
                        pool = [c for c, m in lst.items() for _ in range(max(0, m))]
                        frng.shuffle(pool)
                        fill.setdefault(("knn-list", 1.0, sp, k), []).append(fill_prec(pool[:n], d, r))
                # autoregressive completion: draw 5 cards, add them to the seen set, re-predict (batched over items)
                for t in TEMPS[:4]:
                    seen_l = [Counter(r) for _, r in its]
                    need = [len(d) - sum(r.values()) for d, r in its]
                    drawn_l: list[list[int]] = [[] for _ in its]
                    while any(len(x) < m for x, m in zip(drawn_l, need, strict=True)):
                        ids, cnt, slots, _, _ = batch_tensors([d for d, _ in its], seen_l, index, V, a.device)
                        lg = (q_ := model.query(ids, cnt, slots)) @ keys.T + bias + model.struct_logit(ids, cnt)
                        del q_
                        lp = F.logsigmoid(lg) * t
                        left = torch.full_like(lp, 3.0)
                        for b, sc in enumerate(seen_l):
                            if sc:
                                jj = torch.as_tensor([index[c] for c in sc], device=a.device)
                                left[b, jj] = 3.0 - torch.as_tensor(list(sc.values()), device=a.device,
                                                                    dtype=torch.float)
                        lp = lp.masked_fill(left <= 0, -1e9)
                        g = lp - torch.log(-torch.log(torch.rand_like(lp).clamp_min(1e-12)))
                        pick = g.topk(5, dim=1).indices.cpu().numpy()
                        for b in range(len(its)):
                            for j in pick[b].tolist():
                                if len(drawn_l[b]) < need[b]:
                                    c = int(codes[j])
                                    drawn_l[b].append(c)
                                    seen_l[b][c] += 1
                    for (d, r), dr in zip(its, drawn_l, strict=True):
                        fill.setdefault(("guess-ar", t, sp, k), []).append(fill_prec(dr, d, r))
                print(f"fill eval {sp} k {k}: {len(its)} items", flush=True)
        frows = [{"model": nm, "temp": t, "split": sp, "k": k, "fill": float(np.mean(v)), "n": len(v)}
                 for (nm, t, sp, k), v in fill.items()]
        with open(a.out / "fill.jsonl", "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in frows))
        fget = {(r["model"], r["temp"], r["split"], r["k"]): r["fill"] for r in frows}
        arms = sorted({(r["model"]) for r in frows})
        fbest = {nm: max((t for (m, t, _, _) in fget if m == nm),
                         key=lambda t: np.mean([fget.get((nm, t, "val", k), 0) for k in (6, 10)])) for nm in arms}
        for nm in arms:
            t = fbest[nm]
            cells = " ".join(f"{sp}@{k} {fget[(nm, t, sp, k)]:.3f}" for sp in ("val", "arch", "gauntlet")
                             for k in (6, 10))
            print(f"FILL {nm} t {t}: {cells}", flush=True)
        kb = {(sp, k): max(fget[("knn", fbest["knn"], sp, k)], fget[("knn-list", 1.0, sp, k)])
              for sp in ("arch", "gauntlet") for k in (6, 10)}
        for nm in ("guess", "guess-ar", "mix0.5", "mixcov", "mixcov2"):
            t = fbest[nm]
            ok = all(fget[(nm, t, sp, k)] >= kb[(sp, k)] for sp in ("arch", "gauntlet") for k in (6, 10))
            print(f"GATE-FILL {nm} t {t}: {'PASS' if ok else 'fail'} vs the better kNN world "
                  + " ".join(f"{sp}@{k} {fget[(nm, t, sp, k)]:.3f}/{kb[(sp, k)]:.3f}" for sp, k in kb), flush=True)
        rows = [{"model": nm, "temp": t, "split": sp, "k": k, "mass1": float(np.mean([x[0] for x in v])),
                 "rprec": float(np.nanmean([x[1] for x in v]))} for (nm, t, sp, k), v in acc.items()]
        (a.out / "temps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        get = {(r["model"], r["temp"], r["split"], r["k"]): r for r in rows}
        best_t = {nm: max(TEMPS, key=lambda t: np.mean([get[(nm, t, "val", k)]["mass1"] for k in (6, 10)]))
                  for nm in ("guess", "knn", "mix0.5")}
        tk = best_t["knn"]
        for nm in ("guess", "mix0.5"):
            t = best_t[nm]
            ok = all(get[(nm, t, sp, k)]["mass1"] >= get[("knn", tk, sp, k)]["mass1"]
                     and get[(nm, t, sp, k)]["rprec"] >= get[("knn", tk, sp, k)]["rprec"] - 0.02
                     for sp in ("arch", "gauntlet") for k in (6, 10))
            cells = " ".join(f"{sp}@{k} {get[(nm, t, sp, k)]['mass1']:.3f}/{get[('knn', tk, sp, k)]['mass1']:.3f}"
                             for sp in ("arch", "gauntlet") for k in (6, 10))
            print(f"GATE {nm} t {t} (knn t {tk}): {'PASS' if ok else 'fail'}; mass1 model/knn {cells}", flush=True)
        return 0

    if a.steps < a.eval_every:
        alert(a.out, f"--steps {a.steps} < --eval-every {a.eval_every}: no eval would run")
        return 3
    ck = None
    if a.eval_only is not None:
        ck = torch.load(a.eval_only, map_location=a.device, weights_only=False)
        cfg = GuessConfig(**ck["cfg"])
        a.struct = int(cfg.struct)
    else:
        cfg = GuessConfig(d=a.d, layers=a.layers, hidden=a.d_hidden, resid_min=a.resid_min, struct=bool(a.struct))
    rel = None
    if cfg.struct:
        from decklight.model.deck_guess import card_relations
        sets, ment, nq = card_relations(codes, load_cards())
        rel = (sets, ment)
        print(f"relations: {sets.shape[1]} setcode columns, {int((sets.sum(1) > 0).sum())} cards with a setcode, "
              f"{ment.shape[1]} mention pairs from {nq} quotes", flush=True)
        if ment.shape[1] == 0 or sets.sum() == 0:
            alert(a.out, "struct: empty card relations (no texts table?)")
            return 3
    if ck is not None:
        st = ck["state"]
        if not np.array_equal(st["codes"].cpu().numpy(), codes):
            alert(a.out, "--eval-only: the checkpoint's card table differs from --emb's")
            return 3
        fq = st["resid_on"].cpu().numpy().astype(int) * cfg.resid_min if cfg.resid_min > 0 else None
        model = DeckGuesser(emb, codes, cfg, freq=fq, relations=rel).to(a.device)
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in st.items()})
        print(f"eval-only {a.eval_only} (step {ck.get('step')})", flush=True)
        return temp_eval(model)
    model = DeckGuesser(emb, codes, cfg, freq=freq_n, relations=rel).to(a.device)
    with torch.no_grad():  # start the bias at the log-odds of the presence rate's typical level
        model.bias.bias.fill_(math.log(freq_p.mean() / (1 - freq_p.mean())))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        keys = model.keys()
        bias = model.bias(model.emb).squeeze(1)
        rows = []
        for sp, byk in evals.items():
            for k, items in byk.items():
                ms = []
                for s in range(0, len(items), 128):
                    chunk = items[s:s + 128]
                    ids, cnt, slots, y, yc = batch_tensors([d for d, _ in chunk], [r for _, r in chunk], index, V,
                                                           a.device)
                    q = model.query(ids, cnt, slots)
                    logit = q @ keys.T + bias + model.struct_logit(ids, cnt)
                    p = torch.sigmoid(logit)
                    # copies over the whole table, a few decks at a time ((B, V, 2d) is ~2 GB at B = 128)
                    ec = torch.cat([(F.softmax(model.copy_logits(q[i:i + 4], keys.unsqueeze(0).expand(
                        len(q[i:i + 4]), -1, -1)), -1) * torch.arange(1, 4, device=a.device)).sum(-1)
                        for i in range(0, len(chunk), 4)])
                    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none").sum(1)
                    for b in range(len(chunk)):
                        ms.append((float(bce[b]),) + mass_and_rprec(p[b].cpu().numpy(), ec[b].cpu().numpy(),
                                                                     y[b].cpu().numpy()))
                row = {"step": step, "split": sp, "k": k, "model": "guess", "bce": float(np.mean([x[0] for x in ms])),
                       "mass": float(np.mean([x[1] for x in ms])), "rprec": float(np.nanmean([x[2] for x in ms])),
                       "mass1": float(np.mean([x[3] for x in ms]))}
                rows.append(row)
        model.train()
        return rows

    init_rows = evaluate(0)
    with open(a.out / "metrics.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in init_rows))
    init_val = np.mean([r["bce"] for r in init_rows if r["split"] == "val"])
    rng = np.random.default_rng(a.seed)
    best = math.inf
    for step in range(1, a.steps + 1):
        idx = rng.integers(0, len(train), size=a.batch)
        decks = [train[i] for i in idx]
        revs = [reveal(rng, d, int(rng.integers(1, a.kmax + 1))) for d in decks]
        ids, cnt, slots, y, yc = batch_tensors(decks, revs, index, V, a.device)
        q = model.query(ids, cnt, slots)
        keys = model.keys()
        logit = q @ keys.T + model.bias(model.emb).squeeze(1) + model.struct_logit(ids, cnt)
        loss_p = F.binary_cross_entropy_with_logits(logit, y, reduction="none").sum(1).mean()
        pos = y > 0
        bi, ci = pos.nonzero(as_tuple=True)
        cl = model.copy_logits(q[bi], keys[ci])
        loss_c = F.cross_entropy(cl, (yc[bi, ci] - 1).clamp(min=0)) if len(bi) else torch.zeros((), device=a.device)
        loss = loss_p + loss_c
        if not torch.isfinite(loss):
            alert(a.out, f"non-finite loss at step {step}")
            return 3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"{step}/{a.steps} loss {loss_p.item():.2f} copies {loss_c.item():.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            rows = evaluate(step)
            with open(a.out / "metrics.jsonl", "a") as f:
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            for r in rows:
                if r["k"] in (3, 10):
                    print(f"EVAL {json.dumps(r)}", flush=True)
            v = np.mean([r["bce"] for r in rows if r["split"] == "val"])
            if step == a.eval_every and v >= init_val:
                alert(a.out, f"val bce {v:.2f} not below the untrained model's {init_val:.2f} at the first eval")
            torch.save({"state": {k: t.half() if t.is_floating_point() else t for k, t in model.state_dict().items()},
                        "cfg": model.config_dict(), "step": step}, a.out / "final.pt")
            if v < best:
                best = v
                torch.save({"state": model.state_dict(), "cfg": model.config_dict(), "step": step}, a.out / "best.pt")
    # mixtures with the corpus kNN (memorised lists + embedding generalisation), on the same reveals
    model.eval()
    mix_rows = []
    with torch.no_grad():
        keys = model.keys()
        bias = model.bias(model.emb).squeeze(1)
        for sp, byk in evals.items():
            for k, items in byk.items():
                if k not in (6, 10):
                    continue
                acc = {lam: [] for lam in (0.25, 0.5, 0.75)}
                for d, r in items:
                    ids, cnt, slots, y, _ = batch_tensors([d], [r], index, V, a.device)
                    q = model.query(ids, cnt, slots)
                    pm = torch.sigmoid(q @ keys.T + bias + model.struct_logit(ids, cnt))[0].cpu().numpy()
                    ecm = (F.softmax(model.copy_logits(q[0], keys), -1) * torch.arange(1, 4, device=a.device)
                           ).sum(-1).cpu().numpy()
                    pk, eck = knn_predict(r)
                    yy = y[0].cpu().numpy()
                    for lam in acc:
                        p = lam * pk + (1 - lam) * pm
                        acc[lam].append((bce_np(p, yy),) + mass_and_rprec(p, lam * eck + (1 - lam) * ecm, yy))
                for lam, ms in acc.items():
                    row = {"step": a.steps, "split": sp, "k": k, "model": f"mix{lam}",
                           "bce": float(np.mean([x[0] for x in ms])), "mass": float(np.mean([x[1] for x in ms])),
                           "rprec": float(np.nanmean([x[2] for x in ms])), "mass1": float(np.mean([x[3] for x in ms]))}
                    mix_rows.append(row)
                    print(f"EVAL {json.dumps(row)}", flush=True)
    with open(a.out / "metrics.jsonl", "a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in mix_rows))
    temp_eval(model)
    final_val = np.mean([r["bce"] for r in rows if r["split"] == "val"])
    if final_val >= init_val:
        alert(a.out, f"final val bce {final_val:.2f} >= untrained {init_val:.2f}")
        return 3
    print(f"done in {time.time() - t0:.0f} s; best val bce {best:.2f} (untrained {init_val:.2f})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
