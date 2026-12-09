"""Unknown-deck guesser (wsp 2026-11-21): P(a card is in the opponent's deck | the opponent cards seen so far).

User (2026-11-21): "make sure the deck guesser is general enough, we need to be very comprehensive so even obscure
decks cannot stun us, the goal is to somehow use the card embeddings too since they encode information that [can] be
shared across decks even if they are not similar in name/archetype".

Design (after tsoj/yugioh_ai's `human_decks` existence + count models, which use a learned per-card table):
- Every card is represented by its frozen text embedding (`data/cards/emb/*.npz`, one 512-d vector per code, card text
  and effects), projected to `d`. No per-card free parameters by default, so a card never seen in any training deck
  still gets a meaningful score from what its text says, and evidence transfers between cards that do similar things
  (two different hand traps, two searchers of the same type) even across archetypes.
- Optional `resid_min`: cards seen in >= resid_min training decks also get a small learned residual (memorises
  frequent staples; off by default, measured against the pure-embedding model).
- Encoder: the seen cards (one token per distinct code + its seen-copy count) through a small transformer, pooled by
  a learned query, plus the number seen and the deck size, then an MLP to a query vector `q`.
- Presence: logit(c) = q . key(c) + bias(c), with key and bias both functions of the card's embedding. Scored for
  every card in the table (~15k), so the output space is the whole card pool, not a deck vocabulary.
- Copies: 3 logits (1, 2, 3 copies) per candidate from [q * key(c), key(c)].

Inference cost: one encoder pass over <= 60 tokens plus a (15k x d) matmul. For the phone the key table is
precomputed (`export_tables`), so the card embeddings themselves never ship.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GuessConfig:
    d: int = 128
    layers: int = 2
    heads: int = 4
    hidden: int = 256
    resid_min: int = 0  # 0 = pure embedding model
    max_copies: int = 3
    struct: bool = False  # + structural features per candidate (shared setcodes, text mentions, own seen copies)


class DeckGuesser(nn.Module):
    def __init__(self, emb: np.ndarray, codes: np.ndarray, cfg: GuessConfig, freq: np.ndarray | None = None,
                 relations: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """`relations` = `card_relations(codes, cards)[:2]` (needed when cfg.struct; rebuilt from the cdb at load
        time rather than stored, so the checkpoint stays small)."""
        super().__init__()
        self.cfg = cfg
        e = torch.as_tensor(np.asarray(emb, np.float32))
        e = e / (e.norm(dim=1, keepdim=True) + 1e-6)
        self.register_buffer("emb", e, persistent=True)  # (V, E) frozen
        self.register_buffer("codes", torch.as_tensor(np.asarray(codes, np.int64)), persistent=True)
        V, E = e.shape
        d = cfg.d
        self.tok = nn.Sequential(nn.Linear(E, d), nn.LayerNorm(d))
        self.key = nn.Sequential(nn.Linear(E, d), nn.LayerNorm(d))
        self.bias = nn.Linear(E, 1)
        self.count_emb = nn.Embedding(cfg.max_copies + 2, d)  # seen copies 1..max (+ overflow)
        layer = nn.TransformerEncoderLayer(d, cfg.heads, cfg.hidden, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, cfg.heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(d + 2, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, d))
        self.copies = nn.Sequential(nn.Linear(2 * d, cfg.hidden // 2), nn.GELU(), nn.Linear(cfg.hidden // 2,
                                                                                            cfg.max_copies))
        self.empty = nn.Parameter(torch.zeros(1, 1, d))  # the token when nothing is seen yet
        if cfg.resid_min > 0:
            if freq is None:
                raise ValueError("resid_min needs the training-deck frequency per card")
            self.register_buffer("resid_on", torch.as_tensor(np.asarray(freq) >= cfg.resid_min), persistent=True)
            self.resid = nn.Embedding(V, d)
            nn.init.zeros_(self.resid.weight)
        else:
            self.resid = None
        self.index = {int(c): i for i, c in enumerate(np.asarray(codes).tolist())}
        if cfg.struct:
            if relations is None:
                raise ValueError("cfg.struct needs relations=card_relations(codes, cards)[:2]")
            sets, ment = relations
            si = np.nonzero(sets)
            st = torch.sparse_coo_tensor(torch.as_tensor(np.stack(si)), torch.ones(len(si[0])),
                                         (V, sets.shape[1])).coalesce()
            mi = torch.as_tensor(np.asarray(ment, np.int64))
            mt = torch.sparse_coo_tensor(mi, torch.ones(mi.shape[1]), (V, V)).coalesce()
            self.register_buffer("sets_sp", st, persistent=False)  # (V, A)
            self.register_buffer("sets_t", st.t().coalesce(), persistent=False)  # (A, V)
            self.register_buffer("ment_sp", mt, persistent=False)  # (V, V): i quotes j
            self.register_buffer("ment_t", mt.t().coalesce(), persistent=False)
            self.struct_mlp = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))

    def keys(self) -> torch.Tensor:
        k = self.key(self.emb)
        if self.resid is not None:
            k = k + self.resid.weight * self.resid_on.unsqueeze(1)
        return k

    def struct_logit(self, ids: torch.Tensor, cnt: torch.Tensor) -> torch.Tensor | float:
        """(B, V) logit term from per-candidate structure, 0.0 when cfg.struct is off. Features (log1p): seen copies
        sharing a setcode with the candidate, seen copies whose text quotes it, seen copies it quotes, its own seen
        copies. No per-card parameters: the same function applies to archetypes never seen in training."""
        if not self.cfg.struct:
            return 0.0
        B, V = ids.shape[0], self.emb.shape[0]
        S = torch.zeros(B, V, device=ids.device).scatter_add_(1, ids, cnt.float())  # padding has cnt 0
        St = S.t()  # (V, B)
        f_set = torch.sparse.mm(self.sets_sp, torch.sparse.mm(self.sets_t, St))  # (V, B)
        f_in = torch.sparse.mm(self.ment_t, St)  # seen cards quoting the candidate
        f_out = torch.sparse.mm(self.ment_sp, St)  # seen cards the candidate quotes
        x = torch.log1p(torch.stack([f_set.t(), f_in.t(), f_out.t(), S], dim=-1))  # (B, V, 4)
        return self.struct_mlp(x).squeeze(-1)

    def query(self, ids: torch.Tensor, cnt: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
        """ids, cnt: (B, L) seen card indices and seen copies (cnt 0 = padding); slots: (B,) deck size."""
        B = ids.shape[0]
        pad = cnt == 0
        x = self.tok(self.emb[ids]) + self.count_emb(cnt.clamp(max=self.cfg.max_copies + 1))
        x = torch.cat([self.empty.expand(B, 1, -1), x], dim=1)  # the empty token keeps every row non-empty
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        h = self.enc(x, src_key_padding_mask=pad)
        p, _ = self.pool(self.pool_q.expand(B, 1, -1), h, h, key_padding_mask=pad)
        n_seen = cnt.sum(1, keepdim=True).float() / 60.0
        return self.head(torch.cat([p.squeeze(1), n_seen, slots.float().unsqueeze(1) / 60.0], dim=1))

    def forward(self, ids, cnt, slots, keys: torch.Tensor | None = None) -> torch.Tensor:
        """Presence logits (B, V) over the whole card table."""
        q = self.query(ids, cnt, slots)
        k = self.keys() if keys is None else keys
        return q @ k.T + self.bias(self.emb).squeeze(1) + self.struct_logit(ids, cnt)

    def copy_logits(self, q: torch.Tensor, k_sel: torch.Tensor) -> torch.Tensor:
        """q: (B, d) or (d,); k_sel: (..., d) keys of candidates -> (..., max_copies) logits for 1..max copies."""
        if q.dim() == 2 and k_sel.dim() == 3:
            q = q.unsqueeze(1)
        return self.copies(torch.cat([q * k_sel, k_sel], dim=-1))

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    # ---- inference helpers (one opponent, CPU) -------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, seen: dict[int, int], slots: int) -> tuple[np.ndarray, np.ndarray]:
        """For one opponent: (P(present) per table card, expected copies if present) given seen {code: copies}."""
        items = [(self.index[c], n) for c, n in seen.items() if c in self.index and n > 0]
        dev = self.emb.device
        ids = torch.tensor([[i for i, _ in items]] if items else [[0]], dtype=torch.long, device=dev)
        cnt = torch.tensor([[n for _, n in items]] if items else [[0]], dtype=torch.long, device=dev)
        q = self.query(ids, cnt, torch.tensor([slots], device=dev))
        k = self.keys()
        p = torch.sigmoid(q @ k.T + self.bias(self.emb).squeeze(1) + self.struct_logit(ids, cnt))[0]
        cl = self.copy_logits(q[0], k)
        ec = (F.softmax(cl, dim=-1) * torch.arange(1, self.cfg.max_copies + 1, device=dev)).sum(-1)
        return p.cpu().numpy(), ec.cpu().numpy()


class ListKnn:
    """Corpus-kNN over real decklists, the guesser's baseline and its partner in the mixture worlds (NOTEBOOK
    2026-11-21 06:27). `lists`: decklists as canonical codes (all in `index`). For revealed copies r ({code: n}):
    - neighbours: the top-k lists, weighted by exp(-4 x copies of r they miss);
    - p: P(an unseen copy is present) = neighbour-weighted presence (copies beyond the seen ones), mixed 2% with the
      corpus frequency; ec: expected hidden copies when present;
    - coverage: the share of r's copies the best list holds (1 = some real list contains every revealed card), the
      weight of kNN in the mixture."""

    def __init__(self, lists: list[list[int]], index: dict[int, int], V: int, top: int = 64) -> None:
        """numpy only (no scipy: some vast torch images lack it, and so does the phone): rows (per list) and columns
        (per card) as sorted index arrays with counts."""
        from collections import Counter

        if not lists:
            raise ValueError("ListKnn: no lists")
        rows, cols, vals = [], [], []
        for i, d in enumerate(lists):
            for c, n in Counter(d).items():
                rows.append(i), cols.append(index[c]), vals.append(n)
        rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        vals = np.asarray(vals, dtype=np.float32)
        # rows are already grouped by list (built in list order): offsets into cols/vals
        self.r_off = np.searchsorted(rows, np.arange(len(lists) + 1))
        self.r_col, self.r_val = cols, vals
        o = np.lexsort((rows, cols))  # per card, its lists in ascending order
        self.c_off = np.searchsorted(cols[o], np.arange(V + 1))
        self.c_row, self.c_val = rows[o], vals[o]
        self.index, self.V, self.n, self.top = index, V, len(lists), min(top, len(lists))
        fr = np.bincount(cols, minlength=V).astype(np.float64)
        self.freq_p = (fr + 0.5) / (len(lists) + 1.0)

    def _col(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.c_off[j], self.c_off[j + 1]
        return self.c_row[a:b], self.c_val[a:b]

    def _miss(self, r: dict[int, int]) -> np.ndarray:
        """Per list, the revealed copies it does not hold: sum over r of max(0, n - count in the list)."""
        miss = np.full(self.n, float(sum(r.values())))
        for c, n in r.items():
            rr, vv = self._col(self.index[c])
            miss[rr] -= np.minimum(n, vv)
        return miss

    def neighbours(self, r: dict[int, int]):
        """(list indices, weights) of the top neighbours; None when nothing is revealed."""
        if not r:
            return None
        lw = -4.0 * self._miss(r)
        top = np.argpartition(-lw, self.top - 1)[:self.top]
        w = np.exp(lw[top] - lw[top].max())
        return top, w / w.sum()

    def coverage(self, r: dict[int, int]) -> float:
        tot = sum(r.values())
        return float(1.0 - self._miss(r).min() / tot) if tot else 0.0

    def predict(self, r: dict[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if not r:
            return self.freq_p, np.ones(self.V)
        top, w = self.neighbours(r)
        pres, cnt = np.zeros(self.V), np.zeros(self.V)
        for t, wt in zip(top.tolist(), w.tolist(), strict=True):
            a, b = self.r_off[t], self.r_off[t + 1]
            pres[self.r_col[a:b]] += wt
            cnt[self.r_col[a:b]] += wt * self.r_val[a:b]
        p = 0.98 * pres + 0.02 * self.freq_p
        order = np.argsort(top)
        ts = top[order]
        for c, n in r.items():  # copies already seen are not hidden (review F12)
            j = self.index[c]
            rr, vv = self._col(j)
            pos = np.searchsorted(rr, ts)
            hit = (pos < len(rr)) & (rr[np.minimum(pos, max(len(rr) - 1, 0))] == ts) if len(rr) else np.zeros(len(ts), bool)
            cnts = np.zeros(len(ts))
            cnts[hit] = vv[pos[hit]]
            ww = w[order]
            p[j] = float((ww * (cnts > n)).sum())
            cnt[j] = float((ww * np.maximum(cnts - n, 0)).sum())
        return p, np.maximum(cnt / np.maximum(p, 1e-6), 1.0)


MIXES = ("none", "half", "cov", "cov2")


def mix_weight(mix: str, cov: float) -> float:
    """Weight of kNN in the guesser/kNN mixture: none 0, half 0.5, cov = coverage, cov2 = coverage squared."""
    if mix not in MIXES:
        raise ValueError(f"mix {mix!r}: one of {MIXES}")
    return {"none": 0.0, "half": 0.5, "cov": cov, "cov2": cov * cov}[mix]


def make_canon(index: dict[int, int], cards):
    """code -> the code the guesser scores (itself, or its alias for alternate artworks), None when neither has an
    embedding. `cards`: the engine's card table (`.get(code).alias`)."""
    def canon(c: int) -> int | None:
        if c in index:
            return c
        cd = cards.get(c)
        al = int(getattr(cd, "alias", 0) or 0) if cd is not None else 0
        return al if al in index else None
    return canon


def load_card_embeddings(path) -> tuple[np.ndarray, np.ndarray]:
    """(codes, card vectors) from a `data/cards/emb/*.npz` (keys `codes`, `card`)."""
    z = np.load(path, allow_pickle=True)
    return np.asarray(z["codes"], np.int64), np.asarray(z["card"], np.float32)


def sample_hidden(rng: np.random.Generator, p: np.ndarray, ec: np.ndarray, codes: np.ndarray, n: int,
                  seen: dict[int, int], allow=None, max_copies: int = 3, temp: float = 1.0) -> list[int]:
    """`n` hidden codes for one world: cards drawn without replacement by weight P(present) x expected copies,
    each card's total copies (seen + drawn) capped at `max_copies` (`temp`: weights use P(present)^temp, picked on val
    by train_deck_guess's temperature eval); `allow(code) -> bool` filters (e.g. monster only
    for a face-down monster slot). Returns fewer than `n` codes only when the allowed pool runs dry."""
    w = (np.asarray(p, np.float64) ** temp * np.maximum(ec, 1.0)).astype(np.float64)  # temp > 1 sharpens
    codes_l = [int(c) for c in codes.tolist()]
    left = np.array([max_copies - seen.get(c, 0) for c in codes_l], np.int64)
    w[left <= 0] = 0.0
    if allow is not None:
        for j in np.nonzero(w > 0)[0].tolist():
            if not allow(codes_l[j]):
                w[j] = 0.0
    out: list[int] = []
    while len(out) < n and w.sum() > 0:
        j = int(rng.choice(len(w), p=w / w.sum()))
        out.append(codes_l[j])
        left[j] -= 1
        if left[j] <= 0:
            w[j] = 0.0
    return out


def card_relations(codes: np.ndarray, cards, cdb_paths=None, max_targets: int = 300):
    """Structural card relations that hold for archetypes never seen in training (wsp 2026-11-21: "even obscure decks
    cannot stun us"), for the table `codes`:
    - `sets` (V, A) 0/1: the card's setcodes, full 16-bit code and its base archetype (low 12 bits) as columns;
    - `ment` (2, E) index pairs (i, j): card i's text quotes card j's name, or an archetype string contained in j's
      name (`a "Branded" card`; strings matching > `max_targets` names are dropped as too generic).
    Texts come from the cdbs' `texts` table (BabelCDB). Returns (sets float32 array, ment int64 array, n_quotes)."""
    import re
    import sqlite3

    from decklight.engine.resources import default_cdbs

    idx = {int(c): i for i, c in enumerate(np.asarray(codes).tolist())}
    V = len(idx)
    cols: dict[int, int] = {}
    r, c = [], []
    for code, i in idx.items():
        cd = cards.get(code)
        for s in (getattr(cd, "setcodes", ()) or ()) if cd is not None else ():
            for key in {int(s), 0x10000 | (int(s) & 0x0FFF)}:
                r.append(i), c.append(cols.setdefault(key, len(cols)))
    sets = np.zeros((V, max(1, len(cols))), np.float32)
    sets[r, c] = 1.0
    names: dict[int, str] = {}
    descs: dict[int, str] = {}
    for path in cdb_paths or default_cdbs():
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            for code, name, desc in con.execute("SELECT id, name, desc FROM texts"):
                if int(code) in idx:
                    names[int(code)], descs[int(code)] = str(name or ""), str(desc or "")
        finally:
            con.close()
    by_name: dict[str, list[int]] = {}
    by_word: dict[str, set[int]] = {}
    for code, nm in names.items():
        low = nm.lower()
        by_name.setdefault(low, []).append(idx[code])
        for w in set(re.findall(r"[a-z0-9]+", low)):
            by_word.setdefault(w, set()).add(code)
    quote_re = re.compile(r'"([^"]{2,60})"')
    cache: dict[str, list[int]] = {}

    def targets(q: str) -> list[int]:
        q = q.lower().strip()
        got = cache.get(q)
        if got is None:
            if q in by_name:
                got = by_name[q]
            else:
                ws = re.findall(r"[a-z0-9]+", q)
                pool = set.intersection(*(by_word.get(w, set()) for w in ws)) if ws else set()
                hit = [idx[k] for k in pool if q in names[k].lower()]
                got = hit if len(hit) <= max_targets else []
            cache[q] = got
        return got

    name_of = {idx[k]: v.lower() for k, v in names.items()}
    pairs = set()
    n_quotes = 0
    for code, desc in descs.items():
        i = idx[code]
        for q in quote_re.findall(desc):
            n_quotes += 1
            for j in targets(q):
                if name_of.get(j) != name_of.get(i):  # itself, or an alternate artwork of itself
                    pairs.add((i, j))
    ment = np.array(sorted(pairs), np.int64).T.reshape(2, -1)
    return sets, ment, n_quotes
