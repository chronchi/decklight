"""Opponent-deck prior for honest search when the opponent's decklist is unknown (wsp plan E0/E1).

The honest Determinizer (search/determinize.py) re-samples hidden cards by permuting codes inside the opponent's TRUE
decklist: it knows the 40-60 cards, just not where they are. Against a stranger that list is unknown. With a
`DeckPrior`, each world first picks a candidate list D from a pool of real decklists, weighted by the pool weight and by
how well D explains the opponent's cards seen so far, then fills the opponent's hidden main-deck and extra-deck slots
from D (minus the copies already seen). Seen cards keep their codes and slots, so the world still has to replay to the
searching player's exact observation (the Determinizer's rejection check is unchanged).

    prior = DeckPrior.from_dirs([Path("data/cache/wsp_prior/public")], known=engine.cards)
    d = prior.pick(rng, seen_codes=[...], exclude={"Labrynth"})

`cond=False` is the "blind" arm: D is drawn by pool weight alone, ignoring what has been seen.

One sampler from a text spec, shared by every caller (`parse_sampler` + `build_sampler`, the syntax of
`world_rate.py --sampler` and `search_match.py --opp-sampler`):

    either:lists=data/cache/wsp_guess/corpus_pool.npz,guess=data/cache/wsp_guess/final.pt,temp=1,share=0.5

is `MixPrior(ListPrior(corpus pool), GuesserPrior(finetuned guesser, temp 1), share 0.5)`. A spec with no key
(`true:`) is the true decklist: `build_sampler` returns None (the caller then passes no prior).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from decklight.decks import load_ydk


@dataclass(frozen=True)
class PriorDeck:
    name: str
    main: tuple[int, ...]
    extra: tuple[int, ...]
    weight: float
    counts: Counter = field(compare=False, hash=False, repr=False)


class DeckPrior:
    """A weighted pool of decklists; `pick` draws one conditioned on the opponent's seen codes."""

    def __init__(self, decks: list[PriorDeck], cond: bool = True, eps: float = 0.02) -> None:
        if not decks:
            raise ValueError("DeckPrior: empty deck pool")
        if not 0.0 < eps < 1.0:
            raise ValueError(f"DeckPrior: eps must be in (0, 1), got {eps}")
        self.decks = decks
        self.cond = cond
        self.log_eps = math.log(eps)
        self.picks: Counter = Counter()  # deck name -> times picked (reported by the caller)

    @classmethod
    def from_dirs(cls, dirs: list[Path], known=None, cond: bool = True, eps: float = 0.02) -> DeckPrior:
        """Every `*.ydk` in `dirs`. Weights: `<dir>/weights.json` ({stem: weight}) if present, else 1 per deck; each
        dir's weights are normalised to sum 1, so every dir carries the same total mass. With `known` (the engine's
        card table, `.get(code)`), decks with a code the engine lacks are dropped (the count is in `self.dropped`)."""
        decks: list[PriorDeck] = []
        dropped = []
        for d in dirs:
            files = sorted(Path(d).glob("*.ydk"))
            if not files:
                raise ValueError(f"DeckPrior: no .ydk in {d}")
            wfile = Path(d) / "weights.json"
            wmap = json.loads(wfile.read_text()) if wfile.exists() else {}
            raw = []
            for f in files:
                y = load_ydk(f)
                codes = list(y.main) + list(y.extra)
                if known is not None and any(known.get(int(c)) is None for c in codes):
                    dropped.append(f.stem)
                    continue
                raw.append((f.stem, y, float(wmap.get(f.stem, 1.0))))
            tot = sum(w for _, _, w in raw)
            for stem, y, w in raw:
                main, extra = tuple(int(c) for c in y.main), tuple(int(c) for c in y.extra)
                decks.append(PriorDeck(stem, main, extra, w / tot, Counter(main + extra)))
        out = cls(decks, cond=cond, eps=eps)
        out.dropped = dropped
        return out

    def log_weights(self, seen_codes: list[int], exclude: set[str] | frozenset[str] = frozenset(),
                    exclude_lists: list[tuple[int, ...]] = ()) -> list[float]:
        """Unnormalised log posterior per deck (-inf for excluded decks). A seen copy that D does not contain costs
        log(eps) (D can still explain it: side decks, tech, a different version of the list)."""
        seen = Counter(int(c) for c in seen_codes)
        near = self._near(exclude_lists)
        out = []
        for i, d in enumerate(self.decks):
            if d.name in exclude or i in near:
                out.append(-math.inf)
                continue
            lw = math.log(d.weight)
            if self.cond:
                miss = sum(max(0, n - d.counts.get(c, 0)) for c, n in seen.items())
                lw += miss * self.log_eps
            out.append(lw)
        return out

    NEAR_DUP = 0.9  # a stored list sharing >= 90% of an excluded list's copies is that list (wsp review F14)

    def _near(self, exclude_lists) -> frozenset[int]:
        """Indices of stored decks that are an excluded list or a near-duplicate of one (cached per list set)."""
        key = tuple(sorted(tuple(sorted(x)) for x in exclude_lists))
        cache = self.__dict__.setdefault("_near_cache", {})
        got = cache.get(key)
        if got is None:
            hit = set()
            for x in key:
                cx = Counter(x)
                need = self.NEAR_DUP * max(1, len(x))
                for i, d in enumerate(self.decks):
                    if sum(min(n, d.counts.get(c, 0)) for c, n in cx.items()) >= need:
                        hit.add(i)
            got = cache[key] = frozenset(hit)
        return got

    def pick(self, rng, seen_codes: list[int], exclude: set[str] | frozenset[str] = frozenset(),
             exclude_lists: list[tuple[int, ...]] = (), sizes: tuple[int, int] | None = None) -> PriorDeck:
        lw = self.log_weights(seen_codes, exclude, exclude_lists)
        m = max(lw)
        if m == -math.inf:
            raise ValueError("DeckPrior: every deck is excluded")
        ws = [math.exp(x - m) for x in lw]
        r = rng.random() * sum(ws)
        acc = 0.0
        for d, w in zip(self.decks, ws, strict=True):
            acc += w
            if r < acc:
                self.picks[d.name] += 1
                return d
        d = next(d for d, w in zip(reversed(self.decks), reversed(ws), strict=True) if w > 0)
        self.picks[d.name] += 1
        return d


class ListPrior:
    """DeckPrior's posterior over a large pool of real lists (`train_deck_guess.py --dump-knn` npz: 48k purged train
    lists, canonical codes, main + extra together), vectorised by card columns: each seen copy a list lacks costs
    log(eps), on top of a prior weight per list (`weights`, e.g. play counts, raised to `wpow`; uniform if None). A list that holds >= NEAR_DUP of an excluded list's copies (the
    true list, passed by the Determinizer) is never picked. Main and extra are split by card type (Fusion / Synchro /
    Xyz / Link go to the extra part). NOTEBOOK 2026-11-21 world-rate screen: whole real lists replay better than lists
    built card by card. `exclude` (deck names) is accepted for the DeckPrior interface; the pool has no names."""

    NEAR_DUP = DeckPrior.NEAR_DUP

    def __init__(self, lists: list[list[int]], cards, eps: float = 0.02, weights=None, wpow: float = 1.0) -> None:
        import numpy as np

        if not lists:
            raise ValueError("ListPrior: empty list pool")
        if weights is not None:
            weights = np.asarray(weights, np.float64)
            if weights.shape != (len(lists),) or not (weights > 0).all():
                raise ValueError(f"ListPrior: weights must be {len(lists)} positive numbers")
            self.log_w = wpow * np.log(weights)
        else:
            self.log_w = np.zeros(len(lists))
        if not 0.0 < eps < 1.0:
            raise ValueError(f"ListPrior: eps must be in (0, 1), got {eps}")
        xmask = GuesserPrior._xmask()
        self.cards = cards
        self.log_eps = math.log(eps)
        vocab = sorted({int(c) for d in lists for c in d})
        self.index = {c: i for i, c in enumerate(vocab)}
        self.is_x = {c: bool((getattr(cards.get(c), "type", 0) or 0) & xmask) for c in vocab}
        rows, cols, cnts, self.lists = [], [], [], []
        for r, d in enumerate(lists):
            cn = Counter(int(c) for c in d)
            for c, n in cn.items():
                rows.append(r)
                cols.append(self.index[c])
                cnts.append(n)
            self.lists.append(cn)
        rows, cols, cnts = np.asarray(rows), np.asarray(cols), np.asarray(cnts, np.float64)
        o = np.argsort(cols, kind="stable")
        self.c_row, self.c_val = rows[o], cnts[o]
        self.c_off = np.searchsorted(cols[o], np.arange(len(vocab) + 1))
        self.n = len(lists)
        self.picks: Counter = Counter()
        self.dropped: list[str] = []
        self.decks: list = []
        self._cache: dict = {}

    @classmethod
    def load(cls, path, cards, eps: float = 0.02, weighted: bool = True, wpow: float = 1.0) -> ListPrior:
        """`weighted`: use the pool's `weights` (play counts, dump_corpus_pool.py) when it has them."""
        import numpy as np

        z = np.load(path)
        flat, offs = z["codes"].tolist(), z["offsets"].tolist()
        lists = [flat[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
        w = z["weights"] if weighted and "weights" in z.files else None
        if weighted and w is None:
            raise ValueError(f"ListPrior: {path} has no weights (re-dump with dump_corpus_pool.py, or weighted=False)")
        out = cls(lists, cards, eps=eps, weights=w, wpow=wpow)
        unknown = [c for c in out.index if cards.get(c) is None]
        if unknown:
            raise ValueError(f"ListPrior: {len(unknown)} pool codes are not in the engine's card table "
                             f"(e.g. {unknown[:3]}); rebuild the pool with this card data")
        return out

    def _canon(self, c: int) -> int | None:
        if c in self.index:
            return c
        cd = self.cards.get(c)
        al = int(getattr(cd, "alias", 0) or 0) if cd is not None else 0
        return al if al in self.index else None

    def _overlap(self, cnt: Counter):
        """Per list, sum over cnt of min(n, copies in the list) (codes outside the pool overlap nothing)."""
        import numpy as np

        ov = np.zeros(self.n)
        for c, n in cnt.items():
            k = self._canon(int(c))
            if k is None:
                continue
            j = self.index[k]
            a, b = self.c_off[j], self.c_off[j + 1]
            ov[self.c_row[a:b]] += np.minimum(n, self.c_val[a:b])
        return ov

    def _cum(self, seen_codes, exclude_lists):
        import numpy as np

        seen = Counter(int(c) for c in seen_codes)
        key = (tuple(sorted(seen.items())), tuple(sorted(tuple(sorted(x)) for x in exclude_lists)))
        got = self._cache.get(key)
        if got is None:
            miss = sum(seen.values()) - self._overlap(seen)
            lw = self.log_w + miss * self.log_eps
            for x in exclude_lists:
                lw[self._overlap(Counter(x)) >= self.NEAR_DUP * max(1, len(x))] = -np.inf
            if not np.isfinite(lw).any():
                raise ValueError("ListPrior: every list is excluded")
            got = np.cumsum(np.exp(lw - lw.max()))
            if len(self._cache) > 256:
                self._cache.clear()
            self._cache[key] = got
        return got

    def pick(self, rng, seen_codes: list[int], exclude=frozenset(), exclude_lists=(),
             sizes: tuple[int, int] | None = None) -> PriorDeck:
        import numpy as np

        cum = self._cum(seen_codes, exclude_lists)
        r = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), self.n - 1)
        cn = self.lists[r]
        codes = sorted(c for c, n in cn.items() for _ in range(n))
        main = tuple(c for c in codes if not self.is_x[c])
        extra = tuple(c for c in codes if self.is_x[c])
        self.picks[f"list{r}"] += 1
        return PriorDeck(f"list{r}", main, extra, 1.0 / self.n, cn)


def fill_codes(rng, pool: list[int], n: int, fallback: list[int]) -> list[int] | None:
    """`n` codes: a shuffled draw without replacement from `pool`, padded by draws with replacement from `fallback`
    (D's own list) when the pool is short. None when n > 0 and both are empty."""
    pool = list(pool)
    rng.shuffle(pool)
    out = pool[:n]
    if len(out) < n:
        if not fallback:
            return None
        out += [fallback[rng.randrange(len(fallback))] for _ in range(n - len(out))]
    return out


class GuesserPrior:
    """The learned deck guesser (model/deck_guess.py) as an opponent prior: `pick` returns one sampled list per call,
    the seen codes plus hidden cards drawn from P(present | seen) x expected copies, main-deck cards for the main
    part and Extra Deck cards (Fusion/Synchro/Xyz/Link) for the extra part. The list sizes are public (the opponent's
    deck, hand and field counts), passed by the Determinizer as `sizes`. Predictions are cached per seen multiset.
    `exclude`/`exclude_lists` are accepted for the DeckPrior interface and ignored: the guesser generates lists rather
    than picking stored ones, so there is no stored true list to exclude (review F7; it never trains on the gauntlet
    lists it is scored on)."""

    def __init__(self, model, cards, max_copies: int = 3, temp: float = 1.0, mode: str = "ind",
                 pool: int = 16, chunk: int = 5, knn=None, mix: str = "none") -> None:
        """mode "ind": hidden cards drawn independently by P(present)^temp x copies (`sample_hidden`). mode "ar":
        autoregressive completion (draw `chunk` cards, add them to the seen set, re-predict), which keeps the drawn
        cards coherent; `pool` lists are completed per seen multiset in one batch and cached.
        `knn` (model/deck_guess.ListKnn on the model's index) with `mix` (half / cov / cov2, `mix_weight`): P and the
        copies are blended with corpus kNN, weighted by how well a real list covers the seen cards (known archetypes
        lean on kNN, decks no list explains on the embedding guesser). ind mode only."""
        from decklight.model.deck_guess import MIXES

        if mode not in ("ind", "ar"):
            raise ValueError(f"GuesserPrior mode {mode!r}: 'ind' or 'ar'")
        if mix not in MIXES:
            raise ValueError(f"GuesserPrior mix {mix!r}: one of {MIXES}")
        if (mix != "none") != (knn is not None):
            raise ValueError("GuesserPrior: mix needs knn and knn needs a mix (got mix "
                             f"{mix!r}, knn {'set' if knn is not None else 'None'})")
        if mix != "none" and mode != "ind":
            raise ValueError("GuesserPrior: the kNN mixture is implemented for mode 'ind' only")
        if knn is not None and knn.V != len(model.codes):
            raise ValueError(f"GuesserPrior: kNN table has {knn.V} cards, the guesser {len(model.codes)}")
        self.knn, self.mix = knn, mix
        self.mix_w: list[float] = []  # kNN weight per prediction (reported by the caller)
        import numpy as np

        from decklight.engine import constants as C
        from decklight.model.deck_guess import make_canon

        self.model = model.eval()
        self.cards = cards
        self.canon = make_canon(model.index, cards)
        self.codes = model.codes.cpu().numpy()
        xmask = C.TYPE_FUSION | C.TYPE_SYNCHRO | C.TYPE_XYZ | C.TYPE_LINK
        self.is_extra = np.array([bool((getattr(cards.get(int(c)), "type", 0) or 0) & xmask)
                                  for c in self.codes.tolist()])
        self.max_copies = max_copies
        self.temp = float(temp)
        self.mode, self.pool, self.chunk = mode, int(pool), int(chunk)
        self._pools: dict = {}
        self.picks: Counter = Counter()
        self.dropped: list[str] = []
        self.decks: list = []
        self._cache: dict = {}

    def _predict(self, seen: Counter, slots: int):
        key = (tuple(sorted(seen.items())), slots)
        got = self._cache.get(key)
        if got is None:
            got = self.model.predict(dict(seen), slots)
            if self.knn is not None:
                from decklight.model.deck_guess import mix_weight

                w = mix_weight(self.mix, self.knn.coverage(seen))
                pk, eck = self.knn.predict(dict(seen))
                got = ((1 - w) * got[0] + w * pk, (1 - w) * got[1] + w * eck)
                self.mix_w.append(w)
            self._cache[key] = got
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
        return got

    def pick(self, rng, seen_codes: list[int], exclude=frozenset(), exclude_lists=(),
             sizes: tuple[int, int] | None = None) -> PriorDeck:
        import numpy as np

        from decklight.model.deck_guess import sample_hidden

        if sizes is None:
            raise ValueError("GuesserPrior.pick needs sizes=(main, extra)")
        n_main, n_extra = sizes
        raw = [int(c) for c in seen_codes]
        seen = Counter(c for c in (self.canon(x) for x in raw) if c is not None)
        g = np.random.default_rng(rng.getrandbits(63))
        if self.mode == "ar":
            return self._pick_ar(g, raw, seen, n_main, n_extra)
        p, ec = self._predict(seen, n_main + n_extra)
        ex = {c for c in raw if (getattr(self.cards.get(c), "type", 0) or 0)
              & (self._xmask())}
        seen_main = [c for c in raw if c not in ex]
        seen_extra = [c for c in raw if c in ex]
        main = seen_main + sample_hidden(g, np.where(self.is_extra, 0.0, p), ec, self.codes,
                                         max(0, n_main - len(seen_main)), seen, max_copies=self.max_copies,
                                         temp=self.temp)
        extra = seen_extra + sample_hidden(g, np.where(self.is_extra, p, 0.0), ec, self.codes,
                                           max(0, n_extra - len(seen_extra)), seen, max_copies=self.max_copies,
                                           temp=self.temp)
        if len(main) > n_main or len(extra) > n_extra:  # review F8: the caller's sizes contradict its seen cards
            raise ValueError(f"GuesserPrior: seen cards exceed the public sizes (main {len(main)}>{n_main} or "
                             f"extra {len(extra)}>{n_extra})")
        self.picks["guess"] += 1
        return PriorDeck("guess", tuple(main), tuple(extra), 1.0, Counter(main + extra))

    def _pick_ar(self, g, raw: list[int], seen: Counter, n_main: int, n_extra: int) -> PriorDeck:
        ex = {c for c in raw if (getattr(self.cards.get(c), "type", 0) or 0) & self._xmask()}
        seen_main = [c for c in raw if c not in ex]
        seen_extra = [c for c in raw if c in ex]
        if len(seen_main) > n_main or len(seen_extra) > n_extra:
            raise ValueError(f"GuesserPrior: seen cards exceed the public sizes (main {len(seen_main)}>{n_main} or "
                             f"extra {len(seen_extra)}>{n_extra})")
        key = (tuple(sorted(seen.items())), n_main, n_extra)
        lists = self._pools.get(key)
        if lists is None:
            lists = self._pools[key] = self._complete(g, seen, n_main - len(seen_main), n_extra - len(seen_extra))
            if len(self._pools) > 64:
                self._pools.pop(next(iter(self._pools)))
        hm, hx = lists[int(g.integers(len(lists)))]
        main, extra = seen_main + list(hm), seen_extra + list(hx)
        self.picks["guess-ar"] += 1
        return PriorDeck("guess", tuple(main), tuple(extra), 1.0, Counter(main + extra))

    def _complete(self, g, seen: Counter, need_m: int, need_x: int) -> list[tuple[list[int], list[int]]]:
        """`pool` autoregressive completions of one opponent's hidden main / extra cards, batched."""
        import torch
        import torch.nn.functional as F

        m = self.model
        dev = m.emb.device
        B, V = self.pool, len(self.codes)
        is_x = torch.as_tensor(self.is_extra, device=dev)
        gen = torch.Generator(device=dev).manual_seed(int(g.integers(2**62)))
        seen_l = [Counter(seen) for _ in range(B)]
        out_m: list[list[int]] = [[] for _ in range(B)]
        out_x: list[list[int]] = [[] for _ in range(B)]
        with torch.no_grad():
            keys = m.keys()
            bias = m.bias(m.emb).squeeze(1)
            while any(len(out_m[b]) < need_m or len(out_x[b]) < need_x for b in range(B)):
                L = max(1, max(len(sc) for sc in seen_l))
                ids = torch.zeros(B, L, dtype=torch.long, device=dev)
                cnt = torch.zeros(B, L, dtype=torch.long, device=dev)
                left = torch.full((B, V), float(self.max_copies), device=dev)
                for b, sc in enumerate(seen_l):
                    if sc:
                        jj = torch.as_tensor([m.index[c] for c in sc], device=dev)
                        vv = torch.as_tensor(list(sc.values()), device=dev)
                        ids[b, : len(sc)], cnt[b, : len(sc)] = jj, vv
                        left[b, jj] = self.max_copies - vv.float()
                slots = torch.full((B,), len(seen) + need_m + need_x, device=dev)
                lg = m.query(ids, cnt, slots) @ keys.T + bias + m.struct_logit(ids, cnt)
                lp = F.logsigmoid(lg) * self.temp
                full_m = torch.as_tensor([len(out_m[b]) >= need_m for b in range(B)], device=dev)
                full_x = torch.as_tensor([len(out_x[b]) >= need_x for b in range(B)], device=dev)
                ban = (left <= 0) | (full_m[:, None] & ~is_x[None]) | (full_x[:, None] & is_x[None])
                lp = lp.masked_fill(ban, -1e9)
                u = torch.rand(lp.shape, generator=gen, device=dev).clamp_min(1e-12)
                pick = (lp - torch.log(-torch.log(u))).topk(self.chunk, dim=1).indices.cpu().numpy()
                for b in range(B):
                    for j in pick[b].tolist():
                        c = int(self.codes[j])
                        if self.is_extra[j]:
                            if len(out_x[b]) < need_x:
                                out_x[b].append(c)
                                seen_l[b][c] += 1
                        elif len(out_m[b]) < need_m:
                            out_m[b].append(c)
                            seen_l[b][c] += 1
        return list(zip(out_m, out_x, strict=True))

    @staticmethod
    def _xmask() -> int:
        from decklight.engine import constants as C

        return C.TYPE_FUSION | C.TYPE_SYNCHRO | C.TYPE_XYZ | C.TYPE_LINK

    @classmethod
    def load(cls, ckpt, cards, device: str = "cpu", temp: float = 1.0, mode: str = "ind", knn=None,
             mix: str = "none") -> GuesserPrior:
        """`knn`: a `train_deck_guess.py --dump-knn` pool (.npz of canonical-code lists), used with `mix`."""
        import torch

        from decklight.model.deck_guess import DeckGuesser, GuessConfig

        z = torch.load(ckpt, map_location=device, weights_only=False)
        st = z["state"]
        cfg = GuessConfig(**z["cfg"])
        freq = None
        if cfg.resid_min > 0:  # the residual mask is a saved buffer; any freq passes the constructor's check
            freq = st["resid_on"].cpu().numpy().astype(int) * cfg.resid_min
        codes = st["codes"].cpu().numpy()
        rel = None
        if cfg.struct:  # structural relations are rebuilt from the cdb (not stored in the checkpoint)
            from decklight.model.deck_guess import card_relations

            rel = card_relations(codes, cards)[:2]
        m = DeckGuesser(st["emb"].float().cpu().numpy(), codes, cfg, freq=freq, relations=rel)
        m.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in st.items()})
        kn = None
        if knn is not None:
            import numpy as np

            from decklight.model.deck_guess import ListKnn

            zk = np.load(knn)
            flat, offs = zk["codes"].tolist(), zk["offsets"].tolist()
            lists = [flat[offs[i]:offs[i + 1]] for i in range(len(offs) - 1)]
            bad = {c for d in lists for c in d if c not in m.index}
            if bad:
                raise ValueError(f"GuesserPrior: kNN pool {knn} holds {len(bad)} codes the guesser lacks "
                                 "(dumped with another embedding table?)")
            kn = ListKnn(lists, m.index, len(codes))
        return cls(m.to(device), cards, temp=temp, mode=mode, knn=kn, mix=mix)


class MixPrior:
    """Two opponent priors sharing one proposal budget: each `pick` draws from `a` with probability `share`, else from
    `b` (NOTEBOOK 2026-11-21 screen 3: the corpus pool and the guesser fail on different decisions). Same interface."""

    def __init__(self, a, b, share: float = 0.5) -> None:
        if not 0.0 < share < 1.0:
            raise ValueError(f"MixPrior: share must be in (0, 1), got {share}")
        self.a, self.b, self.share = a, b, float(share)
        self.picks: Counter = Counter()
        self.dropped: list[str] = []
        self.decks: list = []

    def pick(self, rng, seen_codes, exclude=frozenset(), exclude_lists=(), sizes=None) -> PriorDeck:
        src = self.a if rng.random() < self.share else self.b
        d = src.pick(rng, seen_codes, exclude, exclude_lists, sizes=sizes)
        self.picks["a" if src is self.a else "b"] += 1
        return d


# --- one sampler from a text spec: the single implementation behind world_rate.py --sampler and search_match.py
# --- --opp-sampler. Same syntax in both: `name:key=val,...` (e.g. the `either` screen arm of NOTEBOOK 2026-11-21).
SAMPLER_KEYS = ("prior", "guess", "temp", "knn", "mix", "mode", "lists", "weighted", "wpow", "share")


def parse_sampler(spec: str) -> tuple[str, dict]:
    """`name:key=val,...` -> (name, kwargs); raises ValueError on an unknown key, so a typo fails before a launch."""
    name, _, rest = spec.partition(":")
    try:
        kv = dict(x.split("=", 1) for x in rest.split(",") if x)
    except ValueError as e:
        raise ValueError(f"sampler spec {spec!r} is not name:key=val,...: {e}") from e
    for k in kv:
        if k not in SAMPLER_KEYS:
            raise ValueError(f"unknown sampler key {k!r} in {spec!r} (known: {', '.join(SAMPLER_KEYS)})")
    if not name:
        raise ValueError(f"sampler spec {spec!r} has no name (e.g. 'either:lists=...,guess=...')")
    return name, kv


def build_sampler(spec: str, cards):
    """The opponent prior a `name:key=val,...` spec names, or None when the spec is the true decklist.

    `lists` -> ListPrior (whole real lists; `weighted`/`wpow` as in ListPrior.load), `guess` -> GuesserPrior
    (`temp`, `mode`, `knn`+`mix`), both -> MixPrior(share), `prior` -> DeckPrior.from_dirs (`;`-separated dirs).
    `cards` is the engine's card table. The true list is excluded by the Determinizer's `exclude_lists`, not here.
    """
    _name, kv = parse_sampler(spec)
    lp = None
    if "lists" in kv:
        lp = ListPrior.load(kv["lists"], cards, weighted=kv.get("weighted", "1") == "1",
                            wpow=float(kv.get("wpow", 1.0)))
    if "guess" in kv:
        gp = GuesserPrior.load(kv["guess"], cards, temp=float(kv.get("temp", 1.0)),
                               mode=kv.get("mode", "ind"), knn=kv.get("knn") or None,
                               mix=kv.get("mix", "none"))
        if lp is not None:  # lists + guess: one proposal budget, share = the lists' part
            return MixPrior(lp, gp, share=float(kv.get("share", 0.5)))
        return gp
    if lp is not None:
        return lp
    if "prior" in kv:
        return DeckPrior.from_dirs([Path(x) for x in kv["prior"].split(";")], known=cards)
    return None  # the true decklist


def describe_sampler(spec: str, prior) -> str:
    """One job-log line: what the spec built (pool sizes make a silent mis-load visible)."""
    name, kv = parse_sampler(spec)
    if prior is None:
        return f"sampler {name}: the true decklist (no prior)"
    if isinstance(prior, MixPrior):
        a = f"{len(prior.a.decks)} decks" if isinstance(prior.a, DeckPrior) else f"{prior.a.n} lists"
        b = "GuesserPrior" if isinstance(prior.b, GuesserPrior) else type(prior.b).__name__
        return f"sampler {name}: MixPrior share {prior.share} ({a} + {b}), keys {sorted(kv)}"
    if isinstance(prior, ListPrior):
        return f"sampler {name}: ListPrior {prior.n} lists, keys {sorted(kv)}"
    if isinstance(prior, GuesserPrior):
        return f"sampler {name}: GuesserPrior temp {prior.temp}, keys {sorted(kv)}"
    return f"sampler {name}: DeckPrior {len(prior.decks)} decks, keys {sorted(kv)}"
