"""MyCard's deck RNG: `std::seed_seq` + `std::mt19937` + `mtrandom::shuffle_vector` (ocgcore/mtrandom.h, v2).

The room server shuffles each submitted main deck with `mtrandom rnd(seed_sequence, 8)`, deck 0 then deck 1 on the
same stream (single_duel.cpp TPResult). The permutation depends only on the seeds and the deck lengths, so the
order a client must submit to reach a recorded post-shuffle deck is the inverse permutation of the recorded one.
"""

from __future__ import annotations

import random

_M32 = 0xFFFFFFFF
_N = 624


def seed_seq_generate(seeds: list[int], n: int = _N) -> list[int]:
    """`std::seed_seq::generate` (C++ [rand.util.seedseq]) for n outputs."""
    s = len(seeds)
    t = 11 if n >= 623 else 7 if n >= 68 else 5 if n >= 39 else 3 if n >= 7 else (n - 1) // 2
    p, q = (n - t) // 2, (n - t) // 2 + t
    b = [0x8B8B8B8B] * n
    m = max(s + 1, n)
    for k in range(m):
        r1 = (1664525 * _t(b[k % n] ^ b[(k + p) % n] ^ b[(k - 1) % n])) & _M32
        r2 = (r1 + (s if k == 0 else (k % n) + seeds[k - 1] if k <= s else k % n)) & _M32
        b[(k + p) % n] = (b[(k + p) % n] + r1) & _M32
        b[(k + q) % n] = (b[(k + q) % n] + r2) & _M32
        b[k % n] = r2
    for k in range(m, m + n):
        r3 = (1566083941 * _t((b[k % n] + b[(k + p) % n] + b[(k - 1) % n]) & _M32)) & _M32
        r4 = (r3 - (k % n)) & _M32
        b[(k + p) % n] ^= r3
        b[(k + q) % n] ^= r4
        b[k % n] = r4
    return b


def _t(x: int) -> int:
    return x ^ (x >> 27)


class MtRandom:
    """`std::mt19937(seed_seq(seeds))`; the state words are the seed_seq output (C++ [rand.eng.mers] seed(q))."""

    def __init__(self, seeds: list[int]):
        state = seed_seq_generate([int(x) & _M32 for x in seeds])
        # [rand.eng.mers]: if the top bit of x0 and all other words are zero, x0 = 2^31; never the case here
        self._r = random.Random()
        self._r.setstate((3, tuple(state) + (_N,), None))

    def rand(self) -> int:
        return self._r.getrandbits(32)

    def integer_v2(self, lo: int, hi: int) -> int:
        rng = hi - lo + 1
        bound = (-rng & _M32) % rng
        x = self.rand()
        while x < bound:
            x = self.rand()
        return lo + x % rng

    def shuffle(self, v: list) -> list:
        v = list(v)
        for i in range(len(v) - 1):
            r = self.integer_v2(i, len(v) - 1)
            v[i], v[r] = v[r], v[i]
        return v


def server_shuffle(seeds: list[int], main0: list, main1: list) -> tuple[list, list]:
    """The two shuffled main decks, as `TPResult` produces them (deck 0 first, one stream)."""
    rnd = MtRandom(seeds)
    return rnd.shuffle(main0), rnd.shuffle(main1)


def submit_order(seeds: list[int], shuffled0: list, shuffled1: list) -> tuple[list, list]:
    """The main-deck orders to submit so that the server's shuffle yields `shuffled0`/`shuffled1`."""
    p0, p1 = server_shuffle(seeds, list(range(len(shuffled0))), list(range(len(shuffled1))))
    out0, out1 = [None] * len(shuffled0), [None] * len(shuffled1)
    for pos, src in enumerate(p0):
        out0[src] = shuffled0[pos]
    for pos, src in enumerate(p1):
        out1[src] = shuffled1[pos]
    return out0, out1
