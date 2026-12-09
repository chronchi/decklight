"""`decklight.mycard.mtrandom` against MyCard's C++ `mtrandom` (ocgcore c87afdda, `shuffle_vector` v2)."""

from decklight.mycard.mtrandom import server_shuffle, submit_order

SEEDS = [0x12345678, 0x9ABCDEF0, 1, 2, 0xFFFFFFFF, 0, 42, 0xDEADBEEF]
# g++ -std=c++17: std::seed_seq q(SEEDS); mtrandom rnd(q); rnd.shuffle_vector(iota 40); rnd.shuffle_vector(iota 15)
CPP_40 = [25, 37, 2, 17, 4, 35, 31, 10, 23, 39, 24, 27, 29, 20, 1, 21, 13, 5, 30, 15, 28, 22, 26, 36, 19, 34, 6, 12, 8,
          11, 32, 0, 33, 3, 7, 18, 9, 14, 38, 16]  # fmt: skip
CPP_15 = [1, 8, 11, 10, 4, 6, 3, 9, 13, 2, 12, 14, 7, 0, 5]


def test_server_shuffle_matches_cpp():
    assert server_shuffle(SEEDS, list(range(40)), list(range(15))) == (CPP_40, CPP_15)


def test_submit_order_inverts_the_shuffle():
    want0, want1 = [f"a{i}" for i in range(40)], [f"b{i}" for i in range(15)]
    sub0, sub1 = submit_order(SEEDS, want0, want1)
    assert server_shuffle(SEEDS, sub0, sub1) == (want0, want1)
