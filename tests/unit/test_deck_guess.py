"""Unknown-deck guesser (wsp 2026-11-21): model shapes, sampler, and the training script end to end on a tiny corpus."""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from decklight.model.deck_guess import DeckGuesser, GuessConfig, sample_hidden

ROOT = Path(__file__).resolve().parents[2]


def _toy(V=60, E=16, seed=0):
    rng = np.random.default_rng(seed)
    return np.arange(1000, 1000 + V), rng.normal(size=(V, E)).astype(np.float32)


def test_forward_shapes_and_predict():
    codes, emb = _toy()
    m = DeckGuesser(emb, codes, GuessConfig(d=16, layers=1, heads=2, hidden=32))
    ids = torch.tensor([[0, 3, 0], [5, 0, 0]])
    cnt = torch.tensor([[2, 1, 0], [1, 0, 0]])
    out = m(ids, cnt, torch.tensor([40, 40]))
    assert out.shape == (2, 60) and torch.isfinite(out).all()
    p, ec = m.predict({1000: 2, 1003: 1, 99999: 1}, 40)  # unknown codes are ignored
    assert p.shape == (60,) and ec.shape == (60,) and (ec >= 1).all() and (ec <= 3).all()
    p0, _ = m.predict({}, 40)  # nothing seen yet
    assert np.isfinite(p0).all()


def test_struct_features_follow_setcodes_and_mentions():
    """The structural term sees setcode sharing and text mentions of the seen cards, with no per-card parameters."""
    codes, emb = _toy()
    sets = np.zeros((60, 3), np.float32)
    sets[[0, 1, 2], 0] = 1  # cards 0-2 share archetype 0
    ment = np.array([[0], [7]])  # card 0 quotes card 7
    m = DeckGuesser(emb, codes, GuessConfig(d=16, layers=1, heads=2, hidden=32, struct=True), relations=(sets, ment))
    ids, cnt = torch.tensor([[0]]), torch.tensor([[2]])
    S = torch.zeros(1, 60).scatter_add_(1, ids, cnt.float()).t()
    f_set = torch.sparse.mm(m.sets_sp, torch.sparse.mm(m.sets_t, S)).t()[0]
    f_in = torch.sparse.mm(m.ment_t, S).t()[0]
    assert f_set[1] == 2 and f_set[2] == 2 and f_set[5] == 0
    assert f_in[7] == 2 and f_in[1] == 0
    out = m(ids, cnt, torch.tensor([40]))
    assert out.shape == (1, 60) and torch.isfinite(out).all()
    assert all("sets" not in k and "ment" not in k for k in m.state_dict())  # rebuilt at load, never stored
    with torch.no_grad():  # a struct MLP that reads only the mention feature moves exactly the quoted card
        for prm in m.struct_mlp.parameters():
            prm.zero_()
        m.struct_mlp[0].weight[0, 1] = 1.0
        m.struct_mlp[2].weight[0, 0] = 1.0
    d = m(ids, cnt, torch.tensor([40])) - (m.query(ids, cnt, torch.tensor([40])) @ m.keys().T
                                           + m.bias(m.emb).squeeze(1))
    assert d[0, 7] > 0.5 and float(d[0].abs().sum() - d[0, 7].abs()) < 1e-5


def test_sample_hidden_caps_copies_and_filters():
    codes = np.array([1, 2, 3, 4])
    p = np.array([0.9, 0.9, 0.0, 0.5])
    ec = np.array([3.0, 1.0, 1.0, 2.0])
    rng = np.random.default_rng(0)
    got = sample_hidden(rng, p, ec, codes, 10, seen={1: 2}, allow=lambda c: c != 4)
    cnt = Counter(got)
    assert cnt[1] <= 1 and cnt[2] <= 3 and cnt[3] == 0 and cnt[4] == 0
    assert len(got) == cnt[1] + cnt[2]  # the pool ran dry before 10


def test_train_script_end_to_end(tmp_path):
    codes, emb = _toy(V=80)
    np.savez(tmp_path / "emb.npz", codes=codes, card=emb)
    rng = np.random.default_rng(1)
    decks = []
    for a in range(12):  # 12 "archetypes", each a core of 8 cards x3 + random fill
        core = rng.choice(80, size=8, replace=False)
        for _ in range(30):
            fill = rng.choice(80, size=16).tolist()
            d = [int(codes[c]) for c in core.tolist() * 3 + fill]
            decks.append({"main": d, "extra": [], "n": 1, "arch": f"0x{a:04x}"})
    with gzip.open(tmp_path / "corpus.json.gz", "wt") as f:
        json.dump({"decks": decks}, f)
    gdir = tmp_path / "g"
    gdir.mkdir()
    (gdir / "x.ydk").write_text("#main\n" + "\n".join(str(c) for c in decks[0]["main"]) + "\n#extra\n!side\n")
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/train_deck_guess.py"),
                        "--corpus", str(tmp_path / "corpus.json.gz"), "--emb", str(tmp_path / "emb.npz"),
                        "--gauntlet", str(gdir), "--out", str(out), "--steps", "60", "--batch", "16",
                        "--eval-every", "30", "--eval-n", "8", "--d", "16", "--layers", "1", "--device", "cpu"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rows = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert {x["split"] for x in rows} == {"val", "arch", "gauntlet"}
    assert (out / "final.pt").exists() and (out / "baselines.jsonl").exists()
    assert "GATE guess t " in r.stdout and (out / "temps.jsonl").exists()  # temperature eval after training
    out2 = tmp_path / "ev"
    r2 = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/train_deck_guess.py"),
                         "--corpus", str(tmp_path / "corpus.json.gz"), "--emb", str(tmp_path / "emb.npz"),
                         "--gauntlet", str(gdir), "--out", str(out2), "--eval-n", "8", "--device", "cpu",
                         "--eval-only", str(out / "final.pt")], capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0, r2.stdout[-2000:] + r2.stderr[-2000:]
    assert "GATE mix0.5 t " in r2.stdout and not (out2 / "metrics.jsonl").exists()
    temps = [json.loads(x) for x in (out2 / "temps.jsonl").read_text().splitlines()]
    assert {x["model"] for x in temps} == {"guess", "knn", "mix0.5"} and len({x["temp"] for x in temps}) == 7
    assert "GATE-FILL guess-ar t " in r2.stdout and "FILL knn-list t 1.0" in r2.stdout
    assert "GATE-FILL mixcov t " in r2.stdout
    r3 = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/train_deck_guess.py"),
                         "--corpus", str(tmp_path / "corpus.json.gz"), "--emb", str(tmp_path / "emb.npz"),
                         "--gauntlet", str(gdir), "--out", str(tmp_path / "k"), "--dump-knn", str(tmp_path / "k.npz")],
                        capture_output=True, text=True, timeout=300)
    assert r3.returncode == 0, r3.stdout[-2000:] + r3.stderr[-2000:]
    zk = np.load(tmp_path / "k.npz")
    assert len(zk["offsets"]) > 100 and zk["offsets"][-1] == len(zk["codes"])


def test_list_knn_coverage_and_hidden_copies():
    from decklight.model.deck_guess import ListKnn, mix_weight

    index = {c: i for i, c in enumerate(range(10, 20))}
    knn = ListKnn([[10, 10, 11, 12], [13, 14, 15, 15, 15]], index, 10)
    assert knn.coverage({10: 2, 11: 1}) == 1.0 and abs(knn.coverage({10: 1, 13: 1, 19: 2}) - 0.25) < 1e-9
    p, ec = knn.predict({10: 2, 11: 1})
    assert p[index[10]] < 1e-6 and p[index[11]] < 1e-6  # every copy the neighbour holds is already seen
    assert p[index[12]] > 0.9 and p[index[19]] < 0.05
    p, ec = knn.predict({15: 1})
    assert p[index[15]] > 0.9 and abs(ec[index[15]] - 2.0) < 0.05  # two more copies hidden
    assert mix_weight("cov2", 0.5) == 0.25 and mix_weight("none", 1.0) == 0.0


EMB = ROOT / "data" / "cards" / "emb" / "qwen3-0.6b-d512.npz"


def test_guesser_prior_feeds_public_replay_worlds(tmp_path):
    """An (untrained) guesser as the Determinizer's opponent prior: worlds replay and keep the public list sizes."""
    import random

    import pytest

    if not EMB.exists() or not (ROOT / "decks/gauntlet").exists():
        pytest.skip("needs data/cards/emb and decks/gauntlet")
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.model.deck_guess import load_card_embeddings
    from decklight.search.deck_prior import GuesserPrior
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice

    codes, emb = load_card_embeddings(EMB)
    m = DeckGuesser(emb, codes, GuessConfig(d=16, layers=1, heads=2, hidden=32))
    torch.save({"state": m.state_dict(), "cfg": m.config_dict(), "step": 0}, tmp_path / "g.pt")
    eng = Engine()
    prior = GuesserPrior.load(tmp_path / "g.pt", eng.cards)
    g = ROOT / "decks/gauntlet"
    cfg = DuelConfig(load_ydk(g / "Labrynth.ydk"), load_ydk(g / "Pachycephalo.ydk"), seed=9000)
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(0)
    tr.update(env)
    prefix, keys = [], []
    while obs is not None and not (int(env.player) == 0 and int(obs["global"][2]) >= 2) and len(prefix) < 400:
        keys.append(key_rank_of_choice(obs, 0))
        prefix.append(0)
        obs = env.step(0)
        tr.update(env)
    det = Determinizer(eng, cfg, True, 0, prefix, tr.seen, obs, random.Random(1), prefix_keys=keys, tries=32,
                       opp_prior=prior, public_replay=True)
    worlds = [w for w in (det.sample() for _ in range(3)) if w is not None]
    assert worlds, det.reasons
    for w, _ in worlds:
        assert len(w.deck1.main) == len(cfg.main_of(1)) and len(w.deck1.extra) <= len(cfg.deck1.extra)
    assert prior.picks["guess"] >= len(worlds)


def test_guesser_prior_knn_mixture(tmp_path):
    """mix cov2: a seen set a pool list covers fully leans on that list; the kNN table must match the guesser's."""
    import random

    import pytest

    if not EMB.exists():
        pytest.skip("needs data/cards/emb")
    from decklight.engine.duel import Engine
    from decklight.model.deck_guess import load_card_embeddings
    from decklight.search.deck_prior import GuesserPrior

    codes, emb = load_card_embeddings(EMB)
    m = DeckGuesser(emb, codes, GuessConfig(d=16, layers=1, heads=2, hidden=32))
    torch.save({"state": m.state_dict(), "cfg": m.config_dict(), "step": 0}, tmp_path / "g.pt")
    eng = Engine()
    base = GuesserPrior.load(tmp_path / "g.pt", eng.cards)
    main_c = [int(c) for c in codes.tolist() if not base.is_extra[base.model.index[int(c)]]][:60]
    lists = [main_c[:20] * 2, main_c[20:60]]
    flat = [c for d in lists for c in d]
    np.savez(tmp_path / "k.npz", codes=np.array(flat), offsets=np.array([0, 40, 80]))
    prior = GuesserPrior.load(tmp_path / "g.pt", eng.cards, temp=3.0, knn=tmp_path / "k.npz", mix="cov2")
    rng = random.Random(0)
    d = prior.pick(rng, main_c[:5], sizes=(40, 0))
    share = sum(c in set(main_c[:20]) for c in d.main) / len(d.main)
    assert prior.mix_w == [1.0] and share >= 0.9, share  # full coverage: worlds come from list 0
    with pytest.raises(ValueError, match="mix needs knn"):
        GuesserPrior.load(tmp_path / "g.pt", eng.cards, mix="cov")
    np.savez(tmp_path / "bad.npz", codes=np.array([-5] * 40), offsets=np.array([0, 40]))
    with pytest.raises(ValueError, match="codes the guesser lacks"):
        GuesserPrior.load(tmp_path / "g.pt", eng.cards, knn=tmp_path / "bad.npz", mix="cov")


def test_guesser_prior_autoregressive_lists(tmp_path):
    """mode "ar": public sizes, main/extra separation, copy caps, seen cards kept, pooled completions reused."""
    import random

    import pytest

    if not EMB.exists():
        pytest.skip("needs data/cards/emb")
    from decklight.engine.duel import Engine
    from decklight.model.deck_guess import load_card_embeddings
    from decklight.search.deck_prior import GuesserPrior

    codes, emb = load_card_embeddings(EMB)
    m = DeckGuesser(emb, codes, GuessConfig(d=16, layers=1, heads=2, hidden=32))
    torch.save({"state": m.state_dict(), "cfg": m.config_dict(), "step": 0}, tmp_path / "g.pt")
    eng = Engine()
    prior = GuesserPrior.load(tmp_path / "g.pt", eng.cards, temp=2.0, mode="ar")
    prior.pool = 4
    main_c = [int(c) for c in codes.tolist() if not prior.is_extra[prior.model.index[int(c)]]][:3]
    seen = [main_c[0]] * 3 + [main_c[1]]
    rng = random.Random(0)
    for _ in range(6):
        d = prior.pick(rng, seen, sizes=(40, 15))
        assert len(d.main) == 40 and len(d.extra) == 15
        cnt = Counter(d.main + d.extra)
        assert max(cnt.values()) <= 3 and cnt[main_c[0]] == 3 and cnt[main_c[1]] >= 1
        assert not any(prior.is_extra[prior.model.index[c]] for c in d.main if c in prior.model.index)
        assert all(prior.is_extra[prior.model.index[c]] for c in d.extra)
    assert len(prior._pools) == 1 and prior.picks["guess-ar"] == 6
