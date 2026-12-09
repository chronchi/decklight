"""Concession model v2: labels, and train_concession.py end to end on tiny synthetic (decider, waiting) shards."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from decklight.model.concession import HEADS, concession_labels

ROOT = Path(__file__).parents[2]


def test_labels_horizons_and_sides():
    # one surrender game, K = 8 decisions over turns 1-2 (last turn 2); seat 1 lost (conceded); rows: (decider, waiting)
    k = np.repeat(np.arange(8), 2)
    seat = np.array([[0, 1] if i < 4 else [1, 0] for i in range(8)]).ravel()
    meta = {"k": k, "K": np.full(16, 8), "turn": np.where(k < 4, 1, 2), "last_turn": np.full(16, 2),
            "z": np.where(seat == 1, -1.0, 1.0), "src": np.array(["surrender"] * 16)}  # fmt: skip
    y = concession_labels(meta, now=3)
    assert y.shape == (16, 6) and y.dtype == np.float32
    loser, winner = seat == 1, seat == 0
    h = {n: y[:, i].astype(bool) for i, n in enumerate(HEADS)}
    assert (h["self_ever"] == loser).all() and (h["other_ever"] == winner).all()
    assert (h["self_turn"] == (loser & (k >= 4))).all() and (h["other_turn"] == (winner & (k >= 4))).all()
    assert (h["self_now"] == (loser & (k >= 5))).all() and (h["other_now"] == (winner & (k >= 5))).all()
    lp0 = meta | {"src": np.array(["lp0"] * 16)}
    assert concession_labels(lp0).sum() == 0


def _shard(path: Path, games: list[int], rng) -> None:
    """(decider, waiting) row pairs with the concession shard keys; game g has 2 turns of 4 decisions."""
    rows = []
    for g in games:
        lost = g % 2
        for k in range(8):
            dec = k // 4
            for role, seat in enumerate((dec, 1 - dec)):
                rows.append((g, k, role, seat, 1 if k < 4 else 2, -1.0 if seat == lost else 1.0))
    n = len(rows)
    obs = {"cards": rng.integers(0, 3, size=(n, 160, 21)).astype(np.int32), "card_mask": np.zeros((n, 160), bool),
           "global": rng.integers(0, 3, size=(n, 24)).astype(np.int32), "chain": np.zeros((n, 16, 5), np.int32),
           "chain_mask": np.zeros((n, 16), bool), "history": rng.integers(0, 3, size=(n, 32, 13)).astype(np.int32),
           "history_mask": np.zeros((n, 32), bool)}  # fmt: skip
    obs["cards"][..., 0] = rng.integers(1, 50, size=(n, 160))
    obs["card_mask"][:, :5] = True
    obs["history_mask"][:, :3] = True
    col = lambda i, dt: np.array([r[i] for r in rows], dtype=dt)
    np.savez_compressed(path, **obs, game=col(0, np.int32), k=col(1, np.int32), role=col(2, np.int8),
                        seat=col(3, np.int8), turn=col(4, np.int32), z=col(5, np.float32), K=np.full(n, 8, np.int32),
                        last_turn=np.full(n, 2, np.int32),
                        src=np.array(["surrender" if g % 3 else "lp0" for g, *_ in rows]))  # fmt: skip


def test_train_concession_end_to_end(tmp_path):
    import torch

    from decklight.model.concession import concession_logits, load_concession
    from decklight.model.policy import PolicyNet

    rng = np.random.default_rng(0)
    n, d = 50, 8
    emb = tmp_path / "emb.npz"
    np.savez(emb, codes=np.arange(1, n + 1), card=rng.normal(size=(n, d)).astype(np.float32),
             effects=rng.normal(size=(n, 2, d)).astype(np.float32), n_effects=np.ones(n, dtype=np.int64))  # fmt: skip
    (tmp_path / "train").mkdir()
    (tmp_path / "held").mkdir()
    for u in range(3):
        _shard(tmp_path / "train" / f"t{u:04d}.npz", list(range(1 + 40 * u, 41 + 40 * u)), rng)
    _shard(tmp_path / "held" / "h0000.npz", list(range(1000, 1012)), rng)
    init = tmp_path / "init"
    init.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    net = PolicyNet(dict(np.load(emb)), d=32, layers=1, heads=2, value=True)
    torch.save(net.state_dict(), init / "best.pt")
    (init / "metrics.jsonl").write_text(json.dumps({"args": {"d": 32, "layers": 1, "heads": 2}}) + "\n")

    spec = importlib.util.spec_from_file_location(
        "train_concession", ROOT / "scripts/train/train_concession.py"
    )
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)
    out = tmp_path / "conc"
    old = sys.argv
    sys.argv = ["train_concession", "--shards", str(tmp_path / "train"), "--heldout", str(tmp_path / "held"),
                "--emb", str(emb), "--init", str(init / "best.pt"), "--out", str(out), "--batch", "16",
                "--device", "cpu", "--workers", "0", "--buffer", "2", "--val-units", "3", "--lr-units", "3",
                "--evals", "2", "--curves", "3"]  # fmt: skip
    try:
        assert tc.main() == 0
    finally:
        sys.argv = old
    recs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert recs[0]["args"]["concession"] == 2 and "value_lr" in recs[0]["baselines"]["heldout"]
    evals = [r for r in recs if "step" in r]
    assert evals and "best_step" in recs[-1]
    for h in HEADS:
        m = evals[-1]["heldout"][h]
        assert (
            m["n"] > 0
            and np.isfinite(m["brier"])
            and 0 <= m["ece"] <= 1
            and set(m["brier_role"]) == {"decider", "waiting"}
        )
    assert np.isfinite(evals[-1]["heldout"]["auc_self_now"])
    cv = json.loads((out / "curves.json").read_text())
    assert cv and all(len(g["steps"]) == 8 and {"seat0", "seat1"} <= set(g["steps"][0]) for g in cv)
    m = load_concession(out / "best.pt", emb, recs[0]["args"], torch.device("cpu"))
    p = dict(np.load(tmp_path / "held" / "h0000.npz"))
    with torch.no_grad():
        lo = concession_logits(m, {k: torch.from_numpy(p[k][:4]) for k in tc.ENC})
    assert lo.shape == (4, 6) and torch.isfinite(lo).all()


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bot_check_passes_a_real_signal_and_fails_noise(tmp_path):
    import gzip

    cbc = _load("cbc", "scripts/eval/audit/concession_bot_check.py")
    rng = np.random.default_rng(0)

    def write(path, signal):
        with gzip.open(path, "wt") as f:
            for _ in range(300):
                winner = int(rng.integers(2))
                dec = []
                for k in range(20):
                    seat = int(rng.integers(2))
                    edge = (1.0 if seat == winner else -1.0) * k / 20
                    x = float(1 / (1 + np.exp(-(4 * edge * signal + rng.normal()))))
                    dec.append([seat, 1 + k // 10, 0, 0, 0, 0, 0, [8000, 8000], [], round(float(rng.normal()), 3),
                                [0.0, 1 - x, 0.0, 0.0, x, 0.0]])  # fmt: skip
                f.write(json.dumps({"arm": "a", "winner": winner, "decisions": dec}) + "\n")

    write(tmp_path / "good.jsonl.gz", 1.0)
    out, safe = cbc.check(cbc.load([tmp_path / "good.jsonl.gz"]))
    assert safe and out["pass"]["G3"] and out["games"] == 300 and out["auc"]["x"] > 0.7
    old = sys.argv
    sys.argv = ["cbc", str(tmp_path / "good.jsonl.gz")]
    try:
        assert cbc.main() == 0  # the printed report (numpy bools broke json.dumps on the first real run)
    finally:
        sys.argv = old
    write(tmp_path / "noise.jsonl.gz", 0.0)
    out, safe = cbc.check(cbc.load([tmp_path / "noise.jsonl.gz"]))
    assert not safe and not out["pass"]["G3"]
