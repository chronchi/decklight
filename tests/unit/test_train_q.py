"""scripts/eval/wsp/train_q.py: replay logged games to searched decisions and fit the q_head (tiny policy, real engine)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
EMB = ROOT / "data" / "cards" / "emb" / "qwen3-0.6b-d512.npz"
G = ROOT / "decks" / "gauntlet"


def _games(d: Path, n_games: int = 8) -> None:
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine

    eng = Engine()
    rng = np.random.default_rng(0)
    pairs = [("Labrynth", "Pachycephalo"), ("Pachycephalo", "Labrynth")]
    with open(d / "games-0.jsonl", "w") as f:
        for gi in range(n_games):
            names = pairs[gi % 2]
            seed = 9000 + gi
            env = CppEnv(eng, DuelConfig(load_ydk(G / f"{names[0]}.ydk"), load_ydk(G / f"{names[1]}.ydk"), seed=seed),
                         True)
            obs = env.reset()
            choices, search = [], []
            while obs is not None and len(choices) < 150:
                legal = np.flatnonzero(obs["action_mask"])
                if int(env.player) == 0 and len(legal) >= 2 and len(search) < 6:
                    c = [int(x) for x in legal[:3]]
                    sc = [float(x) for x in rng.uniform(-1, 1, len(c))]
                    search.append({"k": len(choices), "cands": c, "scores": sc, "chosen": c[int(np.argmax(sc))],
                                   "played": c[0], "scores_all": {"value@h1": sc},
                                   "ho": {"gap": float(rng.uniform(-0.2, 0.2)), "se": 0.05}})
                choices.append(int(legal[0]))
                obs = env.step(int(legal[0]))
            f.write(json.dumps({"seed": seed, "decks": list(names), "s_seat": 0, "game_idx": gi, "choices": choices,
                                "search": search}) + "\n")


def _ckpt(d: Path) -> Path:
    from decklight.model.policy_v3 import make_policy

    a = {"d": 16, "layers": 1, "heads": 2, "observable_history": True}
    net = make_policy(EMB, a)
    (d / "pol").mkdir()
    torch.save(net.state_dict(), d / "pol" / "best.pt")
    (d / "pol" / "metrics.jsonl").write_text(json.dumps({"args": a}) + "\n")
    return d / "pol" / "best.pt"


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/train_q.py"), *args], capture_output=True,
                          text=True, timeout=600, check=False)


def test_train_q_end_to_end_and_desync(tmp_path):
    if not EMB.exists() or not G.exists():
        pytest.skip("needs data/cards/emb and decks/gauntlet")
    gdir = tmp_path / "g"
    gdir.mkdir()
    _games(gdir)
    ck = _ckpt(tmp_path)
    base = ["--ckpt", str(ck), "--emb", str(EMB), "--deck-dir", str(G), "--steps", "40", "--eval-every", "20",
            "--batch", "8", "--workers", "2", "--device", "cpu", "--val-frac", "0.25"]
    r = _run(["--games", f"a={gdir}", "--out", str(tmp_path / "q"), *base])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "TEST " in r.stdout and "replay 8/8" in r.stdout
    z = torch.load(tmp_path / "q" / "q_head.pt", weights_only=False)
    assert z["trunk_sha256"] and set(z["q_head"]) and z["step"] > 0
    rows = [json.loads(x) for x in (tmp_path / "q" / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["split"] == "test" and 0.0 <= rows[-1]["rank_acc"] <= 1.0
    # step 0: q_head is zero at its output, so no override at any margin and recover is 0
    assert rows[1]["step"] == 0 and rows[1]["override@0.0"] == 0.0 and abs(rows[1]["recover@0.0"]) < 1e-9
    # unfrozen Q copy on resolved decisions only: trains, saves the whole Q net, reports z2_ metrics
    r3 = _run(["--games", f"a={gdir}", "--out", str(tmp_path / "q3"), *base, "--unfreeze", "1", "--min-z", "1"])
    assert r3.returncode == 0, r3.stdout[-3000:] + r3.stderr[-3000:]
    assert "unfreeze 1" in r3.stdout and "z2_recover@0.05" in r3.stdout
    assert "q_net" in torch.load(tmp_path / "q3" / "q_head.pt", weights_only=False)
    r4 = _run(["--games", f"a={gdir}", "--out", str(tmp_path / "q4"), *base, "--min-z", "99"])
    assert r4.returncode == 2 and "train 0" in r4.stdout
    # desync: a logged choice changed before a searched decision -> exit 2
    recs = [json.loads(x) for x in (gdir / "games-0.jsonl").read_text().splitlines()]
    k0 = recs[0]["search"][-1]["k"]
    recs[0]["choices"] = recs[0]["choices"][: k0 // 2]
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "games-0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    r2 = _run(["--games", f"a={bad}", "--out", str(tmp_path / "q2"), *base])
    assert r2.returncode == 2 and "ALERT train_q" in r2.stdout, r2.stdout[-2000:]


def test_train_q_illegal_candidate_alerts(tmp_path):
    if not EMB.exists() or not G.exists():
        pytest.skip("needs data/cards/emb and decks/gauntlet")
    gdir = tmp_path / "g"
    gdir.mkdir()
    _games(gdir, n_games=4)
    recs = [json.loads(x) for x in (gdir / "games-0.jsonl").read_text().splitlines()]
    recs[0]["search"][0]["cands"][1] = 63  # option slot 63 is never legal this early
    (gdir / "games-0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs))
    ck = _ckpt(tmp_path)
    r = _run(["--games", f"a={gdir}", "--out", str(tmp_path / "q"), "--ckpt", str(ck), "--emb", str(EMB),
              "--deck-dir", str(G), "--steps", "5", "--workers", "1", "--device", "cpu"])
    assert r.returncode == 2 and "illegal" in r.stdout, r.stdout[-2000:]
