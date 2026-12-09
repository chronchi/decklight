"""scripts/eval/wsp/belief/world_rate.py: per-sampler world replayability at the searcher's decisions (real engine)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "decks" / "gauntlet"


def test_world_rate_true_list(tmp_path):
    if not G.exists():
        pytest.skip("needs decks/gauntlet")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_train_q import _games

    gdir = tmp_path / "g"
    gdir.mkdir()
    _games(gdir, n_games=2)
    out = tmp_path / "wr.jsonl"
    r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/world_rate.py"), "--games", str(gdir),
                        "--n", "2", "--per-game", "1", "--workers", "1", "--samples", "2", "--tries", "8",
                        "--sampler", "true:", "--out", str(out)], capture_output=True, text=True, timeout=300,
                       check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows and all(x["sampler"] == "true" and x["proposals"] > 0 for x in rows)
    assert all(x["fill"] == 1.0 for x in rows if x["fill"] is not None)  # the true list fills every slot correctly
    assert "RATE true" in r.stdout
    bad = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/eval/wsp/belief/world_rate.py"), "--games", str(gdir),
                          "--sampler", "x:nope=1", "--out", str(out)], capture_output=True, text=True, timeout=60,
                         check=False)
    assert bad.returncode != 0 and "unknown sampler key" in bad.stderr + bad.stdout
