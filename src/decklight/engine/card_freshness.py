"""Is our card data (BabelCDB card stats, CardScripts Lua) the one ProjectIgnis serves? (user 2026-11-20: "how can we
make sure we always have the most updated database? Shouldn't we check before any game?")

The EDOPro servers our bots play on run ProjectIgnis' latest BabelCDB and CardScripts; both are submodules here. Five
recorded games could not be replayed on 2026-11-20 because their players used prerelease cards newer than our
submodules. `check()` compares each submodule's checked-out commit with its upstream branch head
(`git ls-remote`, a few seconds); `update()` fast-forwards both (shallow fetch + checkout of the upstream head).
vast boxes get the laptop's working tree (infra/vast.py ships the submodules), so a current laptop means current boxes.

    uv run python scripts/data/cards_fresh.py            # exit 2 + the action when behind
    uv run python scripts/data/cards_fresh.py --update   # then commit the submodule pointers
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPOS = {"BabelCDB": "third_party/BabelCDB", "CardScripts": "third_party/CardScripts"}
BRANCH = "master"
ACTION = "update with `uv run python scripts/data/cards_fresh.py --update` (then commit third_party/BabelCDB and CardScripts)"


@dataclass
class RepoState:
    name: str
    local: str  # checked-out commit
    local_date: str
    upstream: str | None  # upstream branch head; None when it could not be read
    error: str = ""

    @property
    def current(self) -> bool:
        return self.upstream is not None and self.local == self.upstream


def _git(path: Path, *args: str, timeout: int = 30) -> str:
    out = subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, timeout=timeout, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} in {path}: {out.stderr.strip() or out.stdout.strip()}")
    return out.stdout.strip()


def state(name: str, timeout: int = 20) -> RepoState:
    path = ROOT / REPOS[name]
    local = _git(path, "rev-parse", "HEAD")
    date = _git(path, "log", "-1", "--format=%ci")
    try:
        url = _git(path, "remote", "get-url", "origin")
        line = _git(path, "ls-remote", url, f"refs/heads/{BRANCH}", timeout=timeout)
        return RepoState(
            name, local, date, line.split()[0] if line else None, "" if line else "no upstream branch"
        )
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        return RepoState(name, local, date, None, str(e)[:200])


def check(timeout: int = 20) -> list[str]:
    """One line per problem, each ending in what to do; empty when both repos match upstream."""
    out = []
    for name in REPOS:
        s = state(name, timeout)
        if s.upstream is None:
            out.append(
                f"{name}: cannot read upstream ({s.error}); check the network, then rerun scripts/data/cards_fresh.py"
            )
        elif not s.current:
            out.append(f"{name} is behind ProjectIgnis (ours {s.local[:8]} from {s.local_date}, upstream "
                       f"{s.upstream[:8]}): {ACTION}")  # fmt: skip
    return out


def update(timeout: int = 300) -> list[str]:
    """Check out each repo's upstream head; one line per repo saying what changed."""
    out = []
    for name, rel in REPOS.items():
        path = ROOT / rel
        before = _git(path, "rev-parse", "HEAD")
        _git(path, "fetch", "--depth", "1", "origin", BRANCH, timeout=timeout)
        _git(path, "checkout", "-q", "FETCH_HEAD")
        after = _git(path, "rev-parse", "HEAD")
        date = _git(path, "log", "-1", "--format=%ci")
        out.append(
            f"{name}: {before[:8]} -> {after[:8]} ({date})"
            if before != after
            else f"{name}: already {after[:8]}"
        )
    return out
