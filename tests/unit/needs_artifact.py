"""Guard for tests that check a `runs/` or `data/` artifact which is not in git.

Those tests carry `pytest.mark.artifact` and are deselected by the default `-m "not artifact"`
(pyproject.toml): the artifact is a measurement of a past job, not code, so it must not decide
whether the suite is green. Run them with `-m artifact` after restoring the artifact; when it is
missing the failure says exactly which command restores it (never a silent skip).

Usage:

    from needs_artifact import require_artifact

    require_artifact(CARD_TEST, "the internal archive tool: pull runs/ft-curve-20261022-1928",
                     what="the card-test records")
"""

from __future__ import annotations

from pathlib import Path

import pytest


def require_artifact(path: str | Path, restore: str, what: str = "the artifact") -> None:
    p = Path(path)
    if p.exists():
        return
    pytest.fail(
        f"{what} is missing: {p} is not in git (it was archived to cold storage).\n"
        f"Restore it with:\n    {restore}\n"
        f"then run these tests with: uv run pytest tests/unit -m artifact",
        pytrace=False,
    )
