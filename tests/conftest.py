import os
import re
import sys
from pathlib import Path

import pytest

# The value YGO_CORE had when this conftest was imported: test modules that need the Rust core set
# it only around the import that binds that core, then restore it (a leaked value would select the
# Rust core in every later test of the same xdist worker and in every subprocess it spawns).
_YGO_CORE_AT_IMPORT = os.environ.get("YGO_CORE")
_TESTS_DIR = Path(__file__).resolve().parent

# Under pytest-xdist each worker gets one intra-op thread: 4 workers x 4 torch/OpenMP threads on the laptop's 4 cores
# spun against each other and turned a 3 s collector test into 203 s (NOTEBOOK 2026-11-01, test budget). Set before
# torch is imported, so test subprocesses inherit it too.
if os.environ.get("PYTEST_XDIST_WORKER"):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

from decklight.engine.resources import CORE_LIB

FIXTURES = Path(__file__).parent / "fixtures"

# The Rust core bakes in the `third_party/BabelCDB` path of the checkout it was built in
# (`rust/ocgshim` cdb_dir: $CARGO_MANIFEST_DIR/../../third_party/BabelCDB). A core built in another
# checkout (a worktree) therefore loads no card DB and every Rust-core test fails with "card N is not
# in the card DB". Point it at this checkout's data: for a core built here that is the same path, and
# the override is the shim's documented knob (`YGO_RS_CDB_DIR`). A core that cannot load a DB at all
# still fails loudly.
os.environ.setdefault("YGO_RS_CDB_DIR", str(Path(__file__).resolve().parents[1] / "third_party" / "BabelCDB"))


def pytest_configure(config):
    if os.environ.get("PYTEST_XDIST_WORKER"):
        import torch

        torch.set_num_threads(1)


def pytest_collection_modifyitems(config, items):
    """Tier marker = top-level test folder (unit / engine / gpu)."""
    for item in items:
        tier = Path(item.fspath).relative_to(Path(__file__).parent).parts[0]
        item.add_marker(getattr(pytest.mark, tier))


def pytest_collection_finish(session):
    """Fail the session if an imported test module left YGO_CORE changed.

    Module-level `os.environ["YGO_CORE"] = "rust"` is import-time state: under xdist every worker
    imports every test module at collection, so a value left behind selects the Rust core for every
    later test and every subprocess that worker starts. The modules that need the Rust binding set it
    only around their import and restore it; this names the module that did not.
    """
    now = os.environ.get("YGO_CORE")
    if now == _YGO_CORE_AT_IMPORT:
        return
    suspects = []
    assign = re.compile(r"os\.environ\s*\[\s*[\"']YGO_CORE[\"']\s*\]\s*=")
    for name, mod in sorted(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if not path:
            continue
        p = Path(path).resolve()
        if _TESTS_DIR not in p.parents or p.suffix != ".py" or p.name == "conftest.py":
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        if assign.search(text):
            suspects.append(f"{name} ({p.relative_to(_TESTS_DIR)})")
    if not suspects:
        # A shell export before pytest is the baseline (no change), so a changed value must have come
        # from a module; if none names it, still fail rather than guess.
        suspects = ["an imported module (no test file mentions YGO_CORE)"]
    pytest.exit(
        f"YGO_CORE leaked at collection: it was {_YGO_CORE_AT_IMPORT!r} when tests/conftest.py was "
        f"imported and is {now!r} now. Set it only around the import that binds the core, then "
        f"restore it. Suspects: {', '.join(suspects)}",
        returncode=3,
    )


@pytest.fixture(scope="session")
def engine():
    if not CORE_LIB.exists():
        pytest.skip("core not built: run scripts/dev/build_core.sh")
    from decklight.engine.duel import Engine

    return Engine()


@pytest.fixture(scope="session")
def decks():
    from decklight.decks import load_ydk

    return {p.stem: load_ydk(p) for p in sorted((FIXTURES / "decks").glob("*.ydk"))}


@pytest.fixture(autouse=True)
def _no_real_opencode_log(monkeypatch, tmp_path):
    """llm reads opencode's log for rate/usage limits; tests must not depend on the machine's live log."""
    from decklight.demos import llm

    monkeypatch.setattr(llm, "OPENCODE_LOG", tmp_path / "no-opencode.log")
    monkeypatch.setattr(llm, "QUOTA_MARKER", tmp_path / "QUOTA_EXCEEDED")
