"""Every input the export ships must resolve inside the export (release v0.4 step 2 §8.5, R13).

Export-only: the export writer drops a `.decklight-export` marker at the export root, so this file skips in the private
checkout and cannot be vacuous there. It is the link test the 1d gate dropped from the repo: before the export exists a
link check either fails (the private targets are not shipped) or passes on a tree no reader gets.

Checks: markdown links and images, Cargo `path =` dependencies, `include_str!`/`include_bytes!` literals, `.gitmodules`
paths (the export suite symlinks the submodules in) and the paths a shipped CI workflow runs.
"""

from __future__ import annotations

import fnmatch
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not (ROOT / ".decklight-export").is_file(),
    reason="not an export tree (run it inside the export export_suite.sh writes)",
)

LINK_RE = re.compile(r"\[[^\]]*\]\(\s*<?([^)>\s]+)>?")
CARGO_PATH_RE = re.compile(r'^\s*path\s*=\s*"([^"]+)"', re.MULTILINE)
INCLUDE_RE = re.compile(r'include_(?:str|bytes)!\s*\(\s*"([^"]+)"')
WORKFLOW_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]+")
URL_SCHEMES = ("http://", "https://", "mailto:", "irc:", "ftp:")


def _tracked(glob: str) -> list[Path]:
    return sorted(p for p in ROOT.rglob(glob) if p.is_file() and ".git" not in p.parts)


def _inside(base: Path, target: str) -> Path:
    """`target` resolved against `base`, normalised; asserted to stay inside ROOT by the caller."""
    p = (base / target).resolve()
    return p


def test_markdown_links_resolve_inside_the_export():
    broken = []
    for path in _tracked("*.md"):
        text = path.read_text()
        for n, line in enumerate(text.splitlines(), 1):
            for m in LINK_RE.finditer(line):
                target = m.group(1)
                if target.startswith(URL_SCHEMES) or target.startswith("#"):
                    continue
                target = target.split("#", 1)[0]
                if not target:
                    continue
                resolved = _inside(path.parent, target)
                if ROOT not in resolved.parents and resolved != ROOT:
                    broken.append(f"{path.relative_to(ROOT)}:{n}\t{target}\toutside the export")
                elif not resolved.exists():
                    broken.append(f"{path.relative_to(ROOT)}:{n}\t{target}\tmissing")
    assert not broken, "markdown inputs missing from the export:\n" + "\n".join(broken)


def test_cargo_path_dependencies_resolve():
    broken = []
    for manifest in _tracked("Cargo.toml"):
        text = manifest.read_text()
        for m in CARGO_PATH_RE.finditer(text):
            target = m.group(1)
            line = text.count("\n", 0, m.start()) + 1
            resolved = _inside(manifest.parent, target)
            if not resolved.exists():
                broken.append(f"{manifest.relative_to(ROOT)}:{line}\tpath = {target}\tmissing")
    assert not broken, "Cargo path deps missing from the export:\n" + "\n".join(broken)


def test_include_str_and_include_bytes_literals_resolve():
    broken = []
    for source in _tracked("*.rs"):
        text = source.read_text()
        for m in INCLUDE_RE.finditer(text):
            target = m.group(1)
            line = text.count("\n", 0, m.start()) + 1
            here = _inside(source.parent, target)
            manifest = next((p for p in source.parents if (p / "Cargo.toml").is_file()), None)
            there = _inside(manifest, target) if manifest is not None else None
            if not (here.exists() or (there is not None and there.exists())):
                broken.append(f"{source.relative_to(ROOT)}:{line}\t{target}\tmissing (file- and manifest-relative)")
    assert not broken, "include_str!/include_bytes! inputs missing from the export:\n" + "\n".join(broken)


def test_submodule_paths_exist():
    gitmodules = ROOT / ".gitmodules"
    if not gitmodules.is_file():
        pytest.skip("no .gitmodules in this export")
    paths = re.findall(r'^\s*path\s*=\s*(.+)$', gitmodules.read_text(), re.MULTILINE)
    assert paths, ".gitmodules has no path entry"
    missing = [p.strip() for p in paths if not os.path.exists(ROOT / p.strip())]
    assert not missing, "submodule paths the export suite did not link in: " + ", ".join(missing)


def test_ci_workflow_paths_exist():
    workflows = _tracked("*.yml")
    broken = []
    checked = 0
    for wf in workflows:
        if ".github" not in wf.parts:
            continue
        for n, line in enumerate(wf.read_text().splitlines(), 1):
            stripped = line.strip()
            if not stripped.startswith(("run:", "- run:", "run: |", "- run: |")):
                continue
            for token in WORKFLOW_PATH_RE.findall(stripped):
                if not any(fnmatch.fnmatchcase(token, f"*{ext}") for ext in (
                    ".py", ".sh", ".toml", ".json", ".md", ".yml", ".yaml", ".cfg", ".txt")):
                    continue
                checked += 1
                if not (ROOT / token).exists():
                    broken.append(f"{wf.relative_to(ROOT)}:{n}\t{token}\tmissing")
    assert checked, "no CI path was checked: the workflow scan went blind"
    assert not broken, "CI paths missing from the export:\n" + "\n".join(broken)
