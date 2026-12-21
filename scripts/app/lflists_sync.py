#!/usr/bin/env python3
"""Check the EDOPro banlists this app vendors, and optionally compare them with upstream.

    uv run python scripts/app/lflists_sync.py --check
    uv run python scripts/app/lflists_sync.py --live              # clone upstream HEAD, report drift
    uv run python scripts/app/lflists_sync.py --live --update     # copy upstream HEAD and rewrite SOURCE.md

`--check` recomputes every list's hash with the same port the room gate uses (`room_gate.lflist_hash`, the Python
twin of `decklight-rooms/src/lflist.rs`), prints file, list name, hash and entry count, and exits non-zero on a parse
error or an empty list. `--live` clones https://github.com/ProjectIgnis/LFLists at its HEAD into a scratch directory
under the system temp dir and reports every file that differs; nothing is written unless `--update` is given.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LISTS = ROOT / "config/app/lflists"
SOURCE = LISTS / "SOURCE.md"
UPSTREAM = "https://github.com/ProjectIgnis/LFLists"
MIN_COUNT, MAX_COUNT = -26, 4  # EDOPro's defined shift range (`deck_manager.cpp:63-85`)

# The room gate's hash is the reviewed port of EDOPro's `LoadLFListSingle`; do not fork it here.
sys.path.insert(0, str(ROOT / "scripts/app"))
import room_gate


class ParseError(Exception):
    """A vendored list that cannot be right: it is reported and the run fails."""


def split_lists(text: str) -> list[tuple[str, str]]:
    """Every `!name` list in a file as `(name, chunk)`, the chunk starting at its `!name` line.

    `lflist_hash` covers one list (it stops at the next `!`), so a file with several lists is checked by hashing
    each chunk; `parse_lflist` in the Rust crate registers each one too.
    """
    lists: list[tuple[str, str]] = []
    name: str | None = None
    lines: list[str] = []
    for raw in text.splitlines(keepends=True):
        line = raw.split("\r", 1)[0]
        if line.startswith("!"):
            if name is not None:
                lists.append((name, "".join(lines)))
            name, lines = line[1:].strip(), [raw]
        elif name is not None:
            lines.append(raw)
    if name is not None:
        lists.append((name, "".join(lines)))
    return lists


def entries(chunk: str, where: str) -> list[tuple[int, int]]:
    """The `(code, count)` pairs of one list, refusing what the hash would silently skip."""
    found: list[tuple[int, int]] = []
    for number, raw in enumerate(chunk.splitlines(), 1):
        line = raw.split("\r", 1)[0]
        if number == 1 or not line or line.startswith(("#", "$whitelist")):
            continue
        if " " not in line:
            continue  # EDOPro skips a line without a space
        code_text, rest = line.split(" ", 1)
        count_text = rest.split(" ", 1)[0]
        try:
            code, count = int(code_text), int(count_text)
        except ValueError:
            continue  # EDOPro catches the stoul/stol throw and skips the line (Speed's "--SS05 Bakura")
        if code == 0:
            continue  # EDOPro ignores code 0
        if not MIN_COUNT <= count <= MAX_COUNT:
            raise ParseError(
                f"{where}: line {number}: count {count} outside EDOPro's shift range {MIN_COUNT}..{MAX_COUNT}"
            )
        found.append((code, count))
    return found


def check(print_rows: bool = True) -> list[tuple[str, str, int, int]]:
    """Every vendored list as `(file, name, hash, entries)`; exits 2 on a parse error or an empty list."""
    files = sorted(LISTS.glob("*.conf"))
    if not files:
        print(f"ALERT lflists_sync: no *.conf under {LISTS.relative_to(ROOT)}", file=sys.stderr)
        sys.exit(2)
    rows: list[tuple[str, str, int, int]] = []
    for path in files:
        try:
            lists = split_lists(path.read_text(encoding="utf-8"))
            if not lists:
                raise ParseError("no !name list")
            for name, chunk in lists:
                found = entries(chunk, f"{path.name} [{name}]")
                if not found:
                    raise ParseError(f"{path.name} [{name}]: empty list")
                rows.append((path.name, name, room_gate.lflist_hash(chunk), len(found)))
        except (OSError, ParseError) as e:
            print(f"ALERT lflists_sync: {e}", file=sys.stderr)
            sys.exit(2)
    if print_rows:
        for file, name, hashed, count in rows:
            print(f"{file}\t{name}\t0x{hashed:08x}\t{count} entries")
        print(f"{len(rows)} lists in {len(files)} files", file=sys.stderr)
    return rows


def clone_head(scratch: Path) -> tuple[Path, str, str]:
    """Clone upstream at HEAD into `scratch`; return the checkout, its commit and date."""
    if shutil.which("git") is None:
        print("ALERT lflists_sync: --live needs git", file=sys.stderr)
        sys.exit(2)
    target = scratch / "LFLists"
    run = subprocess.run(
        ["git", "clone", "--quiet", "--depth", "1", UPSTREAM, str(target)],
        capture_output=True, text=True, check=False,
    )
    if run.returncode != 0:
        print(f"ALERT lflists_sync: git clone failed: {run.stderr.strip()}", file=sys.stderr)
        sys.exit(2)

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(target), *args], capture_output=True, text=True, check=False
        )
        if done.returncode != 0:
            print(f"ALERT lflists_sync: git {' '.join(args)}: {done.stderr.strip()}", file=sys.stderr)
            sys.exit(2)
        return done.stdout.strip()

    return target, git("rev-parse", "HEAD"), git("show", "-s", "--format=%cs", "HEAD")


def compare(upstream: Path) -> bool:
    """Print the files that differ; True when upstream and the vendored copy are byte-identical."""
    same = True
    for path in sorted(upstream.glob("*.conf")):
        ours = LISTS / path.name
        if not ours.is_file():
            print(f"only upstream: {path.name}")
            same = False
        elif ours.read_bytes() != path.read_bytes():
            print(f"differs: {path.name}")
            same = False
    for path in sorted(LISTS.glob("*.conf")):
        if not (upstream / path.name).is_file():
            print(f"only vendored: {path.name}")
            same = False
    if same:
        print("vendored lists match upstream")
    return same


def licence_line() -> str:
    """Upstream's own licence statement for these files."""
    return (
        "Licence: upstream states none - ProjectIgnis/LFLists has no LICENSE file at this commit (GitHub reports "
        "no licence); the same lists ship in ProjectIgnis/Distribution, whose LICENSE is AGPL-3.0."
    )


def write_source(commit: str, date: str, rows: list[tuple[str, str, int, int]]) -> None:
    by_file: dict[str, list[tuple[str, int]]] = {}
    for file, name, hashed, _ in rows:
        by_file.setdefault(file, []).append((name, hashed))
    lines = [
        "# EDOPro banlists (lflists)",
        "",
        f"Source: {UPSTREAM}",
        f"Commit: {commit}",
        f"Date: {date}",
        licence_line(),
        "",
        "Every file below is a byte-for-byte copy of upstream at that commit. `scripts/app/lflists_sync.py --check`",
        "recomputes the hashes; `--live` reports drift from upstream HEAD.",
        "",
        "Files:",
    ]
    for file in sorted(by_file):
        names = ", ".join(f"{name} (0x{hashed:08x})" for name, hashed in by_file[file])
        lines.append(f"- `{file}` - {names}")
    SOURCE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SOURCE.relative_to(ROOT)}")


def update(upstream: Path, commit: str, date: str) -> None:
    """Copy upstream's lists over the vendored ones and rewrite SOURCE.md."""
    for path in sorted(upstream.glob("*.conf")):
        shutil.copyfile(path, LISTS / path.name)
    rows = check(print_rows=False)
    write_source(commit, date, rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="hash every vendored list (no network)")
    ap.add_argument("--live", action="store_true", help=f"also clone {UPSTREAM} at HEAD and report drift")
    ap.add_argument("--update", action="store_true", help="with --live: copy upstream and rewrite SOURCE.md")
    args = ap.parse_args()
    if args.update and not args.live:
        ap.error("--update needs --live")
    check()
    if not args.live:
        return 0
    with tempfile.TemporaryDirectory(prefix="lflists-") as tmp:
        upstream, commit, date = clone_head(Path(tmp))
        same = compare(upstream)
        if args.update:
            update(upstream, commit, date)
            return 0
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
