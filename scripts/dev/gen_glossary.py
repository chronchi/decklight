#!/usr/bin/env python3
"""Generate docs/glossary.md from config/names.json (release v0.4, plan §4/R5).

One entry per public metric or model id: `id` (code), `name` (UI and docs), `definition` (one sentence, with units)
and `old_ids` (the labels records and briefs keep using). Code that crosses an interface uses the id, the app shows
the name, and NOTEBOOK/briefs keep the old labels.

    uv run python scripts/dev/gen_glossary.py            # rewrite docs/glossary.md
    uv run python scripts/dev/gen_glossary.py --check    # exit 1 when docs/glossary.md is not exactly this output

Exit 2 on an invalid registry (a missing key, a duplicate id, an empty definition).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAMES = ROOT / "config/names.json"
GLOSSARY = ROOT / "docs/glossary.md"

INTRO = (
    "Metrics and model ids used by decklight's code, documents and app. The *id* is what code and JSON use,\n"
    "the *name* is what the app and docs say, the *definition* gives the unit, and *old ids* are the labels in\n"
    "records, NOTEBOOK entries and briefs before the rename. Percentages are percentage points (pp); a level on\n"
    "the 0-100 win-chance scale is `50 x (1 + v)` and a change is `50 x dv`, with the model's `v` in [-1, 1].\n"
)
HEADER = ("| id | name | definition | old ids |\n"
          "|---|---|---|---|\n")
ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
KEYS = ("id", "name", "definition", "old_ids")


def load(path: Path = NAMES) -> list[dict]:
    """The registry, checked: a list of entries with the four keys, unique ids and non-empty text."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"ALERT gen_glossary: {path}: {e}")
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"ALERT gen_glossary: {path} must hold a non-empty JSON list")
    seen: set[str] = set()
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or set(e) != set(KEYS):
            raise SystemExit(f"ALERT gen_glossary: entry {i} must have exactly {', '.join(KEYS)}")
        if not ID_RE.match(e["id"]):
            raise SystemExit(f"ALERT gen_glossary: entry {i}: id {e['id']!r} is not snake_case")
        if e["id"] in seen:
            raise SystemExit(f"ALERT gen_glossary: duplicate id {e['id']!r}")
        seen.add(e["id"])
        for key in ("name", "definition"):
            if not isinstance(e[key], str) or not e[key].strip():
                raise SystemExit(f"ALERT gen_glossary: {e['id']}: {key} is empty")
        if not isinstance(e["old_ids"], list) or not e["old_ids"] or not all(
            isinstance(x, str) and x.strip() for x in e["old_ids"]
        ):
            raise SystemExit(f"ALERT gen_glossary: {e['id']}: old_ids must be a non-empty list of strings")
    return entries


def markdown(entries: list[dict]) -> str:
    """The glossary document: title, how to read it, and one table row per entry."""
    def cell(text: str) -> str:
        return text.replace("|", "\\|").strip()

    rows = [
        "| `" + e["id"] + "` | " + cell(e["name"]) + " | " + cell(e["definition"]) + " | "
        + ", ".join("`" + x + "`" for x in e["old_ids"]) + " |"
        for e in entries
    ]
    return (
        "# Glossary\n\n"
        + INTRO
        + "\nGenerated from `config/names.json` by `scripts/dev/gen_glossary.py`; do not edit by hand.\n\n"
        + HEADER
        + "\n".join(rows)
        + "\n"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 when docs/glossary.md is stale")
    ap.add_argument("--names", type=Path, default=NAMES, help="the registry (default config/names.json)")
    ap.add_argument("--out", type=Path, default=GLOSSARY, help="the document (default docs/glossary.md)")
    a = ap.parse_args(argv)
    text = markdown(load(a.names))
    current = a.out.read_text(encoding="utf-8") if a.out.is_file() else ""
    if a.check:
        if current != text:
            print(f"ALERT gen_glossary: {a.out} is stale; run scripts/dev/gen_glossary.py", flush=True)
            return 1
        print(f"gen_glossary: {a.out} is current ({len(load(a.names))} entries)", flush=True)
        return 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    print(f"gen_glossary: wrote {a.out} ({len(load(a.names))} entries)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
