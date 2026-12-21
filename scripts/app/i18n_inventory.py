"""Inventory of user-visible literals (docs/plans/i18n.md §3, Revision 1 "Inventory by source list").

Lists the English literals that reach the DOM from the client sources — HTML template text, the text of a
`textContent`/`innerText` assignment, `aria-label`/`title`/`placeholder`/`alt` values, and the argument of a toast
(`say`, `showNotice`, `notice`) or `confirm`/`alert`/`prompt` — and nothing that a catalog key, a CSS class, an id, a
URL or a format token already covers. Skip `web/i18n/` and `web/vendor/` (catalogs and third-party code).

Run:
    uv run python scripts/app/i18n_inventory.py            # counts per file + `file:line literal`
    uv run python scripts/app/i18n_inventory.py --gate     # exit 1 while any non-allowlisted literal remains
    uv run python scripts/app/i18n_inventory.py --all      # also print the allowlisted occurrences

`config/i18n/inventory_allow.tsv` (`file\tliteral\treason`) holds the literals that are not UI copy (brand names,
formats, deliberate English); the gate ignores those and reports the rest. The script needs no DOM and no parser: a
small lexer finds the string literals (comments and regexes skipped), then the extraction rules above decide.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ALLOW = ROOT / "config" / "i18n" / "inventory_allow.tsv"
SKIP_DIRS = {"i18n", "vendor", "node_modules", "__pycache__"}
VISIBLE_ATTRS = ("aria-label", "title", "placeholder", "alt")

CATALOG_KEY = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z0-9_]+)+$")
URL = re.compile(r"^(?:https?://|//|/|\.{1,2}/|#|data:|blob:|mailto:|tel:)", re.IGNORECASE)
ASSET = re.compile(
    r"^[\w.-]+\.(?:js|mjs|css|json|png|jpe?g|svg|webp|gif|html?|webmanifest|woff2?|ttf|otf|mp4|webm|ydk|txt|md)$", re.IGNORECASE
)
TOKEN = re.compile(r"^[a-z0-9_.:-]+$")
NUMBERISH = re.compile(r"^[\d\s.,:%+\-×/=()°]+$")
CSSISH = re.compile(r"(?:var\(--|rgba?\(|hsla?\(|\d+px\b|\d+rem\b|\d+ms\b)")
CONTROL = {"true", "false", "null", "undefined", "auto", "none", "dark", "light", "system", "app", "en", "ltr", "rtl"}

MARKUP_TEXT = re.compile(r">([^<>{}]+)<")
ATTR = re.compile(
    r"""\b(aria-label|title|placeholder|alt)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE
)
HTML_TAG = re.compile(r"<[a-zA-Z][^>]*>")

# The literal is the argument of a visible sink, or a field that a renderer puts in the DOM.
SINK_BEFORE = re.compile(
    r"(?:"
    r"\b(?:say|showNotice|notice|toast|alert|confirm|prompt)\s*\(\s*"
    r"|(?:textContent|innerText)\s*=\s*"
    r"|setAttribute\(\s*['\"](?:aria-label|title|placeholder|alt)['\"]\s*,\s*"
    r"|(?:label|title|placeholder|alt|text|message|hint|note)\s*:\s*"
    r")$"
)


@dataclass(frozen=True)
class Occurrence:
    """One `file:line` literal; `allowed` means the TSV covers it."""

    file: str
    line: int
    literal: str
    allowed: bool = False
    reason: str = ""


@dataclass(frozen=True)
class Literal:
    text: str
    line: int
    template: bool
    offset: int = 0


# ---------------------------------------------------------------- lexing

def string_literals(source: str):
    """Every string literal (single, double, template) with its 1-based start line; comments are skipped."""
    i, n, line = 0, len(source), 1
    while i < n:
        c = source[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c == "/" and i + 1 < n and source[i + 1] == "/":
            j = source.find("\n", i + 2)
            i = n if j < 0 else j
            continue
        if c == "/" and i + 1 < n and source[i + 1] == "*":
            j = source.find("*/", i + 2)
            end = n if j < 0 else j + 2
            line += source.count("\n", i, end)
            i = end
            continue
        if c in "'\"`":
            quote = c
            start_line = line
            j = i + 1
            buf = []
            while j < n:
                d = source[j]
                if d == "\\" and j + 1 < n:
                    buf.append(source[j:j + 2])
                    j += 2
                    continue
                if d == quote:
                    j += 1
                    break
                if d == "\n":
                    line += 1
                    if quote != "`":   # an ordinary string cannot span lines: stop at the newline
                        break
                buf.append(d)
                j += 1
            yield Literal("".join(buf), start_line, quote == "`", i)
            i = j
            continue
        i += 1


def statement_around(source: str, start: int, end: int) -> str:
    """The rough statement (or template line) holding a literal, for the markup-concatenation heuristic."""
    left = max(source.rfind(";", 0, start), source.rfind("{", 0, start), source.rfind("\n", 0, start))
    right = source.find(";", end)
    if right < 0:
        right = source.find("\n", end)
    if right < 0:
        right = len(source)
    return source[left + 1:right]


# ---------------------------------------------------------------- filtering

def visible(text: str, *, markup: bool = False) -> str | None:
    """The literal as UI copy, or None when it is a key/CSS/id/URL/format token."""
    s = html.unescape(text or "").strip()
    if not s or not re.search(r"[^\W\d_]", s, re.UNICODE):
        return None
    if CATALOG_KEY.fullmatch(s) or URL.match(s) or ASSET.fullmatch(s):
        return None
    if "<" in s or ">" in s or "\\" in s:   # markup fragments are structure, not copy
        return None
    if '="' in s or "='" in s or s[0] in "'\"" or s[-1] in "'\"":   # attribute fragments
        return None
    if not markup and "/" in s and " " not in s:   # a path, not a sentence
        return None
    if NUMBERISH.fullmatch(s) or CSSISH.search(s) or (s.startswith("{") and s.endswith("}")):
        return None
    if (not markup and TOKEN.fullmatch(s)) or s in CONTROL:
        return None
    return s


def line_at(text: str, offset: int, base_line: int) -> int:
    return base_line + text.count("\n", 0, offset)


# ---------------------------------------------------------------- extraction

def from_js(source: str):
    """`(line, literal)` for every user-visible literal of a JS module."""
    for lit in string_literals(source):
        body = lit.text
        found = []
        for m in MARKUP_TEXT.finditer(body):
            found.append((line_at(body, m.start(1), lit.line), m.group(1), True))
        for m in ATTR.finditer(body):
            value = m.group(2) if m.group(2) is not None else m.group(3)
            found.append((line_at(body, m.start(), lit.line), value, True))
        if not found:
            # A plain literal concatenated into markup (`"Source code (GitHub)" + ext`) or a visible sink.
            prefix = source[max(0, lit.offset - 120):lit.offset]
            context = statement_around(source, lit.offset, lit.offset + len(body) + 2)
            if SINK_BEFORE.search(prefix) or (HTML_TAG.search(context) and HTML_TAG.search(context).group(0) not in body):
                found.append((lit.line, body, False))
        for line, value, markup in found:
            s = visible(value, markup=markup)
            if s is not None:
                yield line, s



def from_html(source: str):
    """`(line, literal)` for the text nodes and visible attributes of an HTML file; scripts and styles are skipped."""
    stripped = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", lambda m: "\n" * m.group(0).count("\n"), source,
                      flags=re.IGNORECASE | re.DOTALL)
    for m in MARKUP_TEXT.finditer(stripped):
        s = visible(m.group(1), markup=True)
        if s is not None:
            yield source.count("\n", 0, m.start(1)) + 1, s
    for m in ATTR.finditer(stripped):
        value = m.group(2) if m.group(2) is not None else m.group(3)
        s = visible(value, markup=True)
        if s is not None:
            yield source.count("\n", 0, m.start()) + 1, s


def from_manifest(source: str):
    """The app's name/short_name/description values of the web manifest."""
    try:
        data = json.loads(source)
    except json.JSONDecodeError:
        return
    if not isinstance(data, dict):
        return
    for key in ("name", "short_name", "description"):
        value = data.get(key)
        if isinstance(value, str):
            s = visible(value)
            if s is not None:
                yield 1, s


def sources(root: Path):
    """`(path, kind)` for the client files the inventory covers."""
    web = root / "web"
    for path in sorted(web.rglob("*.js")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield path, "js"
    index = web / "index.html"
    if index.is_file():
        yield index, "html"
    manifest = web / "manifest.webmanifest"
    if manifest.is_file():
        yield manifest, "manifest"


def load_allow(path: Path | None) -> dict[tuple[str, str], str]:
    """`(file, literal) -> reason` from the allowlist TSV; a missing file is an empty allowlist."""
    allow: dict[tuple[str, str], str] = {}
    if not path or not path.is_file():
        return allow
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2 or parts[0] == "file":
            continue
        allow[(parts[0], parts[1])] = parts[2] if len(parts) > 2 else ""
    return allow


def inventory(root: Path = ROOT, allow_path: Path | None = DEFAULT_ALLOW) -> list[Occurrence]:
    """Every user-visible literal under `root/web`, allowlist applied."""
    allow = load_allow(allow_path)
    out: list[Occurrence] = []
    for path, kind in sources(root):
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        pairs = from_js(source) if kind == "js" else from_html(source) if kind == "html" else from_manifest(source)
        seen = set()
        for line, literal in pairs:
            key = (line, literal)
            if key in seen:
                continue
            seen.add(key)
            reason = allow.get((rel, literal))
            out.append(Occurrence(rel, line, literal, reason is not None, reason or ""))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root (default: this checkout)")
    ap.add_argument("--allow", type=Path, default=DEFAULT_ALLOW, help="allowlist TSV")
    ap.add_argument("--gate", action="store_true", help="exit 1 while a non-allowlisted literal remains")
    ap.add_argument("--all", action="store_true", help="also print allowlisted occurrences")
    args = ap.parse_args(argv)

    found = inventory(args.root, args.allow)
    by_file: dict[str, list[Occurrence]] = {}
    for occ in found:
        by_file.setdefault(occ.file, []).append(occ)
    remaining = 0
    for file in sorted(by_file):
        occs = by_file[file]
        open_ = [o for o in occs if not o.allowed]
        remaining += len(open_)
        print(f"{file}: {len(open_)} user-visible literals ({len(occs) - len(open_)} allowlisted)")
    print()
    for occ in found:
        if occ.allowed and not args.all:
            continue
        suffix = f"\t(allowlisted: {occ.reason})" if occ.allowed else ""
        print(f"{occ.file}:{occ.line}\t{occ.literal!r}{suffix}")
    print(f"\n{remaining} literal(s) not allowlisted; {len(found) - remaining} allowlisted", file=sys.stderr)
    if args.gate and remaining:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
