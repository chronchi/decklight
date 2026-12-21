"""The i18n inventory script (brief i18n-runtime step 6): its extraction rules on small synthetic files."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "app" / "i18n_inventory.py"
spec = importlib.util.spec_from_file_location("i18n_inventory", SCRIPT)
inv = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = inv
spec.loader.exec_module(inv)


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def found(root: Path) -> list[tuple[str, int, str]]:
    return [(o.file, o.line, o.literal) for o in inv.inventory(root, root / "allow.tsv")]


def test_js_literals_that_reach_the_dom(tmp_path: Path) -> None:
    write(tmp_path, "web/a.js", """const markup = '<div aria-label="Close">Hello <b>world</b></div>';
el.textContent = "Saved";
say("Paused.");
if (ok) confirm("Delete this deck?");
el.setAttribute("aria-label", "Back");
const id = "deckrow";
const url = "https://example.com/help";
const key = "app.settings.language.app";
const format = "{n, plural, one {# card} other {# cards}}";
// "Commented out" is not code.
""")
    got = found(tmp_path)
    literals = {lit for _, _, lit in got}
    assert {"Close", "Hello", "world"} <= literals
    assert {"Saved", "Paused.", "Delete this deck?", "Back"} <= literals
    for skipped in ("deckrow", "https://example.com/help", "app.settings.language.app", "Commented out"):
        assert skipped not in literals
    assert ("web/a.js", 3, "Paused.") in got


def test_html_text_and_visible_attributes(tmp_path: Path) -> None:
    write(tmp_path, "web/index.html", """<!doctype html>
<title>decklight</title>
<button aria-label="Settings">Settings</button>
<div id="app"></div>
<img src="logo.png" alt="The decklight mark">
""")
    literals = list(inv.inventory(tmp_path, tmp_path / "allow.tsv"))
    got = {(o.line, o.literal) for o in literals}
    assert (2, "decklight") in got
    assert (3, "Settings") in got                     # text and aria-label both count
    assert (5, "The decklight mark") in got
    assert not any(lit == "app" for _, lit in got)     # ids are not copy


def test_allowlist_and_gate(tmp_path: Path) -> None:
    write(tmp_path, "web/a.js", 'say("Paused.");\nconfirm("Delete this deck?");\n')
    write(tmp_path, "allow.tsv", "file\tliteral\treason\nweb/a.js\tPaused.\ttoast\n")
    occ = inv.inventory(tmp_path, tmp_path / "allow.tsv")
    assert [(o.literal, o.allowed) for o in occ] == [("Paused.", True), ("Delete this deck?", False)]
    assert inv.main(["--root", str(tmp_path), "--allow", str(tmp_path / "allow.tsv"), "--gate"]) == 1
    write(tmp_path, "allow.tsv",
          "file\tliteral\treason\nweb/a.js\tPaused.\ttoast\nweb/a.js\tDelete this deck?\tconfirm copy\n")
    assert inv.main(["--root", str(tmp_path), "--allow", str(tmp_path / "allow.tsv"), "--gate"]) == 0


def test_visible_filters_keys_css_ids_urls_and_formats() -> None:
    assert inv.visible("Settings") == "Settings"
    assert inv.visible("Hello world") == "Hello world"
    assert inv.visible("world", markup=True) == "world"        # markup text may be a lowercase word
    assert inv.visible("world") is None                        # a bare token is a class/id
    assert inv.visible("app.settings.language.app") is None
    assert inv.visible("https://example.com") is None
    assert inv.visible("./logo.png") is None
    assert inv.visible("deckrow") is None
    assert inv.visible("rgba(0, 0, 0, .5)") is None
    assert inv.visible("{n, plural, other {#}}") is None
    assert inv.visible("1,234") is None
    assert inv.visible("dark") is None
