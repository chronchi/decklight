"""Per-app language list: `scripts/app/gen_locales_config.py` generates `res/xml/locales_config.xml` from the registry."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "app"))

import gen_locales_config as G

REGISTRY = [{"tag": "en", "native_name": "English"}, {"tag": "pt-BR", "native_name": "Português (Brasil)"}]


def _write(tmp_path: Path, entries) -> Path:
    import json

    p = tmp_path / "locales.json"
    p.write_text(json.dumps(entries, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def test_render_is_android_locale_config():
    xml = G.render(REGISTRY)
    assert xml.startswith('<?xml version="1.0" encoding="utf-8"?>\n')
    # The platform schema: <locale-config xmlns:android=...><locale android:name="tag"/></locale-config>.
    assert xml.rstrip().endswith("</locale-config>")
    assert 'xmlns:android="http://schemas.android.com/apk/res/android"' in xml
    assert '<locale android:name="en" />' in xml
    assert '<locale android:name="pt-BR" />' in xml
    # Registry order is kept (en first, as shipped), and nothing else leaks in.
    assert xml.index('android:name="en"') < xml.index('android:name="pt-BR"')
    assert xml.count("<locale ") == 2


def test_write_then_check_passes(tmp_path, capsys):
    reg = _write(tmp_path, REGISTRY)
    out = tmp_path / "res/xml/locales_config.xml"
    assert G.main(["--registry", str(reg), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == G.render(REGISTRY)
    assert G.main(["--registry", str(reg), "--out", str(out)]) == 0
    out.write_text("stale\n", encoding="utf-8")
    assert G.main(["--registry", str(reg), "--out", str(out), "--check"]) == 1
    assert "stale" in capsys.readouterr().err


def test_check_fails_when_file_missing(tmp_path, capsys):
    reg = _write(tmp_path, REGISTRY)
    assert G.main(["--registry", str(reg), "--out", str(tmp_path / "nope.xml"), "--check"]) == 1
    assert "missing" in capsys.readouterr().err


def test_registry_must_be_usable(tmp_path, capsys):
    # Bad JSON, empty list, a bad tag and a duplicate all refuse with exit 2 (never a broken manifest).
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert G.main(["--registry", str(bad), "--out", str(tmp_path / "x.xml")]) == 2
    for entries in (
        [],
        [{"tag": "pt_BR", "native_name": "Português"}],
        [{"tag": "en", "native_name": "English"}, {"tag": "EN", "native_name": "English"}],
    ):
        reg = _write(tmp_path, entries)
        assert G.main(["--registry", str(reg), "--out", str(tmp_path / "x.xml")]) == 2
    assert "ALERT" in capsys.readouterr().err
    assert not (tmp_path / "x.xml").exists()


def test_default_run_in_repo():
    """The shipped registry and the committed generated file agree (the release gate, from the real paths)."""
    assert G.DEFAULT_REGISTRY.is_file()
    assert G.main(["--check"]) == 0


def test_manifest_points_at_the_generated_file():
    """The manifest names the resource and the resource lists exactly the registry (the wiring, not just the file)."""
    import xml.etree.ElementTree as ET

    tags = [e["tag"] for e in G.load_registry(G.DEFAULT_REGISTRY)]
    assert tags[0] == "en", "the source locale always ships first"
    root = ET.parse(G.DEFAULT_OUT).getroot()
    android = "{http://schemas.android.com/apk/res/android}name"
    assert [e.get(android) for e in root] == tags
    manifest = ROOT / "rust/app/src-tauri/gen/android/app/src/main/AndroidManifest.xml"
    assert 'android:localeConfig="@xml/locales_config"' in manifest.read_text(encoding="utf-8")


@pytest.mark.parametrize("tag", ["en", "pt-BR", "zh-Hant-TW", "es-419"])
def test_accepts_bcp47_tags(tmp_path, tag):
    assert G.load_registry(_write(tmp_path, [{"tag": tag, "native_name": "x"}]))[0]["tag"] == tag


def test_rejects_malformed_registry(tmp_path):
    p = _write(tmp_path, [{"tag": "en"}])
    with pytest.raises(ValueError, match="native_name"):
        G.load_registry(p)
    p = _write(tmp_path, [{"native_name": "English"}])
    with pytest.raises(ValueError, match="tag"):
        G.load_registry(p)
    p = _write(tmp_path, ["en"])
    with pytest.raises(TypeError, match="not an object"):
        G.load_registry(p)
