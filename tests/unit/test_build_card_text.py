"""Locale card-text table (`scripts/app/build_card_text.py`): per-field NULLs, alias rows, meta, determinism.

A tiny fixture: the API cache directory is seeded with two `cardinfo-*.json` files and their `.meta.json`, so the
builder never opens a socket. `desc` is a whole printed text and `pend_desc`/`monster_desc` its parts on a Pendulum
card; each falls back to English on its own.
"""

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "app"))
from scripts.app import build_card_text as BT

TAG = "pt-BR"
API_LANG = "pt"
FETCHED = "2026-12-10T06:00:00Z"


def _card(cid, name, desc, **extra):
    return {"id": cid, "name": name, "desc": desc, **extra}


def _seed_cache(cache: Path, locale_cards: list[dict], english_cards: list[dict]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for api_lang, cards in ((API_LANG, locale_cards), (None, english_cards)):
        path, meta = BT.cache_files(cache, api_lang)
        path.write_text(json.dumps({"data": cards}, ensure_ascii=False), encoding="utf-8")
        meta.write_text(json.dumps({"url": "fixture", "fetched_at": FETCHED}), encoding="utf-8")


def _seed_cdb(path: Path, rows: list[tuple[int, int]]) -> None:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE datas (id INT, ot INT, alias INT, setcode INT, type INT, atk INT, def INT, "
        "level INT, race INT, attribute INT, category INT)"
    )
    con.executemany("INSERT INTO datas VALUES (?, 1, ?, 0, 33, 1000, 1000, 4, 1, 16, 0)", rows)
    con.commit()
    con.close()


@pytest.fixture
def fixture(tmp_path: Path) -> dict:
    """Our cdb: 100/200/300, the alternate art 301 (alias 300), 700 (alias 300, no YGOPRODeck id of its own),
    900 (alias 100, but its own YGOPRODeck card) and 400 with no locale record."""
    cdb = tmp_path / "cards.cdb"
    _seed_cdb(cdb, [(100, 0), (200, 0), (300, 0), (301, 300), (700, 300), (900, 100), (400, 0)])
    english = [
        _card(100, "Base", "Base text. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nMonster text.",
              archetype="Alpha", pend_desc="Pendulum text.", monster_desc="Monster text."),
        _card(200, "Same Name", "English text."),
        # The alternate art is in card_images; the base card carries the translated text.
        _card(300, "Alt Base", "Base text. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nMonster text.",
              archetype="Beta", pend_desc="Pendulum text.", monster_desc="Monster text.",
              card_images=[{"id": 300}, {"id": 301}]),
        # English only: no locale record for 400 (the reason the report names it).
        _card(400, "Untranslated", "Still English.", archetype="Gamma"),
        # A code whose name is *treated as* 100's (alias), but YGOPRODeck knows it as its own card with no
        # Portuguese text: it must not borrow 100's text.
        _card(900, "Treated As Base", "Different English text.", archetype="Delta"),
    ]
    locale = [
        # name and desc translated, both parts translated.
        _card(100, "Base PT", "Texto base. [ Pendulum Effect ] \nTexto pêndulo.\n\n[ Monster Effect ] \nTexto monstro.",
              pend_desc="Texto pêndulo.", monster_desc="Texto monstro."),
        # name identical to English -> NULL; desc translated.
        _card(200, "Same Name", "Texto em português.", name_en="Same Name"),
        # pendulum part left in English (a real YGOPRODeck case): desc differs, pend_desc is NULL.
        _card(300, "Alt Base PT", "Texto base. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nTexto monstro.",
              pend_desc="Pendulum text.", monster_desc="Texto monstro.",
              card_images=[{"id": 300}, {"id": 301}]),
    ]
    cache = tmp_path / "cache"
    _seed_cache(cache, locale, english)
    return {"cache": cache, "cdb": cdb, "out": tmp_path / "out"}


def _rows(path: Path) -> list[tuple]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return list(con.execute(f"SELECT {', '.join(BT.TEXT_COLS)} FROM texts ORDER BY id"))
    finally:
        con.close()


def test_per_field_nulls_and_alias_rows(fixture):
    report = BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    path = fixture["out"] / "locale" / TAG / "texts.cdb"
    assert path.is_file() and report["path"].endswith("locale/pt-BR/texts.cdb")
    rows = _rows(path)
    assert rows == [
        (100, "Base PT", "Texto base. [ Pendulum Effect ] \nTexto pêndulo.\n\n[ Monster Effect ] \nTexto monstro.",
         "Texto pêndulo.", "Texto monstro."),
        # Name was identical to English: NULL, not a copy of the English name.
        (200, None, "Texto em português.", None, None),
        # Alternate art: the same text under the base id and under its card_images id.
        (300, "Alt Base PT", "Texto base. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nTexto monstro.",
         None, "Texto monstro."),
        (301, "Alt Base PT", "Texto base. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nTexto monstro.",
         None, "Texto monstro."),
        # An alias-only code (our alt art, no YGOPRODeck id): reads its base card's text.
        (700, "Alt Base PT", "Texto base. [ Pendulum Effect ] \nPendulum text.\n\n[ Monster Effect ] \nTexto monstro.",
         None, "Texto monstro."),
    ]
    # 400 has no locale record and 900 (a YGOPRODeck card of its own) has no Portuguese text: both are reported
    # and get no row (the reader falls back to English for them), rather than borrowing the alias base's text.
    assert report["rows"] == 5 and report["no_record"] == 2 and report["same_text"] == 0
    assert report["missing_by_archetype"] == {"Delta": 1, "Gamma": 1}


def test_meta(fixture):
    BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    con = sqlite3.connect(f"file:{fixture['out'] / 'locale' / TAG / 'texts.cdb'}?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta"))
        cols = [r[1] for r in con.execute("PRAGMA table_info(texts)")]
    finally:
        con.close()
    assert meta == {"count": "5", "fetched_at": FETCHED, "lang": TAG, "source": "YGOPRODeck API v7"}
    assert cols == list(BT.TEXT_COLS)


def test_same_text_card_gets_no_row(fixture):
    """A locale record identical to English is not a translation: no row, reported as untranslated."""
    cache = fixture["cache"]
    path, _ = BT.cache_files(cache, API_LANG)
    cards = json.loads(path.read_text())["data"] + [_card(500, "Untranslated", "Still English.")]
    path.write_text(json.dumps({"data": cards}), encoding="utf-8")
    en_path, _ = BT.cache_files(cache, None)
    english = json.loads(en_path.read_text())["data"] + [
        _card(500, "Untranslated", "Still English.", archetype="Gamma")
    ]
    en_path.write_text(json.dumps({"data": english}), encoding="utf-8")
    con = sqlite3.connect(fixture["cdb"])
    con.execute("INSERT INTO datas VALUES (500, 1, 0, 0, 33, 1000, 1000, 4, 1, 16, 0)")
    con.commit()
    con.close()

    report = BT.run(TAG, cache_dir=cache, cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    assert report["rows"] == 5
    assert report["same_text"] == 1
    assert report["missing_by_archetype"] == {"Delta": 1, "Gamma": 2}
    assert [r[0] for r in _rows(fixture["out"] / "locale" / TAG / "texts.cdb")] == [100, 200, 300, 301, 700]


def test_deterministic(fixture):
    """Same input, same file: a rebuild must not churn the pack hash."""
    first = fixture["out"] / "one"
    second = fixture["out"] / "two"
    BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=first, decks_dir=None)
    BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=second, decks_dir=None)
    a = first / "locale" / TAG / "texts.cdb"
    b = second / "locale" / TAG / "texts.cdb"
    assert _rows(a) == _rows(b)
    assert a.read_bytes() == b.read_bytes()


def test_cache_reused_without_network(fixture, monkeypatch):
    """A cached list is used as is (one bulk pull stored locally); no --refresh, no request."""
    calls = []

    def boom(*a, **kw):
        calls.append(a)
        raise AssertionError("network used with a warm cache")

    monkeypatch.setattr(BT.urllib.request, "urlopen", boom)
    BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    assert not calls


from typing import Self


class _Response:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def read(self) -> bytes:
        return self.data

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> bool:
        return False


def test_cold_cache_fetches_one_request_per_list(tmp_path, monkeypatch):
    """A cold cache (or --refresh) makes exactly two requests: the locale list with `language=pt`, then English."""
    urls: list[str] = []
    bodies = {
        True: {"data": [_card(100, "Nome PT", "Texto em português.")]},
        False: {"data": [_card(100, "Name", "English text.")]},
    }

    def fake(req, timeout):
        urls.append(req.full_url)
        return _Response(json.dumps(bodies["language=pt" in req.full_url]).encode())

    monkeypatch.setattr(BT.urllib.request, "urlopen", fake)
    cdb = tmp_path / "hot.cdb"
    _seed_cdb(cdb, [(100, 0)])
    report = BT.run(TAG, cache_dir=tmp_path / "cold", cdb=cdb, out_root=tmp_path / "out", decks_dir=None)

    assert urls == [BT.API + "?language=pt", BT.API]
    assert report["rows"] == 1
    path, meta_path = BT.cache_files(tmp_path / "cold", API_LANG)
    assert path.is_file() and json.loads(meta_path.read_text())["bytes"] == path.stat().st_size
    assert json.loads(meta_path.read_text())["fetched_at"].endswith("Z")
    assert _rows(tmp_path / "out" / "locale" / TAG / "texts.cdb") == [
        (100, "Nome PT", "Texto em português.", None, None)
    ]


def test_unknown_lang_fails(fixture):
    with pytest.raises(SystemExit) as e:
        BT.run("xx-YY", cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    assert e.value.code == 2


def test_empty_source_fails(fixture):
    """No translated text at all is a broken build, not an empty table."""
    path, _ = BT.cache_files(fixture["cache"], API_LANG)
    path.write_text(json.dumps({"data": []}), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=None)
    assert e.value.code == 2


def test_deck_coverage(fixture, tmp_path):
    decks = tmp_path / "decks"
    decks.mkdir()
    (decks / "a.ydk").write_text("#main\n100\n200\n400\n#extra\n300\n!side\n400\n")
    report = BT.run(TAG, cache_dir=fixture["cache"], cdb=fixture["cdb"], out_root=fixture["out"], decks_dir=decks)
    assert report["decks"] == {"decks": 1, "cards": 4, "translated": 3, "coverage": 0.75}
