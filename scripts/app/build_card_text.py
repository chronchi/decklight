"""Build a per-locale card-text table (plan `docs/plans/i18n.md` §6): `locale/<tag>/texts.cdb`.

Source: the YGOPRODeck API v7 (`cardinfo.php?language=pt` for pt-BR) plus the English list, one bulk pull per
language, cached under `data/cache/ygoprodeck/` with its fetch date and reused unless `--refresh` (the API terms,
read 2026-12-10, allow local storage and 20 requests/s; a build makes two requests).

The user's rule (§6): use whatever translation exists and fall back to English per card **and per field** (name,
text, pendulum text, monster text). So the table holds only cards whose text differs from English and a field is
NULL when that field is not translated; the reader falls back to English per field (and shows the "EN" marker).

Alternate-art ids: YGOPRODeck lists them in `card_images[].id` and our `cards.cdb` repeats them as their own `datas`
row with `alias` pointing at the base id. A row is written for every YGOPRODeck id that exists in our `datas`; a code
YGOPRODeck does not know at all (no English record) reads its alias base's text. The alias never overrides a code
YGOPRODeck knows: BabelCDB also uses `alias` for cards whose name is *treated as* another's (A Legendary Ocean ->
Umi), and borrowing that card's text would be wrong. Codes left without a translation are reported (count and by
archetype), so the gaps are visible at every rebuild.

    uv run python scripts/app/build_card_text.py --lang pt-BR [--refresh] [--out data/cache/app]
    uv run python scripts/app/build_card_text.py --lang pt-BR --cache-dir /tmp/fixture   # tests: no network

`--out` is the output root: the table goes to `<out>/locale/<tag>/texts.cdb` (the app's card-data unit ships that
path, scripts/app/build_app_assets.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = ROOT / "data" / "cache" / "ygoprodeck"
DEFAULT_CDB = ROOT / "third_party" / "BabelCDB" / "cards.cdb"
DEFAULT_OUT = ROOT / "data" / "cache" / "app"
DEFAULT_DECKS = ROOT / "decks" / "pool"
API = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
SOURCE = "YGOPRODeck API v7"
# App locale tag -> YGOPRODeck `language` parameter. One line per language (fr, de, it are the next ones).
API_LANG = {"pt-BR": "pt", "fr": "fr", "de": "de", "it": "it"}
# Translated text fields, in the table's column order. `desc` is the whole printed text (all sections) and
# `pend_desc` / `monster_desc` its parts on a Pendulum card; each falls back to English on its own.
FIELDS = ("name", "desc", "pend_desc", "monster_desc")
TEXT_COLS = ("id", *FIELDS)


def die(msg: str) -> None:
    print(f"ALERT build_card_text: {msg}", file=sys.stderr)
    sys.exit(2)


# --------------------------------------------------------------------------------------- cache / API


def cache_files(cache_dir: Path, api_lang: str | None) -> tuple[Path, Path]:
    """`cardinfo-<lang>.json` (the API response, byte for byte) and its `.meta.json` (fetch date, url, sha)."""
    stem = f"cardinfo-{api_lang or 'en'}"
    return cache_dir / f"{stem}.json", cache_dir / f"{stem}.meta.json"


def read_cache(cache_dir: Path, api_lang: str | None, refresh: bool) -> tuple[list[dict], str]:
    """The cached card list and its fetch date; one API request when there is no usable cache."""
    path, meta_path = cache_files(cache_dir, api_lang)
    if refresh or not (path.is_file() and meta_path.is_file()):
        return fetch(cache_dir, api_lang)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fetched_at = str(meta["fetched_at"])
        cards = payload["data"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        die(f"cache {path} is unreadable ({e}); rerun with --refresh")
    if not isinstance(cards, list) or not cards:
        die(f"cache {path} holds no cards; rerun with --refresh")
    return cards, fetched_at


def fetch(cache_dir: Path, api_lang: str | None) -> tuple[list[dict], str]:
    url = API + (f"?language={api_lang}" if api_lang else "")
    req = urllib.request.Request(url, headers={"User-Agent": "decklight card pack build (ygo-zero)"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            raw = r.read()
    except OSError as e:
        die(f"GET {url} failed: {e}")
    try:
        payload = json.loads(raw)
        cards = payload["data"]
    except (ValueError, KeyError, TypeError):
        die(f"GET {url}: response is not the JSON card list ({len(raw)} bytes)")
    if not isinstance(cards, list) or not cards:
        die(f"GET {url}: no cards in the response")
    bad = [c for c in cards if not isinstance(c, dict) or not isinstance(c.get("id"), int) or not isinstance(c.get("name"), str)]
    if bad:
        die(f"GET {url}: {len(bad)} cards without an id and a name")
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    cache_dir.mkdir(parents=True, exist_ok=True)
    path, meta_path = cache_files(cache_dir, api_lang)
    # Both files land by rename, so an interrupted build never leaves a cache a later run would believe.
    for target, data in (
        (path, raw),
        (meta_path, (
            json.dumps(
                {"url": url, "fetched_at": fetched_at, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()},
                indent=1,
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")),
    ):
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, target)
    print(f"fetched {url}: {len(cards)} cards, {len(raw) / 1e6:.1f} MB, cached {path}")
    return cards, fetched_at


def cards_by_id(cards: list[dict], what: str) -> dict[int, dict]:
    """Every id the API exposes for a card: the card's own id and its alternate arts (`card_images[].id`)."""
    out: dict[int, dict] = {}
    for card in cards:
        images = card.get("card_images") or [{"id": card["id"]}]
        for image in images:
            cid = image.get("id") if isinstance(image, dict) else None
            if not isinstance(cid, int):
                die(f"{what}: card {card['id']} has an image entry without an id")
            if cid in out and out[cid] is not card:
                die(f"{what}: id {cid} is claimed by two cards ({out[cid]['id']}, {card['id']})")
            out[cid] = card
    return out


# --------------------------------------------------------------------------------------- table


def our_codes(cdb: Path) -> dict[int, int]:
    """`id -> alias` from our `datas` table (alias 0 = none); an aliased code is an alternate art of its base."""
    if not cdb.is_file():
        die(f"missing {cdb}")
    con = sqlite3.connect(f"file:{cdb}?mode=ro", uri=True)
    try:
        rows = {int(i): int(a or 0) for i, a in con.execute("SELECT id, alias FROM datas")}
    except sqlite3.Error as e:
        die(f"{cdb}: {e}")
    finally:
        con.close()
    if not rows:
        die(f"{cdb} has no datas rows")
    return rows


def translated_rows(
    cards: list[dict], english: list[dict], ours: dict[int, int]
) -> tuple[list[tuple], list[int], list[int], dict[str, int]]:
    """Rows for the codes whose text differs from English; the codes without one, by reason.

    A field is NULL when the locale's record is missing, the field is empty, or it is identical to English (then
    the reader shows the English text with the "EN" marker). A card with no translated field gets no row.

    The alias is only a stand-in for a code YGOPRODeck does not know at all: BabelCDB also uses `alias` for cards
    whose name is *treated as* another card's (A Legendary Ocean -> Umi, Odd-Eyes Arcray Dragon -> Supreme King
    Z-ARC), and borrowing that card's text would be wrong. A code YGOPRODeck knows reads its own record (its
    alternate arts are already the same record through `card_images`)."""
    by_code, by_en = cards_by_id(cards, "locale"), cards_by_id(english, "english")
    rows: list[tuple] = []
    no_record: list[int] = []
    same_text: list[int] = []
    missing_by_archetype: dict[str, int] = {}
    for code in sorted(ours):
        alias = ours[code]
        known = code in by_en
        rec = by_code.get(code) if known else (by_code.get(alias) if alias else None)
        eng = by_en.get(code) if known else (by_en.get(alias) if alias else None)
        if rec is None or eng is None:
            no_record.append(code)
            archetype = str((eng or {}).get("archetype") or (rec or {}).get("archetype") or "(none)")
            missing_by_archetype[archetype] = missing_by_archetype.get(archetype, 0) + 1
            continue
        values = tuple(rec.get(f) if rec.get(f) and rec.get(f) != eng.get(f) else None for f in FIELDS)
        if not any(values):
            # The locale has the card but nothing is translated (a copy of the English text is not a translation).
            same_text.append(code)
            archetype = str(eng.get("archetype") or "(none)")
            missing_by_archetype[archetype] = missing_by_archetype.get(archetype, 0) + 1
            continue
        rows.append((code, *values))
    return rows, no_record, same_text, missing_by_archetype


def write_table(path: Path, rows: list[tuple], meta: dict[str, str]) -> None:
    """One SQLite file, built fresh next to its destination and moved into place (never a half-written table)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute(
            "CREATE TABLE texts (id INTEGER PRIMARY KEY, name TEXT, desc TEXT, "
            "pend_desc TEXT, monster_desc TEXT)"
        )
        con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        con.executemany(f"INSERT INTO texts ({', '.join(TEXT_COLS)}) VALUES (?,?,?,?,?)", rows)
        con.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", sorted(meta.items()))
        con.commit()
    finally:
        con.close()
    os.replace(tmp, path)


def read_table(path: Path) -> tuple[list[tuple], dict[str, str]]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = list(con.execute(f"SELECT {', '.join(TEXT_COLS)} FROM texts ORDER BY id"))
        meta = dict(con.execute("SELECT key, value FROM meta"))
    finally:
        con.close()
    return rows, meta


# --------------------------------------------------------------------------------------- report


def ydk_codes(decks_dir: Path | None) -> dict[str, set[int]]:
    """`deck file -> card codes` for every `.ydk` (the coverage report); empty when the dir is absent."""
    out: dict[str, set[int]] = {}
    if decks_dir is None or not decks_dir.is_dir():
        return out
    for path in sorted(decks_dir.glob("*.ydk")):
        codes: set[int] = set()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "!")) and line.isdigit():
                codes.add(int(line))
        if codes:
            out[path.stem] = codes
    return out


def run(
    lang: str,
    *,
    cache_dir: Path = DEFAULT_CACHE,
    cdb: Path = DEFAULT_CDB,
    out_root: Path = DEFAULT_OUT,
    decks_dir: Path | None = DEFAULT_DECKS,
    refresh: bool = False,
) -> dict:
    """Fetch-or-cache, map, write `<out_root>/locale/<lang>/texts.cdb`, and return the report."""
    if lang not in API_LANG:
        die(f"no YGOPRODeck language for {lang!r} (supported: {', '.join(API_LANG)})")
    api_lang = API_LANG[lang]
    cards, fetched_at = read_cache(cache_dir, api_lang, refresh)
    english, _ = read_cache(cache_dir, None, refresh)
    ours = our_codes(cdb)
    rows, no_record, same_text, missing_by_archetype = translated_rows(cards, english, ours)
    if not rows:
        die(f"{lang}: no card text differs from English ({len(cards)} source cards)")

    out = out_root / "locale" / lang / "texts.cdb"
    meta = {
        "count": str(len(rows)),
        "fetched_at": fetched_at,
        "lang": lang,
        "source": SOURCE,
    }
    write_table(out, rows, meta)
    # Read the file back: a build that cannot be read is not a build (same rows, same meta).
    back, back_meta = read_table(out)
    if back != rows or back_meta != meta:
        die(f"{out}: written table does not read back ({len(back)} rows vs {len(rows)})")

    translated = {r[0] for r in rows}
    field_counts = {f: sum(1 for r in rows if r[i + 1] is not None) for i, f in enumerate(FIELDS)}
    decks = ydk_codes(decks_dir)
    deck_total = {c for codes in decks.values() for c in codes}
    deck_rows = [len(codes & translated) / len(codes) for codes in decks.values()]

    def pct(n: int, of: int) -> str:
        return f"{n}/{of} ({100.0 * n / of:.1f} %)" if of else f"{n}/0"

    print(f"{lang}: {len(rows)} rows -> {out} ({out.stat().st_size / 1e6:.2f} MB), source {SOURCE}, fetched_at {fetched_at}")
    print(f"  fields translated (of {len(rows)} rows): {field_counts}")
    print(f"  our cards.cdb: {pct(len(rows), len(ours))} with translated text; {pct(len(no_record), len(ours))} without a locale record")
    if same_text:
        print(f"  {len(same_text)} codes have a locale record identical to English ({len(same_text)} skipped)")
    print(f"  decks/pool: {len(decks)} decks, {pct(len(deck_total & translated), len(deck_total))} of their distinct cards")
    if deck_rows:
        print(f"  per-deck coverage: min {100 * min(deck_rows):.1f} %, mean {100 * sum(deck_rows) / len(deck_rows):.1f} %, max {100 * max(deck_rows):.1f} %")
    if missing_by_archetype:
        top = sorted(missing_by_archetype.items(), key=lambda kv: (-kv[1], kv[0]))
        print(f"  no translation by archetype ({len(top)} archetypes): " + ", ".join(f"{a} {n}" for a, n in top[:12]))
    report = {
        "lang": lang,
        "path": str(out.relative_to(ROOT) if out.is_relative_to(ROOT) else out),
        "bytes": out.stat().st_size,
        "rows": len(rows),
        "fields": field_counts,
        "ours": len(ours),
        "no_record": len(no_record),
        "same_text": len(same_text),
        "archetypes": len(missing_by_archetype),
        "missing_by_archetype": missing_by_archetype,
        "decks": {
            "decks": len(decks),
            "cards": len(deck_total),
            "translated": len(deck_total & translated),
            "coverage": len(deck_total & translated) / len(deck_total) if deck_total else 0.0,
        },
    }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build locale/<tag>/texts.cdb from YGOPRODeck card text")
    ap.add_argument("--lang", required=True, help=f"app locale tag ({', '.join(API_LANG)})")
    ap.add_argument("--refresh", action="store_true", help="re-fetch the cached API lists")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output root (table at <out>/locale/<tag>/texts.cdb; default {DEFAULT_OUT})")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help=f"API cache dir (default {DEFAULT_CACHE})")
    ap.add_argument("--cdb", type=Path, default=DEFAULT_CDB, help="our cards.cdb (which codes exist; alias)")
    ap.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS, help="decks for the coverage report (default decks/pool)")
    ap.add_argument("--no-decks", action="store_true", help="skip the decks coverage report")
    a = ap.parse_args(argv)
    report = run(
        a.lang,
        cache_dir=a.cache_dir,
        cdb=a.cdb,
        out_root=a.out,
        decks_dir=None if a.no_decks else a.decks_dir,
        refresh=a.refresh,
    )
    # The full gap list (447 archetypes on the real list) is in the returned dict; the log gets the summary.
    summary = {k: v for k, v in report.items() if k != "missing_by_archetype"}
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
