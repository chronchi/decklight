"""Build the Android app's data archives (A6): everything `decklight-server` reads, laid out as in the repo.

The app embeds one archive per unit (each tree below, plus one for FILES) into the app library and unpacks only the
units whose content hash changed (rust/app/src-tauri/src/lib.rs). CardScripts is shipped as one `DLSPACK1` file
(`third_party/CardScripts.pack`) for the engine, and as its tree too (`belief` unit): the product's belief
reconstruction (tsoj's, inside libocgcore_rs.so) reads the `.lua` files and `lua_fixes` itself. `assets.json` lists
the units in a fixed order (`web` first, so the client can be served while the rest unpacks), each with its archive,
content id, startup phase (`shell`, then `library`, then `bot`) and the paths the app checks after unpacking that
unit. Card images are never included (ADR 0010 / the plan's "Card images").

    uv run python scripts/app/build_app_assets.py [--out data/cache/app/apk]
"""

import argparse
import gzip
import hashlib
import io
import json
import re
import struct
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACK_SOURCE = "config/app/pack_source.json"  # {url, manifest_sha256}; gitignored, written by the dogfood build
PRODUCT_CKPT = "data/cache/ppoB40/best.pt"  # scripts/app/product.sh PRODUCT_CKPT; the onnx unit must be exported from it

# (unit name, tree). The first unit is always the client itself: the gate serves it before the rest is ready.
TREES = [
    ("web", "web"),
    ("babelcdb", "third_party/BabelCDB"),
    ("cardscripts", "third_party/CardScripts"),
    # The belief reconstruction inside libocgcore_rs.so (mode: product) reads the card scripts as *files* and
    # lua_fixes, unlike the engine, which reads the DLSPACK1 pack above (both come from the same tree, so a card
    # update unpacks both; this unit is unpacked after `cardscripts`).
    ("belief", ""),  # curated: third_party/CardScripts + third_party/tsoj-belief/lua_fixes
    # The product's nets (scripts/app/product.sh: ppoB40 policy + value_p2 value), what server.rs Config points the bot at.
    ("onnx", "data/cache/onnx/ppoB40"),
    ("decks-pool", ""),  # curated: manifest + starters + every deck the phone references (see curated_decks)
    ("decks-gauntlet", "decks/gauntlet"),
    # EDOPro's banlists: the room rows name the list and a join checks the deck against it (`online.rs`
    # known_banlists, plan §6.7).
    ("lflists", "config/app/lflists"),
    # The public deck prior the belief worlds draw the opponent's list from (never the human's list): the 500-list
    # unit built by `decklight catalog prior` (plan §4.2/§5.1). A `/2` card pack can override it at startup.
    ("decks-prior", "data/cache/wsp_prior/public"),
    ("primers", "data/primers/studied"),
]
FILES_UNIT = "card-data"
LOCALE_DIR = "data/cache/app/locale"  # locale/<tag>/texts.cdb, built by scripts/app/build_card_text.py (§6)
FILES = [
    "LICENSE",
    "NOTICE",
    "config/app/prebuilt_decks.txt",
    "config/wsp/s1_lookup.json",  # the product's S1 trigger (server.rs s1_table)
    "third_party/edopro-strings.conf",
    "data/cards/emb/qwen3-0.6b-d512.npz",
    "src/decklight/web/winchance_calib.json",
    "src/decklight/web/deck_index.json",
    "src/decklight/web/deck_coverage.json",
    "src/decklight/web/content_sources.json",
    "src/decklight/web/puzzles.json",
    "src/decklight/web/primers.json.gz",
    # Sample games (Ask replay/bot_view and the games list; never the user's history): replay.rs writes_sample_games.
    "config/samples/games/sample-1.match.json.gz",
    "config/samples/games/sample-2.match.json.gz",
    "config/samples/games/sample-3.match.json.gz",
    "config/samples/games/sample-4.match.json.gz",
    "config/samples/games/sample-5.match.json.gz",
    "config/samples/games/sample-6.match.json.gz",
]

# When the app unpacks a unit (rust/app/src-tauri/src/lib.rs): `shell` is the client itself (served the moment it is
# in place), `library` everything the engine, deck catalog and lobby need before the socket opens, `bot` the product's
# belief data and the fast opponent's prior, unpacked by the background loader after the client can connect. `onnx`
# stays in `library` so the lobby can derive the model id before the bot is ready; only its warming is deferred.
PHASE = {
    "web": "shell",
    "babelcdb": "library",
    "cardscripts": "library",
    "decks-pool": "library",
    "decks-gauntlet": "library",
    "lflists": "library",
    "primers": "library",
    "onnx": "library",
    FILES_UNIT: "library",
    "decks-prior": "bot",
    "belief": "bot",
}

# Checked by the app after unpacking this unit (and again when its marker says it is up to date): a missing one is a
# startup error, not a half-working app. Each path must be inside what the unit unpacks (`remove`).
REQUIRED = {
    "web": [
        "web/index.html",
        "web/vendor/markdown-it/markdown-it.esm.min.mjs",
    ],
    "babelcdb": ["third_party/BabelCDB/cards.cdb"],
    "cardscripts": ["third_party/CardScripts.pack"],
    "belief": ["third_party/CardScripts", "third_party/tsoj-belief/lua_fixes"],
    "onnx": [
        "data/cache/onnx/ppoB40/manifest.json",
        "data/cache/onnx/ppoB40/policy.onnx",
        "data/cache/onnx/ppoB40/value.onnx",
    ],
    "decks-pool": ["decks/pool"],
    "decks-gauntlet": ["decks/gauntlet"],
    "lflists": ["config/app/lflists"],
    "decks-prior": ["data/cache/wsp_prior/public"],
    "primers": ["data/primers/studied"],
    FILES_UNIT: FILES,
}
SKIP_PARTS = {".git", "__pycache__", "ci", ".github"}


def die(msg: str) -> None:
    print(f"ALERT build_app_assets: {msg}", file=sys.stderr)
    sys.exit(2)


def files_of(rel: str) -> list[Path]:
    p = ROOT / rel
    if not p.is_dir():
        die(f"missing {rel}")
    return sorted(f for f in p.rglob("*") if f.is_file() and not SKIP_PARTS & set(f.relative_to(ROOT).parts))


def locale_text_files() -> list[str]:
    """The per-locale card-text tables (`locale/<tag>/texts.cdb`, scripts/app/build_card_text.py) to ship.

    They live in a build cache, so a checkout without a run of that script has none: that is a startup with English
    card text in a Portuguese UI, which must fail here instead of shipping half-localized (plan §6)."""
    d = ROOT / LOCALE_DIR
    found = sorted(p.relative_to(ROOT).as_posix() for p in d.glob("*/texts.cdb")) if d.is_dir() else []
    if not any(f.startswith(f"{LOCALE_DIR}/pt-BR/") for f in found):
        die(
            f"missing {LOCALE_DIR}/pt-BR/texts.cdb: run scripts/release/fetch_release.sh (the decklight-serve "
            "asset carries it) or build it with scripts/app/build_card_text.py --lang pt-BR"
        )
    return found


PACK_MAGIC = b"DLSPACK1"


def build_scripts_pack(tree: str, out: Path) -> tuple[bytes, int]:
    """CardScripts -> one `DLSPACK1` file: magic, u32 count, {u16 name_len, name, u64 offset, u32 len}, bytes.
    Entries are sorted by their path relative to the tree; offsets are absolute in the pack."""
    base = ROOT / tree
    if not base.is_dir():
        die(f"missing {tree}")
    entries = []
    for p in files_of(tree):
        rel = p.relative_to(base).as_posix()
        entries.append((rel.encode(), p.read_bytes()))
    entries.sort(key=lambda e: e[0])
    header = 8 + 4 + sum(2 + len(name) + 8 + 4 for name, _ in entries)
    parts = [PACK_MAGIC, struct.pack("<I", len(entries))]
    offset = header
    for name, data in entries:
        parts.append(struct.pack("<H", len(name)))
        parts.append(name)
        parts.append(struct.pack("<QI", offset, len(data)))
        offset += len(data)
    head = b"".join(parts)
    assert len(head) == header
    pack = head + b"".join(data for _, data in entries)
    out.write_bytes(pack)
    return pack, len(entries)


def archive_entries(entries: list[tuple[str, bytes]]) -> tuple[bytes, int]:
    """One deterministic .tar.gz for these (repo-relative name, bytes) pairs."""
    buf = io.BytesIO()
    # Fixed mtime/owner and gzip mtime 0: the same inputs give the same archive and id.
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel, data in entries:
                ti = tarfile.TarInfo(rel)
                ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
                tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue(), len(entries)


def archive_of(paths: list[Path]) -> tuple[bytes, int]:
    """One deterministic .tar.gz for these repo-relative files. Returns (blob, entries)."""
    entries = [(p.relative_to(ROOT).as_posix(), p.read_bytes()) for p in paths]
    return archive_entries(entries)


def check_units(
    units: list[tuple[str, list[Path], list[str]]], required: dict[str, list[str]] | None = None
) -> None:
    """Every unit's phase and required paths are the ones it ships: a typo must fail the build, not the phone."""
    required = REQUIRED if required is None else required
    names = {name for name, _, _ in units}
    if names != set(PHASE):
        die(f"units {sorted(names)} do not match the phase table {sorted(PHASE)}")
    if {PHASE[n] for n in names} != {"shell", "library", "bot"}:
        die(f"the phase table must cover shell, library and bot: {PHASE}")
    for name, _, removes in units:
        need = required.get(name) or die(f"unit {name} has no required paths")
        for rel in need:
            if not any(rel == r or rel.startswith(r + "/") for r in removes):
                die(f"unit {name}: required {rel} is not inside what it unpacks ({removes})")
            # The scripts pack is generated by this script, not a checkout file.
            if rel != "third_party/CardScripts.pack" and not (ROOT / rel).exists():
                die(f"unit {name}: required {rel} is missing")


STARTER_DECKS = ("blue-eyes", "branded")
PREBUILT = ROOT / "config/app/prebuilt_decks.txt"


def read_prebuilt() -> list[str]:
    if not PREBUILT.is_file():
        die(f"missing {PREBUILT.relative_to(ROOT)}")
    stems = [
        line.strip()
        for line in PREBUILT.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not stems:
        die(f"{PREBUILT.relative_to(ROOT)} lists no decks")
    return stems


def puzzle_stems() -> set[str]:
    path = ROOT / "src/decklight/web/puzzles.json"
    try:
        puzzles = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        die(f"puzzles.json unreadable ({e})")
    return {d for p in puzzles for d in p.get("decks", []) if isinstance(d, str)}


def curated_decks() -> tuple[list[Path], dict[str, str]]:
    """The pool/newcards files the phone uses: the prebuilt manifest, the starters, and every puzzle deck.
    Gauntlet and primer decks stay in their own units, so only their absent pool/newcards copies are skipped."""
    reasons: dict[str, str] = {}
    for stem in read_prebuilt():
        reasons.setdefault(stem, "manifest")
    for stem in STARTER_DECKS:
        reasons.setdefault(stem, "starter")
    for stem in sorted(puzzle_stems()):
        reasons.setdefault(stem, "puzzle")
    paths: list[Path] = []
    kept: dict[str, str] = {}
    missing: list[str] = []
    for stem, why in reasons.items():
        for sub in ("pool", "newcards"):
            p = ROOT / "decks" / sub / f"{stem}.ydk"
            if p.is_file():
                paths.append(p)
                kept[stem] = why
                break
        else:
            in_other = (ROOT / "decks/gauntlet" / f"{stem}.ydk").is_file() or (
                ROOT / "data/primers/studied/decks" / f"{stem}.ydk"
            ).is_file()
            if not in_other:
                missing.append(stem)
    if missing:
        die(f"deck stems not in decks/pool|newcards|gauntlet|primers: {sorted(missing)}")
    paths.sort(key=lambda p: p.relative_to(ROOT).as_posix())
    return paths, kept


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "unit"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/cache/app/apk"))
    ap.add_argument("--list", action="store_true", help="print the curated deck files and exit")
    ap.add_argument(
        "--release",
        action="store_true",
        help="release build: never ship config/app/pack_source.json (stock card data only)",
    )
    a = ap.parse_args()
    out = Path(a.out)

    # The shipped nets must be the product's policy (scripts/app/product.sh PRODUCT_CKPT), not a stale export.
    onnx_dir = ROOT / dict(TREES)["onnx"]
    inputs = json.loads((onnx_dir / "manifest.json").read_text())["inputs"]
    if PRODUCT_CKPT not in inputs:
        raise SystemExit(f"ALERT build_app_assets: {onnx_dir} was exported from {sorted(inputs)}, not {PRODUCT_CKPT}")
    print(f"onnx: {onnx_dir.name} policy {PRODUCT_CKPT} sha256 {inputs[PRODUCT_CKPT][:12]}")

    curated, kept = curated_decks()
    why = {w: sum(1 for v in kept.values() if v == w) for w in ("manifest", "starter", "puzzle")}
    pool_n = sum(1 for p in curated if p.parent.name == "pool")
    print(
        f"decks-pool: {len(curated)} curated files ({pool_n} pool, {len(curated) - pool_n} newcards; "
        f"manifest {why['manifest']}, starters {why['starter']}, puzzles {why['puzzle']})"
    )
    for stem in sorted(kept):
        if kept[stem] != "manifest":
            print(f"  keep {stem}: {kept[stem]}")
    if a.list:
        return

    out.mkdir(parents=True, exist_ok=True)
    # CardScripts ships as one pack: the engine reads the few hundred scripts a duel needs straight from it,
    # instead of the app writing ~23k files on first launch (NOTEBOOK 2026-11-12).
    pack, pack_count = build_scripts_pack("third_party/CardScripts", out / "CardScripts.pack")
    print(f"cardscripts.pack: {pack_count} entries, {len(pack) / 1e6:.1f} MB")

    units = []
    for name, t in TREES:
        if name == "cardscripts":
            # The pack only: the CardScripts directory is its own unit now (the belief reconstruction reads it).
            units.append((name, [], ["third_party/CardScripts.pack"]))
        elif name == "decks-pool":
            units.append((name, [], ["decks/pool"]))
        elif name == "belief":
            paths: list[Path] = files_of("third_party/CardScripts") + files_of("third_party/tsoj-belief/lua_fixes")
            units.append((name, paths, ["third_party/CardScripts", "third_party/tsoj-belief/lua_fixes"]))
        else:
            units.append((name, [t], [t]))
    locales = locale_text_files()
    print(f"card-data: {len(locales)} locale text tables ({', '.join(Path(p).parts[-2] for p in locales)})")
    files: list[Path] = []
    for f in FILES + locales:
        if not (ROOT / f).is_file():
            die(f"missing {f}")
        files.append(ROOT / f)
    # The card-pack update source is local to the build (a private URL, gitignored); absent = no update button.
    # A release build ships stock card data only even when the lab pin is present. The unit always owns the pin
    # path for removal, so an upgrade from an install that shipped the pin removes it; it is never required.
    shipped = FILES + locales
    if not a.release and (ROOT / PACK_SOURCE).is_file():
        shipped = shipped + [PACK_SOURCE]
        files.append(ROOT / PACK_SOURCE)
    print(f"pack source: {'shipped' if PACK_SOURCE in shipped else 'none'}{' (release: stock only)' if a.release else ''}")
    removes = shipped + ([] if PACK_SOURCE in shipped else [PACK_SOURCE])
    units.append((FILES_UNIT, [], removes))
    required = {**REQUIRED, FILES_UNIT: FILES + locales}
    check_units(units, required)

    manifest = []
    total_gz = 0
    for name, trees, removes in units:
        if name == "cardscripts":
            blob, entries = archive_entries([("third_party/CardScripts.pack", pack)])
            # The unit id is the pack's own hash: re-packing identical scripts never re-unpacks it.
            sha = hashlib.sha256(pack).hexdigest()
        elif name == "decks-pool":
            blob, entries = archive_of(curated)
            sha = hashlib.sha256(blob).hexdigest()
        elif name == "belief":
            # The unit carries its file list in the `trees` slot (two trees, curated above).
            blob, entries = archive_of(trees)
            sha = hashlib.sha256(blob).hexdigest()
        else:
            paths: list[Path] = []
            for t in trees:
                paths += files_of(t)
            if name == "primers":
                # The studied primers ship without their run log (design §1.1/T10): the log names the run and machine.
                paths = [p for p in paths if p.suffix != ".log"]
            if not trees:
                paths = list(files)
            if not paths:
                die(f"unit {name} has no files")
            if name == "web" and not any(p.name == "index.html" for p in paths):
                die("web unit has no index.html")
            blob, entries = archive_of(paths)
            sha = hashlib.sha256(blob).hexdigest()
        stem = safe_name(name)
        (out / f"{stem}.tar.gz").write_bytes(blob)
        (out / f"{stem}.id").write_text(sha[:16] + "\n")
        total_gz += len(blob)
        manifest.append(
            {
                "name": name,
                "archive": f"{stem}.tar.gz",
                "id": sha[:16],
                "entries": entries,
                "phase": PHASE[name],
                "remove": removes,
                "required": required[name],
            }
        )
        print(f"{name}: {entries} entries, {len(blob) / 1e6:.1f} MB gz, {PHASE[name]}, id {sha[:16]}")

    # The global id stays for the server's art-sync token (.assets_id, read by decklight-server); the app's own
    # staleness decisions use the per-unit ids above.
    overall = hashlib.sha256("".join(f"{u['name']}:{u['id']}\n" for u in manifest).encode()).hexdigest()[:16]
    (out / "assets.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "assets.id").write_text(overall + "\n")
    for stale in ("assets.tar.gz",):
        (out / stale).unlink(missing_ok=True)
    print(
        f"assets: {len(manifest)} units, {sum(u['entries'] for u in manifest)} entries, "
        f"{total_gz / 1e6:.1f} MB gz total, id {overall}"
    )


if __name__ == "__main__":
    main()
