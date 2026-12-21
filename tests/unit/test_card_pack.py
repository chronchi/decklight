"""A5 card-pack builder: manifest/hashes, baseline diff, and that the pack mounts as extra cards.

Fake embeddings only: the Qwen model never loads on the laptop.
"""

import hashlib
import json
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "app"))
from scripts.app import build_card_pack as BP  # noqa: E402

from decklight.engine import resources as R  # noqa: E402

CODE = 999999101


def _source(tmp_path: Path, desc: str = "Pack test card.") -> Path:
    d = tmp_path / "src"
    (d / "script").mkdir(parents=True)
    con = sqlite3.connect(d / "test.cdb")
    con.execute(
        "CREATE TABLE datas (id INT, ot INT, alias INT, setcode INT, type INT, atk INT, def INT, "
        "level INT, race INT, attribute INT, category INT)"
    )
    con.execute(
        "CREATE TABLE texts (id INT, name TEXT, desc TEXT, "
        + ", ".join(f"str{i} TEXT" for i in range(1, 17)) + ")"
    )
    con.execute("INSERT INTO datas VALUES (?, 1, 0, 0, 33, 1000, 1000, 4, 1, 16, 0)", (CODE,))
    con.execute(
        "INSERT INTO texts VALUES (" + ", ".join("?" * 19) + ")",
        (CODE, "Pack Test", desc, *["Pack string."] * 16),
    )
    con.commit()
    con.close()
    (d / "script" / f"c{CODE}.lua").write_text(
        "local s,id=GetID()\n"
        "function s.initial_effect(c)\n"
        "\tlocal e1=Effect.CreateEffect(c)\n"
        "\te1:SetDescription(aux.Stringid(id,0))\n"
        "\te1:SetType(EFFECT_TYPE_ACTIVATE)\n"
        "\te1:SetCode(EVENT_FREE_CHAIN)\n"
        "\tc:RegisterEffect(e1)\n"
        "end\n"
    )
    return d


def _prior(tmp_path: Path) -> Path:
    """The required `decks/prior/`: one list, its weights and the unit's shipped catalogue."""
    d = tmp_path / "prior"
    d.mkdir()
    (d / "a.ydk").write_text("#main\n89631139\n#extra\n")
    (d / "weights.json").write_text('{"a": 1.0}\n')
    (d / "catalog.shipped.json").write_text('{"schema": "decklight.catalog/v2"}\n')
    return d


def _build(tmp_path: Path, src: Path, name: str, prior: Path | None = None, **kw) -> tuple[Path, dict]:
    out = tmp_path / f"{name}.zip"
    manifest = BP.build_pack(
        out_zip=out, pack_id=name, source_dir=src, codes=[CODE], dim=8,
        fake_emb=True, prior_dir=prior or _prior(tmp_path), **kw,
    )
    return out, manifest


def test_pack_manifest_and_files(tmp_path):
    src = _source(tmp_path)
    out, manifest = _build(tmp_path, src, "pack-a")
    assert manifest["format"] == BP.FORMAT
    assert manifest["codes"] == [CODE]
    assert manifest["counts"]["cards"] == 1
    assert manifest["counts"]["scripts"] == 1
    assert manifest["counts"]["embeddings"] == 1
    # Same bytes as the Rust verifier's fixture test: one definition, two implementations.
    assert manifest["decks"]["content_sha256"] == "8780ef8f0bc4eea70db921250a26b002839a7ce9ab723b52094ae78a936e61d7"
    assert manifest["decks"]["catalog_sha256"] == "f1d7f4455188be057d12c70e486a67d55a6caa25d34bce8e73fc14a256053c5e"
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert {"manifest.json", "cards.cdb", "script/" + f"c{CODE}.lua", "emb.npz"} <= names
        assert {"decks/prior/a.ydk", "decks/prior/weights.json",
                "decks/prior/catalog.shipped.json"} <= names
        m = json.loads(z.read("manifest.json"))
        for f in m["files"]:
            data = z.read(f["path"])
            assert len(data) == f["size"]
            import hashlib
            assert hashlib.sha256(data).hexdigest() == f["sha256"]


def test_baseline_diff_is_empty_then_one_changed_card(tmp_path):
    src = _source(tmp_path)
    base = tmp_path / "baseline.json"
    _, first = _build(tmp_path, src, "pack-a", write_baseline=base)
    assert first["counts"]["cards"] == 1

    out2 = tmp_path / "pack-b.zip"
    m2 = BP.build_pack(
        out_zip=out2, pack_id="pack-b", source_dir=src, baseline=json.loads(base.read_text()),
        prior_dir=tmp_path / "prior", dim=8, fake_emb=True,
    )
    assert m2.get("empty") is True and not out2.exists()

    con = sqlite3.connect(src / "test.cdb")
    con.execute("UPDATE texts SET desc='Changed text.' WHERE id=?", (CODE,))
    con.commit()
    con.close()
    out3 = tmp_path / "pack-c.zip"
    m3 = BP.build_pack(
        out_zip=out3, pack_id="pack-c", source_dir=src, baseline=json.loads(base.read_text()),
        prior_dir=tmp_path / "prior", dim=8, fake_emb=True,
    )
    assert m3["codes"] == [CODE]


def test_strings_only_change_builds_a_pack(tmp_path):
    src = _source(tmp_path)
    (src / "strings.conf").write_text("!system 1000 First string.\n")
    base = tmp_path / "baseline.json"
    _build(tmp_path, src, "pack-a", write_baseline=base)
    (src / "strings.conf").write_text("!system 1000 Changed system string.\n")
    out = tmp_path / "strings.zip"
    m = BP.build_pack(
        out_zip=out, pack_id="strings", source_dir=src,
        baseline=json.loads(base.read_text()), prior_dir=tmp_path / "prior", dim=8, fake_emb=True,
    )
    assert m.get("empty") is not True
    assert m["counts"]["cards"] == 0 and m["counts"]["strings"] == 1
    with zipfile.ZipFile(out) as z:
        assert "strings.conf" in z.namelist()


def test_pack_mounts_as_extra_cards(tmp_path, monkeypatch):
    src = _source(tmp_path)
    out, _ = _build(tmp_path, src, "pack-a")
    pack_dir = tmp_path / "mounted"
    pack_dir.mkdir()
    with zipfile.ZipFile(out) as z:
        z.extractall(pack_dir)
    monkeypatch.setenv(R.EXTRA_CARDS_ENV, str(pack_dir))
    cards = R.load_cards()
    assert cards[CODE].attack == 1000
    assert R.index_scripts()[f"c{CODE}.lua"] == pack_dir / "script" / f"c{CODE}.lua"

    z = np.load(pack_dir / "emb.npz")
    assert int(z["dim"]) == 8
    assert z["codes"].tolist() == [CODE]
    assert np.isfinite(z["card"]).all() and (np.abs(z["card"]).sum(1) > 0).all()
    lua = np.load(pack_dir / "lua_desc.npz")
    assert len(lua["keys"]) >= 1 and lua["feats"].shape[1] == len(lua["cols"])


def test_a_v2_pack_without_a_prior_dir_is_refused(tmp_path):
    src = _source(tmp_path)
    with pytest.raises(SystemExit) as e:
        BP.build_pack(out_zip=tmp_path / "x.zip", pack_id="x", source_dir=src, codes=[CODE], dim=8, fake_emb=True)
    assert "prior-dir" in str(e.value)


def test_a_prior_only_change_builds_a_pack(tmp_path):
    """`decks/` is content for the "changed?" test: no card, script or string change still ships a pack."""
    src = _source(tmp_path)
    prior = _prior(tmp_path)
    base = tmp_path / "baseline.json"
    _build(tmp_path, src, "pack-a", prior=prior, write_baseline=base)
    (prior / "b.ydk").write_text("#main\n46986414\n#extra\n")
    out = tmp_path / "prior-only.zip"
    m = BP.build_pack(
        out_zip=out, pack_id="prior-only", source_dir=src,
        baseline=json.loads(base.read_text()), prior_dir=prior, dim=8, fake_emb=True,
    )
    assert m.get("empty") is not True
    assert m["counts"]["cards"] == 0
    assert m["decks"] == BP.prior_block(prior)
    assert m["decks"]["files"] == 4
    with zipfile.ZipFile(out) as z:
        assert "decks/prior/b.ydk" in z.namelist()
        assert json.loads(z.read("manifest.json"))["decks"] == m["decks"]


def _locale_dir(tmp_path: Path, tag: str = "pt-BR", data: bytes = b"SQLite format 3\ncard text\n") -> Path:
    d = tmp_path / "locale"
    (d / tag).mkdir(parents=True, exist_ok=True)
    (d / tag / "texts.cdb").write_bytes(data)
    return d


def test_locale_tables_are_packed_and_hashed(tmp_path):
    """Plan i18n.md §6: `locale/<tag>/texts.cdb` travels with the pack; the `locales` block counts and hashes it."""
    src = _source(tmp_path)
    loc = _locale_dir(tmp_path)
    out, m = _build(tmp_path, src, "pack-loc", locale_dir=loc)
    assert m["format"] == BP.FORMAT
    assert m["locales"]["count"] == 1 and m["counts"]["locales"] == 1
    entry = m["locales"]["files"][0]
    sha = hashlib.sha256((loc / "pt-BR" / "texts.cdb").read_bytes()).hexdigest()
    assert entry == {"tag": "pt-BR", "path": "locale/pt-BR/texts.cdb",
                     "size": (loc / "pt-BR" / "texts.cdb").stat().st_size, "sha256": sha}
    assert m["locales"] == BP.locale_block(loc)
    with zipfile.ZipFile(out) as z:
        assert z.read("locale/pt-BR/texts.cdb") == (loc / "pt-BR" / "texts.cdb").read_bytes()
        packed = json.loads(z.read("manifest.json"))
        assert packed["locales"] == m["locales"]
        # Ordinary pack files too: the existing verifier checks them against `files` (no extra loader code).
        listed = {f["path"]: f for f in packed["files"]}
        assert listed["locale/pt-BR/texts.cdb"]["sha256"] == sha


def test_pack_without_locale_dir_has_an_empty_block(tmp_path):
    """Readers that ignore `locales` keep loading a `/2` pack built without card-text tables."""
    src = _source(tmp_path)
    _, m = _build(tmp_path, src, "pack-a")
    assert m["format"] == BP.FORMAT
    assert m["locales"] == {"count": 0, "content_sha256": hashlib.sha256(b"").hexdigest(), "files": []}


def test_locale_only_change_builds_a_pack(tmp_path):
    src = _source(tmp_path)
    loc = _locale_dir(tmp_path)
    base = tmp_path / "baseline.json"
    _build(tmp_path, src, "pack-a", locale_dir=loc, write_baseline=base)
    (loc / "pt-BR" / "texts.cdb").write_bytes(b"SQLite format 3\ncard text v2\n")
    out = tmp_path / "loc-only.zip"
    m = BP.build_pack(
        out_zip=out, pack_id="loc-only", source_dir=src, baseline=json.loads(base.read_text()),
        prior_dir=tmp_path / "prior", locale_dir=loc, dim=8, fake_emb=True,
    )
    assert m.get("empty") is not True
    assert m["counts"]["cards"] == 0 and m["locales"]["count"] == 1
    with zipfile.ZipFile(out) as z:
        assert z.read("locale/pt-BR/texts.cdb") == b"SQLite format 3\ncard text v2\n"


def test_locale_dir_without_tables_is_refused(tmp_path):
    (tmp_path / "locale" / "pt-BR").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        BP.locale_block(tmp_path / "locale")
    assert "texts.cdb" in str(e.value)


def test_locale_tag_must_be_a_tag(tmp_path):
    loc = _locale_dir(tmp_path, tag="not a tag")
    with pytest.raises(SystemExit) as e:
        BP.locale_block(loc)
    assert "BCP-47" in str(e.value)
