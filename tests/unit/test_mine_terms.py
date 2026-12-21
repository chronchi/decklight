"""pt-BR term mining (`scripts/app/mine_terms.py`) and its glossary table.

A six-card fixture seeds two `cardinfo-*.json` caches, so the miner runs offline: three cards whose English text
says "Special Summon" and whose Portuguese text prints "Invocação-Especial", three that do not, one of them with an
untranslated Portuguese entry (English residue must not become a candidate). The table tests guard the shipped
`web/i18n/glossary/pt-BR.tsv`: shape, kinds, unique terms, and the "low evidence" rule for thin support.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "app"))
from scripts.app import mine_terms as MT

TSV = ROOT / "web/i18n/glossary/pt-BR.tsv"
HEADER = ["en", "pt", "kind", "evidence", "example", "note"]


def _card(cid: int, desc: str) -> dict:
    return {"id": cid, "name": f"Card {cid}", "desc": desc}


@pytest.fixture
def fixture(tmp_path: Path) -> Path:
    """Six aligned cards; 1006 has no Portuguese text (YGOPRODeck left it in English)."""
    english = [
        _card(1001, "Special Summon this card from your hand."),
        _card(1002, "Special Summon 1 monster from your GY."),
        _card(1003, "You can Special Summon it."),
        _card(1004, "Destroy 1 monster your opponent controls."),
        _card(1005, "Destroy all Spell and Trap Cards."),
        _card(1006, "Destroy 1 card; Special Summon this card from your Pendulum Zone."),
    ]
    portuguese = [
        _card(1001, "Invoque este card por Invocação-Especial da sua mão."),
        _card(1002, "Invoque por Invocação-Especial 1 monstro do seu Cemitério."),
        _card(1003, "Você pode Invocá-lo por Invocação-Especial."),
        _card(1004, "Destrua 1 monstro que seu oponente controla."),
        _card(1005, "Destrua todos os Cards de Magia e Armadilha."),
        _card(1006, "If you control no monsters: You can Special Summon this card from your Pendulum Zone."),
    ]
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "cardinfo-en.json").write_text(json.dumps({"data": english}), encoding="utf-8")
    (cache / "cardinfo-pt.json").write_text(json.dumps({"data": portuguese}), encoding="utf-8")
    return cache


@pytest.fixture
def miner(fixture: Path) -> MT.Miner:
    return MT.Miner(MT.load_pairs(fixture, "pt-BR"))


def test_load_pairs_aligns_on_passcode_and_skips_missing_text(fixture: Path):
    pairs = MT.load_pairs(fixture, "pt-BR")
    assert [p.passcode for p in pairs] == [1001, 1002, 1003, 1004, 1005, 1006]


def test_special_summon_is_mined_from_its_cards(miner: MT.Miner):
    term = MT.Term("Special Summon", "summon")
    p, n, hits = miner.mine(term)
    assert (p, n) == (4, 2)
    top = hits[0]
    assert top.pt == "invocação-especial"
    assert top.pos == 3  # 1006's Portuguese text is English, so it contributes no candidate
    assert top.examples == (1001, 1002)
    assert top.score > 2


def test_english_residue_is_not_mined(miner: MT.Miner, fixture: Path):
    assert miner.doc_grams[5] == set(), "the untranslated card must contribute no Portuguese n-gram"
    grams = set().union(*miner.doc_grams)
    assert "pendulum zone" not in grams


def test_destroy_picks_the_printed_verb(miner: MT.Miner):
    _, _, hits = miner.mine(MT.Term("Destroy", "mechanic"))
    by_pt = {h.pt: h for h in hits}
    assert by_pt["destrua"].pos == 2
    assert hits[0].pt == "destrua" and hits[0].pos == 2


def test_term_pattern_covers_inflections_and_case():
    pat = MT.term_pattern(MT.Term("Special Summon", "summon"))
    assert pat.search("Special Summoned this card")
    assert pat.search("Special Summoning")
    assert not pat.search("Special Summonses")
    dark = MT.term_pattern(MT.Term("DARK", "attribute", case_sensitive=True))
    assert dark.search("1 DARK monster") and not dark.search("a dark room")
    # A multi-word term must not match across a word boundary.
    assert not MT.term_pattern(MT.Term("Set", "summon")).search("Settled")


def test_n_grams_keep_compounds_and_drop_stopword_only_ones():
    grams = MT.n_grams("Invoque por Invocação-Especial da sua mão", 4)
    assert "invocação-especial" in grams
    assert "por invocação-especial" in grams
    assert "da sua" not in grams  # only stopwords
    assert all("." not in g and "," not in g for g in grams)


def test_pt_sentences_splits_and_drops_english():
    text = "If you control no monsters: You can Special Summon this card. Destrua 1 monstro que você controla."
    assert MT.pt_sentences(text) == ["Destrua 1 monstro que você controla."]


def test_report_has_two_examples_and_columns(miner: MT.Miner):
    terms = [MT.Term("Special Summon", "summon")]
    lines = MT.report(miner, terms, top=3, min_rate=0.02).splitlines()
    assert lines[0].split("\t") == ["en", "kind", "candidate", "pos", "neg", "score", "examples"]
    first = lines[1].split("\t")
    assert first[2] == "invocação-especial" and len(first[6].split(",")) == 2


def _tsv(tmp_path: Path, rows: list[list[str]]) -> Path:
    path = tmp_path / "glossary.tsv"
    path.write_text("\n".join("\t".join(r) for r in [HEADER] + rows) + "\n", encoding="utf-8")
    return path


def test_verify_accepts_a_correct_row(miner: MT.Miner, tmp_path: Path):
    terms = {"special summon": MT.Term("Special Summon", "summon")}
    path = _tsv(tmp_path, [["Special Summon", "Invocação-Especial", "summon", "3/4", "1001", "s.f."]])
    assert MT.verify(miner, terms, path) == 0


def test_verify_rejects_wrong_evidence_and_unknown_phrase(miner: MT.Miner, tmp_path: Path):
    terms = {"special summon": MT.Term("Special Summon", "summon")}
    wrong = _tsv(tmp_path, [["Special Summon", "Invocação-Especial", "summon", "2/4", "1001", "s.f."]])
    assert MT.verify(miner, terms, wrong) == 1
    unknown = _tsv(tmp_path, [["Special Summon", "Invocação Normal", "summon", "0/4", "", "s.f."]])
    assert MT.verify(miner, terms, unknown) == 1


def test_verify_allows_a_no_evidence_row_marked_low(miner: MT.Miner, tmp_path: Path):
    terms = {"special summon": MT.Term("Special Summon", "summon")}
    path = _tsv(tmp_path, [["Special Summon", "Reforço Especial", "summon", "0/4", "", "low evidence - not printed"]])
    assert MT.verify(miner, terms, path) == 0


def test_inventory_covers_the_glossary_and_the_card_frame_vocabulary():
    terms = MT.inventory()
    by_en = {t.en: t for t in terms}
    assert {"Chain", "Special Summon", "Effect Monster", "Target", "Field Spell", "Counter Trap"} <= set(by_en)
    assert by_en["Special Summon"].kind == "summon"
    assert by_en["DARK"].case_sensitive and by_en["DARK"].kind == "attribute"
    attributes = [t for t in terms if t.kind == "attribute"]
    assert len(attributes) == 7
    types = {t.en for t in terms if t.kind == "monster_type"}
    assert len(types) == 25 and {"Dragon", "Spellcaster", "Illusion", "Cyberse"} <= types
    assert all(t.kind in MT.KINDS for t in terms)
    assert len(terms) >= 150


def test_shipped_tsv_shape_and_low_evidence_rule():
    lines = TSV.read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == HEADER
    rows = [line.split("\t") for line in lines[1:] if line.strip()]
    assert len(rows) >= 150
    assert len({r[0] for r in rows}) == len(rows), "one row per English term"
    for en, pt, kind, evidence, example, note in rows:
        assert en and pt and note, f"{en}: empty cell"
        assert kind in MT.KINDS, f"{en}: kind {kind}"
        support, total = evidence.split("/")
        assert support.isdigit() and total.isdigit(), f"{en}: evidence {evidence}"
        assert example == "" or example.isdigit(), f"{en}: example {example}"
        assert int(support) <= int(total), f"{en}: support above total"
        if int(support) < 20:
            assert MT.LOW in note, f"{en}: {support} supporting cards but no low-evidence note"
