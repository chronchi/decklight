"""decklight.cards.porting: batching and brief rendering (no cargo, no agents)."""

from decklight.cards import porting as P


def _cards(lines):
    return [P.Card(100 + i, "pre-release", n, f"card {i}", i == 0) for i, n in enumerate(lines)]


def test_plan_batches_by_lines_and_keeps_order():
    cards = _cards([600, 500, 300, 300, 500, 90])
    batches = P.plan(cards, 1000)
    assert [[c.code for c in b] for b in batches] == [[100, 101], [102, 103, 104], [105]]
    assert [c for b in batches for c in b] == cards


def test_ncpus():
    assert P.ncpus("0") == 1
    assert P.ncpus("0-1") == 2
    assert P.ncpus("0-1,3") == 3


def test_result_reads_the_last_result_block(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "BRIEFS", tmp_path)
    assert P.result("t", 0) is None
    (tmp_path / "t-b0.log").write_text("brief text: status: done | partial\n...\n## RESULT\nstatus: partial\n")
    assert P.result("t", 0) == "partial"
    (tmp_path / "t-b0.log").write_text("## RESULT\n```\nDONE: 5: 200/200 games identical\nSKIPPED:\n")
    assert P.result("t", 0) == "done"
    (tmp_path / "t-b0.log").write_text("## RESULT\nDONE: 5: ok\nSKIPPED: 6: no PlaceFieldSpell\n")
    assert P.result("t", 0) == "partial"
    (tmp_path / "t-b0.log").write_text("## RESULT\nnothing\n")
    assert P.result("t", 0) == "none"


def test_lane_cores_share_round_robin():
    assert P.lane_cores("0-1", 2) == ["0", "1"]
    assert P.lane_cores("0-1", 4) == ["0", "1", "0", "1"]
    assert P.lane_cores("0", 3) == ["0", "0", "0"]


def test_record_keeps_the_base_and_merges_card_commits(tmp_path, monkeypatch):
    f = tmp_path / "SCRIPTS_COMMIT"
    a, b = "a" * 40, "b" * 40
    f.write_text(f"{a}\n\nWhy this base.\n")
    monkeypatch.setattr(P, "SCRIPTS_COMMIT", f)
    P.record([12, 5], b)
    P.record([12], a)
    assert P.scripts_commit() == a
    assert P.card_commits() == {5: b, 12: a}
    assert "Why this base." in f.read_text()
