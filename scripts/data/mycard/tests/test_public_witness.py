"""Bounded proof tests for the ADR 0013 conditional-public state/timing witness.

The fixture run needs the separately hashed witness build (`scripts/data/mycard/public_witness.py build`).
These tests are marker `artifact`; they do not run in the default unit suite and they never scan a
corpus or build Rust/EDOPro.
"""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

from . import witness as W

pytestmark = pytest.mark.artifact

RELEASE_PATCHES = (
    "scripts/data/mycard/patches/mycard-core-instrumentation-1a0.patch",
    "scripts/data/mycard/patches/mycard-core-metadata-v1.patch",
)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_witness_patch_is_separate_and_does_not_touch_release_patches():
    doc = W.verify_pins()
    assert doc["raw_patch"]["sha256"] == W.RAW_PATCH_SHA256
    assert doc["metadata_patch"]["sha256"] == W.METADATA_PATCH_SHA256
    text = W.WITNESS_PATCH.read_text()
    touched = {line.split()[1][2:] for line in text.splitlines() if line.startswith("+++ b/")}
    assert touched == {"card.cpp"}
    assert "public_witness::evaluate(this)" in text
    assert "query_select_info" not in text
    assert "get_message_with_meta_v1" not in text
    for rel in RELEASE_PATCHES:
        assert _sha(W.ROOT / rel) in (W.RAW_PATCH_SHA256, W.METADATA_PATCH_SHA256)


def test_witness_build_adds_only_the_test_symbols():
    patch_sha = _sha(W.WITNESS_PATCH)
    so = W.witness_build_dir(patch_sha) / "libocgcore.so"
    if not so.exists():
        pytest.fail(f"missing {so}; run `uv run python scripts/data/mycard/public_witness.py build`")
    added = _dyn_symbols(so) - _dyn_symbols(W.ORACLE)
    assert added == set(W.WITNESS_SYMBOLS)
    symbols = _dyn_symbols(so)
    assert "query_select_info" not in symbols
    assert "get_message_with_meta_v1" not in symbols


def _dyn_symbols(path) -> set[str]:
    import subprocess
    p = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True, check=True)
    return {line.split()[-1] for line in p.stdout.splitlines() if line.strip()}


def test_state_and_timing_fixtures():
    patch_sha = _sha(W.WITNESS_PATCH)
    build = W.witness_build_dir(patch_sha)
    if not (build / "libocgcore.so").exists():
        pytest.fail(f"missing {build}; run `uv run python scripts/data/mycard/public_witness.py build`")
    result = W.run_cases(build)
    assert result["ok"], json.dumps(result["issues"], indent=1)
    assert result["numbers"]["failed"] == 0
    # The three decisive state/timing cases must have produced real bit changes.
    assert result["arms"]["a_flag_isolated_card"]["isolated"] is False
    assert result["arms"]["a_id_isolated_card"]["isolated"] is False
    assert result["arms"]["decision2_between"]["isolated_d2_public"] is False
    assert result["cases"]["reveal"]["write"]["row"]["public"] is True
    assert result["cases"]["reveal"]["nowrite"]["row"]["public"] is False
    # Isolation mechanisms that the release would need stay explicitly unapproved.
    assert result["isolation"]["fork_child"].startswith("UNVERIFIED")
    assert "NO release contract" in result["isolation"]["release"]


def _later_build():
    build = W.witness_build_dir(_sha(W.WITNESS_PATCH))
    if not (build / "libocgcore.so").exists():
        pytest.fail(f"missing {build}; run `uv run python scripts/data/mycard/public_witness.py build`")
    return build


def test_later_legal_action_fixture():
    result = W.run_later_action(_later_build())
    assert result["status"] == "pass", json.dumps(
        {"issues": result["issues"], "inconclusive": result.get("inconclusive")}, indent=1)
    assert result["numbers"]["failed"] == 0
    assert result["first_byte_difference"] is None
    diff = result["first_option_difference"]
    assert diff is not None and diff["index"] == 0 and diff["codes"] == [None, None, W.LATER]
    assert [o["code"] for o in result["arms"]["witness_on"]["d2_options"]] == [W.LATER]
    assert [o["code"] for o in result["arms"]["oracle"]["d2_options"]] == []
    assert [o["code"] for o in result["arms"]["witness_off"]["d2_options"]] == []
    assert [o["code"] for o in result["arms"]["control_nowrite"]["d2_options"]] == []
    assert [o["code"] for o in result["arms"]["control_wrong_card"]["d2_options"]] == []
    assert result["arms"]["control_no_query"]["diagnostics"]["rows"] == 0
    row = result["arms"]["witness_on"]["query"]["rows"][0]
    assert row["evaluated"] is True and row["effect"] is True and row["zone"] == 0
    assert row["controller"] == 0 and row["loc"] == W.H.LOCATION_HAND and row["position"] == 0x0A
    assert result["reader_control"]["write_on"][0]["public"] is True
    assert result["reader_control"]["write_off"][0]["public"] is False


def test_later_legal_action_unavailable_window_is_inconclusive(monkeypatch):
    def unavailable(d, idle1):
        return {"window": "unavailable", "window_detail": "injected for the test",
                "idle2": None, "starter_index": None}

    monkeypatch.setattr(W, "_later_tail", unavailable)
    result = W.run_later_action(_later_build())
    assert result["status"] == "inconclusive"
    assert result["ok"] is False
    assert result["inconclusive"]["d1_write_established"] is True


def test_later_legal_action_edo_arm():
    result = W.run_later_action_edo(_later_build())
    assert result["status"] == "pass", json.dumps(
        {"issues": result["issues"], "classification": result["classification"]}, indent=1)
    assert result["numbers"]["failed"] == 0
    # The EDOPro arm offers the same reader only after the same D1 query and starter action.
    assert [o["code"] for o in result["arms"]["edo"]["d2_options"]] == [W.LATER]
    assert [o["code"] for o in result["arms"]["edo_no_query"]["d2_options"]] == []
    assert [o["code"] for o in result["arms"]["edo_no_write"]["d2_options"]] == []
    assert [o["code"] for o in result["arms"]["edo_setflag"]["d2_options"]] == [W.LATER]
    # The D1 condition reached the write inside EDOPro: public on a face-down hand card, the
    # effect made available, and the flag probe flipping with the query only.
    q = result["arms"]["edo"]["query"]
    assert q["has_query_is_public"] is True
    assert q["card"]["code"] == W.A_WRITE
    assert q["card"]["public"] is True and q["card"]["position"] == W.POS_FACEDOWN
    assert result["arms"]["edo_probe_on"]["reader"]["card"]["public"] is True
    assert result["arms"]["edo_probe_off"]["reader"]["card"]["public"] is False
    assert result["classification"] == {
        "fixture_support": "supported", "missing": [], "d2_observation": "offered",
        "write_reached": True, "support_control": "reader_offered_after_direct_flag", "reason": None}
    # Only the intended difference: the D2 list; witness-on and EDOPro agree on everything else.
    assert result["comparison"]["differences"]["witness_on_vs_edo"] == []
    assert result["comparison"]["differences"]["witness_off_vs_edo"] == ["d2"]
    assert result["first_option_difference"]["index"] == 0
    assert result["first_option_difference"]["codes"] == [None, None, W.LATER, W.LATER]
    assert result["mycard_replay"]["matches"] is True
    assert result["evidence_before"] == result["evidence_after"]
    assert "NO release contract" in result["gates"]["release"]


def test_later_legal_action_edo_missing_fixture_is_classified(monkeypatch):
    scripts = tuple(n for n in W.EDO_FIXTURE_SCRIPTS if n != "c92010051.lua")
    monkeypatch.setattr(W, "EDO_FIXTURE_SCRIPTS", scripts)
    result = W.run_later_action_edo(_later_build())
    assert result["status"] == "inconclusive"
    assert result["ok"] is False
    assert result["classification"]["fixture_support"] == "missing_script"
    assert "c92010051.lua" in result["classification"]["missing"]
    assert result["classification"]["reason"] == "fixture_script_missing"


def test_later_legal_action_edo_unavailable_window_is_inconclusive(monkeypatch):
    def unavailable(d, idle1, *, setflag=False):
        return {"window": "unavailable", "window_detail": "injected for the test",
                "idle2": None, "starter_index": None}

    monkeypatch.setattr(W, "_later_edo_tail", unavailable)
    result = W.run_later_action_edo(_later_build())
    assert result["status"] == "inconclusive"
    assert result["classification"]["d2_observation"] == "unavailable"
    assert result["classification"]["write_reached"] is True


def test_select_chain_options_and_monster_place_response():
    link = bytes([16, 1, 1, 0]) + struct.pack("<II", 0, 0)
    link += bytes([0, 0]) + struct.pack("<III", W.CHAIN_OPTION, 1 | (W.H.LOCATION_HAND << 8), 0)
    decoded = W.select_chain_options(link)
    assert decoded["player"] == 1 and decoded["count"] == 1
    assert decoded["links"] == [{
        "index": 0, "description_kind": 0, "forced": False, "code": W.CHAIN_OPTION,
        "controller": 1, "location": W.H.LOCATION_HAND, "sequence": 0, "effect_description": 0,
    }]
    # player 0, one place, MZONE sequences 0-4 allowed (the zero bits of the mask).
    place = bytes([18, 0, 1]) + struct.pack("<I", 0xFFFFFFE0)
    assert W._nebula_place_response(place) == bytes([0, W.H.LOCATION_MZONE, 0])


def test_nebula_real_bundle_fixture_is_inconclusive_at_the_chain_response():
    """The reviewed window materializes before the chain response; record it as inconclusive.

    `field::add_chain` step 9 runs `adjust_all()` before `process_quick_effect` emits
    `SELECT_CHAIN`, so the selected hand card is already stored `POS_FACEUP` there. The test pins
    that measured path (and the pre-activation negative control), not a desired pass.
    """
    result = W.run_nebula_boundary(_later_build())
    assert result["status"] == "inconclusive"
    assert result["ok"] is False and result["outcome"] is None
    assert result["bundle_pins"]["scripts"][W.NEBULA_SCRIPT]["blob"] == W.NEBULA_SCRIPT_BLOB
    assert result["bundle_pins"]["scripts"][W.RESPECT_PLAY_SCRIPT]["blob"] == W.RESPECT_PLAY_SCRIPT_BLOB
    inc = result["inconclusive"]
    assert "face_up_refresh_before_activation_chain_response" in inc["reason"]
    assert "stored_position_not_face_down" in inc["reason"]
    assert "effect_public_branch_not_reached" in inc["reason"]
    assert "add_chain" in inc["explanation"] and "adjust_all" in inc["explanation"]

    for tag in ("oracle", "witness_off", "witness_on"):
        arm = result["arms"][tag]
        assert arm["window"] == "reached"
        assert arm["activation_index"] == 0
        assert arm["target_select"]["codes"] == [W.NEBULA_TARGET]
        links = arm["chain"]["links"]
        assert any(link["code"] == W.CHAIN_OPTION and link["controller"] == 1
                   and link["location"] == W.H.LOCATION_HAND and not link["forced"]
                   for link in links)
        assert arm["chain_response"] == "ffffffff"
        assert arm["next_idle"] is not None

    row = result["arms"]["witness_on"]["query_target"]["rows"][0]
    assert row["controller"] == 0 and row["loc"] == W.H.LOCATION_HAND and row["zone"] == 1
    assert row["faceup"] is True and row["position"] == W.POS_FACEUP
    assert row["evaluated"] is False and row["effect"] is False and row["chain"] is False
    baseline = result["arms"]["witness_on"]["query_baseline_target"]["rows"][0]
    assert baseline["faceup"] is False and (baseline["position"] & W.POS_FACEUP) == 0
    assert baseline["evaluated"] is True and baseline["effect"] is False

    measurement = result["measurement"]
    assert measurement["observed_path"] == "faceup_short_circuit"
    assert measurement["stored_position"]["pre_activation"]["oracle_faceup"] is False
    assert measurement["stored_position"]["activation_chain_response"]["oracle_faceup"] is True
    assert all(value is None for value in measurement["legacy_bytes"].values())
    assert measurement["diagnostics"]["on_target"]["rows"] == 1
    assert measurement["diagnostics"]["off_target"]["rows"] == 0
    assert measurement["diagnostics"]["on_target"]["errors"] == 0
    assert measurement["continuation"]["next_idle_sha"]["oracle"] is not None
    assert len(set(measurement["continuation"]["next_idle_sha"].values())) == 1
    assert measurement["continuation"]["trace_differences"]["oracle_vs_witness_off"] is None
    assert measurement["continuation"]["trace_differences"]["witness_on_vs_witness_off"] is None
    respect = result["respect_play"]
    assert respect["status"] == "pass" and respect["outcome"] == "materialized"
    assert respect["numbers"]["failed"] == 0
    respect_row = respect["arms"]["witness_on"]["query"]["rows"][0]
    assert respect_row["controller"] == 0 and respect_row["loc"] == W.H.LOCATION_HAND
    assert respect_row["faceup"] is True and respect_row["position"] == W.POS_FACEUP
    assert respect_row["evaluated"] is False and respect_row["effect"] is False
    assert respect["measurement"]["stored_position"]["pre_activation"]["oracle_faceup"] is False
    assert respect["measurement"]["stored_position"]["post_resolution"]["oracle_faceup"] is True
    assert all(value is None for value in respect["measurement"]["legacy_bytes"].values())

    failed = {c["name"] for c in result["checks"] if not c["pass"]}
    assert failed == {
        "nebula: the selected row is stored face-down (required for a valid divergence)",
        "nebula: the selected row reaches the EFFECT_PUBLIC branch (required for a valid divergence)",
        "nebula: the ordinary oracle stores the selected card face-down",
        "nebula: the disabled witness reads the same stored face-down position",
    }


def test_nebula_unavailable_activation_is_inconclusive(monkeypatch):
    monkeypatch.setattr(W, "P_idle_index", lambda data, code: None)
    result = W.run_nebula_boundary(_later_build())
    assert result["status"] == "inconclusive"
    assert result["ok"] is False
    assert result["inconclusive"]["reason"] == "the activation chain window is unavailable"
    assert all(arm["window"] == "unavailable" for arm in result["arms"].values())
