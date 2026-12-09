"""Runtime A/B/C arms for the bounded `live-writer` checkpoint.

This is the artifact arm: it needs the pinned oracle (`1b949fe5…`) and metadata sibling
(`f91f0fca…`) and skips when either is absent or changed.  It writes no fixture; the committed
`.bin` batches must be reproduced byte-for-byte on every arm.
"""

from __future__ import annotations

import pytest

from . import harness as H
from . import live_writer as LW

FIX = H.ROOT / "tests" / "fixtures" / "backend"
ORACLE_SHA = "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65"
METADATA_SHA = "f91f0fcabdb880239d02d1569610bb9d068d2099696d316dd69395faea146705"


def _pinned() -> bool:
    return (LW.ORACLE.is_file() and H.sha256_file(LW.ORACLE) == ORACLE_SHA
            and LW.METADATA.is_file() and H.sha256_file(LW.METADATA) == METADATA_SHA)


@pytest.mark.skipif(not _pinned(), reason="the pinned oracle/metadata cores are not present")
def test_all_three_named_batches_are_identical_on_all_three_arms():
    results = LW.run_cases()
    assert set(results) == {"deck_top_clear", "deck_top_high", "swap"}
    fixtures = {"deck_top_clear": "DECK_TOP_live_clear",
                "deck_top_high": "DECK_TOP_live_high",
                "swap": "SWAP_GRAVE_DECK_live"}
    for name, result in results.items():
        committed = (FIX / "mycard" / f"{fixtures[name]}.bin").read_bytes()
        assert result["C"]["raw"] == committed
        assert result["A"]["raw"] == result["B"]["raw"] == result["C"]["raw"]
        assert result["A"]["core_sha256"] == ORACLE_SHA
        assert result["B"]["core_sha256"] == result["C"]["core_sha256"] == METADATA_SHA
        assert result["C"]["process_size"] == len(committed)
        assert result["C"]["rows"] == [tuple(row) for row in LW.CASES[name]["rows"]]
        assert result["A"]["rows"] == [] and result["B"]["rows"] == []
        assert result["C"]["checkpoint"] == result["A"]["checkpoint"] == result["B"]["checkpoint"]
