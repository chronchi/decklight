"""Fast, core-free checks for the stage 1a.0 parity harness.

The full ABI exercise needs a built core (`core_patch_check.py smoke`); these tests pin the comparison and
snapshot primitives so a one-byte difference or a malformed record cannot pass silently.
"""

from __future__ import annotations

import copy

import pytest

from . import harness as H
from . import positive


def test_git_blob_sha1_is_the_framed_object_hash():
    # `$ printf hello | git hash-object --stdin` = b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0
    assert H.git_blob_sha1(b"hello") == "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"


def test_first_difference_reports_the_first_byte():
    assert H.first_difference(b"\x00\x01\x02", b"\x00\x09\x02") == {"index": 1, "a": 1, "b": 9}
    assert H.first_difference(b"abc", b"abc") == {}
    assert H.first_difference(b"abc", b"abcd") == {"index": 3, "a": None, "b": 100}


def _trace():
    return [{"i": 0, "status": 0x10000001, "msg_len": 2, "msg": "2800", "used": 0,
             "uncached": [{"tag": "field_info", "ret": 8, "len": 8, "sha": H.sha256_bytes(b"12345678")}],
             "cached": [], "mixed": [{"ret": 8, "ext": False, "legacy_ret": 8, "legacy_flag": 0,
                                      "legacy_sha": H.sha256_bytes(b"12345678")}]}]  # fmt: skip


def test_compare_traces_fails_on_a_one_byte_message_change():
    a, b = _trace(), copy.deepcopy(_trace())
    b[0]["msg"] = "2801"
    with pytest.raises(AssertionError, match="msg"):
        H.compare_traces(a, b)


def test_compare_traces_fails_on_a_one_byte_query_change():
    a, b = _trace(), copy.deepcopy(_trace())
    b[0]["uncached"][0]["sha"] = H.sha256_bytes(b"12345679")
    with pytest.raises(AssertionError, match="first differing"):
        H.compare_traces(a, b)


def test_malformed_select_record_is_rejected():
    with pytest.raises(Exception):
        positive.decode_select_info(bytes([H.MSG_SELECT_CARD, 1]) + bytes(15))
    with pytest.raises(ValueError):
        H.decode_ext_tail(b"12345678\x00", 8)


def test_patch_is_the_reviewed_raw_subset():
    text = (H.ROOT / "scripts/data/mycard/patches/mycard-core-instrumentation-1a0.patch").read_text()
    assert "QUERY_CARDID" in text and "QUERY_STATUS_FULL" in text
    assert "QUERY_IS_PUBLIC" not in text  # not advertised before the conditional-public gate
    assert "query_select_info" in text
    touched = {line.split()[1][2:] for line in text.splitlines() if line.startswith("+++ b/")}
    assert touched == {"common.h", "card.cpp", "ocgapi.h", "ocgapi.cpp"}
    # The appended order is card ID then raw status, after every legacy field.
    assert text.index("QUERY_CARDID") < text.index("QUERY_STATUS_FULL") < text.index("finalize = buf")
