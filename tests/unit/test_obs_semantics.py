"""Observation-semantics boundary (ADR 0013 §4.3.1): names, global[23], shards, checkpoints, Forge.

Pure fixtures only: no engine, no training, no native capture. Each test builds the smallest
artifact that reaches the boundary under test.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from decklight.engine.obs_semantics import (
    ALL,
    OBS_VERSION_V1,
    OBS_VERSION_V2,
    PLAYER_VIEW_V2,
    V1,
    ObsSemanticsError,
    canonical,
    require_semantics,
    semantics_of_version,
    version,
)
from decklight.model.bc_data import SEMANTICS_KEY, load_shards
from decklight.model.policy import PolicyNet
from decklight.model.policy_v3 import make_policy

ROOT = Path(__file__).resolve().parents[2]


def _load_train_bc():
    spec = importlib.util.spec_from_file_location("train_bc_semantics", ROOT / "scripts/train/train_bc.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _emb(d=8, n=10):
    rng = np.random.default_rng(0)
    return {
        "codes": np.arange(1, n + 1),
        "card": rng.normal(size=(n, d)).astype(np.float32),
        "effects": rng.normal(size=(n, 2, d)).astype(np.float32),
        "n_effects": np.ones(n, dtype=np.int64),
    }


def _shard(path: Path, tags=(1, 1), metadata: str | None = None, *, kind: bool = True,
           with_global: bool = True, tag_dtype=np.int32) -> None:
    n = len(tags)
    d = {
        "action": np.arange(n, dtype=np.int64),
        "weight": np.ones(n, np.float32),
        "line": np.array([f"l{i}" for i in range(n)]),
        "deck": np.array(["d0"] * n),
        "src": np.array(["t"] * n),
        "equiv": np.zeros((n, 64), bool),
    }
    if kind:
        d["kind"] = np.array(["line"] * n)
    if with_global:
        g = np.zeros((n, 24), tag_dtype)
        g[:, 23] = np.asarray(tags, tag_dtype)
        d["global"] = g
    if metadata is not None:
        d[SEMANTICS_KEY] = np.array([metadata])
    np.savez_compressed(path, **d)


def _obs(tag: int, b: int = 2):
    obs = {
        "cards": np.zeros((b, 160, 21), np.int32),
        "card_mask": np.zeros((b, 160), bool),
        "global": np.zeros((b, 24), np.int32),
        "chain": np.zeros((b, 16, 5), np.int32),
        "chain_mask": np.zeros((b, 16), bool),
        "actions": np.zeros((b, 64, 10), np.int32),
        "action_mask": np.zeros((b, 64), bool),
        "history": np.zeros((b, 32, 13), np.int32),
        "history_mask": np.zeros((b, 32), bool),
    }
    obs["global"][:, 23] = tag
    return obs


def _ckpt(tmp_path: Path, sem: str, *, metrics_sem: str | None = None, write_metrics: bool = True,
          marker: float | None = None, marker_dtype=torch.uint8) -> Path:
    d = tmp_path / "run" / "bc"
    d.mkdir(parents=True)
    net = PolicyNet(_emb(), d=8, layers=1, heads=2, obs_semantics=sem)
    state = net.state_dict()
    if marker is not None and "player_view" in state:
        state["player_view"] = torch.tensor([marker], dtype=marker_dtype)
    torch.save(state, d / "best.pt")
    if write_metrics:
        args = {"d": 8, "layers": 1, "heads": 2, "v3": False, "hist": 0, "known": False}
        if metrics_sem is not None:
            args["obs_semantics"] = metrics_sem
        (d / "metrics.jsonl").write_text(json.dumps({"epoch": 0, "args": args}) + "\n")
    return d / "best.pt"


# --- names and numeric tags ---------------------------------------------------------------------


def test_names_and_versions_are_a_bijection():
    assert ALL == (V1, PLAYER_VIEW_V2)
    assert version(V1) == OBS_VERSION_V1 == 1
    assert version(PLAYER_VIEW_V2) == OBS_VERSION_V2 == 2
    for name in ALL:
        assert semantics_of_version(version(name)) == name


def test_canonical_rejects_missing_numeric_and_unknown_names():
    with pytest.raises(ObsSemanticsError, match="must be a string"):
        canonical(None)
    with pytest.raises(ObsSemanticsError, match="must be a string"):
        canonical(1)
    with pytest.raises(ObsSemanticsError, match="unknown obs semantics"):
        canonical("player_view.v3")
    with pytest.raises(ObsSemanticsError, match="unknown obs semantics"):
        canonical(" v1")
    assert canonical(np.str_("v1")) == V1


def test_unknown_numeric_tag_has_a_named_failure():
    with pytest.raises(ObsSemanticsError, match="unknown obs version 7"):
        semantics_of_version(7)
    assert semantics_of_version(2) == PLAYER_VIEW_V2


def test_semantics_of_version_rejects_fractional_and_coercible_values():
    # int() used to truncate: 1.5 -> 1 and a numeric string "1" -> 1 must not pass as v1.
    for bad in (1.0, 1.5, 2.9, True, "1", "2", np.float32(2.0), np.float64(1.5)):
        with pytest.raises(ObsSemanticsError, match="must be an integer"):
            semantics_of_version(bad)
    assert semantics_of_version(np.int32(1)) == V1  # real v1 rows are int32
    assert semantics_of_version(np.uint8(2)) == PLAYER_VIEW_V2


def test_require_semantics_is_exact():
    assert require_semantics(V1, V1) == V1
    with pytest.raises(ObsSemanticsError, match="!= expected"):
        require_semantics(V1, PLAYER_VIEW_V2, "checkpoint")
    with pytest.raises(ObsSemanticsError, match="unknown obs semantics"):
        require_semantics("v9", V1)


# --- policy / checkpoint marker -----------------------------------------------------------------


def test_v1_state_dict_has_no_marker_and_stays_strict_loadable():
    v1 = PolicyNet(_emb(), d=8, layers=1, heads=2)
    assert v1.obs_semantics == V1
    assert "player_view" not in v1.state_dict()
    clone = PolicyNet(_emb(), d=8, layers=1, heads=2)
    clone.load_state_dict(v1.state_dict(), strict=True)  # unchanged v1 key set


def test_v2_marker_is_numeric_global23_and_both_directions_fail_strict_load():
    v2 = PolicyNet(_emb(), d=8, layers=1, heads=2, obs_semantics=PLAYER_VIEW_V2)
    sd = v2.state_dict()
    assert int(sd["player_view"]) == OBS_VERSION_V2
    assert v2.obs_semantics == PLAYER_VIEW_V2
    v2b = PolicyNet(_emb(), d=8, layers=1, heads=2, obs_semantics=PLAYER_VIEW_V2)
    v2b.load_state_dict(sd, strict=True)
    v1 = PolicyNet(_emb(), d=8, layers=1, heads=2)
    with pytest.raises(RuntimeError):
        v1.load_state_dict(sd, strict=True)  # unexpected player_view
    with pytest.raises(RuntimeError):
        v2.load_state_dict(v1.state_dict(), strict=True)  # missing player_view


def test_make_policy_reads_the_named_semantics_and_defaults_legacy_to_v1():
    a = {"d": 8, "layers": 1, "heads": 2, "v3": False, "obs_semantics": PLAYER_VIEW_V2}
    assert make_policy(_emb(), a).obs_semantics == PLAYER_VIEW_V2
    assert make_policy(_emb(), {"d": 8, "layers": 1, "heads": 2}).obs_semantics == V1
    with pytest.raises(ObsSemanticsError):
        make_policy(_emb(), {"d": 8, "layers": 1, "heads": 2, "obs_semantics": "v3"})


def test_bc_policy_loads_v1_legacy_and_strict_v2(tmp_path):
    from decklight.eval.bc_policy import BCPolicy

    v1 = BCPolicy(_ckpt(tmp_path / "v1", V1), _emb())
    assert v1.semantics == V1
    with pytest.raises(ObsSemanticsError, match="metrics"):
        BCPolicy(_ckpt(tmp_path / "bare_v2", PLAYER_VIEW_V2, write_metrics=False), _emb())
    with pytest.raises(ObsSemanticsError, match="say v1"):
        BCPolicy(_ckpt(tmp_path / "v2_labelled_v1", PLAYER_VIEW_V2, metrics_sem=V1), _emb())
    with pytest.raises(ObsSemanticsError, match="lack the player_view marker"):
        BCPolicy(_ckpt(tmp_path / "v1_labelled_v2", V1, metrics_sem=PLAYER_VIEW_V2), _emb())
    with pytest.raises(ObsSemanticsError, match="contradictory"):
        BCPolicy(_ckpt(tmp_path / "bad_marker", PLAYER_VIEW_V2, metrics_sem=PLAYER_VIEW_V2, marker=3), _emb())
    with pytest.raises(ObsSemanticsError, match="must be an integer"):
        BCPolicy(_ckpt(tmp_path / "float_marker", PLAYER_VIEW_V2, metrics_sem=PLAYER_VIEW_V2,
                       marker=2.0, marker_dtype=torch.float32), _emb())
    v2 = BCPolicy(_ckpt(tmp_path / "v2", PLAYER_VIEW_V2, metrics_sem=PLAYER_VIEW_V2), _emb())
    assert v2.semantics == PLAYER_VIEW_V2
    assert v2.logits(_obs(2)).shape == (2, 64)
    with pytest.raises(ObsSemanticsError, match="row tags"):
        v2.logits(_obs(1))
    v1.logits(_obs(1))
    with pytest.raises(ObsSemanticsError, match="row tags"):
        v1.logits(_obs(2))


# --- shard metadata and batch ingest ------------------------------------------------------------


def test_legacy_metadata_free_v1_shards_load(tmp_path):
    _shard(tmp_path / "a.npz", tags=(1, 1))
    data = load_shards(tmp_path)
    assert SEMANTICS_KEY not in data  # legacy path: v1, no metadata written or required
    assert data["action"].tolist() == [0, 1]


def test_metadata_free_v2_rows_are_refused(tmp_path):
    _shard(tmp_path / "a.npz", tags=(2, 2))
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        load_shards(tmp_path)


def test_metadata_free_mixed_v1_v2_rows_are_refused(tmp_path):
    # Acceptance blocker: an untagged (1, 2) shard used to load as legacy v1 row by row.
    _shard(tmp_path / "a.npz", tags=(1, 2))
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        load_shards(tmp_path)


def test_metadata_free_directory_mixing_v1_and_v2_shards_is_refused(tmp_path):
    _shard(tmp_path / "a.npz", tags=(1,))
    _shard(tmp_path / "b.npz", tags=(2,))
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        load_shards(tmp_path)


def test_metadata_free_mixed_rows_are_refused_on_the_slow_path(tmp_path):
    # kind=False makes the key sets differ from a current shard, forcing the concatenate path.
    _shard(tmp_path / "a.npz", tags=(1, 2), kind=False)
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        load_shards(tmp_path)


def test_metadata_free_unrelated_legacy_tags_still_load_as_v1(tmp_path):
    # Proven legacy shards predate the tag contract; global[23] never held a version there.
    _shard(tmp_path / "a.npz", tags=(0, 7))
    data = load_shards(tmp_path)
    assert SEMANTICS_KEY not in data
    assert data["global"][:, 23].tolist() == [0, 7]


def test_v2_shard_needs_the_explicit_request(tmp_path):
    _shard(tmp_path / "a.npz", tags=(2, 2), metadata=PLAYER_VIEW_V2)
    with pytest.raises(ObsSemanticsError, match="!= expected"):
        load_shards(tmp_path)  # default v1
    data = load_shards(tmp_path, semantics=PLAYER_VIEW_V2)
    assert data[SEMANTICS_KEY].tolist() == [PLAYER_VIEW_V2]
    assert np.unique(data["global"][:, 23]).tolist() == [2]


def test_metadata_and_row_tags_must_agree(tmp_path):
    _shard(tmp_path / "a.npz", tags=(2, 2), metadata=V1)
    with pytest.raises(ObsSemanticsError, match="row tags"):
        load_shards(tmp_path, semantics=None)
    _shard(tmp_path / "a.npz", tags=(1, 1), metadata=PLAYER_VIEW_V2)
    with pytest.raises(ObsSemanticsError, match="row tags"):
        load_shards(tmp_path, semantics=None)


def test_mixed_directory_and_unknown_metadata_are_refused(tmp_path):
    _shard(tmp_path / "a.npz", tags=(1,), metadata=V1)
    _shard(tmp_path / "b.npz", tags=(2,), metadata=PLAYER_VIEW_V2)
    with pytest.raises(ObsSemanticsError, match="mixed obs semantics"):
        load_shards(tmp_path, semantics=None)
    other = tmp_path / "other"
    other.mkdir()
    _shard(other / "a.npz", tags=(1,), metadata="player_view.v3")
    with pytest.raises(ObsSemanticsError, match="unknown obs semantics"):
        load_shards(other, semantics=None)


def test_slow_path_also_validates_and_returns_the_name(tmp_path):
    _shard(tmp_path / "a.npz", tags=(2, 2), metadata=PLAYER_VIEW_V2)
    _shard(tmp_path / "b.npz", tags=(2,), metadata=PLAYER_VIEW_V2, kind=False)  # key sets differ -> slow path
    data = load_shards(tmp_path, semantics=PLAYER_VIEW_V2)
    assert data[SEMANTICS_KEY].tolist() == [PLAYER_VIEW_V2]
    assert len(data["action"]) == 3


def test_batches_refuses_arrays_that_do_not_match_the_requested_semantics():
    train_bc = _load_train_bc()
    data = _obs(1)
    data.update({"action": np.array([0, 0]), "weight": np.ones(2, np.float32),
                 "equiv": np.zeros((2, 64), bool)})
    data[SEMANTICS_KEY] = np.array([V1])
    got = list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))
    assert len(got) == 1 and got[0][6].tolist() == [0, 1]
    with pytest.raises(ObsSemanticsError, match="!= expected"):
        list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None,
                              semantics=PLAYER_VIEW_V2))
    data["global"][:, 23] = 2
    with pytest.raises(ObsSemanticsError, match="row tags"):
        list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))
    # metadata-free data is the legacy v1 path: batches does not reinterpret its rows
    del data[SEMANTICS_KEY]
    data["global"][:, 23] = 7
    assert len(list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))) == 1


def test_batches_refuses_unlabelled_v2_rows_including_mixtures():
    # The loader now refuses these; the batch entry point must not admit them when data is built in memory.
    train_bc = _load_train_bc()
    data = _obs(1)
    data.update({"action": np.array([0, 1]), "weight": np.ones(2, np.float32),
                 "equiv": np.zeros((2, 64), bool)})
    data["global"][1, 23] = 2  # v1/v2 mixture without metadata
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))
    data["global"][:, 23] = 2  # all v2 without metadata
    with pytest.raises(ObsSemanticsError, match="v2 rows"):
        list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))
    # Unrelated legacy tags stay the metadata-free v1 legacy path (existing inspection behavior).
    data["global"][:, 23] = 0
    assert len(list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))) == 1


def test_train_bc_exposes_the_flag_with_a_v1_default():
    train_bc = _load_train_bc()
    # argparse is exercised through parse_args on the module's parser only in main(); pin the constants it binds.
    assert train_bc.OBS_SEMANTICS == ALL
    assert train_bc.OBS_SEMANTICS_V1 == V1
    assert train_bc.canonical_semantics(PLAYER_VIEW_V2) == PLAYER_VIEW_V2


def test_float_tags_are_refused_at_shard_batch_and_policy_boundaries(tmp_path):
    d = tmp_path / "shards"
    d.mkdir()
    _shard(d / "a.npz", tags=(1.5, 1.5), tag_dtype=np.float32)  # fractional
    with pytest.raises(ObsSemanticsError, match="must be integers"):
        load_shards(d)
    _shard(d / "a.npz", tags=(1.0, 1.0), tag_dtype=np.float32)  # whole numbers, still not v1
    with pytest.raises(ObsSemanticsError, match="must be integers"):
        load_shards(d)

    from decklight.eval.bc_policy import BCPolicy

    train_bc = _load_train_bc()
    data = _obs(1)
    data.update({"action": np.array([0, 0]), "weight": np.ones(2, np.float32),
                 "equiv": np.zeros((2, 64), bool)})
    data[SEMANTICS_KEY] = np.array([V1])
    data["global"] = data["global"].astype(np.float32)
    with pytest.raises(ObsSemanticsError, match="must be integers"):
        list(train_bc.batches(data, np.array([0, 1]), 2, torch.device("cpu"), False, None))
    with pytest.raises(ObsSemanticsError, match="must be integers"):
        BCPolicy(_ckpt(tmp_path / "v1", V1), _emb()).logits(data)


def test_empty_v2_rows_cannot_evidence_a_batch(tmp_path):
    # A v2 declaration with no rows to tag is not evidence: refused instead of loading as an empty v2 batch.
    d = tmp_path / "v2_empty"
    d.mkdir()
    _shard(d / "a.npz", tags=(), metadata=PLAYER_VIEW_V2)
    with pytest.raises(ObsSemanticsError, match="empty rows"):
        load_shards(d, semantics=PLAYER_VIEW_V2)
    # Same at the batch boundary when the metadata-free legacy path would otherwise skip the row check.
    train_bc = _load_train_bc()
    data = _obs(1, b=0)
    data.update({"action": np.zeros(0, np.int64), "weight": np.zeros(0, np.float32),
                 "equiv": np.zeros((0, 64), bool)})
    empty_idx = np.zeros(0, np.int64)
    assert list(train_bc.batches(data, empty_idx, 2, torch.device("cpu"), False, None)) == []
    with pytest.raises(ObsSemanticsError, match="cannot evidence"):
        list(train_bc.batches(data, empty_idx, 2, torch.device("cpu"), False, None,
                              semantics=PLAYER_VIEW_V2))


def test_legitimately_empty_legacy_and_v1_inspection_is_preserved(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    _shard(legacy / "a.npz", tags=())  # metadata-free, zero rows
    data = load_shards(legacy)
    assert SEMANTICS_KEY not in data and len(data["action"]) == 0
    v1_empty = tmp_path / "v1_empty"
    v1_empty.mkdir()
    _shard(v1_empty / "a.npz", tags=(), metadata=V1)  # tagged v1, zero rows
    data = load_shards(v1_empty)
    assert data[SEMANTICS_KEY].tolist() == [V1] and len(data["action"]) == 0


# --- Forge pack ---------------------------------------------------------------------------------


def _fingerprint(pack: Path, compat: dict) -> Path:
    pack.mkdir()
    manifest = {"protocol": "forge-pack/2", "compat": compat}
    (pack / "pack.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return pack


def test_forge_compat_fingerprint_refuses_v2_and_leaves_v1_bytes_unchanged(tmp_path):
    from decklight.forge.pack import compat_fingerprint

    emb = tmp_path / "emb.npz"
    emb.write_bytes(b"emb")
    m = tmp_path / "metrics.jsonl"
    m.write_text(json.dumps({"args": {"d": 8, "layers": 1, "heads": 2}}) + "\n")
    got = compat_fingerprint(m, emb, tmp_path / "none.cdb")
    assert set(got) == {"obs_version", "arch", "emb", "emb_sha256", "cards_db_sha256", "core"}
    assert "obs_semantics" not in got
    m.write_text(json.dumps({"args": {"d": 8, "obs_semantics": PLAYER_VIEW_V2}}) + "\n")
    with pytest.raises(ValueError, match="player_view.v2"):
        compat_fingerprint(m, emb, tmp_path / "none.cdb")


def test_forge_fingerprint_of_refuses_v2_weights(tmp_path):
    from decklight.forge.pack import fingerprint_of

    ckpt = _ckpt(tmp_path, PLAYER_VIEW_V2, metrics_sem=PLAYER_VIEW_V2)
    with pytest.raises(ValueError, match="player_view.v2"):
        fingerprint_of(ckpt, "v2")


def test_forge_validator_refuses_a_v2_compat(tmp_path):
    from decklight.forge.pack import validate_pack

    compat = {"obs_version": 1, "arch": {}, "emb": "", "emb_sha256": "", "cards_db_sha256": "",
              "core": "", "obs_semantics": PLAYER_VIEW_V2}
    errors, _ = validate_pack(_fingerprint(tmp_path / "pack", compat))
    assert any("player_view.v2" in e for e in errors)


def test_forge_validator_refuses_a_pack_whose_weights_carry_v2(tmp_path):
    from safetensors.torch import load_file, save_file

    from decklight.forge.pack import WEIGHTS_REL, sha256_file, validate_pack

    spec = importlib.util.spec_from_file_location("forge_pack_fixtures",
                                                  ROOT / "tests" / "unit" / "test_forge_pack.py")
    assert spec is not None and spec.loader is not None
    fixtures = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fixtures
    spec.loader.exec_module(fixtures)
    ctx = fixtures._setup(tmp_path)
    pack = fixtures._build(ctx, tmp_path / "pack")
    wpath = pack / WEIGHTS_REL
    weights = load_file(str(wpath))
    weights["player_view"] = torch.tensor([OBS_VERSION_V2], dtype=torch.uint8)
    save_file(weights, str(wpath))
    manifest = json.loads((pack / "pack.json").read_text(encoding="utf-8"))
    manifest["files"][WEIGHTS_REL] = sha256_file(wpath)
    manifest["pack_id"] = f"{manifest['archetype']}-{manifest['files'][WEIGHTS_REL][:12]}"
    (pack / "pack.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    errors, _ = validate_pack(pack, ctx["release"])
    assert any("player_view.v2" in e for e in errors), errors
