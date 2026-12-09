"""A trained BC PolicyNet as a gauntlet policy (argmax over legal options, or sampling with a temperature).

pol = BCPolicy("runs/<run>/bc/best.pt", "data/cards/emb/qwen3-0.6b-d512.npz")   # args read from metrics.jsonl
actions = pol(buf, rows)                                                         # VecEnv buffers, like policies.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from decklight.engine.obs_semantics import (
    PLAYER_VIEW_V2,
    V1,
    ObsSemanticsError,
    canonical,
    integral_tag,
    version,
)
from decklight.eval.loopguard import LoopGuard
from decklight.model.bc_data import KNOWN_KEYS, OBS_HISTORY_KEYS, OBS_KEYS, row_semantics
from decklight.model.ckpt import load_state
from decklight.model.policy_v3 import make_policy


def _run_args_record(ckpt: Path) -> dict | None:
    """The training args recorded next to a checkpoint, or None when no args record exists."""
    m = ckpt.parent / "metrics.jsonl"
    if m.is_file():
        for raw in m.read_text().splitlines():
            rec = json.loads(raw)
            if isinstance(rec.get("args"), dict):
                return rec["args"]
    return None


def _run_args(ckpt: Path) -> dict:
    return _run_args_record(ckpt) or {}


def _checkpoint_semantics(ckpt: Path, args: dict, state: dict) -> str:
    """The checkpoint's named observation semantics, failing closed on a missing or contradictory config.

    v2 weights carry a `player_view` marker, so their metrics must say `player_view.v2`; v1 weights must
    not be labelled v2. A v2 checkpoint without metrics is refused instead of defaulting to v1 (a bare
    `best.pt` copied next to no metrics file)."""
    declared = args.get("obs_semantics")
    marker = state.get("player_view")
    if declared is None:
        if marker is not None:
            raise ObsSemanticsError(
                f"{ckpt}: player_view.v2 weights need metrics.jsonl args.obs_semantics "
                "(a bare v2 checkpoint cannot default to v1)"
            )
        return V1
    sem = canonical(declared, f"{ckpt} metrics args.obs_semantics")
    if sem == V1:
        if marker is not None:
            raise ObsSemanticsError(
                f"{ckpt}: weights carry the player_view marker but metrics args say v1"
            )
        return sem
    if marker is None:
        raise ObsSemanticsError(
            f"{ckpt}: metrics args say {PLAYER_VIEW_V2!r} but the weights lack the player_view marker"
        )
    try:
        flat = marker.reshape(-1)
        if flat.numel() != 1:
            raise ObsSemanticsError(
                f"{ckpt}: player_view marker must be one value, got shape {tuple(marker.shape)}"
            )
        got = integral_tag(flat[0], f"{ckpt} player_view marker")
    except (AttributeError, TypeError) as e:
        raise ObsSemanticsError(f"{ckpt}: malformed player_view marker {marker!r}") from e
    want = version(PLAYER_VIEW_V2, f"{ckpt} player_view marker")
    if got != want:
        raise ObsSemanticsError(f"{ckpt}: player_view marker {got} != {want} (contradictory)")
    return sem


class BCPolicy:
    def __init__(self, ckpt: str | Path, emb: str | Path, temperature: float = 0.0, seed: int = 0,
                 threads: int = 2, batch: int = 256, device: str = "cpu", loop_guard: bool = True) -> None:  # fmt: skip
        ckpt = Path(ckpt)
        args = _run_args(ckpt)
        state = load_state(ckpt)
        self._semantics = _checkpoint_semantics(ckpt, args, state)
        a = {**args, "obs_semantics": self._semantics}
        torch.set_num_threads(threads)
        self.hist = int(a.get("hist", 0) or 0)
        self.known = bool(a.get("known", False))
        self.model = make_policy(emb, a)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.temperature, self.batch = temperature, batch
        self.rng = np.random.default_rng(seed)
        self.name = f"bc:{ckpt.parent.parent.name}"
        # exact-repetition loops (SELECT/UNSELECT, SPSUMMON/cancel) are broken per env slot: eval/loopguard.py
        self.guard = LoopGuard() if loop_guard else None

    @property
    def semantics(self) -> str:
        """The checkpoint's named observation semantics.

        A `BCPolicy` built around an in-memory net (eval_starts.policy_from_net, which skips `__init__`)
        reports the net's own declared semantics instead of defaulting to v1."""
        declared = getattr(self, "_semantics", None)
        return declared if declared is not None else getattr(self.model, "obs_semantics", V1)

    @torch.no_grad()
    def logits(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        row_semantics(obs["global"], self.semantics, f"{self.name} input")
        if self.known and not all(k in obs for k in KNOWN_KEYS):
            raise KeyError("this checkpoint was trained with --known: the obs needs card_known/known_code")
        if self.hist > 0:
            if "hist_long" not in obs:
                raise KeyError(
                    "this checkpoint was trained with --hist: the obs needs hist_long/hist_long_mask"
                )
            t = {
                k: torch.from_numpy(np.ascontiguousarray(obs[k])).to(self.device)
                for k in OBS_KEYS
                if k not in ("history", "history_mask")
            }
            t["history"] = torch.from_numpy(np.ascontiguousarray(obs["hist_long"][:, : self.hist])).to(
                self.device
            )
            t["history_mask"] = torch.from_numpy(
                np.ascontiguousarray(obs["hist_long_mask"][:, : self.hist])
            ).to(self.device)
            if self.known:
                for k in KNOWN_KEYS:
                    t[k] = torch.from_numpy(np.ascontiguousarray(obs[k])).to(self.device)
        else:
            keys = tuple(OBS_KEYS) + (tuple(KNOWN_KEYS) if self.known else ())
            keys += OBS_HISTORY_KEYS if getattr(self.model, "observable", False) else ()
            t = {k: torch.from_numpy(np.ascontiguousarray(obs[k])).to(self.device) for k in keys}
        return self.model(t).float().cpu().numpy()

    def __call__(
        self, buf: dict[str, np.ndarray], rows: np.ndarray, slots: np.ndarray | None = None
    ) -> np.ndarray:
        """Actions for buf rows `rows`. `slots` names the env behind each row for the loop guard (default: the row
        index, right for VecEnv buffers whose rows are fixed env slots)."""
        keys = tuple(OBS_KEYS) + (("hist_long", "hist_long_mask") if self.hist > 0 else ())
        keys += tuple(KNOWN_KEYS) if self.known else ()
        keys += OBS_HISTORY_KEYS if getattr(self.model, "observable", False) else ()
        slots = rows if slots is None else slots
        out = np.zeros(len(rows), np.int32)
        for i in range(0, len(rows), self.batch):
            r = rows[i : i + self.batch]
            lg = self.logits({k: buf[k][r] for k in keys})
            if self.guard is None:
                if self.temperature <= 0:
                    out[i : i + len(r)] = lg.argmax(1)
                else:
                    z = lg / self.temperature
                    z = np.exp(z - z.max(1, keepdims=True))
                    z /= z.sum(1, keepdims=True)
                    out[i : i + len(r)] = [self.rng.choice(len(p), p=p) for p in z]
                continue
            for j, row in enumerate(r):
                obs = {k: buf[k][row] for k in ("cards", "card_mask", "global", "chain", "chain_mask", "actions",
                                                 "action_mask")}  # fmt: skip
                z = lg[j].astype(np.float64)[: obs["action_mask"].shape[0]]
                z[~obs["action_mask"].astype(bool)] = -np.inf
                slot = int(slots[i + j])
                z, key = self.guard.mask(slot, obs, z)
                if self.temperature <= 0:
                    a = int(np.argmax(z))
                else:
                    p = np.exp((z - z.max()) / self.temperature)
                    a = int(self.rng.choice(len(p), p=p / p.sum()))
                self.guard.note(slot, key, a)
                out[i + j] = a
        return out
