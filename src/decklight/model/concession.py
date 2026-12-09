"""Concession model v2 (docs/plans/2026-11-19-concession-v2.md; user 2026-11-19: "concession in a decision, for example
at each step in a combo we get the probability of concession from both sides").

At every decision, each seat's own view (the decider's obs, or the waiting seat's `StreamView.waiting_obs`) predicts six
probabilities: for itself and for the other seat, "concedes now" (the game ends by that seat's surrender within the next
NOW decisions of the game), "this turn" (in the current turn) and "ever". Inputs are the encoder keys only (cards,
global, chain, history); the head sits on the human value's encoder (global token).

Shards: `build_human_shards.py --concession` (seat, role, k, K, turn, last_turn, game, z, src per row).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

NOW = 5  # decisions
HEADS = ("self_now", "self_turn", "self_ever", "other_now", "other_turn", "other_ever")


def concession_labels(meta: dict[str, np.ndarray], now: int = NOW) -> np.ndarray:
    """[N, 6] float32 in HEADS order. The loser of a surrender game concedes after the game's last decision (k = K-1),
    in its last turn; LP-0 games are 0 everywhere. z is the row seat's result."""
    sur = meta["src"] == "surrender"
    soon = meta["K"] - 1 - meta["k"] < now
    turn = meta["turn"] == meta["last_turn"]
    out = []
    for side in (meta["z"] < 0, meta["z"] > 0):  # self conceded (self lost), other conceded (self won)
        c = sur & side
        out += [c & soon, c & turn, c]
    return np.stack(out, axis=1).astype(np.float32)


def add_heads(model: nn.Module, d: int) -> nn.Module:
    """Attach the 6-logit concession head (on the encoder's global token, like value_head)."""
    model.conc_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(HEADS)))
    return model


def encoder_batch(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The encoder keys plus an empty option set (encode() trims on action_mask; the head never reads options)."""
    b = obs["cards"].shape[0]
    dev = obs["cards"].device
    return obs | {"actions": torch.zeros(b, 1, 10, dtype=torch.int32, device=dev),
                  "action_mask": torch.zeros(b, 1, dtype=torch.bool, device=dev)}  # fmt: skip


def concession_logits(model: nn.Module, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    """[B, 6] logits in HEADS order (sigmoid -> probabilities)."""
    _, enc, _, _ = model.encode(encoder_batch(obs))
    return model.conc_head(enc[:, 0])


def load_concession(ckpt: Path, emb: Path | str, args: dict, device) -> nn.Module:
    """A trained concession checkpoint (train_concession.py best.pt) with the architecture in `args`."""
    from decklight.model.policy_v3 import make_policy

    v3 = {k: args[k] for k in ("v3", "desc_strings", "desc_lua") if k in args}
    d = args.get("d", 256)
    m = add_heads(make_policy(emb, {"d": d, "layers": args.get("layers", 4), "heads": args.get("heads", 4), **v3},
                              value=True), d)  # fmt: skip
    st = torch.load(ckpt, map_location="cpu")
    st = st.get("model", st)
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in st.items()})
    return m.to(device).eval()
