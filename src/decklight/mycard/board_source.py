"""A worker-local `BoardSource` over MyCard's own query API, plus the mount's observation checks.

`engine.obs.Board` reads a board through six methods (`engine/obs.py:93-130`): per-location card
rows, `(lps, chain)` from the field query, and `turn` / `phase` / `first_player` / `turn_player` /
`memory`. This module supplies those from a MyCard core the worker owns:

- rows: `query_field_card(..., legacy.QUERY_FLAGS, use_cache=0)` + `legacy.parse_field` (the stored
  projection: hand+face-up `public`, presentation deck order). **Not ADR-exact** — no
  `QUERY_IS_PUBLIC`/`QUERY_CARDID`/`QUERY_STATUS_FULL`/`query_select_info` on this core. The mount
  records the consequence instead of claiming §7.2;
- `(lps, chain)`: `query_field_info` + `mycard.field_info` (the true MyCard layout);
- turn/phase/first/turn player: `field_info.MetaFold` over the same client message stream;
- `memory`: the seat's message-derived `StreamState.memory` (the only client-visible hand memory;
  a diagnostic input the pinned checkpoint does not read — `known=False`).

Hiding stays in `engine.obs`: a hidden row keeps `card_mask=1` and is zeroed by content
(`obs.py:240-260`); this module never masks rows. `option_code` then makes a hidden opponent option
code 0, and `actions`/`history` inherit that.

The check helpers below are pure functions over a built observation, so the driver and the unit
tests assert the same rules: schema/shape/dtype/version (`obs.py:13-20,272-279`), no code outside the
client-visible set, the client's own `MSG_CHAINING` codes, and the public divergence against the
message-derived board.
"""

from __future__ import annotations

import ctypes as ct
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from decklight.engine import constants as C
from decklight.engine import obs as O
from decklight.engine import query as Q
from decklight.mycard import field_info as FI
from decklight.mycard import legacy

EXPECTED = {
    "cards": ((O.MAX_CARDS, O.CARD_COLS), np.int32),
    "card_mask": ((O.MAX_CARDS,), np.bool_),
    "card_known": ((O.MAX_CARDS,), np.uint8),
    "known_code": ((O.MAX_CARDS,), np.int32),
    "global": ((O.GLOBAL_COLS,), np.int32),
    "chain": ((O.MAX_CHAIN, O.CHAIN_COLS), np.int32),
    "chain_mask": ((O.MAX_CHAIN,), np.bool_),
    "actions": ((O.MAX_OPTIONS, O.ACTION_COLS), np.int32),
    "action_mask": ((O.MAX_OPTIONS,), np.bool_),
    "history": ((O.HISTORY, O.HISTORY_COLS), np.int32),
    "history_mask": ((O.HISTORY,), np.bool_),
    "hist_long": ((O.HISTORY_MAX, O.HISTORY_COLS), np.int32),
    "hist_long_mask": ((O.HISTORY_MAX,), np.bool_),
    "obs_history": ((O.HISTORY, O.HISTORY_COLS), np.int32),
    "obs_history_mask": ((O.HISTORY,), np.bool_),
}


class BoardSourceError(RuntimeError):
    """The MyCard query returned something the pinned layout does not describe."""


@dataclass
class MyCardBoardSource:
    """`BoardSource` over one `(core, pd)` the worker owns; `fold` carries turn/phase."""

    core: object
    pd: int
    fold: FI.MetaFold
    memory: object

    def __post_init__(self) -> None:
        lib = self.core.lib
        if not getattr(lib, "_field_info_bound", False):
            lib.query_field_info.argtypes = [ct.c_void_p, ct.c_void_p]
            lib.query_field_info.restype = ct.c_int32
            lib._field_info_bound = True
        self._buf = ct.create_string_buffer(0x20000)

    # --- rows ---

    def query_location(self, player: int, location: int, flags: int | None = None):
        """`query_field_card` with the cache off: `legacy.parse_field` rows (not ADR-exact)."""
        if flags is not None and flags != legacy.QUERY_FLAGS:
            raise BoardSourceError(f"query flags {flags:#x} != the pinned {legacy.QUERY_FLAGS:#x}")
        return legacy.parse_field(
            self.core.query_field(self.pd, player, location, legacy.QUERY_FLAGS), player, location
        )

    def field_info(self) -> FI.FieldInfo:
        n = int(self.core.lib.query_field_info(self.pd, self._buf))
        if n <= 0:
            raise BoardSourceError(f"query_field_info returned {n}")
        return FI.parse_field_info(self._buf.raw[:n])

    # --- board surface ---

    def field_state(self) -> tuple[tuple[int, int], list[Q.ChainLink]]:
        info = self.field_info()
        return info.lp, list(info.chain)

    @property
    def turn(self) -> int:
        return self.fold.turn

    @property
    def phase(self) -> int:
        return self.fold.phase

    @property
    def first_player(self):
        return self.fold.first_player

    @property
    def turn_player(self) -> int:
        return self.fold.turn_player


# --- observation checks (pure) -------------------------------------------------------------------


def schema_problems(obs: dict, n_options: int, n_rows: int, truncated: int) -> list[str]:
    """PM-4: the pinned v1 input contract, checked without a model."""
    bad: list[str] = []
    for key, (shape, dtype) in EXPECTED.items():
        a = obs.get(key)
        if a is None:
            bad.append(f"{key}: missing")
            continue
        if a.shape != shape:
            bad.append(f"{key}: shape {a.shape} != {shape}")
        if a.dtype != np.dtype(dtype):
            bad.append(f"{key}: dtype {a.dtype} != {np.dtype(dtype)}")
    if bad:
        return bad
    if int(obs["global"][23]) != O.OBS_VERSION:
        bad.append(f"global[23]={int(obs['global'][23])} != OBS_VERSION {O.OBS_VERSION}")
    if int(obs["global"][22]) != int(truncated):
        bad.append(f"global[22]={int(obs['global'][22])} != truncated {truncated}")
    if int(obs["action_mask"].sum()) != min(n_options, O.MAX_OPTIONS):
        bad.append(
            f"action_mask.sum()={int(obs['action_mask'].sum())} != min({n_options}, {O.MAX_OPTIONS})"
        )
    if int(obs["card_mask"].sum()) != n_rows:
        bad.append(f"card_mask.sum()={int(obs['card_mask'].sum())} != {n_rows} rows")
    pub = obs["cards"][..., 6]
    if not np.isin(pub, (0, 1)).all():
        bad.append(f"cards[...,6] carries {sorted(set(pub.ravel().tolist()) - {0, 1})}")
    if obs["cards"][~obs["card_mask"]].any():
        bad.append("a masked card row is non-zero")
    if obs["actions"][~obs["action_mask"]].any():
        bad.append("a masked action row is non-zero")
    if obs["chain"][~obs["chain_mask"]].any():
        bad.append("a masked chain row is non-zero")
    return bad


def row_identity_violations(board, obs: dict, code_map=None) -> list[dict]:
    """Slot-level identity: an invisible row is content-zeroed, a visible row keeps its (remapped) code.

    This is the check `code_violations` cannot make: a hidden row that leaks a passcode which is also
    visible somewhere else still passes a membership test, but fails here because its own row must
    be all-zero. `visible` is the stored proxy (`Board._public`); whether that proxy is the ADR-exact
    predicate is the open public-column decision, measured by `public_divergence`.
    """
    out: list[dict] = []
    for i, row in enumerate(board.rows):
        expected = int(row.card.code)
        if code_map is not None:
            expected = int(code_map.get(expected, expected))
        got = int(obs["cards"][i, 0])
        if not row.visible:
            if got != 0:
                out.append({"row": i, "code": got, "issue": "invisible row kept a code"})
            if obs["cards"][i, 7:].any():
                out.append({"row": i, "code": got, "issue": "invisible row kept stat columns"})
        elif got != expected:
            out.append({"row": i, "code": got, "expected": expected, "issue": "visible code changed"})
    return out


def code_violations(obs: dict, allowed: set[int]) -> list[dict]:
    """Every card-code column holds a client-visible code, a remap of one, or 0 (`obs.CODE_COLUMNS`).

    `desc >> 20` columns (actions/history col 3) also carry system-string ids below 10000, which the
    corpus counter already treats as non-cards (`stream_replay.py:_count_unknown`); passcodes are
    8-digit, so only values >= 10000 can name a hidden card there.
    """
    ok = np.array(sorted({0, *allowed}), dtype=np.int64)
    out: list[dict] = []
    desc_columns = {("actions", 3), ("history", 3), ("obs_history", 3)}
    for entry in O.CODE_COLUMNS:
        a = obs.get(entry["key"])
        if a is None:
            continue
        col = np.asarray(a[..., entry["col"]], dtype=np.int64).ravel()
        i = np.searchsorted(ok, col).clip(max=len(ok) - 1)
        miss = np.flatnonzero(ok[i] != col)
        if (entry["key"], entry["col"]) in desc_columns:
            miss = miss[col[miss] >= 10000]
        for j in miss:
            out.append({"key": entry["key"], "col": entry["col"], "index": int(j), "code": int(col[j])})
    known, kc = obs["card_known"], obs["known_code"]
    bad = np.flatnonzero((kc != 0) & (known != 1))
    for j in bad:
        out.append({"key": "known_code", "col": 0, "index": int(j), "code": int(kc[j])})
    return out


def history_masking_violations(obs: dict, entries, me: int, code_map=None) -> list[dict]:
    """The history transform's no-leak rule, re-derived from the entries `build_obs` was given.

    A foreign private entry (`actor != me and not e.public`) must lose its code columns 2-4 in both
    windows (`obs.py:324-331`); every other entry keeps its own code in column 2. This checks the
    masking itself, independently of the query board: a leak can only be an entry that should have
    been blanked and was not.
    """
    out: list[dict] = []
    for key in ("history", "obs_history"):
        a = obs[key]
        window = list(reversed(entries[-a.shape[0] :]))
        if len(window) != int(obs[f"{key}_mask"].sum()):
            out.append({"key": key, "index": -1, "issue": "mask count differs from the supplied entries"})
            continue
        for i, e in enumerate(window):
            if e.actor != me and not e.public:
                for col in (2, 3, 4):
                    if int(a[i, col]) != 0:
                        out.append({"key": key, "index": i, "col": col, "code": int(a[i, col]),
                                    "issue": "foreign private entry kept a code"})
            elif int(a[i, 2]) != int(code_map.get(int(e.row[2]), int(e.row[2])) if code_map else e.row[2]):
                out.append({"key": key, "index": i, "col": 2, "code": int(a[i, 2]),
                            "issue": "visible entry code changed"})
    return out


def chain_code_mismatches(
    obs_chain: np.ndarray, chain_mask: np.ndarray, client_trace: list[int]
) -> tuple[bool, list[int], int]:
    """Compare the obs chain codes to the codes the client received (`MSG_CHAINING`), per link.

    Returns `(checked, mismatched_indices, links)`. `checked=False` when the client trace and the
    query chain name different lengths (nothing is claimed then).
    """
    codes = [int(c) for c in obs_chain[chain_mask, 1]]
    if len(codes) != len(client_trace):
        return False, [], len(codes)
    return True, [i for i, (a, b) in enumerate(zip(codes, client_trace, strict=True)) if a != b], len(codes)


def _identity_counts(rows) -> dict[tuple[int, int], Counter]:
    out: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for row in rows:
        c = row.card
        if c.code and row.visible and not c.location & C.LOCATION_OVERLAY:
            out[(c.controller, c.location)][c.code] += 1
    return out


def public_divergence(board, view) -> dict:
    """Rows where the query board's visible identity differs from the seat's message-derived board.

    Both sides are multisets per (controller, location) so hand-slot renumbering is not a false
    difference. Counts only: the mount measures the known stored/message divergence (PM-9).
    """
    query = _identity_counts(board.rows)
    state = view.state
    client: dict[tuple[int, int], Counter] = defaultdict(Counter)
    for p in (0, 1):
        for loc in Q.QUERY_LOCATIONS:
            for c in state.query_location(p, loc):
                if c is not None and c.code:
                    client[(p, loc)][c.code] += 1
    for code in state.extra_list:  # the seat knows its own extra deck list (StreamState tracks no rows)
        client[(state.seat, C.LOCATION_EXTRA)][code] += 1
    keys = set(query) | set(client)
    only_query = only_client = 0
    rows = []
    for key in sorted(keys):
        q, c = query.get(key, Counter()), client.get(key, Counter())
        a, b = q - c, c - q
        if a or b:
            rows.append({
                "player": key[0], "location": key[1],
                "only_query": sum(a.values()), "only_client": sum(b.values()),
            })
            only_query += sum(a.values())
            only_client += sum(b.values())
    return {"rows": len(rows), "only_query": only_query, "only_client": only_client,
            "detail": rows[:8]}  # fmt: skip


def client_codes(view) -> set[int]:
    """Codes the seat's message-derived board knows (the independent no-leak oracle)."""
    codes = set(view.state.deck_list) | set(view.state.extra_list)
    for p in (0, 1):
        for loc in Q.QUERY_LOCATIONS:
            for c in view.state.query_location(p, loc):
                if c is not None and c.code:
                    codes.add(c.code)
    return codes
