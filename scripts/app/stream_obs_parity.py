#!/usr/bin/env python3
"""Gate, step 4 part B piece 1: the policy's `Obs` built from a room's packet stream.

    PYTHONPATH=src taskset -c 0-1 .venv/bin/python -u scripts/app/stream_obs_parity.py \
        --dump data/cache/app/stream_obs/obs.jsonl.gz --packets data/cache/app/stream_obs/packets.jsonl.gz \
        [--onnx data/cache/onnx/tw40] [--json report.json] [--limit N]

`rust/crates/decklight-edopro/src/bin/stream_obs.rs` plays games over the same host packet stream and dumps, at every
seat decision with more than one option, the C++ engine seat's observation next to the Rust
`decklight_view::StreamObs` one. This script

- replays the same packet streams through Python `StreamView` (the oracle) and compares, field by field:
    gate 1  Rust `StreamObs.obs()`  vs  Python `StreamView.obs()`   (must be 0 differences),
    gate 2  both vs the engine seat's observation, counted exactly like `scripts/eval/audit/client_parity.py`
            (the residual is the documented stream limits), and checks Rust's residual == Python's;
- replays each game in `PyEnv(auto_single=True)` with the dumped choices (client_parity's truth path) and checks
  the dumped engine observation is the truth observation (fail-loud invariant);
- asks the product policy (tw40 ONNX, `obs_history` source) for the masked argmax from each side and reports how
  often the stream obs picks the same action as the env obs.

Exit 2 on any ALERT (a gate-1 difference, a Rust/Python residual difference, a decision misalignment, the
truth-obs invariant failing). Exit 3 when nothing was compared.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

# `client_parity.py`'s keys, in its order.
KEYS = ("cards", "card_mask", "card_known", "known_code", "global", "chain", "chain_mask",
        "actions", "action_mask", "history", "history_mask", "hist_long", "hist_long_mask")
MASK_KEYS = frozenset({"card_mask", "chain_mask", "action_mask", "history_mask", "hist_long_mask",
                       "obs_history_mask"})
SHAPES = {
    "cards": (160, 21),
    "chain": (16, 5),
    "actions": (64, 10),
    "history": (32, 13),
    "hist_long": (512, 13),
    "obs_history": (32, 13),
}


def die(msg: str) -> None:
    print(f"ALERT stream_obs_parity: {msg}", flush=True)
    raise SystemExit(2)


# ---------------------------------------------------------------- inputs


def iter_dump(path: Path):
    """Framed records: u32 header length, header JSON, u32 blob length, blob."""
    with gzip.open(path, "rb") as fh:
        while True:
            h = fh.read(4)
            if not h:
                return
            if len(h) != 4:
                die(f"{path}: truncated header length")
            (n,) = struct.unpack("<I", h)
            hdr = json.loads(fh.read(n))
            m_raw = fh.read(4)
            if len(m_raw) != 4:
                die(f"{path}: truncated blob length")
            (m,) = struct.unpack("<I", m_raw)
            blob = fh.read(m) if m else b""
            if len(blob) != m:
                die(f"{path}: truncated blob ({len(blob)} of {m})")
            yield hdr, blob


def decode_obs(raw: bytes, layout: dict) -> dict[str, np.ndarray]:
    if len(raw) != layout["size"]:
        die(f"obs blob is {len(raw)} bytes, layout says {layout['size']}")
    out: dict[str, np.ndarray] = {}
    for name, off, count, ty in layout["fields"]:
        dt = np.dtype("<i4") if ty == "i32" else np.dtype("u1")
        out[name] = np.frombuffer(raw, dtype=dt, count=count, offset=off).copy()
        if name in SHAPES:
            out[name] = out[name].reshape(SHAPES[name])
    if "priv_code" not in out:
        die("layout has no priv_code")
    return out


def as_cmp(obs: dict[str, np.ndarray], key: str) -> np.ndarray:
    v = obs[key]
    return v.astype(bool) if key in MASK_KEYS else v


def first_diff(a: np.ndarray, b: np.ndarray) -> dict | None:
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)]}
    neq = np.asarray(a) != np.asarray(b)
    if not neq.any():
        return None
    idx = tuple(int(x) for x in np.argwhere(neq)[0])
    return {"idx": list(idx), "a": int(np.asarray(a)[idx]), "b": int(np.asarray(b)[idx]),
            "n_diff": int(neq.sum())}


def load_packets(path: Path) -> dict:
    packets: dict[tuple[int, int], list[bytes]] = defaultdict(list)
    streams: dict[tuple[int, int], dict] = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            k = rec.get("k")
            if k == "stream":
                streams[(rec["g"], rec["s"])] = {"main": rec["main"], "extra": rec.get("extra", [])}
            elif k == "pkt":
                packets[(rec["g"], rec["s"])].append(bytes.fromhex(rec["msg"]))
            else:
                die(f"{path}: unknown record {k}")
    return {"packets": packets, "streams": streams}


# ---------------------------------------------------------------- truth replay


def truth_obs(engine, rec: dict) -> dict[int, list[dict]]:
    """`scripts/eval/audit/client_parity.py`'s `truth_replay`: obs at the first pick of each decision, per seat."""
    from scripts.eval.audit.client_parity import KEYS as CP_KEYS
    from scripts.eval.audit.client_parity import truth_replay

    from decklight.decks.ydk import Deck
    from decklight.engine.duel import DuelConfig

    if tuple(CP_KEYS) != KEYS:
        die(f"client_parity's KEYS changed: {tuple(CP_KEYS)}")
    cfg = DuelConfig(
        Deck(tuple(rec["main0"]), tuple(rec["extra0"])),
        Deck(tuple(rec["main1"]), tuple(rec["extra1"])),
        seed=rec["seed"], shuffle=False, flags=rec["flags"], lp=rec["lp"], hand=rec["hand"], draw=rec["draw"],
    )
    env, obses = truth_replay(engine, cfg, rec, [0, 1])
    if not env.done:
        die(f"game {rec['g']}: truth replay did not finish")
    if env.winner != rec["winner"]:
        die(f"game {rec['g']}: truth winner {env.winner} != dumped {rec['winner']}")
    for s in (0, 1):
        if len(obses[s]) != rec["decisions"][s]:
            die(f"game {rec['g']} seat {s}: truth replay saw {len(obses[s])} decisions, "
                f"dumped {rec['decisions'][s]}")
    return obses


# ---------------------------------------------------------------- tw40 policy


def ensure_ort() -> None:
    import glob
    import os

    if os.environ.get("ORT_DYLIB_PATH"):
        return
    libs = sorted(glob.glob(str(ROOT / ".venv/lib/python3.*/site-packages/onnxruntime/capi/libonnxruntime.so.*")))
    if libs:
        os.environ["ORT_DYLIB_PATH"] = libs[-1]


class Tw40:
    def __init__(self, onnx_dir: Path, emb: Path) -> None:
        ensure_ort()
        import onnxruntime as ort

        from decklight.model.bc_data import OBS_HISTORY_KEYS, OBS_KEYS
        from decklight.model.onnx_export import raw_table, read_metadata, sorted_codes

        self.keys = tuple(OBS_KEYS) + tuple(OBS_HISTORY_KEYS)
        self.man = json.loads((onnx_dir / "manifest.json").read_text())
        e = dict(np.load(emb))
        self.codes = sorted_codes(e)
        self.raw = raw_table(e)
        self.unknown = np.load(onnx_dir / "unknown.npy").reshape(1, -1).astype(np.float32)
        self.sess = {k: ort.InferenceSession(str(onnx_dir / f"{k}.onnx"), providers=["CPUExecutionProvider"])
                     for k in ("card_proj", "policy")}
        self.src = read_metadata(onnx_dir / "policy.onnx").get("history_source", "history")
        self.text = self.sess["card_proj"].run(["text"], {"raw": np.concatenate([self.unknown, self.raw])})[0]
        self.inputs = [n for n in self.man["graphs"]["policy"]["inputs"] if n != "text"]

    def argmax(self, rows: list[dict]) -> tuple[list[int], np.ndarray]:
        from decklight.model.onnx_export import codes_to_rows, pad_logits, trim_obs_np, with_history_source

        batch = {k: np.stack([r[k] for r in rows]) for k in self.keys}
        for k in MASK_KEYS:
            if k in batch:
                batch[k] = batch[k].astype(bool)  # the graph takes bool masks; the Obs stores u8
        sl = codes_to_rows(batch, self.codes)
        sl, n_opt = trim_obs_np(with_history_source(sl, self.src))
        feed = {name: np.ascontiguousarray(sl[name]) for name in self.inputs}
        feed["text"] = self.text
        logits = pad_logits(self.sess["policy"].run(["logits"], feed)[0], n_opt)
        mask = batch["action_mask"].astype(bool)
        z = np.where(mask, logits, -np.inf)
        return [int(x) for x in np.argmax(z, axis=1)], logits


# ---------------------------------------------------------------- unit-test fixtures

#: The `Obs` field order (`ygoenv_sys::Obs`), for the canonical digest.
FIELDS = ("cards", "card_mask", "card_known", "known_code", "priv_code", "global", "chain", "chain_mask",
          "actions", "action_mask", "history", "history_mask", "hist_long", "hist_long_mask",
          "obs_history", "obs_history_mask")
MASK_FIELDS = frozenset({"card_mask", "chain_mask", "action_mask", "history_mask", "hist_long_mask",
                         "obs_history_mask"})
#: `Obs` fields stored as u8 (masks and `card_known`); every other field is int32.
U8_FIELDS = MASK_FIELDS | {"card_known"}
#: Field lengths and dtypes, for observations that only build a subset (`build_waiting_obs`).
FIELD_META = {
    "cards": (160 * 21, "i4"), "card_mask": (160, "u1"), "card_known": (160, "u1"),
    "known_code": (160, "i4"), "priv_code": (160, "i4"), "global": (24, "i4"),
    "chain": (16 * 5, "i4"), "chain_mask": (16, "u1"), "actions": (64 * 10, "i4"),
    "action_mask": (64, "u1"), "history": (32 * 13, "i4"), "history_mask": (32, "u1"),
    "hist_long": (512 * 13, "i4"), "hist_long_mask": (512, "u1"),
    "obs_history": (32 * 13, "i4"), "obs_history_mask": (32, "u1"),
}


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def field_bytes(obs: dict) -> dict[str, bytes]:
    out = {}
    for k in FIELDS:
        v = obs.get(k)
        if v is None:
            # not built by this view (`priv_code`: a stream cannot know it; a waiting obs has no options)
            count, dt = FIELD_META[k]
            v = np.zeros(count, dtype=dt)
        if k in MASK_FIELDS:
            out[k] = np.asarray(v, dtype=bool).astype(np.uint8).tobytes()
        elif k in U8_FIELDS:
            out[k] = np.ascontiguousarray(v, dtype="u1").tobytes()
        else:
            out[k] = np.ascontiguousarray(v, dtype="<i4").tobytes()
    return out


def obs_digest(obs: dict) -> int:
    """FNV-1a over the arrays in `Obs` field order, the same way the Rust test hashes the struct bytes."""
    return fnv1a64(b"".join(field_bytes(obs).values()))


def _loc(out: bytearray, con: int, loc: int, seq: int, pos: int) -> None:
    out += bytes([con, loc]) + struct.pack("<II", seq, pos)


def _start(seat: int, n0: int, e0: int, n1: int, e1: int) -> bytes:
    return struct.pack("<BBIIHHHH", 0x4, seat, 8000, 8000, n0, e0, n1, e1)


def _draw(p: int, cards: list[tuple[int, int]]) -> bytes:
    out = bytearray([0x5A, p]) + struct.pack("<I", len(cards))
    for code, pos in cards:
        out += struct.pack("<II", code, pos)
    return bytes(out)


def _move(code: int, f: tuple[int, int, int, int], t: tuple[int, int, int, int]) -> bytes:
    out = bytearray([0x32]) + struct.pack("<I", code)
    _loc(out, *f)
    _loc(out, *t)
    out += struct.pack("<I", 0)
    return bytes(out)


def _chaining(code: int, con: int, loc: int, seq: int, pos: int, desc: int, link: int) -> bytes:
    out = bytearray([0x46]) + struct.pack("<I", code)
    _loc(out, con, loc, seq, pos)
    out += bytes([0, 0]) + struct.pack("<I", 0) + struct.pack("<Q", desc) + struct.pack("<I", link)
    return bytes(out)


def _new_turn(p: int) -> bytes:
    return bytes([0x28, p])


def _new_phase(phase: int) -> bytes:
    return bytes([0x29]) + struct.pack("<H", phase)


def _select_card(p: int, cancel: bool, mn: int, mx: int, cards: list[tuple[int, int, int, int, int]]) -> bytes:
    out = bytearray([0x0F, p, int(cancel)]) + struct.pack("<II", mn, mx) + struct.pack("<I", len(cards))
    for code, con, loc, seq, pos in cards:
        out += struct.pack("<I", code) + bytes([con, loc]) + struct.pack("<II", seq, pos)
    return bytes(out)


def write_fixtures(path: Path) -> int:
    """The `decklight-view` unit fixtures: fixed packet streams + expected Obs digests (from Python)."""
    from decklight.engine import constants as C
    from decklight.engine.actions import Option
    from decklight.engine.obs import HistoryEntry, history_entry
    from decklight.engine.resources import load_cards
    from decklight.play.stream import StreamState, StreamView

    cards = load_cards()
    BLUE_EYES, DARK_MAGICIAN, DARK_HOLE = 89631139, 46986414, 53129443
    out = []

    # A: the full `build_obs` path over a stream (own/opponent rows, overlay-less board, chain, memory).
    packets = [
        _start(0, 3, 0, 0, 0),
        _draw(0, [(BLUE_EYES, C.POS_FACEUP), (DARK_HOLE, C.POS_FACEUP)]),
        _draw(1, [(DARK_MAGICIAN, C.POS_FACEUP)]),
        _move(BLUE_EYES, (0, C.LOCATION_HAND, 0, 0), (0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK)),
        _move(DARK_MAGICIAN, (1, C.LOCATION_HAND, 0, 0), (1, C.LOCATION_MZONE, 0, C.POS_FACEDOWN_DEFENSE)),
        _chaining(DARK_HOLE, 0, C.LOCATION_MZONE, 0, C.POS_FACEUP, 0x123456 << 20, 1),
        _new_turn(1),
        _new_phase(C.PHASE_MAIN1),
    ]
    st = StreamState([BLUE_EYES, BLUE_EYES, DARK_HOLE], [], cards, 0)
    for p in packets:
        st.feed(p)
    from decklight.engine.obs import Board

    board = Board(st, 0)
    opts = [
        Option(1, None, 0, 0, 0),  # SUMMON without a card (row -1)
        Option(6, None, DARK_HOLE, 0xABC << 20, 2),  # ACTIVATE (no card ref)
        Option(19, arg=0),  # PLACE
        Option(20, arg=C.POS_FACEDOWN),  # POSITION
    ]
    # Real card refs for the summon/activation rows, so the row index path is exercised too.
    from decklight.engine.messages import CardRef

    opts[0] = Option(1, CardRef(BLUE_EYES, 0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK), BLUE_EYES)
    opts[1] = Option(
        6, CardRef(DARK_HOLE, 0, C.LOCATION_MZONE, 0, C.POS_FACEUP), DARK_HOLE, 0xABC << 20, 1
    )
    opts.append(Option(15, CardRef(DARK_MAGICIAN, 1, C.LOCATION_HAND, 0, C.POS_FACEUP), DARK_MAGICIAN))
    hist = [
        history_entry(board, opts[0], C.MSG_SELECT_IDLECMD, 0, st.turn, st.phase),
        history_entry(board, opts[1], C.MSG_SELECT_IDLECMD, 0, st.turn, st.phase),
        HistoryEntry([4, -1, 0, 0, 0, 0, C.MSG_SELECT_IDLECMD, 3, 1, 0], 1, st.turn, st.phase, False),
        HistoryEntry([6, -1, DARK_MAGICIAN, 0, 0, 0, C.MSG_CHAINING, 3, 0, 0], 1, st.turn - 1, st.phase, True),
        HistoryEntry([11, -1, 0, 0, 0, 0, C.MSG_CHAINING, 0, -1, 0], 1, st.turn, st.phase, True),  # PASS
        HistoryEntry([19, -1, 0, 0, 0, 3, C.MSG_SELECT_PLACE, 3, 0, 0], 1, st.turn, st.phase, False),  # PLACE
    ]

    class _Msg:
        type = C.MSG_SELECT_IDLECMD

    class _Dec:
        msg = _Msg()
        step = 0
        selected = [CardRef(BLUE_EYES, 0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK)]

    from decklight.engine.obs import build_obs

    obs = build_obs(board, _Dec(), opts, hist, st)
    out.append({
        "name": "board_options",
        "packets": [p.hex() for p in packets],
        "deck_main": [BLUE_EYES, BLUE_EYES, DARK_HOLE],
        "deck_extra": [],
        "seat": 0,
        "options": [[int(o.kind), 0 if o.card is None else 1,
                     -1 if o.card is None else o.card.controller,
                     -1 if o.card is None else o.card.location,
                     -1 if o.card is None else o.card.sequence,
                     -1 if o.card is None else o.card.position,
                     o.code, o.desc, o.arg] for o in opts],
        "history": [{"row": list(e.row), "actor": e.actor, "turn": e.turn, "phase": e.phase,
                     "public": bool(e.public)} for e in hist],
        "msg_type": int(C.MSG_SELECT_IDLECMD),
        "step": 0,
        "digest": f"{obs_digest(obs):#018x}",
        "fields": {k: f"{fnv1a64(v):#018x}" for k, v in field_bytes(obs).items()},
        "debug": {"card_known": obs["card_known"].tolist(), "known_code": obs["known_code"].tolist(),
                  "cards_code": obs["cards"][:, 0].tolist(), "cards_loc": obs["cards"][:, 1].tolist()},
        "obs_summary": {"n_cards": int(obs["card_mask"].sum()),
                        "n_actions": int(obs["action_mask"].sum()),
                        "n_chain": int(obs["chain_mask"].sum()),
                        "n_history": int(obs["history_mask"].sum()),
                        "n_hist_long": int(obs["hist_long_mask"].sum()),
                        "card_known": int(obs["card_known"].sum())},
    })

    # B: the `StreamObs` decision path (real select -> pending options), empty decks and card DB.
    packets_b = [
        _start(0, 0, 0, 0, 0),
        _draw(0, [(BLUE_EYES, C.POS_FACEUP)]),
        _draw(1, [(DARK_MAGICIAN, C.POS_FACEUP)]),
        _select_card(0, False, 1, 1, [
            (BLUE_EYES, 0, C.LOCATION_HAND, 0, C.POS_FACEUP),
            (DARK_MAGICIAN, 1, C.LOCATION_HAND, 0, C.POS_FACEUP),
        ]),
    ]
    view = StreamView({"main": [], "extra": []}, {}, seat=0)
    for p in packets_b:
        view.feed(p)
    if not view.needs_answer:
        die("fixture B: the select did not leave a pending decision")
    obs_b = view.obs()
    wobs = view.waiting_obs()
    out.append({
        "name": "select_pending",
        "packets": [p.hex() for p in packets_b],
        "deck_main": [],
        "deck_extra": [],
        "seat": 0,
        "msg_type": int(view.decision.msg.type),
        "step": int(view.decision.step),
        "n_options": len(view.opts),
        "digest": f"{obs_digest(obs_b):#018x}",
        "fields": {k: f"{fnv1a64(v):#018x}" for k, v in field_bytes(obs_b).items()},
        "waiting_digest": f"{obs_digest(wobs):#018x}",
        "waiting_fields": {k: f"{fnv1a64(v):#018x}" for k, v in field_bytes(wobs).items()},
        "debug": {"card_known": obs_b["card_known"].tolist(), "known_code": obs_b["known_code"].tolist(),
                  "cards_code": obs_b["cards"][:, 0].tolist(), "cards_loc": obs_b["cards"][:, 1].tolist()},
        "obs_summary": {"n_cards": int(obs_b["card_mask"].sum()),
                        "n_actions": int(obs_b["action_mask"].sum()),
                        "n_history": int(obs_b["history_mask"].sum())},
    })

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fixtures": out}, indent=1))
    for f in out:
        print(f"{f['name']}: digest {f['digest']} {f['obs_summary']}", flush=True)
    print(f"wrote {path}")
    return 0


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--packets", type=Path, default=None)
    ap.add_argument("--onnx", default="data/cache/onnx/tw40", help="product ONNX dir (empty to skip the policy)")
    ap.add_argument("--emb", default="data/cards/emb/qwen3-0.6b-d512.npz")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0, help="compare at most N games (0 = all)")
    ap.add_argument("--show", type=int, default=5, help="first-difference examples per key")
    ap.add_argument("--fixtures", type=Path, default=None,
                    help="write the decklight-view unit fixtures (packet streams + expected Obs digests) and exit")
    a = ap.parse_args()

    if a.fixtures is not None:
        raise SystemExit(write_fixtures(a.fixtures))
    if a.dump is None or a.packets is None:
        ap.error("--dump and --packets are required (or use --fixtures)")

    from decklight.engine.duel import Engine
    from decklight.play.stream import StreamView

    pkt = load_packets(a.packets)
    engine = Engine()
    cards = engine.cards
    tw = Tw40(Path(a.onnx), Path(a.emb)) if a.onnx else None

    gate1: Counter[str] = Counter()
    py_res: Counter[str] = Counter()
    rs_res: Counter[str] = Counter()
    seats_seen: Counter[int] = Counter()
    examples: dict[str, list[dict]] = defaultdict(list)
    residual_examples: dict[str, list[dict]] = defaultdict(list)
    tw_stat = {"n": 0, "agree": 0, "ties": 0, "mismatches": []}
    state = {"total": 0, "games": 0}
    layout = {"v": None}

    def run_policy(pairs: list[tuple[dict, dict, dict]]) -> None:
        if tw is None or not pairs:
            return
        chunk = 128
        for c0 in range(0, len(pairs), chunk):
            batch = pairs[c0:c0 + chunk]
            ae, le = tw.argmax([e for e, _, _ in batch])
            ar, _ = tw.argmax([r for _, r, _ in batch])
            for (env_obs, _rs, ident), i, j, logits in zip(batch, ae, ar, le):
                tw_stat["n"] += 1
                legal = env_obs["action_mask"].astype(bool)
                lv = logits[legal]
                if len(lv) >= 2:
                    s = np.sort(lv)
                    if s[-1] - s[-2] < 1e-5:
                        tw_stat["ties"] += 1
                        continue
                if i == j:
                    tw_stat["agree"] += 1
                elif len(tw_stat["mismatches"]) < 20:
                    tw_stat["mismatches"].append({**ident, "env": i, "stream": j, "n": int(legal.sum())})

    def process_game(rec: dict, events: list[tuple[dict, bytes]]) -> None:
        g = rec["g"]
        lay = layout["v"]
        views = {}
        for s in (0, 1):
            key = (g, s)
            if key not in pkt["streams"]:
                die(f"game {g}: no stream header for seat {s} in {a.packets}")
            d = pkt["streams"][key]
            views[s] = StreamView({"main": list(d["main"]), "extra": list(d["extra"])}, cards, seat=s)
        truth = truth_obs(engine, rec)
        by_seat: dict[int, list[tuple[dict, bytes]]] = defaultdict(list)
        for hdr, blob in events:
            by_seat[hdr["s"]].append((hdr, blob))
        pairs: list[tuple[dict, dict, dict]] = []
        n_obs = 0
        n_take = 0
        for s in (0, 1):
            view = views[s]
            fed = 0
            queue = by_seat[s]
            qi = 0
            for payload in pkt["packets"].get((g, s), []):
                view.feed(payload)
                fed += 1
                while qi < len(queue) and queue[qi][0]["pkt_i"] == fed:
                    hdr, blob = queue[qi]
                    qi += 1
                    if hdr["k"] == "take":
                        n_take += 1
                        if not view.needs_answer:
                            die(f"game {g} seat {s}: take at pkt {fed} (step {hdr['step']}) but the "
                                f"Python view has no pending decision")
                        if len(view.opts) != hdr["n"] or view.decision.step != hdr["step"]:
                            die(f"game {g} seat {s}: take at pkt {fed}: Python has {len(view.opts)} "
                                f"options at step {view.decision.step}, Rust {hdr['n']} at step "
                                f"{hdr['step']}")
                        view.take(hdr["choice"])
                        continue
                    n_obs += 1
                    i = hdr["i"]
                    if i >= len(truth[s]):
                        die(f"game {g} seat {s}: decision {i} beyond the truth replay ({len(truth[s])})")
                    if not view.needs_answer:
                        die(f"game {g} seat {s} decision {i}: Python StreamView has no pending decision "
                            f"(pkt {fed})")
                    if len(view.opts) != hdr["n"] or view.decision.step != hdr["step"]:
                        die(f"game {g} seat {s} decision {i}: Python offers {len(view.opts)} options at "
                            f"step {view.decision.step}, Rust {hdr['n']} at step {hdr['step']}")
                    py = view.obs()
                    env_obs = decode_obs(blob[: hdr["len"]], lay)
                    rs = decode_obs(blob[hdr["len"]:], lay)
                    # Fail loud: the engine seat the Rust binary dumped is the truth replay's observation.
                    for k in KEYS:
                        d = first_diff(as_cmp(env_obs, k), as_cmp(truth[s][i], k))
                        if d is not None:
                            die(f"game {g} seat {s} decision {i}: dumped env obs != truth replay at {k}: {d}")
                    state["total"] += 1
                    seats_seen[s] += 1
                    for k in KEYS:
                        a_rs, a_py, a_env = as_cmp(rs, k), as_cmp(py, k), as_cmp(env_obs, k)
                        d = first_diff(a_rs, a_py)
                        if d is None:
                            gate1[k] += 1
                        elif len(examples[k]) < a.show:
                            examples[k].append({"g": g, "s": s, "i": i, "msg": hdr["msg"],
                                                "step": hdr["step"], **d})
                        d = first_diff(a_py, a_env)
                        if d is None:
                            py_res[k] += 1
                        elif len(residual_examples[k]) < a.show:
                            residual_examples[k].append({"g": g, "s": s, "i": i, **d})
                        if first_diff(a_rs, a_env) is None:
                            rs_res[k] += 1
                    if rs["priv_code"].any():
                        die(f"game {g} seat {s} decision {i}: stream priv_code is not zero")
                    pairs.append((env_obs, rs, {"g": g, "s": s, "i": i}))
            if qi != len(queue):
                die(f"game {g} seat {s}: {len(queue) - qi} records never aligned with the packets "
                    f"(fed {fed})")
        run_policy(pairs)
        state["games"] += 1
        print(f"  game {g}: {n_obs} decisions, {n_take} picks", flush=True)

    cur: dict | None = None
    cur_events: list[tuple[dict, bytes]] = []
    for hdr, blob in iter_dump(a.dump):
        k = hdr.get("k")
        if k == "layout":
            if layout["v"] is not None:
                die("two layout records")
            if blob:
                die("layout record carries a blob")
            layout["v"] = hdr
            print(f"layout: {hdr['size']} bytes, {len(hdr['fields'])} fields", flush=True)
        elif k in ("obs", "take"):
            if layout["v"] is None:
                die(f"{k} record before the layout")
            if cur is None:
                cur = {"g": hdr["g"]}
            if hdr["g"] != cur["g"]:
                die(f"{k} record for game {hdr['g']} inside game {cur['g']}")
            cur_events.append((hdr, blob))
        elif k == "pick":
            continue  # STREAM_OBS_TRACE debug records
        elif k == "game":
            if cur is not None and cur["g"] != hdr["g"]:
                die(f"game record {hdr['g']} after obs of game {cur['g']}")
            process_game(hdr, cur_events)
            cur, cur_events = None, []
            if a.limit and state["games"] >= a.limit:
                break
        else:
            die(f"unknown dump record {k}")
    if cur is not None:
        die(f"game {cur['g']}: obs records without a game record")

    total = state["total"]
    if total == 0:
        print("ALERT stream_obs_parity: nothing compared", flush=True)
        raise SystemExit(3)

    print(f"\ndecisions compared: {total} over {state['games']} games (seats {dict(seats_seen)})")
    print("\ngate 1 (Rust StreamObs == Python StreamView.obs), exact per key:")
    for k in KEYS:
        print(f"  {k:<18} {gate1[k]:>7}/{total}")
    print("\nresidual vs the engine seat (client_parity KEYS), Python stream / Rust stream:")
    for k in KEYS:
        print(f"  {k:<18} {py_res[k]:>7}/{total}  {rs_res[k]:>7}/{total}")
    rust_equals_python = all(py_res[k] == rs_res[k] for k in KEYS)
    print(f"\nRust residual == Python residual on every key: {rust_equals_python}")
    if examples:
        print("\nfirst gate-1 differences (a bug if any):")
        for k, v in examples.items():
            for e in v:
                print(f"  {k} {e}")

    tw_report = None
    if tw is not None:
        denom = tw_stat["n"] - tw_stat["ties"]
        tw_report = {"n": tw_stat["n"], "agree": tw_stat["agree"], "ties": tw_stat["ties"],
                     "denom": denom, "rate": (tw_stat["agree"] / denom) if denom else 1.0,
                     "mismatches": tw_stat["mismatches"], "onnx": str(a.onnx)}
        print(f"\ntw40 argmax (stream obs vs env obs): {tw_stat['agree']}/{denom} = "
              f"{tw_report['rate']:.4f} ({tw_stat['ties']} ties of {tw_stat['n']})")
        if tw_stat["mismatches"][:5]:
            print(f"  first mismatches: {tw_stat['mismatches'][:5]}")

    report = {
        "games": state["games"],
        "decisions": total,
        "seats": {str(k): v for k, v in seats_seen.items()},
        "gate1": {k: {"match": int(gate1[k]), "total": total} for k in KEYS},
        "gate1_ok": all(gate1[k] == total for k in KEYS),
        "python_residual": {k: int(py_res[k]) for k in KEYS},
        "rust_residual": {k: int(rs_res[k]) for k in KEYS},
        "rust_residual_equals_python": rust_equals_python,
        "residual_examples": {k: v for k, v in residual_examples.items()},
        "gate1_examples": {k: v for k, v in examples.items()},
        "tw40": tw_report,
    }
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=1))
        print(f"wrote {a.json}")
    if not rust_equals_python:
        die("Rust residual differs from Python's")
    if not report["gate1_ok"]:
        worst = min(gate1[k] for k in KEYS)
        die(f"gate 1: {total - worst} decisions differ")


if __name__ == "__main__":
    main()
