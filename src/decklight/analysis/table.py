"""The decision table (`docs/design/analysis-v1.md` §2): one row per decision of either seat, in engine order.

A decision = a select message with ≥ 1 option and the response to it (a forced single-option select is kept,
flagged `forced`). Every source builds the same row dicts, with the columns of §2 exactly:

    k       index into the record's `responses`; the step id is (turn, seat, k) everywhere
    turn, seat, tp   turn number (1-based), deciding seat, turn player
    phase, msg       core phase and select message type
    window  own_main | battle | own_chain | opp_chain | handtrap | select | yesno | other (`window()`, one definition)
    chain   chain length at the decision
    lp      [seat 0, seat 1]
    count   per seat, seat 0 first: [hand, deck, extra, gy, banished, mzone, szone] (public counts)
    opts    [[kind, code, loc, seq], ...] as `behaviour_log` (kind activate/summon/.../pass/to_end)
    pick    index into `opts` (a list of indices when one response takes several steps)
    valid   {opts, board, codes}: the importer's own checks at this decision; a false row is shown, never judged
    forced  a single legal option

Sources:
- `from_mycard(StreamReplay.out)`: MyCard replays, both seats (`keep_decisions=True`, `keep_counts=True`);
  `valid` comes from the replay's own `opts_mismatch` / `board_mismatch_*` / `codes_unknown` checks (per decision).
- `from_full(record)`: our engine and `.yrpX` records, both seats, replayed to every response.
- `from_seat_stream(stream.jsonl.gz)`: our client's captured stream (`play/stream.py`), viewer rows only.
"""

from __future__ import annotations

import copy
import gzip
import json

BATTLE, IDLE, CHAIN = 0xA, 0xB, 0x10
SELECT = frozenset({0xF, 0x1A})
YESNO = frozenset({0xC, 0xD, 0xE})
HAND = 0x2
WINDOWS = ("own_main", "battle", "own_chain", "opp_chain", "handtrap", "select", "yesno", "other")
COLUMNS = ("k", "turn", "seat", "tp", "phase", "msg", "window", "chain", "lp", "count", "opts", "pick",
           "valid", "forced")  # fmt: skip


def window(seat: int, msg: int, turn_player: int, opts: list) -> str:
    """The decision's window kind (the 8-way split of the divergence profile and `card_use.py`)."""
    own = seat == turn_player
    if msg == BATTLE:
        return "battle"
    if msg == IDLE:
        return "own_main"
    if msg == CHAIN:
        if not own and any(o[0] == "activate" and o[2] == HAND for o in opts):
            return "handtrap"
        return "own_chain" if own else "opp_chain"
    if msg in SELECT:
        return "select"
    if msg in YESNO:
        return "yesno"
    return "other"


def row(
    *, k: int, turn: int, seat: int, tp: int, phase: int, msg: int, chain: int, lp, count, opts,
    pick, valid: dict | None = None, forced: bool = False,
) -> dict:
    """One table row, columns in §2 order, JSON-ready (lists, no tuples)."""
    opts = [[str(o[0]), int(o[1]), int(o[2]), int(o[3])] for o in opts]
    pick = [int(x) for x in pick] if isinstance(pick, (list, tuple)) else int(pick)
    return {
        "k": int(k),
        "turn": int(turn),
        "seat": int(seat),
        "tp": int(tp),
        "phase": int(phase),
        "msg": int(msg),
        "window": window(int(seat), int(msg), int(tp), opts),
        "chain": int(chain),
        "lp": [int(lp[0]), int(lp[1])],
        "count": [[int(x) for x in c] for c in count],
        "opts": opts,
        "pick": pick,
        "valid": {
            "opts": bool((valid or {}).get("opts", True)),
            "board": bool((valid or {}).get("board", True)),
            "codes": bool((valid or {}).get("codes", True)),
        },
        "forced": bool(forced),
    }


# --- MyCard: the replay's own per-decision records -------------------------------------------------------------


def from_mycard(out) -> list[dict]:
    """The table of one MyCard replay from `StreamReplay(keep_decisions=True, keep_counts=True).out`."""
    if not out.decisions:
        raise ValueError(
            "from_mycard: no decision records (build StreamReplay with keep_decisions=True); "
            "out.samples holds only the multi-option decisions behaviour_log/training read"
        )
    rows = []
    for d in out.decisions:
        if d.info.get("counts") is None:
            raise ValueError("from_mycard: no public counts (build StreamReplay with keep_counts=True)")
        rows.append(
            row(k=d.k, turn=d.turn, seat=d.seat, tp=d.info["turn_player"], phase=d.info["phase"], msg=d.msg_type,
                chain=d.info["chain"], lp=d.info["lp"], count=d.info["counts"], opts=d.opts, pick=d.pick,
                valid=d.valid, forced=d.forced)
        )  # fmt: skip
    return rows


# --- our engine and .yrpX: replay the record to every response -------------------------------------------------


def _duel_counts(duel) -> list[list[int]]:
    """Public counts per seat, seat 0 first: [hand, deck, extra, gy, banished, mzone, szone]."""
    from decklight.engine import constants as C

    out = []
    for p in (0, 1):
        n = []
        for loc in (C.LOCATION_HAND, C.LOCATION_DECK, C.LOCATION_EXTRA, C.LOCATION_GRAVE, C.LOCATION_REMOVED):
            n.append(len([c for c in duel.query_location(p, loc) if c is not None]))
        for loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
            n.append(sum(c is not None for c in duel.query_location(p, loc)))
        out.append(n)
    return out


def _duel_truth(duel) -> dict:
    """True hands (codes, in the engine's slot order) and deck counts per seat at this decision.

    Corpus truth, never shown to a tool. The hand is in the duel's own slot (sequence) order, not sorted:
    a caller that knows a card at slot `s` (a revealed or a `belief`-known card) must be able to check it
    against `hands[seat][s]`. Hand slots are compact (no gaps), so the list index is the slot.
    """
    from decklight.engine import constants as C

    hands = []
    for p in (0, 1):
        hands.append([c.code for c in duel.query_location(p, C.LOCATION_HAND) if c is not None and c.code])
    return {"hands": hands, "deck": [len(duel.query_location(p, C.LOCATION_DECK)) for p in (0, 1)]}


def _opt_rows(opts) -> list[tuple[str, int, int, int]]:
    return [
        (
            o.kind.name.lower(),
            int(o.code or (o.card.code if o.card is not None else 0)) & 0x7FFFFFFF,
            o.card.location if o.card is not None else 0,
            o.card.sequence if o.card is not None else 0,
        )
        for o in opts
    ]


def _walk_full(record: dict, engine):
    """Drive `PyEnv` through every recorded response; returns the rows and the truth of each row's decision."""
    from decklight.engine.env import PyEnv
    from decklight.engine.obs import MAX_OPTIONS
    from decklight.play import match_record as MR
    from decklight.play.replay_turns import _path, lps, same

    cfg = MR.config_of(record)
    responses = [bytes.fromhex(e["r"]) for e in record["responses"]]
    env = PyEnv(engine, cfg, auto_single=False)
    obs = env.reset()
    memo0 = {id(engine.cards): engine.cards, id(engine): engine}
    rows: list[dict] = []
    truth: list[dict] = []
    while obs is not None and len(env.duel.responses) < len(responses):
        k = len(env.duel.responses)
        want = responses[k]
        opt = record["responses"][k].get("opt")
        if opt is not None:
            path = [int(i) for i in opt]
        else:
            try:
                found = _path(env.dec, want, memo0)
            except Exception as e:  # noqa: BLE001 - _Budget: an option search over budget (replay_turns._Budget)
                raise ValueError(f"response {k} ({want.hex()}): option search failed: {type(e).__name__}") from None
            path = None if found is None else [i for i, _n in found]
        if path is None:
            raise ValueError(f"response {k} ({want.hex()}) matches no option at turn {env.duel.turn}")
        tr = _duel_truth(env.duel)
        for i in path:
            if i >= MAX_OPTIONS:
                raise ValueError(f"response {k}: option {i} beyond MAX_OPTIONS")
            opts = _opt_rows(env.dec.options())
            if not 0 <= i < len(opts):
                raise ValueError(f"response {k}: option {i} of {len(opts)}")
            seat, tp = int(env.player), int(env.duel.turn_player)
            step = row(
                k=k, turn=int(env.duel.turn), seat=seat, tp=tp, phase=int(env.duel.phase),
                msg=int(env.dec.msg.type), chain=int(env.duel.chain_len), lp=lps(env), count=_duel_counts(env.duel),
                opts=opts, pick=i, forced=len(opts) == 1,
            )  # fmt: skip
            if rows and rows[-1]["k"] == k:  # one row per select message: a further step of the same response
                prev = rows[-1]
                p0 = prev["pick"] if isinstance(prev["pick"], list) else [prev["pick"]]
                prev["pick"] = p0 + [i]
                prev["forced"] = False
            else:
                rows.append(step)
                truth.append(tr)
            obs = env.step(i)
            if obs is None:
                break
        if len(env.duel.responses) != k + 1:
            raise ValueError(
                f"response {k}: took {len(env.duel.responses) - k} responses for one recorded one "
                f"(the record's opt {opt!r} does not answer it)"
            )
        if not same(env.duel.responses[k], want):
            raise ValueError(f"response {k}: our replay answered {env.duel.responses[k].hex()}, record {want.hex()}")
    got = [bytes(r) for r in env.duel.responses]
    if len(got) != len(responses) or any(not same(a, b) for a, b in zip(got, responses, strict=False)):
        raise ValueError(
            f"the replay took {len(got)} responses of {len(responses)} and they differ from the record"
        )
    final = {
        "lp": lps(env),
        "turn": int(env.duel.turn),
        "winner": env.duel.winner if env.duel.winner in (0, 1) else None,
        "reason": int(env.duel.win_reason),
        "done": bool(env.done),
    }
    return rows, truth, final


def full(record: dict, engine=None) -> tuple[list[dict], dict, dict]:
    """(table rows, truth, final state) of a `full` record of ours (engine/yrpx/converted), one replay."""
    if record.get("kind") != "full":
        raise ValueError(f"from_full: kind is {record.get('kind')!r}, not full")
    if record.get("source") not in (None, "engine", "yrpx", "converted"):
        raise ValueError(
            f"source {record.get('source')!r} replays only in its own core "
            f"({record.get('engine', {}).get('core')}), not ours"
        )
    if engine is None:
        from decklight.engine.duel import Engine

        engine = Engine()
    rows, truth, final = _walk_full(record, engine)
    return rows, turn_ends_from_rows(rows, truth), final


def from_full(record: dict, engine=None) -> list[dict]:
    """The table of a `full` record of ours (source engine/yrpx/converted), both seats."""
    return full(record, engine)[0]


def truth_full(record: dict, engine=None) -> dict:
    """`truth` (§1): both hands and deck counts at the last decision of each turn, from a `full` replay.

    The stored key is `turn_ends`, but the sample is the **last decision row** of the turn, before any
    messages after it (an end-phase effect can change a hand after the last decision; `Step::TurnEnd` in
    `view.rs` reads after the turn's last message, a later moment).
    """
    return full(record, engine)[1]


def turn_ends_from_rows(rows: list[dict], truth: list[dict]) -> dict:
    """The truth of each turn's last decision (`rows[i]` and `truth[i]` are the same decision).

    "turn end" here names that decision, not the state after the turn's last message (see `truth_full`).
    """
    if len(rows) != len(truth):
        raise ValueError(f"{len(rows)} rows for {len(truth)} truth records")
    last: dict[int, dict] = {}
    for r, t in zip(rows, truth, strict=True):
        last[int(r["turn"])] = {"turn": int(r["turn"]), "hands": t["hands"], "deck": t["deck"]}
    return {"turn_ends": [last[t] for t in sorted(last)]}


# --- our client's captured stream (play/stream.py): viewer rows only --------------------------------------------


class SeatStream:
    """A captured client stream read into the pieces a seat record needs (plus its table rows)."""

    def __init__(self, path, head, seat, messages, responses, rows, turn, lp, winner, stopped) -> None:
        self.path, self.head, self.seat = path, head, seat
        self.messages, self.responses, self.rows = messages, responses, rows
        self.turn, self.lp, self.winner, self.stopped = turn, lp, winner, stopped


def _match(dec, want: bytes, depth: int = 6):
    """Option indices whose picks make the decision produce `want`, or None (depth-first over multi-step decisions).

    Works on a copy of the pending `Decision` alone (`copy.deepcopy(view)` would copy the board and, worse, the
    whole card DB for every option tried); the response depends on the message and the picks made so far.
    """
    from decklight.edopro import protocol as P

    for i in range(len(dec.options())):
        d = copy.deepcopy(dec)
        r = d.choose(i)
        if r is not None:
            if P.pack_response(r) == want:
                return [i]
        elif depth > 0:
            rest = _match(d, want, depth - 1)
            if rest is not None:
                return [i] + rest
    return None


def _stream_counts(state, viewer_extra: int | None = None) -> list[list[int]]:
    """Public counts per seat from a `StreamState`, seat 0 first; `viewer_extra`: its own extra deck (the view
    tracks no rows for it)."""
    from decklight.engine import constants as C

    out = []
    for p in (0, 1):
        extra = viewer_extra if (p == state.seat and viewer_extra is not None) else len(state.lists[(p, C.LOCATION_EXTRA)])
        out.append([
            len(state.lists[(p, C.LOCATION_HAND)]),
            int(state.deck_count[p]),
            extra,
            len(state.lists[(p, C.LOCATION_GRAVE)]),
            len(state.lists[(p, C.LOCATION_REMOVED)]),
            sum(c is not None for c in state.slots[(p, C.LOCATION_MZONE)]),
            sum(c is not None for c in state.slots[(p, C.LOCATION_SZONE)]),
        ])
    return out


def read_seat_stream(path, cards: dict | None = None) -> SeatStream:
    """Read a captured client stream (`<name>.stream.jsonl.gz`, `play/session.py`) and build the viewer's rows.

    Raises ValueError when a response cannot be reproduced by our view (the stream then disagrees with what was
    played) or when the stream ends before a decision's response (the normal no_response end).
    """
    from decklight.edopro import protocol as P
    from decklight.engine import constants as C
    from decklight.engine.resources import load_cards
    from decklight.play.stream import StreamView

    path = str(path)
    with gzip.open(path, "rt") as f:
        lines = [json.loads(x) for x in f]
    if not lines:
        raise ValueError(f"{path}: empty stream")
    head, frames = lines[0], lines[1:]
    cards = cards if cards is not None else load_cards()
    outs = [bytes.fromhex(f["hex"]) for f in frames if f["dir"] == "out" and f["proto"] == P.CTOS_RESPONSE]
    messages = [f["hex"] for f in frames if f["dir"] == "in" and f["proto"] == P.STOC_GAME_MSG]
    view, seat, k, rows, stopped = None, 0, 0, [], None
    turn, lp, winner, extra_left = 0, [8000, 8000], None, None
    for f in frames:
        if f["dir"] != "in" or f["proto"] != P.STOC_GAME_MSG:
            continue
        p = bytes.fromhex(f["hex"])
        if not p:
            continue
        if p[0] == C.MSG_START:
            seat = p[1] & 0xF
            view = StreamView({"main": head["main"], "extra": head["extra"]}, cards, seat=seat)
            extra_left = len(head["extra"])
            view.feed(p)
            turn, lp = 0, list(view.state.lp)
            continue
        if p[0] == C.MSG_WIN:
            winner = p[1] if p[1] in (0, 1) else None
        if p[0] == C.MSG_MOVE and len(p) == 1 + 4 + 10 + 10 + 4:
            from_con, from_loc = p[5], p[6]
            to_con, to_loc = p[15], p[16]
            if from_con == seat and from_loc == C.LOCATION_EXTRA:
                extra_left -= 1
            if to_con == seat and to_loc == C.LOCATION_EXTRA:
                extra_left += 1
        if view is None:
            continue
        view.feed(p)
        turn = int(view.state.turn)
        lp = list(view.state.lp)
        while (auto := view.take_auto()) is not None:
            if k >= len(outs) or P.pack_response(auto) != outs[k]:
                raise ValueError(
                    f"{path}: an automatic answer at turn {turn} is not the stream's response {k} "
                    f"(the client sent a different byte order)"
                )
            k += 1  # an auto answer the client also sent: it consumes one response slot
        while view.needs_answer:
            if k >= len(outs):
                stopped = "the stream ends waiting for the viewer's response (no_response)"
                break
            want = outs[k]
            path_opts = view.opts
            picks = _match(view.decision, want)
            if picks is None:
                raise ValueError(
                    f"{path}: no option reproduces response {k} ({want.hex()}) at turn {turn} "
                    f"(msg {type(view.decision.msg).__name__}, {len(path_opts)} options)"
                )
            if len(picks) > 1:
                picks_done = list(picks)
            else:
                picks_done = None
            rows.append(
                row(
                    k=k, turn=turn, seat=seat, tp=int(view.state.turn_player), phase=int(view.state.phase),
                    msg=int(view.decision.msg.type), chain=len(view.state.chain), lp=lp,
                    count=_stream_counts(view.state, extra_left),
                    opts=_opt_rows(path_opts),
                    pick=picks_done or picks[0],
                    forced=len(path_opts) == 1,
                )
            )  # fmt: skip
            for i in picks:  # the view auto-takes the singleton steps itself, so stop once the response is out
                if not view.needs_answer:
                    break
                view.take(i)
            k += 1
            turn = int(view.state.turn)
            lp = list(view.state.lp)
        if stopped:
            break
    if view is None:
        raise ValueError(f"{path}: no MSG_START (not a game stream)")
    return SeatStream(path, head, seat, messages, [o.hex() for o in outs], rows, turn, lp, winner, stopped)


def from_seat_stream(stream) -> list[dict]:
    """The viewer's rows of a captured client stream (a path or a `SeatStream`)."""
    return (stream if isinstance(stream, SeatStream) else read_seat_stream(stream)).rows


def seat_record(
    stream, *, cards: dict | None = None, created: str | None = None, seats: list[dict] | None = None, mode: str = "online"
) -> dict:
    """A v2 `seat` record of a captured client stream: no replay, the viewer's rows, messages and responses.

    The engine and scripts are `unknown` (a public server's, not recorded); the cards are the server's. `game` is
    the sha256 of the stream file, the one source file the game has when the server kept no `.yrpX`.
    """
    import hashlib
    import os
    from datetime import UTC, datetime
    from pathlib import Path

    from decklight.analysis import records2
    from decklight.play import match_record as MR
    from decklight.play.stream import canonical_code_kind

    ss = stream if isinstance(stream, SeatStream) else read_seat_stream(stream, cards)
    head = ss.head
    guessed: set[tuple[int, int]] = set()

    def canon(c: int) -> int:
        if not cards:
            return int(c)
        mapped, kind = canonical_code_kind(int(c), cards)
        if kind == "guessed":
            guessed.add((int(c), mapped))
        return mapped

    decks = []
    for key in ("main", "extra", "side"):
        codes = [canon(c) for c in head.get(key, [])]
        decks.append(codes)
    main, extra, side = decks
    stream_bytes = Path(ss.path).read_bytes()
    # the client names a capture `%Y%m%d-%H%M%S-<name>-<port>.stream.jsonl.gz` (local time); else the file's mtime
    try:
        stamp = "-".join(os.path.basename(ss.path).split("-")[:2])
        ts = int(datetime.strptime(stamp, "%Y%m%d-%H%M%S").timestamp())  # noqa: DTZ007 - local time, as stamped
    except ValueError:
        ts = int(os.path.getmtime(ss.path))
    winner, turn, lp = ss.winner, int(ss.turn), [int(ss.lp[0]), int(ss.lp[1])]
    if winner is None:
        kind = "no_response"
        reason = (ss.stopped or "the capture ends without MSG_WIN (never a surrender)").rstrip()
    else:
        kind = "lp0" if lp[1 - winner] <= 0 else "win_msg"
        reason = None
    rec = {
        "format": records2.FORMAT,
        "id": MR.uuid7(ts * 1000),
        "created": created or datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "app": "decklight-import/2",
        "source": "stream",
        "engine": {"core": "unknown", "protocol": ".".join(str(x) for x in head.get("client_version", [])) or "unknown"},
        "importer": records2.IMPORTER,
        "cards": {"pack": "server", "sha256": "0" * 64, "server": True},
        "kind": "seat",
        "game": hashlib.sha256(stream_bytes).hexdigest(),
        "decks": [{"main": main, "extra": extra, "side": side, "hash": MR.deck_hash(main, extra)}],
        "seats": seats
        or [
            {"type": "human", "client": "decklight"} if s == ss.seat else {"type": "remote", "client": "unknown"}
            for s in (0, 1)
        ],
        "mode": mode,
        "viewer": int(ss.seat),
        "messages": list(ss.messages),
        "responses": [{"seat": int(ss.seat), "r": h, "opt": None} for h in ss.responses],
        "result": {"winner": winner, "turns": turn},
        "end": {"kind": kind, "winner": winner, "lp": lp, "turn": turn, **({"reason": reason} if reason else {})},
        "codes": {"remapped": 0, "guessed": [list(p) for p in sorted(guessed)], "unknown": []},
        "table": ss.rows,
    }
    rec["codes"]["unknown"] = records2.unknown_codes(rec, cards) if cards else []
    return rec
