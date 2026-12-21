"""Match record v2 (`docs/design/schemas/match-record-v2.json`, `docs/design/analysis-v1.md` §1) and its
invariants (§5, fail loud).

`validate(record)` is the one gate every importer and every corpus job passes: the JSON Schema plus the
invariants a schema cannot state (a pick inside its option list, `k` strictly increasing, `result` agreeing with
`end`, a present game key, the three `valid` flags). It raises `ValueError` with every problem found, never a
silent pass.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

FORMAT = "decklight.match/2"
ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "docs" / "design" / "schemas" / "match-record-v2.json"
IMPORTER = {"name": "decklight.analysis.records2", "version": "2"}
WINDOWS = frozenset({"own_main", "battle", "own_chain", "opp_chain", "handtrap", "select", "yesno", "other"})
END_KINDS = frozenset(
    {"lp0", "win_msg", "surrender", "disconnect", "no_response", "deck_out", "turn_limit", "incomplete"}
)


class RecordError(ValueError):
    """A record that cannot be right (schema or §5 invariant)."""


_VALIDATOR = None


def schema_errors(rec: dict) -> list[str]:
    """JSON Schema errors (needs the `jsonschema` dev dependency)."""
    global _VALIDATOR
    if _VALIDATOR is None:
        import jsonschema

        schema = json.loads(SCHEMA_PATH.read_text())
        _VALIDATOR = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    return [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}" for e in _VALIDATOR.iter_errors(rec)]


def invariant_errors(rec: dict) -> list[str]:
    """The §5 invariants, checked on a record that already passed the schema."""
    problems: list[str] = []
    if rec.get("format") != FORMAT:
        problems.append(f"format {rec.get('format')!r} != {FORMAT!r}")
    game = rec.get("game")
    if not isinstance(game, str) or len(game) != 64 or any(c not in "0123456789abcdef" for c in game):
        problems.append(f"game key {game!r} is not a sha256 hex digest")
    rows = rec.get("table")
    if not isinstance(rows, list):
        problems.append("table is not a list")
        rows = []
    prev_k = -1
    for i, r in enumerate(rows):
        where = f"table[{i}]"
        k = r.get("k")
        if not isinstance(k, int) or k < 0:
            problems.append(f"{where}: k {k!r} is not a non-negative integer")
        elif k <= prev_k:
            problems.append(f"{where}: k {k} is not strictly increasing (previous {prev_k})")
        else:
            prev_k = k
        opts, pick = r.get("opts"), r.get("pick")
        if not isinstance(opts, list):
            problems.append(f"{where}: opts is not a list")
            continue
        picks = pick if isinstance(pick, list) else [pick]
        if isinstance(pick, list) and not pick:
            problems.append(f"{where}: an empty pick list")
        # a multi-step response's later picks index their own step's options (the row keeps step 1's opts)
        for j, p in enumerate(picks):
            if not isinstance(p, int) or not 0 <= p < len(opts):
                problems.append(f"{where}: pick {p!r} outside {len(opts)} options")
            if j:
                break
        if r.get("window") not in WINDOWS:
            problems.append(f"{where}: window {r.get('window')!r} is not one of {sorted(WINDOWS)}")
        valid = r.get("valid")
        if not isinstance(valid, dict) or not all(isinstance(valid.get(f), bool) for f in ("opts", "board", "codes")):
            problems.append(f"{where}: valid flags missing (want opts/board/codes booleans, got {valid!r})")
    end, res = rec.get("end"), rec.get("result")
    if isinstance(end, dict) and isinstance(res, dict):
        if end.get("kind") not in END_KINDS:
            problems.append(f"end.kind {end.get('kind')!r} is not one of {sorted(END_KINDS)}")
        if end.get("winner") != res.get("winner"):
            problems.append(f"end.winner {end.get('winner')!r} != result.winner {res.get('winner')!r}")
        if end.get("turn") != res.get("turns"):
            problems.append(f"end.turn {end.get('turn')!r} != result.turns {res.get('turns')!r}")
    if rec.get("kind") == "full" and not rec.get("responses"):
        problems.append("a full record needs its responses")
    if rec.get("kind") == "full" and len(rec.get("decks") or []) != 2:
        problems.append(f"a full record needs both decks (got {len(rec.get('decks') or [])})")
    if rec.get("kind") == "seat" and rec.get("viewer") not in (0, 1):
        problems.append(f"a seat record needs viewer 0/1 (got {rec.get('viewer')!r})")
    return problems


def validate(rec: dict) -> dict:
    """Raise `RecordError` on schema or invariant problems; return the record unchanged."""
    problems = [f"schema: {p}" for p in schema_errors(rec)]
    if not problems:
        problems = invariant_errors(rec)
    if problems:
        name = rec.get("id") or rec.get("game") or "<record>"
        raise RecordError(f"{name}: " + "; ".join(problems[:12]) + (f" (+{len(problems) - 12} more)" if len(problems) > 12 else ""))
    return rec


def replay_key(rec: dict) -> dict:
    """What makes a record replay the same duel: the seed words, decks, add order and every response."""
    if rec.get("kind") != "full":
        raise ValueError(f"replay_key: kind {rec.get('kind')!r} has no replay")
    return {
        "engine_seed": list(rec.get("engine_seed") or []),
        "seed": rec.get("seed"),
        "rules": rec.get("rules"),
        "decks": [
            {"main": list(d["main"]), "extra": list(d["extra"]), "side": list(d.get("side", []))}
            for d in rec["decks"]
        ],
        "add_order": list(rec.get("add_order", [0, 1])),
        "deck_add": rec.get("deck_add"),
        "first": rec.get("first"),
        "responses": [e["r"] for e in rec["responses"]],
    }


def game_key(rec: dict) -> str:
    """§1 `game` for a record without a source file: sha256 of its replay key (canonical JSON)."""
    if rec.get("game"):
        return rec["game"]
    blob = json.dumps(replay_key(rec), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def unknown_codes(rec: dict, cards: dict) -> list[int]:
    """Every code the record names (deck lists and option codes) that our card DB does not have."""
    codes = {c for d in rec["decks"] for part in ("main", "extra", "side") for c in d.get(part, [])}
    for r in rec.get("table", []):
        codes.update(o[1] for o in r.get("opts", []) if o[1])
    return sorted(c for c in codes if c not in cards)


def end_of(result: dict, final: dict) -> dict:
    """The honest `end` of a replayed `full` record (§1: no_response is never a surrender; surrender/disconnect only when the source records it).

    `final` = `table.full`'s final state: {lp, turn, winner, reason, done}.
    """
    winner = result.get("winner")
    lp = [int(final["lp"][0]), int(final["lp"][1])]
    if result.get("surrendered"):
        kind = "surrender"  # the source (a server .yrpX) recorded it; never inferred from LP
    elif result.get("disconnected"):
        kind = "disconnect"
    elif not final.get("done"):
        kind = "no_response"
    elif winner is None:
        kind = "lp0" if max(lp) <= 0 else "win_msg"
    elif lp[1 - winner] <= 0:
        kind = "lp0"
    elif int(result.get("reason", 0) or 0) == 2:
        kind = "deck_out"
    else:
        kind = "win_msg"
    return {"kind": kind, "winner": winner, "lp": lp, "turn": int(final["turn"])}


def save(rec: dict, directory: Path, name: str | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name or rec['id']}.json.gz"
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(rec, f, separators=(",", ":"))
    tmp.replace(path)
    return path


def load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} record (format={rec.get('format')!r})")
    return rec
