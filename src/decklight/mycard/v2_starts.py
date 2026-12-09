"""MyCard S2 start records under the v2 observation, and the backend-aware cell floor count.

A MyCard start is assembled **offline** from the recording: the cut JSON of the screen
(`runs/adr13-sky-screen-845/cuts/<game>.json`, the oracle's turn-2 second-player cut with its
`team_board_fp`) plus `yrp2.parse` (decks, recorded seeds, recorded responses). There is no second
prefix replay in our engine (`build_starts._build_s2`'s matcher), which is the whole reason these
games were `s2_no_match`: their prefix only exists on the MyCard backend.

The line keeps the v4 S2 starts schema (`adr13-sky-69-review-a.findings.md` M6) plus the MyCard
fields of ADR 0013 §5.2: `backend`, `as_of`, `seed_state_mc`, `duel_flag`, `prefix_bytes`,
`source_versions` (MyCard's three revisions) and the server/core pins. `prefix` (our engine's option
indices) is empty and `prefix_len` is the number of recorded responses: a MyCard start is replayed
from `prefix_bytes`, never through `dags.to_set_starts`. The `board_fp` is the MyCard `cards()`
fingerprint (`start_board.board_fingerprint` over `board_probe.board_core`/`cut_core`), team-keyed
like the v4 lines (team 0 = the first player).

The floor count is backend-aware: EDOPro starts count from the v2 gates summary, MyCard starts from
their records. A row without `backend`/`obs_semantics`, a v1 row, and a game counted twice are
refused (the count exits non-zero), never silently dropped or added.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

CELL = ("Sky Striker Mobilize - Linkage!", "70+")
CELL_BUCKET = CELL[1]
AS_OF = "2026-08-15"
SELECTOR_SEED = 261126  # the internal cohort selector's seed
SCREEN_SKIP = "s2_no_match"
BACKEND = "mycard"
OBS_SEMANTICS = "player_view.v2"
PREFIX_ENCODING = "yrp2_response_hex"  # one list element per recorded response (boundaries explicit)


class Refused(ValueError):
    """A row that cannot become a MyCard start or a counted floor row."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def distinct(items) -> list:
    out, seen = [], set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def floor_for(quota: int) -> int:
    """The selector's major-cell rule: a cell fills at least 90% of its train quota (`ceil`)."""
    if quota <= 0:
        raise Refused(f"train quota {quota} is not positive")
    return -(-9 * quota // 10)


# --- candidates ------------------------------------------------------------------------------------


def read_screen_cases(path: Path) -> list[dict]:
    """The screen's cases.tsv (game, cell, bucket, split, skip, rank)."""
    import csv

    with Path(path).open() as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if not rows:
        raise Refused(f"{path} holds no screen cases")
    return rows


def pick_candidates(rows: list[dict], *, cell: tuple[str, str] = CELL, counted: set[str] | frozenset[str],
                    captured: set[str] | frozenset[str], seed: int = SELECTOR_SEED, skip: str = SCREEN_SKIP,
                    date: str = AS_OF) -> list[dict]:
    """Eligible candidates, deterministically ordered.

    Eligible = the screen's `s2_no_match` rows (the v4 builder could not replay the prefix in our
    engine) of this cell and the train split. `counted` (already counted EDOPro starts) are never
    returned; a counted game inside the screen rows raises, because that would be a duplicate.
    Order: the already-captured games first, by the screen's `selected_rank` (the pilot stratum, which
    has a native stream from the same pinned server); then the rest in the S2 v4 selector's order
    (`random.Random(261126).shuffle` of the sorted games, `select_s2_cohort.SEED`). The 845 are one
    cell and one bucket, so the selector's per-cell shuffle is the whole stratification rule.
    """
    eligible = [r for r in rows
                if r.get("cell_archetype") == cell[0] and r.get("bucket") == cell[1]
                and r.get("split") == "train" and r.get("date", date) == date
                and (r.get("audit_skip") == skip)]
    if not eligible:
        raise Refused(f"no {skip} candidate of cell {cell}")
    games = [r["game"] for r in eligible]
    dupes = {g for g in games if games.count(g) > 1}
    if dupes:
        raise Refused(f"the screen lists a game twice: {sorted(dupes)[:3]}")
    clash = sorted(set(games) & set(counted))
    if clash:
        raise Refused(f"a screened candidate is already a counted start: {clash[:3]}")
    pilot = sorted((r for r in eligible if r["game"] in captured),
                   key=lambda r: int(r.get("selected_rank") or 0))
    rest = sorted(r["game"] for r in eligible if r["game"] not in captured)
    random.Random(seed).shuffle(rest)
    return [{"game": r["game"], "rank": int(r.get("selected_rank") or 0), "captured": True} for r in pilot] + [
        {"game": g, "rank": 0, "captured": False} for g in rest
    ]


# --- one start record ------------------------------------------------------------------------------


def _hex_frames(responses) -> list[str]:
    out = []
    for frame in responses:
        if not isinstance(frame, (bytes, bytearray)) or not frame:
            raise Refused("a recorded response is not non-empty bytes")
        out.append(bytes(frame).hex())
    return out


def build_start_record(*, game: str, cut: dict, replay: dict, population: dict, board_fp: str,
                       board: dict, cut_view: dict, stream_sha256=None, server: dict | None = None,
                       controls: dict | None = None) -> dict:
    """One MyCard S2 start line: the v4 schema plus ADR 0013 §5.2's MyCard fields.

    `board`/`cut_view` are the MyCard `cards()` snapshots at the cut (`board_core`/`cut_core`,
    team-keyed), `board_fp` their fingerprint and `cut["team_board_fp"]` the screen's witness. The
    recorded prefix is `replay["responses"][:k]`; its hash must be the screen's `prefix_sha256`.
    """
    if cut.get("game") != game:
        raise Refused(f"cut {cut.get('game')} is not {game}")
    k = cut.get("k")
    if not isinstance(k, int) or k <= 0:
        raise Refused(f"{game}: bad cut k {k!r}")
    responses = list(replay.get("responses") or [])
    if len(responses) <= k:
        raise Refused(f"{game}: {len(responses)} responses do not cover cut k={k}")
    frames = _hex_frames(responses[:k])

    h = hashlib.sha256()
    for frame in responses[:k]:
        h.update(len(frame).to_bytes(4, "little"))
        h.update(bytes(frame))
    prefix_sha = h.hexdigest()
    if cut.get("prefix_sha256") and prefix_sha != cut["prefix_sha256"]:
        raise Refused(f"{game}: prefix_sha256 {prefix_sha} != screen {cut['prefix_sha256']}")

    seeds = cut.get("seeds")
    if not (isinstance(seeds, list) and len(seeds) == 8 and all(0 <= int(s) <= 0xFFFFFFFF for s in seeds)):
        raise Refused(f"{game}: seed_state_mc must be 8 u32, got {seeds!r}")
    decks = replay.get("decks")
    if not (isinstance(decks, list) and len(decks) == 2):
        raise Refused(f"{game}: the recording has no two decks")
    if any(len(d) != 2 for d in decks):
        raise Refused(f"{game}: a deck is not (main, extra)")
    first = cut.get("first_player")
    if first not in (0, 1):
        raise Refused(f"{game}: first player {first!r}")
    if int(cut.get("turn", 0)) != 2 or int(cut.get("seat", -1)) != 1 - int(first):
        raise Refused(f"{game}: the cut is not the second player's turn-2 decision")
    if board_fp != cut.get("team_board_fp"):
        raise Refused(f"{game}: board_fp {board_fp} != the screen's {cut.get('team_board_fp')}")
    own = population.get("game")
    if own != game:
        raise Refused(f"{game}: population row is not for this game")
    for key in ("t1", "t1_first", "archetype"):
        if key not in population:
            raise Refused(f"{game}: population row lacks {key}")
    if tuple(population.get("cell") or ()) != CELL:
        raise Refused(f"{game}: population cell {population.get('cell')} != {CELL}")

    ours = cut.get("our_pins") or {}
    mine = cut.get("mycard_pins") or {}
    if sorted(ours) != ["cdb", "scripts"] or sorted(mine) != ["db", "pre", "scripts"]:
        raise Refused(f"{game}: the cut lacks the as-of pins")
    line = {
        "backend": BACKEND,
        "as_of": cut.get("as_of") or AS_OF,
        "obs_semantics": OBS_SEMANTICS,
        "game": game,
        "date": population.get("date") or AS_OF,
        "src": "mycard",
        "kind": "s2",
        "seed": int(hashlib.md5(game.encode()).hexdigest()[:15], 16),
        "seed_state_mc": [int(s) for s in seeds],
        "duel_flag": int(cut.get("duel_flag") or 0),
        "hand": int(cut["hand"]),
        "draw": int(cut["draw"]),
        "lp": int(cut["lp"]),
        "setup": [],
        "main0": [int(c) for c in decks[0][0]],
        "extra0": [int(c) for c in decks[0][1]],
        "main1": [int(c) for c in decks[1][0]],
        "extra1": [int(c) for c in decks[1][1]],
        "deck_order": "replay_pdeck_main",  # the server's `submit_order(seeds, main[::-1])` input
        "prefix": [],  # no option indices exist on this backend: replay `prefix_bytes`
        "prefix_bytes": frames,
        "prefix_encoding": PREFIX_ENCODING,
        "prefix_len": k,
        "prefix_sha256": prefix_sha,
        "learner_seat": int(cut["seat"]),
        "learner_team": 1,  # team 0 is the first player; the cut is the second player's
        "turn": 2,
        "t1_decisions": int(population["t1"]),
        "t1_first": int(population["t1_first"]),
        "substitutions": {"lookahead": 0, "yesno_activate": 0, "interchangeable_copies": 0},
        "board_fp": board_fp,
        "cut_lp": [int(cut_view[0]["lp"]), int(cut_view[1]["lp"])],
        "cut_size": [{"mzone": len(board[t]["mzone"]), "szone": len(board[t]["szone"]),
                      "hand": sum(board[t]["hand"].values())} for t in (0, 1)],
        "archetypes": population.get("archetype"),
        "eval_slice": False,
        "source_versions": {"scripts": ours["scripts"], "cdb": ours["cdb"]},
        "mycard_versions": {"scripts": mine["scripts"], "db": mine["db"], "pre": mine["pre"]},
        "bundle": {"manifest_sha256": cut.get("bundle_manifest_sha256"),
                   "core": cut.get("core"), "core_source_head": cut.get("core_source_head"),
                   "oracle_sha256": cut.get("oracle_sha256"), "code_map_sha256": cut.get("code_map_sha256")},
        "stream_sha256": list(stream_sha256 or []) or None,
        "server": server,
        "controls": controls or {},
    }
    if line["bundle"]["manifest_sha256"] is None or line["bundle"]["oracle_sha256"] is None:
        raise Refused(f"{game}: the cut lacks the bundle identity")
    return line


def assert_mycard_row(line: dict, *, where: str = "row") -> dict:
    """Refuse an untagged, foreign-backend or v1-only row (used by the floor count)."""
    backend = line.get("backend")
    if backend != BACKEND:
        raise Refused(f"{where}: backend {backend!r} is not {BACKEND!r}")
    sem = line.get("obs_semantics")
    if sem != OBS_SEMANTICS:
        raise Refused(f"{where}: obs_semantics {sem!r} is not {OBS_SEMANTICS!r} (a v1 row does not count)")
    game = line.get("game")
    if not isinstance(game, str) or not game:
        raise Refused(f"{where}: no game id")
    if not line.get("board_fp") or not re.fullmatch(r"[0-9a-f]{64}", str(line["board_fp"])):
        raise Refused(f"{where}: board_fp is not a sha256")
    if line.get("prefix_len") != len(line.get("prefix_bytes") or []):
        raise Refused(f"{where}: prefix_len {line.get('prefix_len')} != len(prefix_bytes)")
    if line.get("as_of") != AS_OF:
        raise Refused(f"{where}: as_of {line.get('as_of')!r} is not the screened bundle {AS_OF}")
    if not line.get("seed_state_mc") or len(line["seed_state_mc"]) != 8:
        raise Refused(f"{where}: no 8-u32 seed_state_mc")
    return line


# --- backend-aware floor count ----------------------------------------------------------------------


def edopro_counted(summary: dict, *, cell: tuple[str, str] = CELL) -> list[str]:
    """Games whose EDOPro v2 start passed every gate in a `v2_edopro_starts` summary."""
    results = summary.get("results")
    if not isinstance(results, list) or not results:
        raise Refused("the EDOPro summary holds no results")
    out = []
    for r in results:
        clean = (r.get("witness_ok") and not r.get("quarantine") and (r.get("g1") or {}).get("ok")
                 and not r.get("g2") and not r.get("g3") and not r.get("tag_bad"))
        if clean:
            out.append(r["game"])
    return distinct(out)


def count_floor(*, edopro: list[str], mycard: list[dict], quota: int, cell: tuple[str, str] = CELL,
                floor: int | None = None) -> dict:
    """`pooled/floor` for one cell: tagged v2 MyCard rows plus the clean EDOPro games, deduped."""
    rows = [assert_mycard_row(dict(line), where=f"mycard {line.get('game')}") for line in mycard]
    games = [r["game"] for r in rows]
    dupes = sorted({g for g in games if games.count(g) > 1})
    if dupes:
        raise Refused(f"MyCard lists a game twice: {dupes[:3]}")
    both = sorted(set(games) & set(edopro))
    if both:
        raise Refused(f"a game is counted on both backends: {both[:3]}")
    need = floor_for(quota) if floor is None else int(floor)
    pooled = len(distinct(edopro)) + len(games)
    return {
        "cell": list(cell), "quota": int(quota), "floor": need, "pooled": pooled,
        "edopro": len(distinct(edopro)), "mycard": len(games),
        "mycard_games": sorted(games), "status": "pass" if pooled >= need else "fail",
        "rule": "a row counts once, tagged backend=mycard + obs_semantics=player_view.v2 (or a clean "
                "EDOPro v2 start); untagged, v1-only and duplicate rows are refused",
    }
