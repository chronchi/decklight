#!/usr/bin/env python3
"""Build the analysis fixture set (`docs/plans/2026-11-24-game-analysis-toolkit.md` step 2): v2 records with the
decision table, owned by `tests/unit/test_records2.py`.

Sources (engine and bot games only; the internal build writes its own set with a private script):
- 5 decklight games from `tests/fixtures/decks` (our engine, a seeded random policy, `full`);
- 60 bot games over the EDOPro protocol (`botgames`): our Rust host and two seeded random clients; each gives a
  `full` record from the host's .yrpX and two `seat` records from the client captures (raw files in
  `data/cache/fixtures-botgames/`). Needs `rust/target/debug/edopro-host` (no Rust core).

Every game that fails to import is listed with its reason in `tests/fixtures/records2/FAILED.tsv` (no silent
skips).

    uv run python -u scripts/data/build_fixtures.py [--only decklight,botgames]

Exit 3: no fixture at all, a source produced none, or the fixture set is above 8 MB.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "records2"
DECKS = ROOT / "tests" / "fixtures" / "decks"
MAX_MB = 8.0
# a real game that ends: prefer an attack/play over passing at random (still a seeded random policy)
PREF = ("attack", "activate", "spsummon", "summon", "mset", "sset", "to_battle", "repos", "yes", "select",
        "position", "place", "option", "number", "attribute", "race", "declare", "cancel", "no", "pass",
        "to_end", "to_main2", "finish", "unselect")  # fmt: skip


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _failed(out: list[tuple[str, str]], where: str, err: BaseException | str) -> None:
    reason = err if isinstance(err, str) else f"{type(err).__name__}: {err}"
    out.append((where, reason.replace("\t", " ").replace("\n", " ")))
    print(f"ALERT {where}: {reason}", flush=True)


def _record_name(source: str, tag: str) -> str:
    return f"{source}-{tag}"


# Provenance manifests (release step 1, design §4): one row per game-bearing file the generator wrote.
ENGINE_GENERATOR = "scripts/data/build_fixtures.py --only decklight"
BOT_GENERATOR = "scripts/data/build_fixtures.py --only botgames"


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _manifest_row(path: Path, origin: str, generator: str, seed: int) -> dict:
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "path": path.relative_to(ROOT).as_posix(),
        "origin": origin,
        "generator": generator,
        "commit": _commit(),
        "seed": seed,
    }


def _write_manifest(rows: list[dict], manifest: Path) -> None:
    rows = sorted(rows, key=lambda r: r["path"])
    manifest.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n")


def _merge_manifest(rows: list[dict], manifest: Path) -> None:
    """Keep rows this run did not write (an adopted row such as `multirole-order10.yrpx`), drop rows whose file is
    gone; a generator must never silently unregister a file another tool adopted."""
    kept = []
    if manifest.exists():
        new_paths = {r["path"] for r in rows}
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            if old.get("path") not in new_paths and (ROOT / str(old.get("path"))).exists():
                kept.append(old)
    _write_manifest(kept + rows, manifest)


def manifest_only() -> int:
    """Write the manifests for the fixtures already on disk, without replaying any game.

    Seeded from the generator's own configuration: engine record names carry their deal seed; bot records come from
    game `i` with seed `20_000 + i`, so the tag in `bot-yrpx-<tag>` / `bot-seat-<tag>-<seat>` gives the seed. The
    `bot-001.yrpx` kept for the public replay fixture is that game's bytes.
    """
    rows = []
    for path in sorted(OUT.glob("engine-*.json.gz")):
        seed = int(path.name.removesuffix(".json.gz").rsplit("-", 1)[1])
        rows.append(_manifest_row(path, "engine", ENGINE_GENERATOR, seed))
    for path in sorted(OUT.glob("bot-*.json.gz")):
        tag = int(path.name.removesuffix(".json.gz").split("-")[2])
        rows.append(_manifest_row(path, "bot", BOT_GENERATOR, 20_000 + tag))
    _merge_manifest(rows, OUT / "PROVENANCE.jsonl")
    print(f"manifest: {len(rows)} rows -> {(OUT / 'PROVENANCE.jsonl').relative_to(ROOT)}", flush=True)
    yrpx = ROOT / "tests" / "fixtures" / "yrpx" / "bot-001.yrpx"
    if yrpx.is_file():
        _merge_manifest([_manifest_row(yrpx, "bot", BOT_GENERATOR, 20_001)], yrpx.parent / "PROVENANCE.jsonl")
        print(f"manifest: 1 row -> {yrpx.parent.relative_to(ROOT) / 'PROVENANCE.jsonl'}", flush=True)
    if not rows:
        print("ALERT manifest-only: no engine-*/bot-* fixtures found", flush=True)
        return 3
    return 0


def _game_messages(path: Path) -> int:
    """How many `STOC_GAME_MSG` frames a captured stream holds (a real game: thousands; an aborted join: none)."""
    with gzip.open(path, "rt") as f:
        lines = [json.loads(x) for x in f]
    return sum(1 for x in lines[1:] if x.get("dir") == "in" and x.get("proto") == 1)


def _write(rec: dict, source: str, tag: str, seen: Counter) -> None:
    from decklight.analysis import records2

    rec["origin"] = f"{source}/{tag}"
    records2.validate(rec)
    path = records2.save(rec, OUT, _record_name(source, tag))
    rec["_path"], rec["_bytes"] = str(path), path.stat().st_size
    seen[rec["game"]] += 1
    if seen[rec["game"]] > 1:
        raise ValueError(f"duplicate game key {rec['game']} (a MyCard file listed twice, or a stream copied)")


def _play(engine, deck0, deck1, seed: int) -> dict:
    """One real duel of our engine with a seeded random policy: the record of it (with the picks per response)."""
    from decklight.engine.duel import DuelConfig
    from decklight.engine.env import PyEnv
    from decklight.play import match_record as MR

    cfg = DuelConfig(deck0, deck1, seed=seed)
    env = PyEnv(engine, cfg, auto_single=False)
    obs = env.reset()
    duel = env.duel
    actors: list[int] = []
    opts: list[list[int]] = []
    pending: list[int] = []
    orig = duel.respond

    def respond(r):
        actors.append(int(env.dec.msg.player))
        opts.append(list(pending))
        pending.clear()
        return orig(r)

    duel.respond = respond
    rng = random.Random(seed)
    step = 0
    while obs is not None and step < 4000:
        names = [o.kind.name.lower() for o in env.opts]
        i = 0
        for want in PREF:
            hits = [j for j, n in enumerate(names) if n == want]
            if hits:
                i = rng.choice(hits)
                break
        pending.append(i)
        obs = env.step(i)
        step += 1
    if obs is not None:
        raise ValueError(f"the random game did not end within 4000 steps (seed {seed})")
    if len(opts) != len(duel.responses):
        raise ValueError(f"{len(opts)} pick lists for {len(duel.responses)} responses")
    return MR.from_duel(
        duel, seats=[{"type": "bot", "model": "random"} for _ in (0, 1)], mode="selfplay",
        app="decklight-import/2", actors=actors, opts=opts,
    )  # fmt: skip


def decklight(failed: list[tuple[str, str]], seen: Counter, engine) -> list[dict]:
    from decklight.analysis import records2, table
    from decklight.decks import load_ydk
    from decklight.engine.resources import load_cards

    cards = load_cards()
    names = ["BlueEyes", "Branded", "Labrynth", "SkyStrikerAce"]
    decks = {n: load_ydk(DECKS / f"{n}.ydk") for n in names}
    pairs = [("BlueEyes", "Branded"), ("Branded", "BlueEyes"), ("Labrynth", "BlueEyes"),
             ("SkyStrikerAce", "Branded"), ("BlueEyes", "Labrynth")]  # fmt: skip
    out = []
    for i, (d0, d1) in enumerate(pairs, 1):
        seed = 9001 + i
        try:
            rec = _play(engine, decks[d0], decks[d1], seed)
            rec["format"] = records2.FORMAT
            rec["source"] = "engine"
            rec["importer"] = records2.IMPORTER
            rec["decks"][0]["name"], rec["decks"][1]["name"] = d0, d1
            rec["game"] = records2.game_key(rec)
            rows, truth, final = table.full(rec, engine)
            rec["table"], rec["truth"] = rows, truth
            rec["codes"] = {"remapped": 0, "unknown": records2.unknown_codes(rec, cards)}
            rec["end"] = records2.end_of(rec["result"], final)
            _write(rec, "engine", f"{d0}-{d1}-{seed}", seen)
            out.append(rec)
        except Exception as e:  # noqa: BLE001 - FAILED.tsv, never a silent skip
            _failed(failed, f"decklight/{d0}-{d1}-{seed}", e)
        print(f"decklight {i}/{len(pairs)} games, {len(out)} ok", flush=True)
    return out


# Bot-vs-bot games over the EDOPro protocol (release step 1: the public stand-ins for the private seat and .yrpX
# fixtures): our Rust host with two of our clients, each a seeded random agent. One game gives a server .yrpX (a `full`
# record) and two client captures (two `seat` records). Seats are recorded as what they are: bots.
HOST = ROOT / "rust" / "target" / "debug" / "edopro-host"
BOT_DECKS = [DECKS / f"{n}.ydk" for n in ("BlueEyes", "Branded", "Labrynth", "SkyStrikerAce")] + [
    ROOT / "decks" / "pool" / "burn.ydk"
]
BOT_GAMES = 60
SURRENDER_SHARE = (
    0.3  # of games where one client surrenders at a seeded response count (only .yrpX ends "surrender")
)
BOT_PORT = 7970
BOT_PAR = 4  # games at once (one host process each, its own port)
BOT_SEATS = [{"type": "bot", "client": "decklight", "bot_mode": "random"} for _ in (0, 1)]
GENERATOR = "scripts/data/build_fixtures.py --only botgames"
YRPX_SAMPLE = (
    "001"  # this game's .yrpX is kept as the public replay fixture (tests/fixtures/yrpx/bot-001.yrpx)
)


def _bot_game(i: int, raw: Path, ports) -> dict:
    """Play game i on a host on a port taken from the free-port queue: its seed, decks, surrender plan and capture
    dir. (A port per worker slot, never i % BOT_PAR: games finish out of order, and a client that joins another game's
    room on a shared port is turned away in the lobby.)"""
    rng = random.Random(20_000 + i)
    d0, d1 = rng.sample(BOT_DECKS, 2)
    seed = 20_000 + i
    quitter = rng.randrange(2) if rng.random() < SURRENDER_SHARE else None
    quit_at = rng.randint(10, 80)
    port = ports.get()
    try:
        return _bot_game_on(i, raw, port, d0, d1, seed, quitter, quit_at)
    finally:
        ports.put(port)


def _bot_game_on(i: int, raw: Path, port: int, d0: Path, d1: Path, seed: int, quitter, quit_at: int) -> dict:
    import subprocess
    import threading

    from decklight.decks import load_ydk
    from decklight.edopro.client import ClientSession, DecisionOnlyView
    from decklight.play.agents import RandomAgent

    gdir = raw / f"game-{i:03d}"
    gdir.mkdir(parents=True, exist_ok=True)
    log = (gdir / "host.log").open("w")
    host = subprocess.Popen(
        [str(HOST), "--deck", str(d0), "--port", str(port), "--remote", "2", "--once", "--seed", str(seed),
         "--replay", "--record-root", str(gdir / "host"), "--duel-timeout-s", "300"],
        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
    )  # fmt: skip
    codes = [None, None]

    def client(seat: int) -> None:
        deck = load_ydk([d0, d1][seat])
        s = ClientSession(
            "127.0.0.1", port, f"bot{seat}", deck, RandomAgent(seed=seed * 2 + seat),
            lambda st, dk: DecisionOnlyView(st, dk), record_dir=gdir / f"c{seat}", timeout_s=60,
            surrender_at=quit_at if quitter == seat else None,
        )  # fmt: skip
        codes[seat] = s.run()

    import time

    # the debug host loads the card DB first: wait until its port is listening (a probe connection would count as a
    # player joining a --once room, so read the socket table instead)
    for _ in range(240):
        if host.poll() is not None:
            raise ValueError(
                f"host exited {host.returncode} before listening (see {gdir.relative_to(ROOT)}/host.log)"
            )
        ss = subprocess.run(
            ["ss", "-ltnH", f"sport = :{port}"], capture_output=True, text=True, check=True
        ).stdout
        if ss.strip():
            break
        time.sleep(0.5)
    else:
        host.kill()
        raise ValueError(f"host not listening on {port} after 120 s")
    threads = []
    for seat in (0, 1):  # join order = seat order
        t = threading.Thread(target=client, args=(seat,))
        t.start()
        threads.append(t)
        time.sleep(0.5)
    for t in threads:
        t.join(timeout=400)
    try:
        host.wait(timeout=60)
    except subprocess.TimeoutExpired:
        host.kill()
        host.wait()
    log.close()
    if codes != [0, 0] or host.returncode != 0:
        raise ValueError(
            f"client exits {codes}, host exit {host.returncode} (see {gdir.relative_to(ROOT)}/host.log)"
        )
    return {
        "i": i,
        "seed": seed,
        "decks": [d0.stem, d1.stem],
        "quitter": quitter,
        "quit_at": quit_at,
        "dir": gdir,
    }


def botgames(failed: list[tuple[str, str]], seen: Counter, engine, n_games: int = BOT_GAMES) -> list[dict]:
    import hashlib
    import queue
    from concurrent.futures import ThreadPoolExecutor

    from decklight.analysis import records2, table
    from decklight.engine.resources import load_cards
    from decklight.play import yrp

    if not HOST.is_file():
        raise SystemExit(
            f"ALERT {HOST} is not built: cargo build -p decklight-tools --bin edopro-host (no Rust core)"
        )
    cards = load_cards()
    raw = ROOT / "data" / "cache" / "fixtures-botgames"
    out: list[dict] = []
    ports: queue.Queue = queue.Queue()
    for k in range(BOT_PAR):
        ports.put(BOT_PORT + k)
    with ThreadPoolExecutor(BOT_PAR) as pool:
        futs = {pool.submit(_bot_game, i, raw, ports): i for i in range(n_games)}
        played = []
        for n, f in enumerate(futs, 1):
            try:
                played.append(f.result())
            except Exception as e:  # noqa: BLE001 - FAILED.tsv, never a silent skip
                _failed(failed, f"botgames/{futs[f]:03d}", e)
            print(f"botgames {n}/{n_games} played, {len(failed)} failed", flush=True)
    for g in played:
        tag = f"{g['i']:03d}"
        prov = {"origin": "bot", "generator": GENERATOR, "seed": g["seed"]}
        try:
            yrpxs = sorted((g["dir"] / "c0").glob("*.[yY][rR][pP][xX]"))
            if not yrpxs:
                raise ValueError("no .yrpX from the host")
            data = yrpxs[0].read_bytes()
            rec, problems = yrp.to_record(
                yrp.parse_yrpx(data),
                engine,
                viewer=None,
                app="decklight-import/2",
                seats=BOT_SEATS,
                mode="selfplay",
            )
            if rec is None:
                raise ValueError("our engine reproduces no add order: " + "; ".join(problems[:3]))
            rec["format"], rec["source"], rec["importer"] = records2.FORMAT, "yrpx", records2.IMPORTER
            rec["game"] = hashlib.sha256(data).hexdigest()
            rows, truth, final = table.full(rec, engine)
            rec["table"], rec["truth"] = rows, truth
            rec["codes"] = {"remapped": 0, "unknown": records2.unknown_codes(rec, cards)}
            rec["end"] = records2.end_of(rec["result"], final)
            rec["provenance"] = prov
            _write(rec, "bot-yrpx", tag, seen)
            if tag == YRPX_SAMPLE:
                (ROOT / "tests" / "fixtures" / "yrpx" / f"bot-{tag}.yrpx").write_bytes(data)
            out.append(rec)
            for seat in (0, 1):
                streams = sorted((g["dir"] / f"c{seat}").glob("*.stream.jsonl.gz"))
                best = max(streams, key=_game_messages) if streams else None
                if best is None or _game_messages(best) == 0:
                    raise ValueError(f"seat {seat}: no capture with game messages")
                srec = table.seat_record(table.read_seat_stream(best, cards), cards=cards, seats=BOT_SEATS,
                                         mode="selfplay")  # fmt: skip
                srec["provenance"] = prov
                _write(srec, "bot-seat", f"{tag}-{seat}", seen)
                out.append(srec)
        except Exception as e:  # noqa: BLE001 - FAILED.tsv, never a silent skip
            _failed(failed, f"botgames/{tag}", e)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="decklight,botgames", help="comma list of sources to build")
    ap.add_argument(
        "--bot-games", type=int, default=BOT_GAMES, help="botgames to play (a smaller run is a smoke test)"
    )
    ap.add_argument(
        "--manifest-only", action="store_true",
        help="write PROVENANCE.jsonl for the fixtures already on disk, without playing any game",
    )  # fmt: skip
    a = ap.parse_args()
    if a.manifest_only:
        return manifest_only()
    only = {s.strip() for s in a.only.split(",") if s.strip()}
    OUT.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[str, str]] = []
    seen: Counter = Counter()
    recs: list[dict] = []
    engine = None
    if only & {"decklight", "botgames"}:
        from decklight.engine.duel import Engine

        engine = Engine()
    if "decklight" in only:
        recs += decklight(failed, seen, engine)
    if "botgames" in only:
        recs += botgames(failed, seen, engine, a.bot_games)
    with (OUT / "FAILED.tsv").open("w") as f:
        for where, reason in failed:
            f.write(f"{where}\t{reason}\n")
    by = Counter((r["source"], r["kind"]) for r in recs)
    ends = Counter(r["end"]["kind"] for r in recs)
    rows = [len(r["table"]) for r in recs]
    size_mb = sum(r["_bytes"] for r in recs) / 1e6
    table_mb = 0.0
    for r in recs:
        table_mb += len(gzip.compress(json.dumps(r["table"], separators=(",", ":")).encode())) / len(recs)
    print(f"records by source/kind: {dict(sorted(by.items()))}", flush=True)
    print(f"end kinds: {dict(sorted(ends.items()))}", flush=True)
    print(
        f"table rows per game: mean {sum(rows) / len(rows):.1f}, min {min(rows)}, max {max(rows)}", flush=True
    )
    print(
        f"fixture size {size_mb:.2f} MB of {MAX_MB} MB; table gz mean {table_mb / 1e3:.2f} KB/game",
        flush=True,
    )
    print(f"FAILED.tsv: {len(failed)} games", flush=True)
    if not recs:
        return 3
    sources = {"decklight": {"engine"}, "botgames": {"yrpx", "stream"}}
    missing = [s for s in sources if s in only and not any(r["source"] in sources[s] for r in recs)]
    if missing:
        print(f"ALERT no fixture from: {', '.join(missing)}", flush=True)
        return 3
    if size_mb > MAX_MB:
        print(f"ALERT the fixture set is {size_mb:.2f} MB, above {MAX_MB} MB", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
