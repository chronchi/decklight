#!/usr/bin/env python3
"""Native MyCard two-seat capture (ADR 0013 §4.3.1; preflight docs/briefs/adr13-v2-mycard-server-preflight.result.md §7).

Runs the as-of MyCard room server (`data/cache/mycard/src/build-server-<commit8>/`, built by
`scripts/data/mycard/build_server.sh` from mycard/ygopro `server` @ 0bce48f4, the server live for the 2026-08-15 cohort)
with two loopback clients and records the exact `STOC_GAME_MSG` bytes the server delivered to each seat.

Receipt (each check is independent of decklight's parsers and filters):
  1. both seats receive game messages; MSG_START copies differ only in the player byte;
  2. privacy pair: every opening/turn MSG_DRAW names real codes from the owner's submitted deck in the owner's copy
     and carries 0 in the same field of the other seat's copy;
  3. bit arm: the same 8x u32 seed twice gives byte-identical per-seat streams; seed[0]^1 changes at least one frame
     (the seed reaches the shuffle);
  4. a wrong CTOS_JoinGame version is refused: no STOC_JOIN_GAME and the seat is closed.
Not claimed: real-replay continuation, the fixture matrix, a native client rendering, or v2 parity.

    (private capture wrapper)                          # isolated (bwrap, loopback only) + all arms + check

Exit: 0 receipt holds; 2 pin/input mismatch (nothing launched); 3 isolation/process failure; 4 a check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import select
import socket
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.data.mycard import native_server_preflight as P  # noqa: E402  (lobby frames and seed argv; no decklight imports)

MC = ROOT / "data/cache/mycard/src"
BUILD = MC / "build-server-0bce48f4"
BINARY_SHA256 = "e259edb5134118ca2db370dbe18197f53a04b7657472a2621820869259a4c901"
CDB = MC / "cdb/db-8c8d2316ea-locales_zh-CN_cards.cdb"  # 2026-08-15 as-of DB (preflight S5)
SCRIPTS_REPO, SCRIPTS_REV = MC / "scripts", "090e881772f488e1256c456b827d5cbed4facf79"  # 2026-08-15 (S4)
PRE_REPO, PRE_REV = MC / "prdb", "2264ecd106abc988da22a47f225b3705288af541"  # 2026-08-15 pre-release package
SERVER_COMMIT = "0bce48f40ef58132d4e569bc85642b2a68cbb413"
MSG_START, MSG_DRAW, MSG_WIN = 4, 90, 5
CTOS_SURRENDER = 0x14
SEEDS = [1, 2, 3, 4, 5, 6, 7, 8]


class Fail(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def alert(out: Path, msg: str) -> None:
    print(f"ALERT mycard_native_capture: {msg}", file=sys.stderr, flush=True)
    with open(out / "ALERT", "a") as f:
        f.write(msg + "\n")


def progress(out: Path, msg: str) -> None:
    print(f"PROGRESS {msg}", flush=True)
    with open(out / "PROGRESS", "a") as f:
        f.write(msg + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normal_deck(cdb: Path, n_codes: int = 14) -> list[int]:
    """Level <= 4 Normal Monsters (type == MONSTER|NORMAL), no alias, lowest codes, 3 copies: any hand can summon."""
    con = sqlite3.connect(f"file:{cdb}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT id FROM datas WHERE type = 17 AND alias = 0 AND (level & 255) BETWEEN 1 AND 4 "
        "AND ot IN (1, 2, 3) ORDER BY id LIMIT ?", (n_codes,)).fetchall()
    con.close()
    if len(rows) != n_codes:
        raise Fail(2, f"{cdb.name}: only {len(rows)} normal monsters for the smoke deck")
    return [r[0] for r in rows for _ in range(3)]


def prepare_runtime(srv: Path) -> dict:
    """The server's cwd: binary, as-of cards.cdb, the tree's lflist.conf and config.h, script/ at the bundle rev."""
    if sha256(BUILD / "ygopro") != BINARY_SHA256:
        raise Fail(2, f"{BUILD / 'ygopro'} is not the pinned build {BINARY_SHA256[:12]}")
    prov = json.loads((BUILD / "provenance.json").read_text())
    if prov["ygopro"]["commit"] != SERVER_COMMIT:
        raise Fail(2, f"build provenance commit {prov['ygopro']['commit']} != {SERVER_COMMIT}")
    srv.mkdir(parents=True, exist_ok=True)
    (srv / "gframe").mkdir(exist_ok=True)
    (srv / "replay").mkdir(exist_ok=True)
    (srv / "expansions").mkdir(exist_ok=True)
    for src, dst in ((BUILD / "ygopro", srv / "ygopro"), (CDB, srv / "cards.cdb"),
                     (BUILD / "gframe/config.h", srv / "gframe/config.h")):
        dst.write_bytes(src.read_bytes())
    (srv / "ygopro").chmod(0o755)
    lflist = subprocess.run(["git", "-C", str(MC / "scripts"), "show", f"{SCRIPTS_REV}:lflist.conf"],
                            capture_output=True)
    (srv / "lflist.conf").write_bytes(lflist.stdout if lflist.returncode == 0 else b"")
    if not (srv / "script/utility.lua").is_file():
        arch = subprocess.run(["git", "-C", str(SCRIPTS_REPO), "archive", "--format=tar", "--prefix=script/",
                               SCRIPTS_REV], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(srv)], input=arch, check=True)
    # the pre-release package goes where the server looks first: ./expansions/*.cdb (Game::LoadExpansions) and
    # ./expansions/script/ (DataManager::ScriptReaderEx), as the oracle loads it (yrp2_replay.Core.as_of)
    if not (srv / "expansions/script").is_dir():
        names = subprocess.run(["git", "-C", str(PRE_REPO), "ls-tree", "--name-only", PRE_REV], capture_output=True,
                               text=True, check=True).stdout.split()
        cdbs = sorted(n for n in names if n.endswith(".cdb"))
        arch = subprocess.run(["git", "-C", str(PRE_REPO), "archive", "--format=tar", PRE_REV, "script", *cdbs],
                              capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(srv / "expansions")], input=arch, check=True)
    n_pre = sum(1 for _ in (srv / "expansions/script").glob("c*.lua"))
    pre_cdbs = sorted(p.name for p in (srv / "expansions").glob("*.cdb"))
    if not n_pre or not pre_cdbs:
        raise Fail(2, f"expansions/ has {n_pre} pre-release scripts and {len(pre_cdbs)} cdbs at {PRE_REV[:8]}")
    n_scripts = sum(1 for _ in (srv / "script").glob("c*.lua"))
    if n_scripts < 10000:
        raise Fail(2, f"script/ has {n_scripts} card scripts at {SCRIPTS_REV[:8]}")
    return {"server_commit": SERVER_COMMIT, "binary_sha256": BINARY_SHA256, "cdb_sha256": sha256(CDB),
            "scripts_rev": SCRIPTS_REV, "card_scripts": n_scripts,
            "pre_rev": PRE_REV, "pre_scripts": n_pre, "pre_cdbs": pre_cdbs, "core": prov["ocgcore"]["commit"]}


class Seat:
    def __init__(self, port: int, name: str):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self.sock.setblocking(False)
        self.name, self.buf, self.frames, self.closed = name, b"", [], False

    def send(self, packet: bytes) -> None:
        """`packet` is a complete frame (the preflight's pack_* helpers return framed bytes)."""
        self.sock.setblocking(True)
        self.sock.sendall(packet)
        self.sock.setblocking(False)

    def pump(self) -> list[tuple[int, bytes]]:
        new = []
        try:
            data = self.sock.recv(1 << 16)
            if not data:
                self.closed = True
            self.buf += data
        except BlockingIOError:
            pass
        except OSError:
            self.closed = True
        while len(self.buf) >= 2:
            (n,) = struct.unpack_from("<H", self.buf)
            if len(self.buf) < 2 + n:
                break
            proto, payload = self.buf[2], self.buf[3:2 + n]
            self.buf = self.buf[2 + n:]
            self.frames.append((proto, payload))
            new.append((proto, payload))
        return new


def run_arm(srv: Path, seeds: list[int], deck: list[int], version: int = P.PRO_VERSION, cap_s: float = 30.0) -> dict:
    proc = subprocess.Popen([str(srv / "ygopro"), *P.server_argv(0, seeds)], cwd=srv, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        line = proc.stdout.readline().decode().strip()
        port = int(line) if line.isdigit() else 0
        if port <= 0:
            raise Fail(3, f"server printed {line!r} instead of a port; stderr {proc.stderr.read(400)!r}")
        s0, s1 = Seat(port, "seat0"), Seat(port, "seat1")
        s0.send(P.pack_player_info("seat0"))
        # server mode builds the room at startup (netserver.cpp:42-58) and ignores CREATE_GAME: both seats join
        s0.send(P.pack_join_game(0))
        time.sleep(0.2)
        s1.send(P.pack_player_info("seat1"))
        s1.send(P.pack_join_game(0, version=version))
        time.sleep(0.2)
        if version != P.PRO_VERSION:
            t0 = time.time()
            while time.time() - t0 < 3 and not s1.closed:
                select.select([s1.sock], [], [], 0.2)
                s1.pump()
            return {"seat1": s1.frames, "seat1_closed": s1.closed}
        for s in (s0, s1):
            s.send(P.pack_update_deck(deck))
        t0 = time.time()
        while time.time() - t0 < 1.0:
            select.select([s0.sock, s1.sock], [], [], 0.1)
            s0.pump(), s1.pump()
        lobby = {s.name: [(proto, p[:8].hex()) for proto, p in s.frames] for s in (s0, s1)}
        if s0.closed or s1.closed:
            raise Fail(3, f"server closed a seat in the lobby: {lobby}")
        # server mode auto-readies on UpdateDeck (single_duel.cpp:429-435); start only if the hand step is not sent
        if not any(proto == P.STOC_PROTO["SELECT_HAND"] for s in (s0, s1) for proto, _ in s.frames):
            s0.send(P.pack_simple("HS_START"))
        pending = list(s0.frames), list(s1.frames)
        s0.frames, s1.frames = [], []
        for s, old in zip((s0, s1), pending):
            s.buf = b"".join(P.frame(proto, p) for proto, p in old) + s.buf  # replay lobby frames through the loop
        surrendered, quiet_since, t0 = False, None, time.time()
        while time.time() - t0 < cap_s:
            r, _, _ = select.select([s0.sock, s1.sock], [], [], 0.2)
            got = False
            for s, hand in ((s0, 1), (s1, 3)):
                for proto, payload in s.pump():
                    got = True
                    if proto == P.STOC_PROTO["SELECT_HAND"]:
                        s.send(P.pack_hand_result(hand))
                    elif proto == P.STOC_PROTO["SELECT_TP"]:
                        s.send(P.pack_tp_result(1))
                    elif proto == P.STOC_PROTO["GAME_MSG"] and payload and 10 <= payload[0] <= 26 and not surrendered:
                        # the first select of the duel: the opening is delivered, end deterministically
                        s0.send(P.frame(CTOS_SURRENDER))
                        surrendered = True
            if s0.closed and s1.closed:
                break
            if surrendered and not got:
                quiet_since = quiet_since or time.time()
                if time.time() - quiet_since > 1.5:
                    break
            elif got:
                quiet_since = None
        if not surrendered:
            raise Fail(3, f"no select message within {cap_s}s (seat0 {len(s0.frames)}, seat1 {len(s1.frames)} frames)")
        return {"seat0": s0.frames, "seat1": s1.frames}
    finally:
        proc.kill()
        proc.wait(timeout=5)


def game_msgs(frames: list[tuple[int, bytes]]) -> list[bytes]:
    return [p for proto, p in frames if proto == P.STOC_PROTO["GAME_MSG"]]


def check_arm(arm: dict, deck: list[int]) -> dict:
    g0, g1 = game_msgs(arm["seat0"]), game_msgs(arm["seat1"])
    problems = []
    if not g0 or not g1:
        problems.append(f"empty game stream (seat0 {len(g0)}, seat1 {len(g1)})")
    st0, st1 = [m for m in g0 if m[0] == MSG_START], [m for m in g1 if m[0] == MSG_START]
    if len(st0) != 1 or len(st1) != 1:
        problems.append(f"MSG_START count seat0 {len(st0)} seat1 {len(st1)}")
    else:
        a, b = st0[0], st1[0]
        diff = [i for i in range(max(len(a), len(b))) if i >= min(len(a), len(b)) or a[i] != b[i]]
        if len(a) != len(b) or diff != [1]:
            problems.append(f"MSG_START copies differ at bytes {diff} (want only the player byte 1)")
    draws0, draws1 = [m for m in g0 if m[0] == MSG_DRAW], [m for m in g1 if m[0] == MSG_DRAW]
    pairs = []
    if len(draws0) != len(draws1) or not draws0:
        problems.append(f"MSG_DRAW counts seat0 {len(draws0)} seat1 {len(draws1)}")
    for a, b in zip(draws0, draws1):
        player, count = a[1], a[2]
        if a[:3] != b[:3] or len(a) != len(b) or len(a) != 3 + 4 * count:
            problems.append(f"MSG_DRAW headers differ or bad length: {a[:3].hex()} vs {b[:3].hex()}")
            continue
        own, other = (a, b) if player == 0 else (b, a)
        own_codes = struct.unpack_from(f"<{count}I", own, 3)
        other_codes = struct.unpack_from(f"<{count}I", other, 3)
        bad_own = [c for c in own_codes if (c & 0x7FFFFFFF) not in set(deck)]
        leaked = [c for c in other_codes if c != 0]
        if bad_own:
            problems.append(f"owner copy of player {player}'s draw names codes not in the deck: {bad_own}")
        if leaked:
            problems.append(f"other seat's copy of player {player}'s draw carries codes {leaked}")
        pairs.append({"player": player, "count": count, "owner_codes": list(own_codes),
                      "other_codes": list(other_codes)})
    return {"game_msgs": [len(g0), len(g1)], "draw_pairs": pairs, "problems": problems,
            "stream_sha256": [hashlib.sha256(b"".join(struct.pack("<I", len(m)) + m for m in g)).hexdigest()
                              for g in (g0, g1)]}


def dump(arm: dict, path: Path) -> None:
    path.write_text(json.dumps({k: [[proto, p.hex()] for proto, p in v] if isinstance(v, list) else v
                                for k, v in arm.items()}) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--srv", type=Path, required=True, help="server runtime dir (outside the capped tree)")
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    try:
        pins = prepare_runtime(a.srv)
        deck = normal_deck(a.srv / "cards.cdb")
        progress(out, f"1/5 runtime ready: {pins['card_scripts']} scripts, deck {len(deck)} normals")
        arms = {"bit_a": run_arm(a.srv, SEEDS, deck), "bit_b": run_arm(a.srv, SEEDS, deck),
                "seed_neg": run_arm(a.srv, [SEEDS[0] ^ 1, *SEEDS[1:]], deck)}
        progress(out, "2/5 three duel arms captured")
        bad_version = run_arm(a.srv, SEEDS, deck, version=0x1354)
        progress(out, "3/5 wrong-version arm captured")
        for name, arm in arms.items():
            dump(arm, out / f"{name}.frames.json")
        dump(bad_version, out / "bad_version.frames.json")
        checks = {name: check_arm(arm, deck) for name, arm in arms.items()}
        problems = [f"{n}: {p}" for n, c in checks.items() for p in c["problems"]]
        same = checks["bit_a"]["stream_sha256"] == checks["bit_b"]["stream_sha256"]
        moved = checks["bit_a"]["stream_sha256"] != checks["seed_neg"]["stream_sha256"]
        if not same:
            problems.append("bit arm: the same seed gave different per-seat streams")
        if not moved:
            problems.append("seed negative: seed[0]^1 gave identical streams (the seed does not reach the shuffle)")
        # JoinGame sends ERRMSG_VERERROR then DisconnectPlayer frees the socket at once (single_duel.cpp:53-58,
        # netserver.cpp:287-296), so the error frame may never reach the wire. The negative is: refused and closed.
        err = [p for proto, p in bad_version["seat1"] if proto == P.STOC_PROTO["ERROR_MSG"]]
        joined = [p for proto, p in bad_version["seat1"] if proto == P.STOC_PROTO["JOIN_GAME"]]
        if joined or not bad_version["seat1_closed"]:
            problems.append(f"wrong-version join was not refused (join frames {len(joined)}, "
                            f"closed {bad_version['seat1_closed']})")
        progress(out, f"4/5 checked: {len(problems)} problems")
        receipt = {"pins": pins, "seeds": SEEDS, "deck": deck, "checks": checks, "bit_identical": same,
                   "seed_moves_stream": moved, "bad_version_error": [e.hex() for e in err], "bad_version_closed": bad_version["seat1_closed"], "problems": problems,
                   "not_claimed": ["real-replay continuation", "fixture matrix", "native client rendering",
                                   "v2 parity"]}
        (out / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
        for p in problems:
            alert(out, p)
        progress(out, f"5/5 receipt {'holds' if not problems else 'FAILS'}")
        return 0 if not problems else 4
    except Fail as e:
        alert(out, str(e))
        return e.code


if __name__ == "__main__":
    sys.exit(main())
