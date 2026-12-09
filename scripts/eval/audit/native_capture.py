#!/usr/bin/env python3
"""Native EDOPro two-seat minimal capture (ADR 0013 §4.3.1, native-capture review B step 1).

What this produces: the *actual bytes* the pinned local EDOPro server (Multirole, the server behind
EDOPro's public lobbies) sent to each of two seats in one synthetic duel, plus a receipt that proves

  * both seats really were delivered game packets by that one room (seat/role evidence: create vs
    join, room id, STOC_TYPE_CHANGE host bit, MSG_START player, the deck each seat submitted);
  * one **decisive private-owner vs other-seat identity control**: for every draw, the owner's copy of
    `MSG_DRAW` names the card and the other seat's copy carries `0` in exactly the same 4-byte field;
    the hand refresh the server builds for the drawer carries `QUERY_CODE`, the copy it builds for
    the other seat does not; and the drawn codes belong to the deck the owner itself submitted;
  * the interpretation is independent: the bytes are read by `scripts/eval/audit/native_capture_parse.py`,
    which imports no `decklight` code (in particular no `filtered_message`/`refresh_packet`), and
    every fixture negative fails with its specified reason.

It does **not** claim: a real-replay or untreated-continuation comparison, the full 12-case fixture
matrix, a native *client* rendering, or any MyCard backend.  Those are recorded as absent flags.

Everything runs inside the bwrap line in `scripts/eval/audit/native_capture.sh`: a network namespace with
only loopback, so the server's `INADDR_ANY` bind cannot be reached from the LAN or tailscale, and
`/` read-only except this checkout.  This script asserts that from *inside* and refuses to launch
otherwise.

    bash scripts/eval/audit/native_capture.sh                       # pins + isolation + capture + check
    uv run python scripts/eval/audit/native_capture.py pins          # pins only
    uv run python scripts/eval/audit/native_capture.py export-fixture --run runs/adr13-v2-edopro-native

Exit codes: 0 the receipt holds; 2 a pin/artifact mismatch (nothing launched); 3 isolation/process/
decoder failure; 4 a required class is missing or a fixture negative is ineffective.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.eval.audit import native_capture_parse as NC  # the independent decoder: stdlib only, no decklight

OK, PINS, PROCESS, COVERAGE = 0, 2, 3, 4

RUN_DIR = ROOT / "data/cache/multirole/run"          # the existing local launch directory
MULTIROLE = ROOT / "data/cache/multirole/Multirole"  # the pinned checkout (rev + binary)
CORE = ROOT / "build/core/libocgcore.so"
CORE_SERVER_COPY = RUN_DIR / "sync/bin/libocgcore.so"
HOST, ROOM_PORT, LISTING_PORT = "127.0.0.1", 7911, 7922
FIXTURE = ROOT / "tests/fixtures/backend/native/edopro"
DECKS = {"create": "decks/pool/snake-eye.ydk", "join": "decks/pool/blue-eyes.ydk"}

# What the receipt must find. Authored from the native rule, not from a capture: a draw is delivered
# to both seats and every hand refresh is built twice (owner full, other stripped).
EXPECTED = {
    "required_classes": ["START", "DRAW", "UPDATE_DATA"],
    "identity_pairs_min": 2,
    "both_directions": True,
}

FLAGS_DECLARED = {
    "native_server_packets": True,
    "python_filter_used_as_authority": False,
    "native_client_decoder": False,
    "synthetic": True,
    "train_only": True,
    "no_eval": True,
    "no_human_data": True,
    "observers_or_recorders_captured": False,
    "determinism": "content-addressed (room seed comes from the lobby RNG; the bytes are pinned by sha256)",
    "server_seed_control": "none (Multirole takes the room seed from the lobby RNG; reproduction is by artifact+pin)",
    "real_replay_compared": False,
    "untreated_continuation": "absent (declared by the brief; not run)",
    "full_fixture_matrix": "absent (review B §5 cases 3-12 not run)",
    "deck_submission_grant_rule": "not exercised as a v2 grant; used only as identity evidence",
    "mycard_backend": "blocked (no native MyCard server artifact; review A B1/B2)",
    "hand_draw_sequence_after_public_effect": "absent (no conditional-public case in this fixture)",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def imports_of(path: Path) -> list[str]:
    """The modules a file actually imports (AST, so a docstring that names a module does not count)."""
    import ast

    mods: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    return sorted(set(mods))


def git_rev(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class Job:
    """ALERT/PROGRESS discipline: one line per problem, never silent."""

    def __init__(self, out: Path) -> None:
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.problems: list[str] = []
        self.pin_problems: list[str] = []

    def alert(self, text: str, *, pin: bool = False) -> None:
        line = f"ALERT native_capture: {text}"
        self.problems.append(text)
        if pin:
            self.pin_problems.append(text)
        print(line, file=sys.stderr, flush=True)
        with open(self.out / "ALERT", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def progress(self, i: int, n: int, what: str) -> None:
        print(f"PROGRESS {i}/{n} {what}", flush=True)
        with open(self.out / "PROGRESS", "a", encoding="utf-8") as fh:
            fh.write(f"{i}/{n} {what}\n")


# --- pins ---------------------------------------------------------------------------------------------------


def collect_pins(job: Job) -> dict:
    decks = {}
    for role, rel in DECKS.items():
        p = ROOT / rel
        if not p.is_file():
            job.alert(f"deck {rel} is missing")
            continue
        decks[role] = {"path": rel, "sha256": sha256(p)}
    pins = {
        "schema": "native-capture-pins/1",
        "backend": "edopro-multirole",
        "server": {
            "name": "Multirole",
            "checkout": str(MULTIROLE.relative_to(ROOT)),
            "rev": git_rev(MULTIROLE),
            "binary": str((MULTIROLE / "build/multirole").relative_to(ROOT)),
            "binary_sha256": sha256(MULTIROLE / "build/multirole") if (MULTIROLE / "build/multirole").is_file() else None,
            "run_config": str((RUN_DIR / "config.json").relative_to(ROOT)),
            "run_config_sha256": sha256(RUN_DIR / "config.json") if (RUN_DIR / "config.json").is_file() else None,
            "ports": {"rooms": ROOM_PORT, "listing": LISTING_PORT},
        },
        "core": {
            "built": {"path": str(CORE.relative_to(ROOT)), "sha256": sha256(CORE) if CORE.is_file() else None},
            "loaded_by_server": {"path": str(CORE_SERVER_COPY.relative_to(ROOT)),
                                 "sha256": sha256(CORE_SERVER_COPY) if CORE_SERVER_COPY.is_file() else None},
            "submodule_rev": git_rev(ROOT / "third_party/ygopro-core"),
        },
        "card_data": {
            "scripts": {"path": "third_party/CardScripts", "rev": git_rev(ROOT / "third_party/CardScripts")},
            "cdb": {"path": "third_party/BabelCDB", "rev": git_rev(ROOT / "third_party/BabelCDB")},
        },
        "native_sources": {rel: sha256(ROOT / rel) for rel in (
            "data/cache/multirole/Multirole/src/Multirole/YGOPro/CoreUtils.cpp",
            "data/cache/multirole/Multirole/src/Multirole/YGOPro/STOCMsg.hpp",
            "data/cache/multirole/Multirole/src/Multirole/Room/State/Dueling.cpp",
        ) if (ROOT / rel).is_file()},
        "protocol": {"pro_version": 0x1354, "client_version": [41, 0, 11, 0]},
        "decks": decks,
        "parse_module": {"path": "scripts/eval/audit/native_capture_parse.py",
                         "sha256": sha256(Path(NC.__file__)),
                         "imports": imports_of(Path(NC.__file__)),
                         "imports_decklight": any(m.split(".")[0] == "decklight"
                                                  for m in imports_of(Path(NC.__file__)))},
        "host": {"python": platform.python_version(), "machine": platform.machine(),
                 "kernel": platform.release()},
        "bwrap": subprocess.run(["bwrap", "--version"], capture_output=True, text=True, check=False).stdout.strip()
        if shutil.which("bwrap") else None,
    }
    missing = []
    if not (MULTIROLE / "build/multirole").is_file():
        missing.append("multirole binary")
    if not (RUN_DIR / "config.json").is_file():
        missing.append("multirole run/config.json")
    if not CORE.is_file():
        missing.append("build/core/libocgcore.so")
    if pins["core"]["loaded_by_server"]["sha256"] != pins["core"]["built"]["sha256"]:
        missing.append("the core the server loads is not build/core/libocgcore.so")
    if pins["parse_module"]["imports_decklight"]:
        missing.append("the decoder imports decklight")
    for m in missing:
        job.alert(f"missing or inconsistent artifact: {m}", pin=True)
    return pins


# --- isolation ----------------------------------------------------------------------------------------------


def _ip(*args: str) -> str:
    try:
        return subprocess.run(["ip", *args], capture_output=True, text=True, check=False).stdout
    except OSError:
        return ""


def _is_loopback_proc_addr(addr: str) -> bool:
    """`/proc/net/tcp{,6}` hex address -> is it loopback/unspecified?"""
    addr = addr.upper()
    if addr in {"00000000", "0100007F", "00000000000000000000000000000000",
                "00000000000000000000000001000000", "0000000000000000FFFF00000100007F",
                "0000000000000000FFFF000000000000"}:
        return True
    if len(addr) == 32 and addr[:20] == "0000000000000000FFFF":
        return _is_loopback_proc_addr(addr[20:])
    return False


def external_sockets() -> list[str]:
    """Non-loopback sockets in /proc/net/tcp*, read without trusting any tool."""
    bad: list[str] = []
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        p = Path(name)
        if not p.exists():
            continue
        for line in p.read_text().splitlines()[1:]:
            cols = line.split()
            if len(cols) < 4:
                continue
            local, remote, state = cols[1], cols[2], cols[3]
            lip, _, lport = local.partition(":")
            rip, _, rport = remote.partition(":")
            if state == "0A":  # LISTEN
                continue
            if not _is_loopback_proc_addr(lip) or not _is_loopback_proc_addr(rip):
                bad.append(f"{name} {lip}:{int(lport, 16)} -> {rip}:{int(rport, 16)} state {state}")
    return bad


def mount_report() -> dict:
    """Proof of the write boundary from the mount table (no probe write is ever attempted)."""
    root_ro = False
    repo_rw = False
    repo_line = None
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        mount_point = fields[4]
        opts = fields[5].split(",")
        if mount_point == "/":
            root_ro = "ro" in opts
        if mount_point == str(ROOT):
            repo_rw = "rw" in opts
            repo_line = line
    return {"root_read_only": root_ro, "repo_read_write": repo_rw,
            "repo_mount": repo_line, "path": str(ROOT)}


def isolation_report() -> dict:
    addrs = _ip("-o", "-4", "addr", "show")
    links = _ip("-o", "link", "show")
    routes = _ip("-4", "route", "show")
    interfaces = sorted({line.split()[1].rstrip(":") for line in addrs.splitlines() if line.strip()})
    link_names = sorted({line.split()[1].rstrip(":") for line in links.splitlines() if line.strip()})
    return {
        "ipv4_interfaces": interfaces,
        "links": link_names,
        "routes": [ln for ln in routes.splitlines() if ln.strip()],
        "only_loopback": interfaces == ["lo"] and link_names == ["lo"],
        "default_route": any(ln.startswith("default") for ln in routes.splitlines()),
        "external_sockets": external_sockets(),
        "loopback": sorted({ln.split()[3] for ln in addrs.splitlines() if "127.0.0.1" in ln}),
    }


# --- capture ------------------------------------------------------------------------------------------------


def wait_port(host: str, port: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((HOST, port))
        except OSError:
            return True
    return False


def capture(args, job: Job) -> tuple[dict, list[dict]]:
    from decklight.decks import load_ydk
    from decklight.edopro import protocol as P
    from decklight.edopro.client import ClientSession, DecisionOnlyView
    from decklight.engine.duel import TCG_FLAGS
    from decklight.engine.resources import default_cdbs, load_cards
    from decklight.play.agents import make_agent

    job.progress(1, 9, "isolation")
    iso = {**isolation_report(), "mounts": mount_report()}
    (job.out / "isolation.json").write_text(json.dumps(iso, indent=1) + "\n")
    if not iso["only_loopback"]:
        job.alert(f"not isolated: interfaces {iso['ipv4_interfaces']} links {iso['links']}")
        return {}, []
    if iso["default_route"]:
        job.alert(f"not isolated: a default route exists ({iso['routes']})")
    if iso["external_sockets"]:
        job.alert(f"a live external connection exists: {iso['external_sockets']}")
    if not (iso["mounts"]["root_read_only"] and iso["mounts"]["repo_read_write"]):
        job.alert(f"not isolated: root read-only {iso['mounts']['root_read_only']}, "
                  f"repo read-write {iso['mounts']['repo_read_write']}")

    job.progress(2, 9, "pins")
    pins = collect_pins(job)
    (job.out / "pins.json").write_text(json.dumps(pins, indent=1) + "\n")
    if job.pin_problems:
        return pins, []

    job.progress(3, 9, "decks and card data")
    decks = {role: load_ydk(ROOT / rel) for role, rel in DECKS.items()}
    cards = load_cards(default_cdbs())
    for role, deck in decks.items():
        missing = sorted({c for c in (*deck.main, *deck.extra) if c not in cards})
        if missing:
            job.alert(f"deck {DECKS[role]} has codes missing from the card set: {missing[:8]}")
    if job.problems:
        return pins, []
    for port in (ROOM_PORT, LISTING_PORT):
        if port_busy(port):
            job.alert(f"port {port} is already in use; refusing to reuse an unknown server")
    if job.problems:
        return pins, []

    job.progress(4, 9, "start the local server")
    log_path = job.out / "server.log"
    log = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - the child holds it open; closed in finally
    srv = subprocess.Popen(["./multirole"], cwd=RUN_DIR, stdout=log, stderr=subprocess.STDOUT,
                           start_new_session=True)
    (job.out / "server.pid").write_text(f"{srv.pid}\n")
    try:
        if not wait_port(HOST, ROOM_PORT, args.start_s):
            job.alert(f"multirole did not open {HOST}:{ROOM_PORT} within {args.start_s:.0f} s "
                      f"(see {log_path.name})")
            return pins, []
        sock_check = {"external_sockets_after_listen": external_sockets()}
        (job.out / "isolation.json").write_text(json.dumps({**iso, **sock_check}, indent=1) + "\n")
        if sock_check["external_sockets_after_listen"]:
            job.alert(f"the listening server has a non-loopback socket: "
                      f"{sock_check['external_sockets_after_listen']}")

        note = f"native-capture-{uuid.uuid4().hex[:8]}"
        rec = job.out / "records"
        results: dict[str, int] = {}
        errors: list[BaseException] = []
        sessions: dict[str, object] = {}

        def seat_session(role: str, gameid: int) -> None:
            try:
                sess = ClientSession(
                    HOST, ROOM_PORT, f"capture-{role}", decks[role],
                    make_agent("random", seed=1000 if role == "create" else 2000),
                    view_factory=lambda seat, codes: DecisionOnlyView(seat, codes, cards=cards),
                    gameid=gameid, timeout_s=args.timeout, record_dir=rec,
                    create=P.HostInfo(rule=args.rule, start_lp=8000,
                                      duel_flag_low=TCG_FLAGS & 0xFFFFFFFF,
                                      duel_flag_high=TCG_FLAGS >> 32, no_shuffle_deck=0)
                    if role == "create" else None,
                    room_notes=note, lobby_timeout_s=args.timeout,
                )
                sessions[role] = sess
                results[role] = sess.run()
            except BaseException as e:  # noqa: BLE001 - reported, never swallowed
                errors.append(e)

        job.progress(5, 9, "seat create (room host)")
        host_thread = threading.Thread(target=seat_session, args=("create", 0), daemon=True)
        host_thread.start()
        deadline = time.monotonic() + args.start_s
        host_sess = None
        while time.monotonic() < deadline:
            host_sess = sessions.get("create")
            if host_sess is not None and getattr(host_sess, "room_id", None) is not None:
                break
            if not host_thread.is_alive():
                break
            time.sleep(0.05)
        room_id = getattr(host_sess, "room_id", None) if host_sess is not None else None
        if room_id is None:
            job.alert("the creating seat never received STOC_CREATE_GAME (no room id)")
            host_thread.join(args.timeout)
            return pins, []

        job.progress(6, 9, f"seat join (room {room_id})")
        join_thread = threading.Thread(target=seat_session, args=("join", int(room_id)), daemon=True)
        join_thread.start()
        for t in (host_thread, join_thread):
            t.join(args.timeout + 30.0)
        if errors:
            job.alert(f"a session raised: {errors[0]!r}")
        still = [r for r, t in (("create", host_thread), ("join", join_thread)) if t.is_alive()]
        if still:
            job.alert(f"session(s) still running after the cap: {still}")
        for role, code in results.items():
            if code != 0:
                job.alert(f"the {role} session exited {code} (0 = the duel finished cleanly)")

        job.progress(7, 9, "stop the server")
        sock_check["external_sockets_after_duel"] = external_sockets()
        if sock_check["external_sockets_after_duel"]:
            job.alert(f"a non-loopback socket existed at the end of the duel: "
                      f"{sock_check['external_sockets_after_duel']}")
        (job.out / "isolation.json").write_text(json.dumps({**iso, **sock_check}, indent=1) + "\n")
        srv.terminate()
        try:
            srv.wait(15)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
        left = subprocess.run(["pidof", "multirole"], capture_output=True, text=True, check=False).stdout.strip()
        if left:
            job.alert(f"a multirole process is still running after the stop: {left}")
        (job.out / "server.log.sha256").write_text(sha256(log_path) + "\n")

        # write each seat's stream exactly as received (frames in arrival order, gzip mtime=0)
        job.progress(8, 9, "write seat streams")
        seats: dict[int, NC.Stream] = {}
        roles: dict[int, str] = {}
        seat_meta: dict[int, dict] = {}
        for role in ("create", "join"):
            sess = sessions.get(role)
            if sess is None:
                job.alert(f"no {role} session to read frames from")
                continue
            items = [(d, NC.Frame(seq=i, proto=p, payload=pl))
                     for i, (_t, d, p, pl) in enumerate(sess.stream)]
            stream = NC.Stream(label=f"{role}", header={
                "server": f"{HOST}:{ROOM_PORT}", "name": sess.name, "role": role,
                "main": list(decks[role].main), "extra": list(decks[role].extra),
                "side": list(decks[role].side), "pro_version": P.PRO_VERSION,
                "client_version": list(P.CLIENT_VERSION), "room_notes": note,
            }, items=items)
            starts = [f for f in stream.inbound() if f.proto == NC.STOC_GAME_MSG
                      and f.payload[:1] == bytes([NC.MSG_START])]
            if not starts:
                job.alert(f"the {role} seat received no MSG_START; its exit code was "
                          f"{results.get(role)!r}")
                continue
            seat = NC.parse_start(starts[0].payload).player
            if seat in seats:
                job.alert(f"both connections claim engine seat {seat}")
                continue
            seats[seat] = stream
            roles[seat] = role
            seat_meta[seat] = {"role": role, "exit_code": results.get(role),
                               "responses": getattr(getattr(sess, "record", None), "n_responses", None),
                               "winner": list(sess.record.winner) if sess.record.winner else None,
                               "duel_end": bool(sess.record.duel_end),
                               "replays": list(sess.record.replays),
                               "alerts": list(sess.record.alerts)}
            NC.write_stream(job.out / f"seat{seat}.stream.jsonl.gz", stream.header, stream.items)
        for meta in seat_meta.values():
            meta["replay_sha256"] = {n: sha256(rec / n) for n in meta["replays"] if (rec / n).is_file()}
        replay_hashes = {h for m in seat_meta.values() for h in m["replay_sha256"].values()}
        replay_note = {
            "server_sent_replay_per_seat": bool(replay_hashes),
            "identical_across_seats": len(replay_hashes) == 1,
            "note": "measured: the .yrpX the server sends is the same file to both seats, i.e. it is the "
                    "core stream, not a seat view (a real replay comparison is declared absent)",
        }
        if sorted(seats) != [0, 1]:
            job.alert(f"did not capture two distinct engine seats: {sorted(seats)}")
            return pins, []

        job.progress(9, 9, "check + negatives")
        receipt = NC.check_capture(seats, roles, EXPECTED)
        negatives = NC.negative_checks(seats, roles, EXPECTED)
        ineffective = [n for n in negatives if not n["effective"]]
        for n in ineffective:
            job.alert(f"ineffective negative {n['name']}: expected {n['expected']}, got {n['got']}")
        body = {
            "schema": "native-capture-receipt/1",
            "backend": "edopro-multirole",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": " ".join(sys.argv),
            "pins": pins,
            "isolation": {**iso, **sock_check},
            "seats": receipt["seats"],
            "seat_meta": {str(k): v for k, v in seat_meta.items()},
            "replays": replay_note,
            "room": receipt["room"],
            "draws": receipt["draws"],
            "extras": receipt["extras"],
            "counts": {**receipt["counts"],
                       "effective_negatives": sum(1 for n in negatives if n["effective"]),
                       "negatives": len(negatives)},
            "negatives": negatives,
            "coverage": receipt["coverage"],
            "expected": EXPECTED,
            "host_info": {"rule": args.rule, "start_lp": 8000, "start_hand": 5, "draw_count": 1,
                          "no_shuffle_deck": 0, "team1": 1, "team2": 1, "best_of": 1,
                          "duel_flag_low": TCG_FLAGS & 0xFFFFFFFF,
                          "duel_flag_high": TCG_FLAGS >> 32,
                          "time_limit": 0, "room_notes": note},
            "disk": (job.out / "disk.log").read_text().strip().splitlines()[-1]
            if (job.out / "disk.log").is_file() else None,
            "flags": {**FLAGS_DECLARED,
                      "writes_outside_scope": {
                          "server_runtime_dir": "data/cache/multirole/run (existing local launch; "
                                                "log/tmp/replays + git FETCH_HEAD in sync/*)",
                          "note": "all untracked cache writes; no authored file outside the brief's scope",
                      }},
            "status": "pass" if not job.problems else "fail",
        }
        (job.out / "receipt.json").write_text(json.dumps(body, indent=1) + "\n")
        return pins, negatives
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(10)
            except subprocess.TimeoutExpired:
                srv.kill()
        if not log.closed:
            log.close()


# --- fixture export -----------------------------------------------------------------------------------------


def export_fixture(run: Path, job: Job) -> int:
    receipt = json.loads((run / "receipt.json").read_text())
    if receipt.get("status") != "pass":
        job.alert(f"{run.name}/receipt.json is not a passing receipt; refusing to export a fixture")
        return PROCESS
    dest = FIXTURE
    dest.mkdir(parents=True, exist_ok=True)
    for s in (0, 1):
        src = run / f"seat{s}.stream.jsonl.gz"
        if not src.is_file():
            job.alert(f"{src} is missing")
            return PROCESS
        shutil.copyfile(src, dest / f"seat{s}.stream.jsonl.gz")
    stream = {f"seat{s}": {"sha256": sha256(dest / f"seat{s}.stream.jsonl.gz")} for s in (0, 1)}
    # re-derive the receipt from the *fixture copies* so the tracked numbers cannot drift
    seats = {s: NC.load_stream(dest / f"seat{s}.stream.jsonl.gz") for s in (0, 1)}
    roles = {s: receipt["seats"][s]["role"] for s in (0, 1)}
    fresh = NC.check_capture(seats, roles, EXPECTED)
    negatives = NC.negative_checks(seats, roles, EXPECTED)
    manifest = {
        "schema": "native-capture-fixture/1",
        "backend": "edopro-multirole",
        "source_run": run.name,
        "pins": receipt["pins"],
        "seats": receipt["seats"],
        "room": receipt["room"],
        "counts": receipt["counts"],
        "extras": fresh.get("extras"),
        "coverage": receipt["coverage"],
        "replays": receipt.get("replays"),
        "host_info": receipt.get("host_info"),
        "expected": EXPECTED,
        "negatives": negatives,
        "streams": stream,
        "flags": receipt["flags"],
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (dest / "expected.json").write_text(json.dumps(EXPECTED, indent=1) + "\n")
    print(f"fixture exported to {dest.relative_to(ROOT)}: "
          f"{fresh['counts']['draw_pairs']} draw pairs, "
          f"{sum(1 for n in negatives if n['effective'])}/{len(negatives)} effective negatives",
          flush=True)
    return OK if all(n["effective"] for n in negatives) else COVERAGE


# --- main ---------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("all", "pins", "capture", "check", "export-fixture"))
    ap.add_argument("--out", type=Path, default=ROOT / "runs/adr13-v2-edopro-native")
    ap.add_argument("--run", type=Path, default=None, help="existing run dir (check/export-fixture)")
    ap.add_argument("--rule", type=int, default=3, help="Multirole card rule (3 official+prerelease, 4 any)")
    ap.add_argument("--timeout", type=float, default=90.0, help="per-session socket timeout")
    ap.add_argument("--start-s", type=float, default=90.0, help="server start / room-id cap")
    args = ap.parse_args()
    job = Job(Path(args.out))
    if args.action in ("check", "export-fixture"):
        run = Path(args.run) if args.run else Path(args.out)
        return export_fixture(run, job) if args.action == "export-fixture" else _check_only(run, job)
    if args.action == "pins":
        pins = collect_pins(job)
        print(json.dumps(pins, indent=1))
        return PINS if job.problems else OK

    pins, negatives = capture(args, job)
    if job.pin_problems or not pins:
        return PINS
    if job.problems or not negatives:
        return PROCESS
    if not all(n["effective"] for n in negatives):
        return COVERAGE
    receipt = json.loads((job.out / "receipt.json").read_text())
    if receipt["status"] != "pass":
        return PROCESS
    print(f"receipt ok: {receipt['counts']['draw_pairs']} draw pairs, "
          f"{receipt['counts']['code_fields_checked']} code fields, "
          f"{receipt['counts']['effective_negatives']}/{receipt['counts']['negatives']} negatives", flush=True)
    if args.action == "all":
        return export_fixture(job.out, job)
    return OK


def _check_only(run: Path, job: Job) -> int:
    """Re-run the receipt on an existing run directory (no server, no build)."""
    seats = {s: NC.load_stream(run / f"seat{s}.stream.jsonl.gz") for s in (0, 1)}
    receipt = json.loads((run / "receipt.json").read_text()) if (run / "receipt.json").is_file() else {}
    roles = {s: receipt.get("seats", [{}] * 2)[s].get("role", "create" if s == 0 else "join")
             for s in (0, 1)}
    fresh = NC.check_capture(seats, roles, EXPECTED)
    negatives = NC.negative_checks(seats, roles, EXPECTED)
    print(json.dumps({"counts": fresh["counts"],
                      "effective_negatives": sum(1 for n in negatives if n["effective"]),
                      "negatives": len(negatives)}, indent=1))
    return OK if all(n["effective"] for n in negatives) else COVERAGE


if __name__ == "__main__":
    sys.exit(main())
