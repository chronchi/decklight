#!/usr/bin/env python3
"""G5 live read-only room lists from the laptop (`docs/plans/2026-12-11-online-rooms.md` §13 G5, U2, U5).

    online_g5.py --rust-bin runs/<build>/bin/decklight-serve

Starts one app server (`decklight-serve`, the vast-built binary), asks it for `online_servers` and then for
`online_rooms` on each vendored server once (no join, no create), and separately does one direct
`GET /api/getrooms` per server with Python's stdlib and default certificate verification. The app call gives the
verdict the screen shows; the direct GET gives the raw JSON types (U2), the status/size, and the TLS result (U5).

Raw bodies are written to `data/cache/online-rooms/g5/` (gitignored). Room names, notes, user names, addresses and
raw bodies never enter `summary.json`, stdout or this program's error text: every string is passed through
[`redact_obj`] / [`redact_text`] with the values harvested from the listing and the vendored addresses.

Exit non-zero when an app error carries no clear message, or when a server returns zero rooms with no error (the
latter is reported, never hidden). A server with zero rooms can be legitimate; the non-zero exit makes the run
visible instead of silently "all green".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "config/app/online_servers.json"
CACHE_DIR = ROOT / "data/cache/online-rooms/g5"
ONLINE_RS = ROOT / "rust/crates/decklight-server/src/online.rs"

# The plan's numbers (§6.2, U5) and the source's current constants. Both are reported: the plan asked whether
# 8 s / 2 MB is enough; the source now declares 10 s / 3 MB, so the table says whether each bound held.
PLAN_LIMITS = {"timeout_s": 8, "body_bytes": 2 * 1024 * 1024}
DIRECT_TIMEOUT_S = 15.0
DIRECT_CAP_BYTES = 8 * 1024 * 1024
APP_WAIT_S = 30.0
USER_AGENT = "decklight/0.4.0"

SHORT = {
    "edopro-eu-casual": "eu-casual",
    "edopro-eu-competitive": "eu-comp",
    "edopro-us-casual": "us-casual",
    "edopro-us-competitive": "us-comp",
    "edopro-asia": "asia",
}

IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def json_type(value: Any) -> str:
    """The JSON type name, with integers kept apart from fractional numbers (U2 asks for `duel_flag`'s kind)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def _add_type(sets: dict[str, set[str]], field: str, value: Any) -> None:
    sets.setdefault(field, set()).add(json_type(value))


def field_type_sets(rooms: list[dict]) -> dict[str, list[str]]:
    """For every field of the room objects, the set of JSON types seen (U2).

    `users` is an array of objects; its item fields are aggregated as `users[].pos` and `users[].name` so the two
    questions the plan asks are separate (the array's type, the members' types).
    """
    sets: dict[str, set[str]] = {}
    for room in rooms:
        if not isinstance(room, dict):
            continue
        for key, value in room.items():
            _add_type(sets, key, value)
            if key == "users" and isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        for sub, member in item.items():
                            _add_type(sets, f"users[].{sub}", member)
    return {key: sorted(types) for key, types in sorted(sets.items())}


def field_presence(rooms: list[dict]) -> dict[str, list[int]]:
    """`{field: [times present, rooms seen]}` so a type set from two rows is not read as five."""
    total = sum(1 for room in rooms if isinstance(room, dict))
    present: dict[str, int] = {}
    for room in rooms:
        if not isinstance(room, dict):
            continue
        seen = set(room)
        for item in room.get("users") or []:
            if isinstance(item, dict):
                seen.update(f"users[].{sub}" for sub in item)
        for key in seen:
            present[key] = present.get(key, 0) + 1
    return {key: [count, total] for key, count in sorted(present.items())}


def app_counts(frame: dict) -> dict:
    """Room/joinable/state counts as the app computed them, never the raw room values."""
    rooms = [room for room in frame.get("rooms") or [] if isinstance(room, dict)]
    joins = {"joinable": 0, "after_join": 0, "refused": 0, "other": 0}
    states: set[str] = set()
    for room in rooms:
        join = room.get("join") if isinstance(room.get("join"), dict) else {}
        kind = join.get("kind")
        joins[kind if kind in joins else "other"] += 1
        state = room.get("state")
        if isinstance(state, str):
            states.add(state)
    return {
        "rooms": len(rooms),
        "joinable": joins["joinable"] + joins["after_join"],
        "joinable_now": joins["joinable"],
        "after_join": joins["after_join"],
        "refused": joins["refused"],
        "other_join": joins["other"],
        "state_types": sorted(states),
    }


def error_is_clear(error: Any) -> bool:
    """An app error is clear when it names a kind or says what happened; a bare object/string is not."""
    if error is None:
        return True
    if not isinstance(error, dict):
        return False
    return bool(str(error.get("msg") or "").strip() or str(error.get("text") or "").strip())


def app_error(error: Any) -> dict | None:
    if error is None:
        return None
    if isinstance(error, dict):
        return {
            "kind": str(error.get("msg") or ""),
            "message": str(error.get("text") or ""),
            "args": error.get("args") if isinstance(error.get("args"), dict) else {},
            "clear": error_is_clear(error),
        }
    return {"kind": "unstructured", "message": str(error), "args": {}, "clear": False}


def source_limits(path: Path = ONLINE_RS) -> dict:
    """The constants the built binary's source declares (10 s / 3 MB today; the plan says 8 s / 2 MB)."""
    out = {"timeout_s": 10, "body_bytes": 3 * 1024 * 1024, "read_from_source": False}
    try:
        text = path.read_text()
    except OSError:
        return out
    timeout = re.search(r"ROOM_LIST_TIMEOUT[^;]*from_secs\((\d+)\)", text, re.DOTALL)
    body = re.search(r"MAX_BODY_BYTES[^;]*=\s*(\d+)\s*\*\s*1024\s*\*\s*1024", text, re.DOTALL)
    if timeout:
        out["timeout_s"] = int(timeout.group(1))
        out["read_from_source"] = True
    if body:
        out["body_bytes"] = int(body.group(1)) * 1024 * 1024
        out["read_from_source"] = True
    return out


def limits_report(app_ms: int, body_bytes: int, limits: dict) -> dict:
    """Whether one server's measured call fits a limit pair (timeout on the app call, cap on the body)."""
    timeout_ms = int(limits["timeout_s"] * 1000)
    body_ok = body_bytes <= int(limits["body_bytes"])
    latency_ok = app_ms <= timeout_ms
    return {
        "timeout_s": limits["timeout_s"],
        "body_bytes": limits["body_bytes"],
        "app_latency_ok": latency_ok,
        "body_ok": body_ok,
        "within": latency_ok and body_ok,
    }


def _distinctive(value: str) -> bool:
    """Text worth redacting. A display name made only of digits (`12`) is indistinguishable from a measured count
    and is never written as a name; redacting it would corrupt every aggregate that happens to equal it."""
    return any(char.isalpha() for char in value)


def private_values(rooms: list[dict], servers: list[dict]) -> set[str]:
    """Every text value that must never reach the summary or stdout: room title/notes, user names, endpoints."""
    values: set[str] = set()
    for room in rooms:
        if not isinstance(room, dict):
            continue
        for key in ("roomname", "roomnotes", "host"):
            value = room.get(key)
            if isinstance(value, str) and value.strip() and _distinctive(value.strip()):
                values.add(value.strip())
        for item in room.get("users") or []:
            if isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str) and name.strip() and _distinctive(name.strip()):
                    values.add(name.strip())
    for server in servers:
        for key in ("address", "roomaddress"):
            value = server.get(key)
            if isinstance(value, str) and value.strip() and _distinctive(value.strip()):
                values.add(value.strip())
    return values


def redact_text(text: str, private: set[str]) -> str:
    """Replace the harvested private values and any IPv4 literal; keys are never touched by the caller."""
    out = str(text)
    for secret in sorted(private, key=len, reverse=True):
        if not secret or not _distinctive(secret):
            continue
        if len(secret) >= 4:
            out = out.replace(secret, "[redacted]")
        else:
            out = re.sub(
                r"(?<![A-Za-z0-9])" + re.escape(secret) + r"(?![A-Za-z0-9])",
                "[redacted]",
                out,
            )
    return IPV4.sub("[redacted-ip]", out)


def redact_obj(value: Any, private: set[str]) -> Any:
    """Recursively redact string values (not dict keys, which are field names) and IP literals."""
    if isinstance(value, str):
        return redact_text(value, private)
    if isinstance(value, dict):
        return {key: redact_obj(item, private) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_obj(item, private) for item in value]
    return value


def fetch_direct(server: dict, server_id: str) -> dict:
    """One `GET /api/getrooms` with stdlib and default certificate verification; at most one network retry.

    The raw body is written to the gitignored cache first; only its size and parsed type sets travel onward.
    """
    protocol = server.get("roomlistprotocol") or "http"
    host = server.get("roomaddress") or server.get("address") or ""
    port = int(server.get("roomlistport") or 0)
    url = f"{protocol}://{host}:{port}/api/getrooms"
    https = protocol.lower() == "https"
    context = ssl.create_default_context() if https else None
    attempt = 0
    while True:
        attempt += 1
        started = time.monotonic()
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/json",
                    "Cache-Control": "no-cache",
                    "User-Agent": USER_AGENT,
                },
            )
            with urllib.request.urlopen(request, timeout=DIRECT_TIMEOUT_S, context=context) as response:
                status = int(response.status)
                body = response.read(DIRECT_CAP_BYTES + 1)
                elapsed_ms = round((time.monotonic() - started) * 1000)
                save_body(server_id, body[:DIRECT_CAP_BYTES])
                return direct_result(status, body, elapsed_ms, attempt, https, None)
        except urllib.error.HTTPError as exc:
            body = exc.read(DIRECT_CAP_BYTES + 1)
            elapsed_ms = round((time.monotonic() - started) * 1000)
            # A status arrived, so for https the certificate verified before the server said "no".
            save_body(server_id, body[:DIRECT_CAP_BYTES])
            return direct_result(int(exc.code), body, elapsed_ms, attempt, https, None)
        except (ssl.SSLCertVerificationError, urllib.error.URLError, TimeoutError, OSError) as exc:
            elapsed_ms = round((time.monotonic() - started) * 1000)
            reason = getattr(exc, "reason", exc)
            tls_failed = https and (
                isinstance(reason, ssl.SSLCertVerificationError)
                or "CERTIFICATE_VERIFY_FAILED" in str(reason)
                or "certificate verify failed" in str(reason).lower()
            )
            transient = not tls_failed and attempt < 2
            if transient:
                time.sleep(0.5)
                continue
            return {
                "ok": False,
                "status": None,
                "latency_ms": elapsed_ms,
                "bytes": 0,
                "attempts": attempt,
                "tls": {
                    "applicable": https,
                    "verified": False if https else None,
                    "error": f"{type(reason).__name__}: {reason}",
                },
                "rooms": None,
                "field_types": {},
                "field_presence": {},
                "json_error": None,
                "empty_body": False,
                "error": f"{type(exc).__name__}: {exc}",
            }


def direct_result(
    status: int, body: bytes, elapsed_ms: int, attempts: int, https: bool, error: str | None
) -> dict:
    """Shape one direct response: status/size/TLS plus the U2 type sets; the body itself is saved elsewhere."""
    truncated = len(body) > DIRECT_CAP_BYTES
    if truncated:
        body = body[:DIRECT_CAP_BYTES]
    empty_body = len(body) == 0
    rooms: list[dict] | None = [] if empty_body else None
    json_error = None
    parsed = None
    if not empty_body and not truncated:
        try:
            parsed = json.loads(body)
        except ValueError as exc:
            json_error = f"malformed JSON: {exc}"
        else:
            if not isinstance(parsed, dict) or not isinstance(parsed.get("rooms"), list):
                json_error = "body is not an object with a rooms array"
            else:
                rooms = [room for room in parsed["rooms"] if isinstance(room, dict)]
    elif truncated:
        json_error = f"body over the {DIRECT_CAP_BYTES} byte read cap"
    ok = status == 200 and (empty_body or rooms is not None)
    return {
        "ok": ok,
        "status": status,
        "latency_ms": elapsed_ms,
        "bytes": len(body),
        "truncated": truncated,
        "attempts": attempts,
        "tls": {
            "applicable": https,
            "verified": True if https else None,
            "error": None,
        },
        "rooms": len(rooms) if rooms is not None else None,
        "field_types": field_type_sets(rooms or []),
        "field_presence": field_presence(rooms or []),
        "json_error": json_error,
        "empty_body": empty_body,
        "error": error,
    }


def empty_without_error(result: dict) -> bool:
    """A 200 listing that parsed to zero rooms and carried no error: reported, and visible in the exit code."""
    direct = result["direct"]
    parsed_empty = direct.get("ok") and direct.get("rooms") == 0 and not direct.get("json_error")
    return bool(parsed_empty and result["app"].get("error") is None)


def exit_reasons(results: list[dict]) -> list[str]:
    reasons = []
    for result in results:
        sid = result["id"]
        app = result["app"]
        if app.get("error") is not None and not app.get("error_clear"):
            reasons.append(f"{sid}: app error without a clear message")
        if empty_without_error(result):
            reasons.append(f"{sid}: 0 rooms with no error")
    return reasons


def save_body(server_id: str, body: bytes) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{server_id}.body").write_bytes(body)


async def run_live(rust_bin: Path, run: Path) -> dict:
    import websockets

    from scripts.app.room_gate import G4Page, _stop, start_server

    bin_dir = rust_bin.parent
    old_path = os.environ.get("LD_LIBRARY_PATH")
    os.environ["LD_LIBRARY_PATH"] = str(bin_dir) + (os.pathsep + old_path if old_path else "")
    servers = json.loads(CONFIG.read_text())["servers"]
    source = source_limits()
    try:
        proc, port, token = start_server(rust_bin, run, "g5")
    except BaseException:
        if old_path is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = old_path
        raise
    results: list[dict] = []
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
            page = G4Page("G5", ws, lambda _: None)
            await page.recv()  # the lobby frame
            await page.send({"t": "online_servers"})
            frame = await page.wait(lambda f: f.get("type") == "online_servers", "online_servers")
            vendored = [row for row in frame.get("servers") or [] if isinstance(row, dict)]
            if frame.get("error") is not None:
                error = app_error(frame.get("error"))
                raise SystemExit(f"online_g5: online_servers failed: {error['kind'] or error['message']}")
            known_ids = [row.get("id") for row in vendored]
            expected_ids = [row["id"] for row in servers]
            if known_ids != expected_ids:
                raise SystemExit(f"online_g5: the app lists {known_ids}, config has {expected_ids}")
            for server in servers:
                sid = server["id"]
                started = time.monotonic()
                await page.send({"t": "online_rooms", "server": sid})
                try:
                    answer = await page.wait(
                        lambda f, sid=sid: (
                            (f.get("type") == "online_rooms" and f.get("server") == sid)
                            or f.get("t") == "error"
                        ),
                        f"online_rooms {sid}",
                        APP_WAIT_S,
                    )
                except TimeoutError:
                    elapsed_ms = round((time.monotonic() - started) * 1000)
                    app = {
                        "ok": False,
                        "latency_ms": elapsed_ms,
                        "rooms": 0,
                        "joinable": 0,
                        "joinable_now": 0,
                        "after_join": 0,
                        "refused": 0,
                        "other_join": 0,
                        "state_types": [],
                        "error": {
                            "kind": "client.timeout",
                            "message": f"no online_rooms frame within {APP_WAIT_S:g} s",
                            "args": {},
                            "clear": True,
                        },
                        "error_clear": True,
                    }
                else:
                    elapsed_ms = round((time.monotonic() - started) * 1000)
                    if answer.get("type") != "online_rooms":
                        error = app_error(answer)
                        app = {
                            "ok": False,
                            "latency_ms": elapsed_ms,
                            "rooms": 0,
                            "joinable": 0,
                            "joinable_now": 0,
                            "after_join": 0,
                            "refused": 0,
                            "other_join": 0,
                            "state_types": [],
                            "error": error,
                            "error_clear": error_is_clear(answer),
                        }
                    else:
                        counts = app_counts(answer)
                        error = app_error(answer.get("error"))
                        app = {
                            "ok": answer.get("error") is None,
                            "latency_ms": elapsed_ms,
                            **counts,
                            "error": error,
                            "error_clear": error_is_clear(answer.get("error")),
                        }
                direct = fetch_direct(server, sid)
                result = {
                    "id": sid,
                    "name": server.get("name") or sid,
                    "app": app,
                    "direct": direct,
                }
                result["limits"] = {
                    "plan": limits_report(app["latency_ms"], int(direct.get("bytes") or 0), PLAN_LIMITS),
                    "source": limits_report(
                        app["latency_ms"], int(direct.get("bytes") or 0), source
                    ),
                }
                result["empty_without_error"] = empty_without_error(result)
                results.append(result)
    finally:
        _stop(proc)
        if old_path is None:
            os.environ.pop("LD_LIBRARY_PATH", None)
        else:
            os.environ["LD_LIBRARY_PATH"] = old_path
    return {"servers": results}


def progress_line(result: dict) -> str:
    app, direct = result["app"], result["direct"]
    tls = "n/a"
    if direct["tls"]["applicable"]:
        tls = "verified" if direct["tls"]["verified"] else "FAILED"
    return (
        f"PROGRESS G5 {result['id']} app={'ok' if app['ok'] else 'error'} "
        f"rooms={app.get('rooms', 0)} joinable={app.get('joinable', 0)} app_ms={app['latency_ms']} "
        f"direct={'ok' if direct['ok'] else 'error'} status={direct.get('status')} "
        f"bytes={direct.get('bytes')} direct_ms={direct['latency_ms']} tls={tls} "
        f"empty_without_error={'yes' if result['empty_without_error'] else 'no'}"
    )


def print_type_table(results: list[dict]) -> None:
    columns = [r["id"] for r in results]
    labels = [SHORT.get(sid, sid) for sid in columns]
    fields = sorted({field for r in results for field in r["direct"]["field_types"]})
    width = max([len("field")] + [len(field) for field in fields] + [13])
    col_widths = [max(len(label), 12) for label in labels]
    header = f"{'field'.ljust(width)}  " + "  ".join(
        label.ljust(col_widths[i]) for i, label in enumerate(labels)
    )
    print("\nU2 JSON types (direct GET, union of each server's rooms; '-' = no rooms there):")
    print(header)
    print("-" * len(header))
    for field in fields:
        cells = []
        for result, col_width in zip(results, col_widths, strict=True):
            types = result["direct"]["field_types"].get(field)
            cell = ", ".join(types) if types else "-"
            cells.append(cell.ljust(col_width))
        print(f"{field.ljust(width)}  " + "  ".join(cells))


def print_final_table(results: list[dict]) -> None:
    print("\nG5 room lists (read-only, one app call and one direct GET per server):")
    header = (
        f"{'server'.ljust(38)} {'app':5} {'rooms':>5} {'join':>5} {'app ms':>7} "
        f"{'direct':6} {'status':>6} {'bytes':>8} {'direct ms':>9} {'TLS':8}"
    )
    print(header)
    print("-" * len(header))
    for result in results:
        app, direct = result["app"], result["direct"]
        tls = "n/a"
        if direct["tls"]["applicable"]:
            tls = "verified" if direct["tls"]["verified"] else "FAILED"
        print(
            f"{result['name'][:38].ljust(38)} {'ok' if app['ok'] else 'error':5} "
            f"{app.get('rooms', 0):>5} {app.get('joinable', 0):>5} {app['latency_ms']:>7} "
            f"{'ok' if direct['ok'] else 'error':6} {direct.get('status')!s:>6} "
            f"{direct.get('bytes', 0):>8} {direct['latency_ms']:>9} {tls:8}"
        )


def summary_payload(results: list[dict], run: Path, rust_bin: Path) -> dict:
    reasons = exit_reasons(results)
    payload = {
        "tag": "online-g5",
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else run.name,
        "rust_bin": str(rust_bin.relative_to(ROOT)) if rust_bin.is_relative_to(ROOT) else rust_bin.name,
        "limits": {
            "plan": PLAN_LIMITS,
            "source": source_limits(),
            "note": "plan §6.2/U5 says 8 s / 2 MB; the source declares its own constants (reported above)",
        },
        "servers": results,
        "totals": {
            "servers": len(results),
            "app_ok": sum(1 for r in results if r["app"]["ok"]),
            "direct_ok": sum(1 for r in results if r["direct"]["ok"]),
            "rooms": sum(int(r["app"].get("rooms") or 0) for r in results),
            "joinable": sum(int(r["app"].get("joinable") or 0) for r in results),
            "limit_plan_within": sum(1 for r in results if r["limits"]["plan"]["within"]),
            "limit_source_within": sum(1 for r in results if r["limits"]["source"]["within"]),
        },
        "exit_reasons": reasons,
        "ok": not reasons,
    }
    private = private_values([], json.loads(CONFIG.read_text())["servers"])
    return redact_obj(payload, private)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rust-bin",
        type=Path,
        default=ROOT / "rust/target/release/decklight-serve",
        help="the vast-built decklight-serve (its directory holds libocgcore.so)",
    )
    args = parser.parse_args(argv)
    rust_bin = args.rust_bin if args.rust_bin.is_absolute() else (Path.cwd() / args.rust_bin)
    rust_bin = rust_bin.resolve()
    if not rust_bin.is_file():
        print(f"ALERT online_g5: no binary at {rust_bin}", file=sys.stderr)
        return 2
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M")
    run = ROOT / "runs" / f"online-g5-{stamp}"
    suffix = 2
    while run.exists():
        run = ROOT / "runs" / f"online-g5-{stamp}-{suffix}"
        suffix += 1
    run.mkdir(parents=True)
    live = asyncio.run(run_live(rust_bin, run))
    results = live["servers"]
    private = private_values([], json.loads(CONFIG.read_text())["servers"])
    for result in results:
        print(redact_text(progress_line(result), private))
    print_final_table(results)
    print_type_table(results)
    asia = next((r for r in results if r["id"] == "edopro-asia"), None)
    if asia is not None:
        direct = asia["direct"]
        tls = direct["tls"]
        verdict = "n/a"
        if tls["applicable"]:
            verdict = "verified" if tls["verified"] else f"FAILED ({tls.get('error')})"
        print(
            f"\nU5 TLS: {asia['name']}: https certificate {verdict}; "
            f"{direct['latency_ms']} ms, {direct.get('bytes', 0)} B, {direct.get('rooms')} rooms "
            f"({'ok' if direct['ok'] else 'error'})"
        )
    payload = summary_payload(results, run, rust_bin)
    (run / "summary.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\nsummary: {run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}/summary.json")
    reasons = payload["exit_reasons"]
    if reasons:
        for reason in reasons:
            print(f"ALERT G5 {redact_text(reason, private)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
