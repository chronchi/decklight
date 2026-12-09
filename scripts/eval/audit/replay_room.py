"""Replay a recorded joined-room stream to a local room client (offline repro of a live game).

The client's record (`<base>.stream.jsonl.gz`, `edopro_join`/`product_join --record-dir`) holds every frame in both
directions. This server sends the recorded `in` frames in order and, at every recorded `out` frame, waits for the
client's next frame (its content is not checked: a client that picks differently desyncs, which the run's own log
shows). Use it to reproduce a live game's search skips with diagnostics on:

    python scripts/eval/audit/replay_room.py REC.stream.jsonl.gz --port 7999 &
    DL_OBS_DIFF=1 rust/target/release/product_join --host 127.0.0.1 --port 7999 --deck <the bot's .ydk> ...
"""
from __future__ import annotations

import argparse
import gzip
import json
import socket
import struct
import sys


def read_frame(c: socket.socket) -> tuple[int, bytes] | None:
    head = b""
    while len(head) < 2:
        b = c.recv(2 - len(head))
        if not b:
            return None
        head += b
    n = struct.unpack("<H", head)[0]
    body = b""
    while len(body) < n:
        b = c.recv(n - len(body))
        if not b:
            return None
        body += b
    return body[0], body[1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stream")
    ap.add_argument("--port", type=int, default=7999)
    a = ap.parse_args()
    rows = [json.loads(l) for l in gzip.open(a.stream, "rt")]
    frames = [r for r in rows if "dir" in r]
    print(f"replay_room: {len(frames)} frames ({sum(r['dir'] == 'in' for r in frames)} in) on 127.0.0.1:{a.port}",
          flush=True)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    c, _ = srv.accept()
    c.settimeout(600)
    outs = 0
    for i, r in enumerate(frames):
        if r["dir"] == "in":
            p = bytes([int(r["proto"])]) + bytes.fromhex(r["hex"])
            c.sendall(struct.pack("<H", len(p)) + p)
        else:
            got = read_frame(c)
            if got is None:
                print(f"replay_room: client closed at frame {i}/{len(frames)} ({outs} outs answered)", flush=True)
                return 1
            outs += 1
            if got[0] != int(r["proto"]) or (got[0] == 1 and got[1].hex() != r["hex"]):
                print(f"replay_room: frame {i}: client sent proto {got[0]} {got[1].hex()[:40]}, recorded "
                      f"{r['proto']} {r['hex'][:40]}", flush=True)
    print(f"replay_room: all {len(frames)} frames sent, {outs} client frames read", flush=True)
    c.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
