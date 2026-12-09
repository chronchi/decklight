#!/usr/bin/env python3
"""Replay MyCard / YGOPro `.yrp` (yrp1 / yrp2) files in MyCard's own engine (feasibility spike, NOTEBOOK 2026-11-09
01:30; user: "Let's try 1 and 2, go with 1 first then 2 for a few tens of games so we can see the feasibility").

A YGOPro replay stores the seed, the decks and every response, not the board: it only replays in the same engine and
card scripts it was recorded with. This drives Fluorohydride ygopro-core (built as `libocgcore.so`, lua 5.4 compiled
as C++) with MyCard's scripts (`mycard/ygopro-scripts`) and card DB (`mycard/ygopro-database` cards.cdb) over ctypes,
the way `ygopro/gframe/replay_mode.cpp` does, and feeds the recorded responses whenever the core waits.

Per replay: header (version, flags, LP, hand, draw, duel flag), deck sizes, cards missing from the DB, responses used
of the total, the raw core buffers (`--dump DIR`: one JSON line per process() call: buffer hex, whether a response
was fed), and the outcome:
- `end`: the duel ended (PROCESSOR_END) with every response consumed;
- `out_of_responses`: the core waits but the replay has no response left (a surrender / disconnect / timeout end: normal);
- `retry`: the core answered a fed response with MSG_RETRY (the replay disagrees with the engine: a desync);
- `leftover`: the duel ended with responses unused (also a desync).

    uv run python scripts/data/mycard/yrp2_replay.py REPLAY.yrp [...] --mc data/cache/mycard/src

Exit 3: no replay parsed, or every parsed replay desynced.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
import lzma
import os
import sqlite3
import struct
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

YRP1, YRP2 = 0x31707279, 0x32707279
F_COMPRESSED, F_TAG, F_SINGLE = 0x1, 0x2, 0x8
LOC_DECK, LOC_EXTRA, POS_FACEDOWN_DEFENSE = 0x01, 0x40, 0x8
P_LEN, P_WAITING, P_END = 0x0FFFFFFF, 0x10000000, 0x20000000
MSG_RETRY = 1
TYPE_LINK, TYPE_TOKEN = 0x4000000, 0x4000
SEED_COUNT, SIZE_SETCODE = 8, 16
RESPONSE_SIZE = 256  # `set_responseb` copies this many bytes unconditionally (`core/common.h:30`)


def pad_response(resp: bytes | bytearray | memoryview) -> bytes:
    """Return `resp` as exactly `RESPONSE_SIZE` bytes, zero-filled after the accepted bytes.

    MyCard's `duel::set_responseb` copies `SIZE_RETURN_VALUE` = 256 bytes from the caller's pointer
    unconditionally (`core/duel.cpp:149-150`); the server reference shape is
    `unsigned char resb[SIZE_RETURN_VALUE]{}` followed by `memcpy(resb, pdata, len)`
    (`ygopro/gframe/single_duel.cpp:1427-1435`), i.e. a 256-byte zero-filled buffer. Passing a shorter
    Python `bytes` object leaves the core reading past the allocation; passing a longer one is silently
    truncated by the copy, which changes the recorded response.

    A 256-byte input is returned unchanged (same bytes, same length); a shorter one is zero-padded; an
    oversized input is rejected instead of truncated. Pure: the input is never mutated. This lives here
    so the standalone `python3 scripts/data/mycard/yrp2_replay.py` entry needs no installed `decklight`.
    """
    if not isinstance(resp, (bytes, bytearray, memoryview)):
        raise TypeError(f"response must be bytes-like, not {type(resp).__name__}")
    raw = bytes(resp)
    if len(raw) > RESPONSE_SIZE:
        raise ValueError(f"response is {len(raw)} bytes, more than the {RESPONSE_SIZE}-byte native buffer")
    return raw.ljust(RESPONSE_SIZE, b"\0")


def feed_response(L, pd, resp: bytes) -> None:
    """Feed one recorded response as the server's fixed 256-byte zero-filled buffer."""
    L.set_responseb(pd, pad_response(resp))


class CardData(ct.Structure):
    _fields_ = [("code", ct.c_uint32), ("alias", ct.c_uint32), ("setcode", ct.c_uint16 * SIZE_SETCODE),
                ("type", ct.c_uint32), ("level", ct.c_uint32), ("attribute", ct.c_uint32), ("race", ct.c_uint32),
                ("attack", ct.c_int32), ("defense", ct.c_int32), ("lscale", ct.c_uint32), ("rscale", ct.c_uint32),
                ("link_marker", ct.c_uint32), ("rule_code", ct.c_uint32)]  # fmt: skip


def parse(raw: bytes) -> dict:
    """The replay's header, players, parameters, decks and responses (`ygopro/gframe/replay.cpp`)."""
    rid, version, flag, seed, datasize, start_time = struct.unpack_from("<6I", raw, 0)
    props, off = raw[24:32], 32
    if rid not in (YRP1, YRP2):
        raise ValueError(f"not a yrp1/yrp2 replay (id {rid:#x})")
    seeds = None
    if rid == YRP2:
        seeds = list(struct.unpack_from(f"<{SEED_COUNT}I", raw, off))
        off += SEED_COUNT * 4 + 16
    body = raw[off:]
    if flag & F_COMPRESSED:
        filt = lzma._decode_filter_properties(lzma.FILTER_LZMA1, props[:5])
        body = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[filt]).decompress(body, max_length=datasize)
        if len(body) != datasize:
            raise ValueError(f"decompressed {len(body)} of {datasize} bytes")
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(body):
            raise ValueError("truncated replay")
        pos += n
        return body[pos - n: pos]

    nplayers = 4 if flag & F_TAG else 2
    names = [take(40).decode("utf-16-le", "replace").split("\0")[0] for _ in range(nplayers)]
    lp, hand, draw, duel_flag = struct.unpack("<iiiI", take(16))
    if flag & F_SINGLE:
        raise ValueError("single-mode (puzzle) replay")
    decks = []
    for _ in range(nplayers):
        n = struct.unpack("<I", take(4))[0]
        main = list(struct.unpack(f"<{n}I", take(4 * n)))
        n = struct.unpack("<I", take(4))[0]
        extra = list(struct.unpack(f"<{n}I", take(4 * n)))
        decks.append((main, extra))
    responses = []
    while pos < len(body):
        n = take(1)[0]
        responses.append(take(n))
    return {"id": "yrp2" if rid == YRP2 else "yrp1", "version": version, "flag": flag, "seed": seed, "seeds": seeds,
            "start_time": start_time, "names": names, "lp": lp, "hand": hand, "draw": draw, "duel_flag": duel_flag,
            "decks": decks, "responses": responses}  # fmt: skip


class GitTree:
    """Files of a git repo at a revision, read through one `git cat-file --batch` process."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self.proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE)  # fmt: skip

    def rev(self, when: int) -> str:
        return subprocess.run(["git", "-C", str(self.repo), "rev-list", "-1", f"--before={when}", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip

    def read(self, rev: str, path: str) -> bytes | None:
        self.proc.stdin.write(f"{rev}:{path}\n".encode())
        self.proc.stdin.flush()
        head = self.proc.stdout.readline().split()
        if len(head) < 3 or head[1] == b"missing":
            return None
        data = self.proc.stdout.read(int(head[2]))
        self.proc.stdout.read(1)
        return data

    def ls(self, rev: str) -> list[str]:
        return subprocess.run(["git", "-C", str(self.repo), "ls-tree", "--name-only", rev], capture_output=True,
                              text=True, check=True).stdout.split()  # fmt: skip


def git_blob_sha1(data: bytes) -> str:
    """The id Git gives `data` as a blob (`core_patch_check.verify_snapshot`'s check, without importing it)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SnapshotTree:
    """`GitTree`'s interface over a bundle (an internal bundler): the files of the revisions a fixed set
    of dates uses, as blobs plus a manifest, so a vast box needs no git history (user, 2026-11-16: "let's send only
    the data necessary"). A date outside the bundle raises, and every blob is checked against the Git id the
    manifest names before it is returned (ADR 0013 §6: a missing or corrupt bundle file is a startup error)."""

    def __init__(self, bundle: Path, key: str) -> None:
        m = json.loads((bundle / "manifest.json").read_text())
        self.blobs, self.revs, self.files = bundle / "blobs", m["revs"][key], m["files"][key]

    def rev(self, when: int) -> str:
        if str(when) not in self.revs:
            raise KeyError(f"date {when} is not in the bundle (make_bundle.py --dates)")
        return self.revs[str(when)]

    def read(self, rev: str, path: str) -> bytes | None:
        files = self.files.get(rev)
        if files is None:
            raise KeyError(f"revision {rev} is not in the bundle manifest")
        sha = files.get(path)
        if sha is None:
            return None
        data = (self.blobs / sha).read_bytes()
        if git_blob_sha1(data) != sha:
            raise ValueError(f"bundle blob {sha} ({path} at {rev}) does not match its Git SHA-1")
        return data

    def ls(self, rev: str) -> list[str]:
        if rev not in self.files:
            raise KeyError(f"revision {rev} is not in the bundle manifest")
        return sorted({p.split("/", 1)[0] for p in self.files[rev]})


def _load_cdb(path: Path, cards: dict) -> None:
    db = sqlite3.connect(path)
    for code, alias, setcode, typ, atk, df, level, race, attr in db.execute(
            "SELECT id, alias, setcode, type, atk, def, level, race, attribute FROM datas"):  # fmt: skip
        cards[int(code)] = (int(alias), int(setcode) & 0xFFFFFFFFFFFFFFFF, int(typ), int(atk), int(df), int(level),
                            int(race), int(attr))  # fmt: skip
    db.close()


_SINGLE_CORE = {"armed": os.environ.get("YGO_SINGLE_CORE") == "1", "pid": None}


def enforce_single_core() -> None:
    """Arm the one-Core-per-process rule (ADR 0013 §8.3) for this process.

    MyCard's script/card readers are process-global, so a second `Core` silently replaces the first one's readers.
    A worker that owns one `(backend, as_of)` group arms this before constructing its one Core; the second
    construction then raises instead of answering from the wrong bundle. Off by default because existing tools
    (`capture_fixtures`, fixture tests) deliberately construct more than one core in one process.
    """
    _SINGLE_CORE["armed"] = True


class Core:
    def __init__(self, mc: Path, lib: Path | None = None) -> None:
        """`lib`: a core build other than `mc/build` (`scripts/data/mycard/build_core.sh <rev>` → `mc/build-<rev>`)."""
        if _SINGLE_CORE["armed"] and _SINGLE_CORE["pid"] == os.getpid():
            raise RuntimeError(
                "a second MyCard Core was constructed in one process; the core's readers are process-global "
                "(ADR 0013 §8.3: one process per (backend, as_of) group)")
        _SINGLE_CORE["pid"] = os.getpid()
        self.lib = ct.CDLL(str(lib or mc / "build" / "libocgcore.so"))
        self.mc = mc
        self.scripts = mc / "scripts"
        self.cards: dict[int, tuple] = {}
        _load_cdb(mc / "cards.cdb", self.cards)
        self.git = None  # (scripts tree, its rev, pre tree, its rev) when replaying as of the recording date
        self.missing: set[int] = set()
        self._bufs: list = []
        L = self.lib
        self._sr = ct.CFUNCTYPE(ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_int))(self._script)
        self._cr = ct.CFUNCTYPE(ct.c_uint32, ct.c_uint32, ct.POINTER(CardData))(self._card)
        L.set_script_reader(self._sr)
        L.set_card_reader(self._cr)
        L.create_duel_v2.restype = L.create_duel.restype = ct.c_void_p
        L.create_duel_v2.argtypes = [ct.POINTER(ct.c_uint32)]
        L.create_duel.argtypes = [ct.c_uint32]
        for f, args in (("start_duel", [ct.c_void_p, ct.c_uint32]), ("end_duel", [ct.c_void_p]),
                        ("set_player_info", [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32]),
                        ("get_message", [ct.c_void_p, ct.c_char_p]), ("process", [ct.c_void_p]),
                        ("new_card", [ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8]),
                        ("new_tag_card", [ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_uint8]),
                        ("set_responseb", [ct.c_void_p, ct.c_char_p])):  # fmt: skip
            getattr(L, f).argtypes = args
        L.process.restype = ct.c_uint32
        L.get_message.restype = ct.c_int32
        L.query_field_card.argtypes = [ct.c_void_p, ct.c_uint8, ct.c_uint8, ct.c_uint32, ct.c_char_p, ct.c_int32]
        L.query_field_card.restype = ct.c_int32
        self._qbuf = ct.create_string_buffer(0x20000)

    def query_field(self, pd, player: int, location: int, flags: int) -> bytes:
        """`query_field_card` with the cache off (every field written)."""
        n = self.lib.query_field_card(pd, player, location, flags, self._qbuf, 0)
        return self._qbuf.raw[:n]

    def as_of(self, when: int, bundle_only: bool = False) -> dict:
        """Use MyCard's scripts, card DB and pre-release package as they were at unix time `when`.

        Default: git history of mycard/ygopro-scripts, mycard/ygopro-database and the pre-release repo, falling
        back to `mc/bundle` when a repo has no history (a vast box). `bundle_only=True` forces the frozen bundle on
        this machine too, returns the full 40-hex revisions, verifies every materialised CDB blob against the
        manifest and records its SHA-256 (ADR 0013 §6). A listed CDB that cannot be read is a startup error in both
        modes; the old code silently continued with a partial card set.
        """
        if bundle_only:
            bundle = self.mc / "bundle"
            self.trees = {k: SnapshotTree(bundle, k) for k in ("scripts", "db", "pre")}
        elif self.git is None:
            bundle = self.mc / "bundle"  # used when the repos' history is absent (a vast box)
            self.trees = {k: GitTree(self.mc / d) if (self.mc / d / ".git").exists() else SnapshotTree(bundle, k)
                          for k, d in (("scripts", "scripts"), ("db", "dbhist"), ("pre", "prdb"))}  # fmt: skip
        revs = {k: t.rev(when) for k, t in self.trees.items()}
        if bundle_only:
            bad = [f"{k} {rev}" for k, rev in revs.items() if len(rev) != 40]
            if bad:
                raise ValueError(f"bundle-only as_of resolved a short revision: {bad}")
        cache = self.mc / "cdb"
        cache.mkdir(exist_ok=True)
        cards: dict[int, tuple] = {}
        self.cdb_paths: list[Path] = []
        self.cdb_sha256: dict[str, str] = {}
        cdbs = [("db", "locales/zh-CN/cards.cdb")] + [("pre", f) for f in sorted(self.trees["pre"].ls(revs["pre"])) if f.endswith(".cdb")]
        for k, f in cdbs:
            out = cache / f"{k}-{revs[k][:10]}-{f.replace('/', '_')}"
            if bundle_only or isinstance(self.trees[k], SnapshotTree):
                # make_bundle.py keeps CDB bytes out of `blobs`; the cache file is the materialised blob and is
                # checked against the manifest's Git SHA-1 (ADR 0013 §6: a missing or corrupt file is a startup error)
                sha = self.trees[k].files[revs[k]].get(f)
                if sha is None:
                    raise ValueError(f"as_of({when}): {f!r} is not listed for {k} {revs[k]} in the bundle")
                if out.exists():
                    data = out.read_bytes()
                else:
                    try:
                        data = self.trees[k].read(revs[k], f)
                    except OSError as e:
                        raise ValueError(
                            f"as_of({when}): CDB {out} is not materialised and the bundle stores no blob for it; "
                            f"materialise the paths listed in {self.mc / 'bundle' / 'cdbs.txt'}") from e
                if git_blob_sha1(data) != sha:
                    raise ValueError(f"as_of({when}): {out} is not the pinned {k} {revs[k]} blob {sha}")
                if not out.exists():
                    out.write_bytes(data)
                data_sha = sha256_bytes(data)
            else:
                data = self.trees[k].read(revs[k], f)
                if data is None:
                    raise ValueError(f"as_of({when}): bundle file {f!r} at {k} {revs[k]} is missing")
                if out.exists():
                    if sha256_bytes(out.read_bytes()) != sha256_bytes(data):
                        raise ValueError(f"as_of({when}): cached CDB {out} differs from the pinned {k} {revs[k]} bytes")
                else:
                    out.write_bytes(data)
                data_sha = sha256_bytes(data)
            _load_cdb(out, cards)
            self.cdb_paths.append(out)
            self.cdb_sha256[str(out)] = data_sha
        self.cards, self.git = cards, revs
        doc = {"revs": revs if bundle_only else {k: v[:10] for k, v in revs.items()},
               "cdbs": len(cdbs), "cards": len(cards), "cdb_sha256": self.cdb_sha256}
        if bundle_only:
            doc["bundle_manifest_sha256"] = sha256_bytes((self.mc / "bundle" / "manifest.json").read_bytes())
        return doc

    def _script(self, name: bytes, ln) -> int:
        base = Path(name.decode()).name
        data = None
        if self.git is not None:
            data = self.trees["pre"].read(self.git["pre"], f"script/{base}") or self.trees["scripts"].read(self.git["scripts"], base)
        elif (self.scripts / base).is_file():
            data = (self.scripts / base).read_bytes()
        if data is None:
            ln[0] = 0
            return 0
        buf = ct.create_string_buffer(data, len(data))
        self._bufs.append(buf)  # the core reads it after we return
        ln[0] = len(data)
        return ct.addressof(buf)

    def _card(self, code: int, out) -> int:
        cd = out.contents
        ct.memset(out, 0, ct.sizeof(CardData))
        cd.code = code
        row = self.cards.get(code)
        if row is None:
            self.missing.add(code)
            return 0
        alias, setcode, typ, atk, df, level, race, attr = row
        k = 0
        while setcode and k < SIZE_SETCODE:
            if setcode & 0xFFFF:
                cd.setcode[k] = setcode & 0xFFFF
                k += 1
            setcode >>= 16
        cd.type, cd.attack, cd.race, cd.attribute = typ, atk, race, attr
        cd.defense, cd.link_marker = (0, df) if typ & TYPE_LINK else (df, 0)
        cd.level, cd.lscale, cd.rscale = level & 0xFF, (level >> 24) & 0xFF, (level >> 16) & 0xFF
        alternative = alias and alias < code + 20 and code < alias + 20
        if code == 5405695 or (alias and not typ & TYPE_TOKEN and not alternative):
            cd.rule_code, alias = alias, 0
        cd.alias = alias
        return 0

    def replay(self, r: dict, dump=None, max_steps: int = 200000, hook=None, on_buffer=None,
               pass_k: bool = False) -> dict:
        """`hook(buffer, response)` sees each waiting buffer and the recorded response fed to it;
        `on_buffer(pd, buffer, response or None[, k])` sees every non-empty buffer (response: the one about to be
        fed; with `pass_k=True`, `k` is the index of that response, i.e. `responses_used` before it).
        Returning True from on_buffer stops before feeding a response and records `requested_cut`."""
        L = self.lib
        self.missing = set()
        if r["seeds"] is not None:
            pd = L.create_duel_v2((ct.c_uint32 * SEED_COUNT)(*r["seeds"]))
        else:
            raise ValueError("yrp1 seeding not implemented")
        for p in (0, 1):
            L.set_player_info(pd, p, r["lp"], r["hand"], r["draw"])
        if r["flag"] & F_TAG:
            order = [(0, False), (1, True), (2, False), (3, True)]  # replay_mode.cpp: decks 1 / 3 are tag partners
            for i, tag in order:
                pl = 0 if i < 2 else 1
                main, extra = r["decks"][i]
                for c in main:
                    L.new_tag_card(pd, c, pl, LOC_DECK) if tag else L.new_card(pd, c, pl, pl, LOC_DECK, 0, POS_FACEDOWN_DEFENSE)
                for c in extra:
                    L.new_tag_card(pd, c, pl, LOC_EXTRA) if tag else L.new_card(pd, c, pl, pl, LOC_EXTRA, 0, POS_FACEDOWN_DEFENSE)
        else:
            for i in (0, 1):
                main, extra = r["decks"][i]
                for c in main:
                    L.new_card(pd, c, i, i, LOC_DECK, 0, POS_FACEDOWN_DEFENSE)
                for c in extra:
                    L.new_card(pd, c, i, i, LOC_EXTRA, 0, POS_FACEDOWN_DEFENSE)
        L.start_duel(pd, r["duel_flag"])
        buf = ct.create_string_buffer(0x20000)
        k, outcome, steps, fed_last = 0, None, 0, False
        while steps < max_steps:
            steps += 1
            res = L.process(pd)
            n = res & P_LEN
            data = b""
            if n:
                L.get_message(pd, buf)
                data = buf.raw[:n]
            if dump is not None:
                dump.write(json.dumps({"hex": data.hex(), "flag": res >> 28, "resp": k}) + "\n")
            if fed_last and data[:1] == bytes([MSG_RETRY]):
                outcome = "retry"
                break
            fed_last = False
            if on_buffer is not None and n:
                waits = bool(res & P_WAITING) and k < len(r["responses"])
                resp = r["responses"][k] if waits else None
                cut = on_buffer(pd, data, resp, k) if pass_k else on_buffer(pd, data, resp)
                if cut is True:
                    outcome = "requested_cut"
                    break
            if res & P_END:
                outcome = "end" if k == len(r["responses"]) else "leftover"
                break
            if res & P_WAITING and n:  # replay_mode.cpp answers only a select message, never a bare wait
                if k >= len(r["responses"]):
                    outcome = "out_of_responses"
                    break
                if hook is not None:
                    hook(data, r["responses"][k])
                feed_response(L, pd, r["responses"][k])
                k += 1
                fed_last = True
        L.end_duel(pd)
        return {"outcome": outcome or "step_cap", "responses_used": k, "responses": len(r["responses"]),
                "missing_cards": sorted(self.missing), "steps": steps}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("replays", nargs="+", type=Path)
    ap.add_argument("--mc", type=Path, default=Path("data/cache/mycard/src"))
    ap.add_argument("--dump", type=Path, default=None)
    ap.add_argument("--asof", action="store_true", help="scripts / card DB / pre-release cards as of each recording date")
    ap.add_argument("--try-dates", default="",
                    help="with --asof: comma-separated YYYY-MM-DD tried in order when a replay desyncs or misses cards "
                         "(MyCard's 2026-11 dump stamps every replay 2026-08-01, NOTEBOOK 2026-11-16)")  # fmt: skip
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    tries = [int(datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=UTC).timestamp()) + 86399
             for d in a.try_dates.split(",") if d]  # fmt: skip
    if tries and not a.asof:
        ap.error("--try-dates needs --asof")
    core = Core(a.mc)
    rows = []
    for i, path in enumerate(a.replays):
        try:
            r = parse(path.read_bytes())
        except (ValueError, lzma.LZMAError, struct.error) as e:
            rows.append({"file": path.name, "error": str(e)})
            print(f"{i + 1}/{len(a.replays)} {path.name}: parse error {e}", flush=True)
            continue
        whens = [r["start_time"]] + tries if a.asof else [None]
        best = None
        for n, when in enumerate(whens, 1):
            dump = None
            if a.dump is not None:
                a.dump.mkdir(parents=True, exist_ok=True)
                dump = open(a.dump / f"{path.stem}.jsonl", "w")
            env = core.as_of(when) if when is not None else {}
            if when is not None:
                env["asof"] = datetime.fromtimestamp(when, UTC).strftime("%Y-%m-%d")
            try:
                res = core.replay(r, dump)
            except ValueError as e:
                res = {"outcome": f"unsupported: {e}"}
            finally:
                if dump is not None:
                    dump.close()
            good = res["outcome"] in ("end", "out_of_responses")
            key = (good, not res.get("missing_cards"), res.get("responses_used", 0))
            if best is None or key > best[0]:
                best = (key, env, res)
            if good and not res.get("missing_cards"):
                break
        _, env, res = best
        if a.asof:
            env["tries"] = n
        row = {"file": path.name, "format": r["id"], "version": hex(r["version"]), "flag": r["flag"], "tag": bool(r["flag"] & F_TAG),
               "names": r["names"], "lp": r["lp"], "hand": r["hand"], "draw": r["draw"], "duel_flag": hex(r["duel_flag"]),
               "main": [len(d[0]) for d in r["decks"]], "extra": [len(d[1]) for d in r["decks"]], **env, **res}  # fmt: skip
        rows.append(row)
        if a.out is not None:  # partial results survive a replay that hangs inside the core
            a.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        print(f"{i + 1}/{len(a.replays)} {path.name}: {r['id']} v{r['version']:#x} {res['outcome']} "
              f"{res.get('responses_used')}/{res.get('responses')} missing {len(res.get('missing_cards', []))}" + (f" asof {env['asof']} ({env['tries']} tries)" if env else ""), flush=True)  # fmt: skip
    ok = [r for r in rows if r.get("outcome") in ("end", "out_of_responses")]
    bad = [r for r in rows if r.get("outcome") in ("retry", "leftover", "step_cap")]
    print(f"replayed {len(ok)}, desynced {len(bad)}, other {len(rows) - len(ok) - len(bad)} of {len(rows)}", flush=True)
    if a.out is not None:
        a.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
