"""Isolated copies of saved-game fixtures used by the Games and Export checks."""

import json
import shutil
import sqlite3
from collections import deque
from contextlib import closing, contextmanager
from html import escape
from pathlib import Path


class GateDiagnostics:
    """Keep the latest UI and socket evidence available after browser teardown."""

    def __init__(self, out: Path):
        self.out = out
        self.replies = deque(maxlen=20)
        self.requests = deque(maxlen=20)
        self.socket_events = deque(maxlen=20)
        self.pages = {}
        self.screenshots = {}
        self.capture_errors = []

    def watch(self, page, label: str = "app") -> None:
        self.pages[label] = page

        def attach(socket):
            self.socket_events.append({"client": label, "event": "open"})
            socket.on("framereceived", lambda raw: self.reply(label, raw))
            socket.on("framesent", lambda raw: self.requests.append(self.frame(label, raw)))
            socket.on("close", lambda *_: self.socket_events.append({"client": label, "event": "close"}))
            socket.on("socketerror", lambda error: self.socket_events.append(
                {"client": label, "event": "error", "detail": str(error)}
            ))

        page.on("websocket", attach)
        page.on("pageerror", lambda error: self.socket_events.append(
            {"client": label, "event": "pageerror", "detail": str(error)}
        ))

    @staticmethod
    def frame(label: str, raw: str | bytes | dict) -> dict:
        if isinstance(raw, dict):
            # Direct helpers may already have decoded their reply.
            return {"client": label, "t": raw.get("t"), "raw": json.dumps(raw)}
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        return {"client": label, "t": parsed.get("t") if isinstance(parsed, dict) else None, "raw": raw}

    def reply(self, label: str, raw: str | bytes | dict) -> None:
        self.replies.append(self.frame(label, raw))

    def snapshot(self) -> None:
        for label, page in self.pages.items():
            if page.is_closed():
                continue
            try:
                self.screenshots[label] = page.screenshot(timeout=4000)
            except Exception as error:
                self.capture_errors.append(f"{label}: {error}")

    @contextmanager
    def live(self):
        try:
            yield
        except (Exception, SystemExit):
            self.snapshot()
            raise

    def write_failure(self, error: str) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "failure.log").write_text(error.rstrip() + "\n")
        for name, entries in (
            ("replies", self.replies), ("requests", self.requests), ("events", self.socket_events),
        ):
            (self.out / f"last-ws-{name}.json").write_text(json.dumps(list(entries), indent=2) + "\n")
        if not self.screenshots:
            # A startup failure can happen before the test has an app page.
            try:
                from playwright.sync_api import sync_playwright

                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch()
                    page = browser.new_page()
                    page.set_content("<h1>G4 failure before an app screenshot</h1><pre>" + escape(error) + "</pre>")
                    self.screenshots["diagnostic"] = page.screenshot(timeout=4000)
                    browser.close()
            except Exception as exc:
                self.capture_errors.append(str(exc))
        for label, png in self.screenshots.items():
            (self.out / f"failure-{label}.png").write_bytes(png)
        if self.capture_errors:
            (self.out / "screenshot-errors.log").write_text("\n".join(self.capture_errors) + "\n")


def copy_records(source: Path, destination: Path) -> Path:
    source = source.resolve(strict=True)
    destination = destination.resolve()
    def ignore_sidecars(directory, names):
        return {name for name in names if name.startswith("index.sqlite")
                and (Path(directory) == source or name != "index.sqlite")}

    shutil.copytree(source, destination, ignore=ignore_sidecars)
    shutil.copyfile(source.parent / "install_id", destination.parent / "install_id")
    uri = (source / "index.sqlite").as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(uri, uri=True)) as original,
        closing(sqlite3.connect(destination / "index.sqlite")) as db,
    ):
        original.backup(db)
        for id_, path in db.execute("SELECT id, path FROM matches").fetchall():
            old = Path(path)
            # The fixture may have been staged on a different machine. Older
            # app indexes can point into the nested LAN host directory.
            relative = Path("rooms", old.name) if old.parent.name == "rooms" else Path(old.name)
            db.execute("UPDATE matches SET path = ? WHERE id = ?", (str(destination / relative), id_))
        db.commit()
    return destination


def write_record(path: Path, record: dict) -> None:
    import gzip

    path.write_bytes(gzip.compress(json.dumps(record).encode(), mtime=0))


def old_app_records(destination: Path) -> None:
    """Model the old app index and the three ways LAN records could be filed."""
    import gzip
    import json

    root = Path(__file__).resolve().parents[2]
    rooms = destination / "rooms"
    rooms.mkdir(parents=True)
    identity = "a94cb12f333c49ff8146d7a84be57e779"
    (destination.parent / "install_id").write_text(identity + "\n")
    with closing(sqlite3.connect(destination / "index.sqlite")) as db:
        db.execute("CREATE TABLE matches (id TEXT PRIMARY KEY, path TEXT)")
        for ordinal in range(1, 4):
            sample = root / f"config/samples/games/sample-{ordinal}.match.json.gz"
            with gzip.open(sample, "rt") as stream:
                record = json.load(stream)
            record["id"] = f"legacy-local-{ordinal}"
            record["created"] = f"2026-12-01T00:00:0{ordinal}Z"
            for seat in record["seats"]:
                if seat["type"] == "human":
                    seat["player"] = identity
            path = destination / f"{record['id']}.match.json.gz"
            write_record(path, record)
            db.execute("INSERT INTO matches VALUES (?, ?)", (record["id"], str(path)))
            # Keep the verified engine replay from the sample. Change its
            # ownership fields to the historical two-remote-seat LAN layout.
            record["id"] = ("lan-indexed", "lan-nested", "lan-unlisted")[ordinal - 1]
            record["created"] = f"2026-11-01T00:00:0{ordinal}Z"
            record["app"] = "decklight-edopro-host/0.4.0"
            record["mode"] = "lan"
            record["practice"] = False
            record["seats"] = [{"type": "remote", "client": "fixture"} for _ in range(2)]
            path = rooms / f"{record['id']}.match.json.gz"
            write_record(path, record)
            if ordinal == 1:
                db.execute("INSERT INTO matches VALUES (?, ?)", (record["id"], str(path)))
            elif ordinal == 2:
                with closing(sqlite3.connect(rooms / "index.sqlite")) as nested:
                    nested.execute("CREATE TABLE matches (id TEXT PRIMARY KEY, path TEXT)")
                    nested.execute("INSERT INTO matches VALUES (?, ?)", (record["id"], str(path)))
                    nested.commit()
        db.commit()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the old-app records fixture for G4")
    parser.add_argument("destination", type=Path)
    old_app_records(parser.parse_args().destination.resolve())
