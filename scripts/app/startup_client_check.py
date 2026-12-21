"""Client-side staged-startup check (smoke-sized).

Serves `web/` with the same static server as web_screens.py, stubs `WebSocket` with a fake that delivers one
`lobby` frame, and answers `/__ready` per scenario. Asserts the Start note/state contract without a real server:

  1. `/__ready` 404 (plain server): everything ready, Start enabled, no note.
  2. `staged:true` with the bot still loading: "Preparing the bot…" under Start, Start disabled, lobby usable.
  3. `staged:true`, product blocked but raw ready: the server's error under Start (role=alert), lobby stays,
     the socket stays open; switching Bot strength to Random enables Start and removes the note.
  4. `staged:true` then ready on a later poll: Start enables and the note disappears without a reload.
  5. Multiplayer while its room scan is in flight (the scan button carries `aria-busy`): the bottom bar
     (Play · Puzzles · Decks · Ask) is still there — the shell must not vanish because a tab is busy.

Exit 1 on any failed assertion, page error or console error.
"""

import functools
import http.server
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
LOBBY = json.loads((WEB / "mock" / "92-lobby-loading-bot.json").read_text())

PENDING = {
    "ready": False, "failed": False, "client": True, "msg": "", "staged": True,
    "library": True, "cards": False,
    "bot": {"nets": False, "belief": False, "raw": False, "done": False, "blocked": False, "error": None},
}
PRODUCT_BLOCKED = {
    "ready": True, "failed": False, "client": True,
    "msg": "belief search failed: no model at data/cache/onnx/tw40", "staged": True,
    "library": True, "cards": True,
    "bot": {"nets": False, "belief": False, "raw": True, "done": True, "blocked": True,
            "error": "belief search failed: no model at data/cache/onnx/tw40"},
}
ALL_READY = {
    "ready": True, "failed": False, "client": True, "msg": "", "staged": True,
    "library": True, "cards": True,
    "bot": {"nets": True, "belief": True, "raw": True, "done": True, "blocked": False, "error": None},
}
LEGACY = {"ready": True, "failed": False, "client": True, "msg": "", "staged": False}


def serve():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(WEB))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, port


def ws_stub():
    """A WebSocket that opens, sends one lobby frame, and records what the client sends."""
    return """
window.__sent = [];
window.__closed = false;
window.__lobby = %s;
class FakeWebSocket {
  constructor(url) {
    this.url = url;
    this.readyState = 0;
    window.__fakeWS = this;
    setTimeout(() => {
      if (this.readyState === 3) return;
      this.readyState = 1;
      if (this.onopen) this.onopen();
      setTimeout(() => {
        if (this.readyState !== 1) return;
        window.__lobbyDelivered = true;
        if (this.onmessage) this.onmessage({data: JSON.stringify(window.__lobby)});
      }, 25);
    }, 25);
  }
  send(s) { window.__sent.push(JSON.parse(s)); }
  close() {
    this.readyState = 3;
    window.__closed = true;
    if (this.onclose) this.onclose({code: 1000});
  }
}
FakeWebSocket.CONNECTING = 0;
FakeWebSocket.OPEN = 1;
FakeWebSocket.CLOSING = 2;
FakeWebSocket.CLOSED = 3;
window.WebSocket = FakeWebSocket;
""" % json.dumps(LOBBY)


def start_state(page):
    return page.evaluate("""() => {
      const b = document.querySelector('#startbtn');
      const n = document.querySelector('#startnote');
      return {
        lobby: !!document.querySelector('#lobby'),
        disabled: b ? !!b.disabled : null,
        describedby: b ? b.getAttribute('aria-describedby') : null,
        note: n ? n.textContent.trim() : null,
        role: n ? n.getAttribute('role') : null,
        underStart: !!(n && n.closest('#startwrap')),
      };
    }""")


def await_start(page):
    page.wait_for_selector("#startbtn", state="attached")
    # The fake socket's lobby frame lands shortly after the socket opens.
    page.wait_for_function("() => !!document.querySelector('#lobby #startbtn')", timeout=5000)


def people_state(page):
    return page.evaluate("""() => {
      const lobby = document.querySelector('#lobby');
      return {
        lobby: !!lobby,
        bar: !!document.querySelector('#lobby > .bbar'),
        tabs: Array.from(document.querySelectorAll('#lobby > .bbar button')).map((b) => b.getAttribute('data-tab')),
        busy: !!document.querySelector('#lobby [aria-busy="true"]'),
        looking: !!lobby && /Looking for rooms/.test(lobby.textContent || ""),
        scanned: (window.__sent || []).some((m) => m.t === "room_scan"),
      };
    }""")


def check(cond, msg, errors):
    if not cond:
        errors.append(msg)


def run_scenario(pw, base, name, responses, errors, query="t=test-token", wait_for="#lobby #startbtn"):
    browser = pw.chromium.launch(**_launch_kwargs_impl())
    ctx = browser.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True)
    page = ctx.new_page()
    page.on("pageerror", lambda e: errors.append(f"{name}: pageerror: {e}"))

    def on_console(m):
        if m.type != "error":
            return
        # A 404 from /__ready is the documented "plain server" answer, and Chromium logs it as a failed resource.
        if "__ready" in ((m.location or {}).get("url") or ""):
            return
        errors.append(f"{name}: console-error: {m.text}")

    page.on("console", on_console)

    queue = list(responses)

    def ready_route(route):
        if not queue:
            body = responses[-1]
        elif len(queue) == 1:
            body = queue[0]
        else:
            body = queue.pop(0)
        if body is None:
            route.fulfill(status=404, body="")
        else:
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    page.route("**/__ready", ready_route)
    page.add_init_script(ws_stub())
    page.goto(base + "?" + query, wait_until="domcontentloaded")
    page.wait_for_function("() => window.__lobbyDelivered === true", timeout=5000)
    page.wait_for_selector(wait_for, state="attached", timeout=5000)
    return browser, ctx, page


def run(base, errors, results):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        # 1. No /__ready (404) on a laptop/plain server: everything is ready at once.
        browser, ctx, page = run_scenario(pw, base, "legacy-404", [None], errors)
        try:
            page.wait_for_timeout(300)
            s = start_state(page)
            check(s["lobby"], "legacy-404: no lobby", errors)
            check(s["disabled"] is False, f"legacy-404: Start is not enabled ({s})", errors)
            check(s["note"] is None, f"legacy-404: unexpected note ({s})", errors)
            results["legacy-404"] = s
        finally:
            ctx.close(); browser.close()

        # 2. Staged, bot still loading: the note is under Start and Start is off; the rest of the lobby works.
        browser, ctx, page = run_scenario(pw, base, "bot-pending", [PENDING], errors)
        try:
            s = start_state(page)
            check(s["lobby"], "bot-pending: no lobby", errors)
            check(s["note"] == "Preparing the bot…", f"bot-pending: note is not 'Preparing the bot…' ({s})", errors)
            check(s["role"] == "status", f"bot-pending: note role is not status ({s})", errors)
            check(s["underStart"], f"bot-pending: note is not in #startwrap ({s})", errors)
            check(s["disabled"] is True, f"bot-pending: Start is not disabled ({s})", errors)
            check(s["describedby"] == "startnote", f"bot-pending: no aria-describedby ({s})", errors)
            check(page.evaluate("!!document.querySelector('.bbar [data-tab=decks]')"),
                  "bot-pending: the lobby tabs are not usable", errors)
            results["bot-pending"] = s
        finally:
            ctx.close(); browser.close()

        # 3. Product blocked, Fast raw ready: per-mode error under Start, lobby and socket stay; Random enables Start.
        browser, ctx, page = run_scenario(pw, base, "bot-error", [PRODUCT_BLOCKED], errors)
        try:
            s = start_state(page)
            check(s["lobby"], "bot-error: the lobby was replaced", errors)
            check(s["disabled"] is True, f"bot-error: Start is not disabled ({s})", errors)
            check(s["role"] == "alert", f"bot-error: note role is not alert ({s})", errors)
            check(bool(s["note"]) and "belief" in s["note"], f"bot-error: server error not shown ({s})", errors)
            check(page.evaluate("window.__closed === false"), "bot-error: the bot error closed the socket", errors)
            page.locator('[data-act="opts"]').click()
            page.locator('[data-mode="random"]').click()
            page.wait_for_timeout(150)
            r = start_state(page)
            check(r["disabled"] is False, f"bot-error: Random did not enable Start ({r})", errors)
            check(r["note"] is None, f"bot-error: Random kept a note ({r})", errors)
            results["bot-error"] = {"before": s, "afterRandom": r}
        finally:
            ctx.close(); browser.close()

        # 4. Staged pending, then ready on a later poll: the note clears and Start enables with no reload.
        # (Two pending answers: boot and onOpen each start a poll; the survivor then asks again after 400 ms.)
        browser, ctx, page = run_scenario(pw, base, "poll-ready", [PENDING, PENDING, ALL_READY, ALL_READY], errors)
        try:
            first = start_state(page)
            check(first["disabled"] is True, f"poll-ready: Start enabled before ready ({first})", errors)
            page.wait_for_function(
                "() => document.querySelector('#startbtn') && !document.querySelector('#startbtn').disabled",
                timeout=5000,
            )
            last = start_state(page)
            check(last["note"] is None, f"poll-ready: note stayed after ready ({last})", errors)
            results["poll-ready"] = {"before": first, "after": last}
        finally:
            ctx.close(); browser.close()

        # 5. Multiplayer with its room scan in flight: the scan button is aria-busy, and the app shell (bottom bar)
        #    must stay. (`?ltab=people` is the documented screenshot/tab hook; Online is the default segment now, and
        #    the Nearby scan lives on Local.)
        browser, ctx, page = run_scenario(pw, base, "multiplayer-scanning", [ALL_READY], errors,
                                          query="t=test-token&ltab=people", wait_for="#lobby > .bbar")
        try:
            page.locator('[data-act="online:tab"][data-tab="local"]').click()
            page.wait_for_timeout(300)
            s = people_state(page)
            check(s["lobby"], "multiplayer-scanning: no lobby", errors)
            check(s["bar"], f"multiplayer-scanning: the bottom bar is missing while scanning ({s})", errors)
            check(len(s["tabs"]) == 4 and s["tabs"][0] in ("play", "people") and s["tabs"][1:] == ["puzzles", "decks", "ask"],
                  f"multiplayer-scanning: bottom bar tabs are {s['tabs']}", errors)
            check(s["busy"], f"multiplayer-scanning: the scan did not render as busy ({s})", errors)
            check(s["looking"], f"multiplayer-scanning: no 'Looking for rooms…' ({s})", errors)
            check(s["scanned"], f"multiplayer-scanning: the client sent no room_scan ({s})", errors)
            results["multiplayer-scanning"] = s
        finally:
            ctx.close(); browser.close()


def _launch_kwargs_impl():
    import os

    env = os.environ.get("CHROME_EXE")
    if env:
        return {"executable_path": env}
    ms = Path.home() / ".cache" / "ms-playwright"
    for cand in sorted(ms.glob("chromium-*/chrome-linux*/chrome"), reverse=True):
        return {"executable_path": str(cand)}
    return {}


def main() -> int:
    OUT = ROOT / "data" / "cache" / "web-screens"
    OUT.mkdir(parents=True, exist_ok=True)
    httpd, port = serve()
    base = f"http://127.0.0.1:{port}/index.html"
    errors: list[str] = []
    results: dict[str, object] = {}
    try:
        run(base, errors, results)
        # One PNG of the pending state for the report (not committed).
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            browser = pw.chromium.launch(**_launch_kwargs_impl())
            ctx = browser.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True)
            page = ctx.new_page()
            page.route("**/__ready", lambda r: r.fulfill(
                status=200, content_type="application/json", body=json.dumps(PENDING)))
            page.add_init_script(ws_stub())
            page.goto(base + "?t=test-token", wait_until="domcontentloaded")
            await_start(page)
            page.wait_for_timeout(300)
            page.screenshot(path=str(OUT / "92-start-note-pending.png"))
            # The same start, on Multiplayer while its room scan runs: the app shell (bottom bar) is already there.
            page.goto(base + "?t=test-token&ltab=people", wait_until="domcontentloaded")
            page.wait_for_function("() => window.__lobbyDelivered === true", timeout=5000)
            page.wait_for_selector("#lobby > .bbar", state="attached", timeout=5000)
            page.wait_for_timeout(150)
            page.screenshot(path=str(OUT / "93-multiplayer-scanning.png"))
            ctx.close(); browser.close()
    finally:
        httpd.shutdown()
    for name, r in results.items():
        print(f"{name}: {json.dumps(r, default=str)}", flush=True)
    if errors:
        print("ERRORS:", flush=True)
        for e in errors:
            print(f"  {e}", flush=True)
        return 1
    print(f"ok: staged startup client states in {OUT / '92-start-note-pending.png'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
