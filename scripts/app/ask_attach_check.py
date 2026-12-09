"""Exercise the Ask composer, attachments and expanded tool results, then follow the same sample in Game Analysis.
A fake OpenAI-compatible endpoint records the attachment request and calls the real replay tools.
Screenshots of each step go to <out_dir>.
    uv run --no-project --with playwright==1.57.0 python -u scripts/app/ask_attach_check.py <out_dir>"""
import json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path.cwd(); out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
PHOTO = next((ROOT / "data/cache/pics/full").glob("*.jpg"))
seen = []


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, body, ctype="application/json"):
        b = body.encode(); self.send_response(200); self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        self.reply(json.dumps({"data": [{"id": "fake"}]}))

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["content-length"])))
        seen.append(req)
        chunk = {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "That card is [[Ash Blossom & Joyous Spring|Ash Blossom]]."}, "finish_reason": None}]}
        end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        if req.get("stream"):
            if req["messages"][-1]["role"] == "user":
                tools = [("card", {"code": 14558127}), ("key_turns", {"record": "sample-1"}),
                         ("timeline", {"record": "sample-1"}), ("game_metrics", {"record": "sample-1"}),
                         ("decisions", {"record": "sample-1", "step": 76}), ("board", {"record": "sample-1", "step": 76}),
                         ("belief", {"record": "sample-1", "step": 76})]
                chunk["choices"][0]["delta"] = {"role": "assistant", "tool_calls": [
                    {"index": i, "id": f"call_{len(seen)}_{name}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}} for i, (name, args) in enumerate(tools)
                ]}
                end["choices"][0]["finish_reason"] = "tool_calls"
            self.reply("data: " + json.dumps(chunk) + "\n\ndata: " + json.dumps(end) + "\n\ndata: [DONE]\n\n", "text/event-stream")
        else:
            self.reply(json.dumps({"choices": [{"index": 0, "message": chunk["choices"][0]["delta"], "finish_reason": "stop"}],
                                   "usage": end["usage"]}))


fake = ThreadingHTTPServer(("127.0.0.1", 8819), Fake)
threading.Thread(target=fake.serve_forever, daemon=True).start()
(out / "ask").mkdir(exist_ok=True)
(out / "ask/settings.json").write_text(json.dumps({"preset": "custom", "model": "fake", "base_url": "http://127.0.0.1:8819/v1"}))
server = os.environ.get("DECKLIGHT_SERVE", str(ROOT / "rust/target/release/decklight-serve"))
srv = subprocess.Popen([server, "--port", "8818", "--token", "smoke", "--ask-dir", str(out / "ask"),
                        "--records", str(out / "records")], stdout=open(out / "server.log", "wb"), stderr=subprocess.STDOUT)
problems = []
try:
    time.sleep(3)
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport={"width": 412, "height": 915}, has_touch=True)
        pg.on("pageerror", lambda e: problems.append("page error: " + str(e)))
        pg.goto("http://127.0.0.1:8818/?t=smoke"); pg.wait_for_selector(".bbar svg", timeout=60000)
        pg.click('[data-tab="ask"]'); pg.wait_for_selector(".ak-plus"); pg.wait_for_timeout(1000)
        print("step: open the attach sheet", flush=True)
        pg.tap(".ak-plus"); pg.wait_for_selector(".ak-arow"); pg.wait_for_timeout(400); pg.screenshot(path=str(out / "1-sheet.png"))
        print("step: attach a card", flush=True)
        pg.tap('[data-act="ask:attach-card"]'); pg.fill("#akattq", "Ash Blossom"); pg.wait_for_selector('[data-act="ask:attach-pick"][data-kind="card"]', timeout=15000)
        pg.wait_for_timeout(300); pg.screenshot(path=str(out / "2-card.png"))
        pg.tap('[data-act="ask:attach-pick"][data-kind="card"]'); pg.wait_for_timeout(500)
        if pg.locator("#akin").evaluate("(el) => el === document.activeElement"):
            problems.append("picking a card focused the composer after a touch")
        print("step: attach a sample game", flush=True)
        pg.tap(".ak-plus"); pg.tap('[data-act="ask:attach-game"]')
        pg.wait_for_selector('[data-act="ask:attach-pick"][data-kind="game"]', timeout=60000); pg.wait_for_timeout(300)
        pg.screenshot(path=str(out / "3-game.png"))
        pg.locator('[data-act="ask:attach-pick"][data-kind="game"]').first.tap(); pg.wait_for_timeout(500)
        if pg.locator(".ak-box").evaluate("(el) => getComputedStyle(el).boxShadow") != "none":
            problems.append("picking a game left a focus ring on the composer")
        print("step: attach a photo", flush=True)
        pg.tap(".ak-plus"); pg.tap('[data-act="ask:attach-photo"]'); pg.wait_for_timeout(300); pg.screenshot(path=str(out / "4-photo.png"))
        with pg.expect_file_chooser() as fc:
            pg.tap('[data-act="ask:photo-pick"]')
        fc.value.set_files(str(PHOTO))
        pg.wait_for_function("document.querySelectorAll('.ak-composer .ak-chip').length === 3", timeout=15000)
        pg.fill("#akin", "What does this card do against this deck?"); pg.wait_for_timeout(300)
        if pg.locator("#akin").evaluate("(el) => el !== document.activeElement || getComputedStyle(el).outlineStyle !== 'none'"):
            problems.append("the focused Ask text field has an outline or was not focused")
        pg.screenshot(path=str(out / "5-composer.png"))
        print("step: send", flush=True)
        pg.tap(".ak-send"); pg.wait_for_selector(".ak-a", timeout=30000); pg.wait_for_timeout(1500)
        pg.screenshot(path=str(out / "6-sent.png"))
        chips = pg.locator(".ak-q .ak-chip").count()
        thumb = pg.locator(".ak-q .ak-chip i").count()
        if chips != 3: problems.append(f"the sent question shows {chips} chips, not 3")
        if thumb != 1: problems.append(f"the sent question shows {thumb} photo thumbnails, not 1")
        if pg.locator(".ak-composer .ak-chip").count(): problems.append("the composer kept its chips after sending")
        link = pg.locator('.ak-a .ak-card[data-code="14558127"]')
        if link.count() != 1 or link.inner_text() != "Ash Blossom":
            problems.append("the answer did not render the card alias as a link to the canonical card")
        print("step: expand replay tool outputs", flush=True)
        pg.tap(".ak-trail .sum")
        for name, detail in [("Card", "Ash Blossom"), ("Key turns", "Turn"), ("Timeline", "Turn 1"),
                             ("Game metrics", "Opening turn"), ("Decisions", "End phase"), ("Board", "Monsters"),
                             ("Known cards", "Opponent's hand")]:
            call = pg.get_by_role("button", name=name + " ·", exact=False).first
            call.tap()
            output = call.locator("xpath=../following-sibling::li[1]").locator(".out")
            if detail not in output.inner_text() or output.locator("pre").count():
                problems.append(f"{name} did not show the expected readable detail")
        timeline_call = pg.get_by_role("button", name="Timeline ·", exact=False).first
        timeline = timeline_call.locator("xpath=../following-sibling::li[1]").locator(".ak-tool-out")
        timeline.get_by_role("button", name="Show tool data").tap()
        if json.loads(timeline.locator("pre").inner_text())["summary"]["record"] != "sample-1":
            problems.append("expanding Timeline tool data lost its payload")
        timeline.get_by_role("button", name="Hide tool data").tap()
        pg.screenshot(path=str(out / "6-expanded-tools.png"))
        print("step: edit and ask again keeps the attachments", flush=True)
        n_before = len(seen)
        pg.tap(".ak-q"); pg.tap('[data-act="ask:editq"]'); pg.wait_for_timeout(400)
        if pg.locator(".ak-box").evaluate("(el) => getComputedStyle(el).boxShadow") != "none":
            problems.append("editing a sent question put a focus ring around the whole composer")
        kept = pg.locator(".ak-composer .ak-chip").count()
        if kept != 3: problems.append(f"editing the question kept {kept} chips, not 3")
        pg.fill("#akin", "And going second?"); pg.tap(".ak-send")
        pg.locator(".ak-turn").filter(has_text="And going second?").locator(".ak-a .ak-card").wait_for(timeout=60000)
        pg.screenshot(path=str(out / "7-edited.png"))
        if len(seen) == n_before: problems.append("the edited question was not sent")
        print("step: a new chat starts without attachments", flush=True)
        pg.tap(".ak-plus"); pg.tap('[data-act="ask:attach-card"]'); pg.fill("#akattq", "Maxx")
        pg.wait_for_selector('[data-act="ask:attach-pick"][data-kind="card"]', timeout=15000)
        pg.locator('[data-act="ask:attach-pick"][data-kind="card"]').first.tap(); pg.wait_for_timeout(300)
        pg.tap('[data-act="ask:new"]'); pg.wait_for_timeout(300)
        if pg.locator(".ak-composer .ak-chip").count(): problems.append("a new chat kept the old chat's attachments")
        print("step: navigate game analysis and draw the opening board", flush=True)
        pg.click('[data-tab="play"]')
        pg.click('.lsub [data-tab="games"]')
        pg.click('.gm-row[data-id="sample-1"]')
        pg.click('[data-act="games:analysis"]')
        pg.wait_for_selector(".gm-end")
        if pg.locator(".gm-anev, .gm-decs, .gm-anboard .ab-still, .gm-metrics").count():
            problems.append("analysis overview loaded rows or rendered a board before opening them")
        pg.screenshot(path=str(out / "8-analysis-overview.png"))
        pg.tap('[data-act="games:anboard"]')
        pg.wait_for_function("document.querySelector('.gm-anboard img')?.naturalWidth > 0", timeout=30000)
        pg.screenshot(path=str(out / "9-analysis-board.png"))
        pg.tap('.gm-anboard .ab-still')
        pg.wait_for_selector("#watch .w-stage iframe")
        pg.tap('#watch [data-w="close"]')
        pg.tap('[data-act="games:ansection"][data-view="turns"]')
        pg.wait_for_selector(".gm-anev .ev")
        if pg.locator(".gm-anev .ev").count() != 12:
            problems.append("turn 1's event list was not paged")
        page1 = pg.locator(".gm-anev").inner_text()
        pg.tap('[data-act="games:anpage"][data-dir="1"]')
        if pg.locator(".gm-anev").inner_text() == page1:
            problems.append("Next did not page through events")
        pg.select_option("#ganturn", "2")
        pg.wait_for_selector('.gm-anpager [data-dir="-1"]:disabled', state="attached")
        pg.tap('[data-act="games:anview"][data-view="decisions"]')
        pg.wait_for_selector('[data-act="games:anchoice"]')
        if pg.locator(".gm-decs .gm-opts").count():
            problems.append("decision options loaded before expanding a decision")
        pg.locator('[data-act="games:anchoice"]').first.tap()
        pg.wait_for_selector(".gm-decs .gm-opt")
        pg.screenshot(path=str(out / "10-analysis-decisions.png"))
        pg.tap('[data-act="games:ansection"][data-view="stats"]')
        pg.wait_for_selector(".gm-metrics")
        pg.tap('[data-act="games:xpanalysis"]')
        pg.tap('.gx [data-act="games:xpmake"]')
        pg.wait_for_selector(".gx-ready")
        mouse = b.new_page(viewport={"width": 412, "height": 915})
        mouse.goto("http://127.0.0.1:8818/?t=smoke")
        mouse.click('[data-tab="ask"]', timeout=60000)
        mouse.fill("#akin", "Focus check")
        if not mouse.evaluate("""matchMedia('(any-pointer: fine)').matches &&
            document.querySelector('#akin:focus-visible') &&
            getComputedStyle(document.querySelector('#akin')).outlineStyle === 'none'"""):
            problems.append("Ask text field focus has an outline in a fine-pointer browser")
        b.close()
finally:
    srv.kill(); fake.shutdown()

if not seen:
    problems.append("the fake model got no request")
for k, req in enumerate(seen):
    msgs = req["messages"]
    (out / f"request-{k}.json").write_text(json.dumps(req, indent=1)[:200000])
    # A follow-up can include prior rounds in history. Inspect only the most recent tool batch.
    batch = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("tool_calls")), None)
    calls = [c["function"]["name"] for c in msgs[batch]["tool_calls"]] if batch is not None else []
    tools = [json.loads(m["content"]) for m in msgs[batch + 1:] if m["role"] == "tool"] if batch is not None else []
    if msgs[-1]["role"] == "tool":
        if len(tools) != 7 or any("error" in t for t in tools):
            problems.append(f"request {k}: a replay tool round did not complete")
        continue
    # The photo is the last message (after the attached reads), so Gemma takes it as the question's image.
    parts = msgs[-1]["content"] if msgs[-1]["role"] == "user" else None
    if not isinstance(parts, list) or not any(x.get("type") == "image_url" and x["image_url"]["url"].startswith("data:image/jpeg;base64,") for x in parts):
        problems.append(f"request {k}: the last message is not the user's JPEG photo")
    print("attached calls", calls, "results", [json.dumps(t)[:80] for t in tools], flush=True)
    if sorted(calls) != ["card", "key_turns"]: problems.append(f"request {k}: unexpected attached tool round {calls}")
    if not any('selected record ID "sample-1"' in str(m.get("content")) for m in msgs if m["role"] == "user"):
        problems.append(f"request {k}: selected game ID is missing from the question")
    if not any(t.get("ref", {}).get("record") == "sample-1" for t in tools):
        problems.append(f"request {k}: key turns are missing the selected game ID")
    if any("error" in t for t in tools): problems.append("an attached read failed: " + str([json.dumps(t)[:200] for t in tools]))
    if any("attach" in m for m in msgs): problems.append("an `attach` key reached the provider")
print("problems", problems)
sys.exit(1 if problems else 0)
