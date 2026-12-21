"""Real-app screenshots of Create room (plan 2026-12-13 G4) in mock mode: the Online list, the sheet, More rules and the
owner's room, at 412 and 360. Run: uv run --no-project --with playwright==1.57.0 python scripts/app/create_room_shots.py web docs/ui/shots/create-room"""
import functools, http.server, json, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright
web, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
base = json.loads((web / "mock/93-online-fit.json").read_text())
fit = base["online"]["rooms"]["rooms"][0]["fit"]
lists = [{"hash": 287454020, "name": "TCG 2026.10"}, {"hash": 573785173, "name": "OCG 2026.10"},
         {"hash": 860116326, "name": "Traditional 2026.10"}, {"hash": 1146447479, "name": "Worlds 2026.10"}]
def online(create=None):
    d = json.loads(json.dumps(base))
    if create: d["online"]["create"] = create
    return d
c = {"lists": lists, "default_hash": 287454020, "fit": fit, "notes": "Bo1, no side"}
owner = {"t": "room", "role": "host", "origin": "created", "state": "waiting", "name": "Vegeta", "name_msg": "",
  "name_args": {}, "server": "eu.example.org:7911", "server_name": "EU Central · Casual", "room_id": 41234,
  "notes": "Bo1, no side", "password": True, "addresses": [], "start_ready": False, "starting": False,
  "rules": {"text": "TCG · 8000 LP · Master Rule 5", "mode": "mr5", "pool": "tcg", "best_of": 1, "lflist": 287454020,
    "lflist_name": "TCG 2026.10", "start_lp": 8000, "start_hand": 5, "draw_count": 1, "time_limit": 180,
    "no_check": False, "no_shuffle": False},
  "note": {"msg": "server.room.created_note", "args": {"server": "EU Central · Casual"},
           "text": "Listed on EU Central · Casual. Anyone there can read these notes."},
  "seats": [{"pos": 0, "name": "Vegeta", "host": True, "you": True, "ready": True, "deck_name": "My Snake-Eye"}, None],
  "ask": None, "hand_result": None, "match": None, "siding": None, "join_outcome": None, "disconnect": None,
  "result": None, "clock": None, "order": None}
SHOTS = [("1-list", 39, online()), ("2-sheet", 39, online(c)), ("3-more", 39, online(dict(c, more=True))),
         ("4-owner", 41, owner)]
h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web)); h.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h); port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch()
    for vw, vh, tag in [(412, 915, ""), (360, 740, "-360")]:
        for name, i, body in SHOTS:
            pg = b.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=2)
            mockfile = "93-online-fit.json" if i == 39 else "95-siding.json"
            pg.route(f"**/mock/{mockfile}*", lambda r, _req=None, bd=body: r.fulfill(status=200, content_type="application/json", body=json.dumps(bd)))
            errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/index.html?mock=1&i={i}"); pg.wait_for_timeout(1800)
            if name == "1-list":
                pg.evaluate("(document.querySelector('.crbtn')||document.body).scrollIntoView({block:'center'})")
            pg.screenshot(path=str(out / f"{name}{tag}.png"))
            if errs: print(name, tag, "ERR", errs)
            pg.close()
    b.close()
print(sorted(x.name for x in out.glob("*.png")))
