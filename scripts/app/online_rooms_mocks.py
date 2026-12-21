"""Online rooms mocks (docs/plans/2026-12-11-online-rooms.md §8): the Multiplayer tab's room browser for public EDOPro
servers. Mock mode, no server; the browser is injected with the existing styles (.seg, .pickbtn, .nearby rows,
.ak-bsheet), nothing in the app changes. Room and player names are invented.
1: Online list (server picker, waiting/joinable rows, a locked room, a started and an unsupported one);
2: a room's details sheet (rules, deck check, password, fair-play note); 3: a server that does not answer.
Each in en and pt-BR (text length).
Run: uv run --no-project --with playwright==1.57.0 --with pillow python scripts/app/online_rooms_mocks.py web OUT"""
import functools, http.server, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>'
RESCAN = ('<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-2.3-5.6"/><path d="M20 4v5h-5"/></svg>')
LOCK = ('<svg viewBox="0 0 20 20" width="14" height="14" aria-hidden="true" style="vertical-align:-2px;margin-right:4px">'
        '<rect x="4.5" y="9" width="11" height="8" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.4"/>'
        '<path d="M7 9V6.5a3 3 0 0 1 6 0V9" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>')

S = {
    "en": dict(online="Online", local="Local", server="Server", srv="EU Central · Competitive", nrooms="61 ROOMS",
               status="6 open · checked 10:42", waiting="Waiting only", joinable="Joinable only",
               join="Join", induel="In duel", head="Rooms",
               rows=[("Kaito", "Casual Bo3, any deck|Bo3 · MR5 · TCG · 8000 LP", "join", False),
                     ("Mirei", "Bo1 · MR5 · TCG · 8000 LP", "join", False),
                     ("Ren", "Bo3 · MR5 · TCG · 8000 LP", "lock", False),
                     ("Sora", "Edison · Bo3 · MR2", "", "Uses a banlist this app does not have"),
                     ("Aoi", "2v2 · MR5", "", "Tag duels (2 vs 2) are not supported yet"),
                     ("Haru vs Yuki", "Bo3 · MR5 · TCG", "started", False)],
               d_title="Kaito", d_notes="Casual Bo3, any deck. Be nice :)", d_host="Players", d_rules="Rules",
               d_rule_rows=[("Match", "Best of 3"), ("Master Rule", "5"), ("Banlist", "TCG 2026.12"),
                            ("Life points", "8000"), ("Starting hand", "5"), ("Time", "3 min per turn")],
               d_deck="Your deck", d_deck_v="Blue-Eyes · legal for this room", d_pw="Password",
               d_pw_ph="this room has a password", d_show="Show",
               d_fair="Hints, undo and what-if are off while you duel a person. Review and Ask work after the duel.",
               err_t="EU Central · Competitive did not answer",
               err_d="No reply after 8 s. Check your internet connection, or pick another server.", retry="Retry",
               other="Other servers", srv_list=["EU Central · Casual", "US West · Competitive", "US West · Casual",
                                                "Asia Central"]),
    "pt-BR": dict(online="Online", local="Local", server="Servidor", srv="EU Central · Competitivo", nrooms="61 SALAS",
                  status="6 abertas · verificado 10:42", waiting="Só esperando", joinable="Só disponíveis",
                  join="Entrar", induel="Em duelo", head="Salas",
                  rows=[("Kaito", "Casual Bo3, qualquer deck|MD3 · MR5 · TCG · 8000 PV", "join", False),
                        ("Mirei", "MD1 · MR5 · TCG · 8000 PV", "join", False),
                        ("Ren", "MD3 · MR5 · TCG · 8000 PV", "lock", False),
                        ("Sora", "Edison · MD3 · MR2", "", "Usa uma banlist que este app não tem"),
                        ("Aoi", "2x2 · MR5", "", "Duelos em dupla (2 contra 2) ainda não são suportados"),
                        ("Haru vs Yuki", "MD3 · MR5 · TCG", "started", False)],
                  d_title="Kaito", d_notes="Casual Bo3, any deck. Be nice :)", d_host="Jogadores",
                  d_rules="Regras",
                  d_rule_rows=[("Partida", "Melhor de 3"), ("Regra Mestra", "5"), ("Banlist", "TCG 2026.12"),
                               ("Pontos de vida", "8000"), ("Mão inicial", "5"), ("Tempo", "3 min por turno")],
                  d_deck="Seu deck", d_deck_v="Blue-Eyes · válido para esta sala", d_pw="Senha",
                  d_pw_ph="esta sala tem senha", d_show="Mostrar",
                  d_fair="Dicas, desfazer e e-se ficam desligados enquanto você duela com uma pessoa. Revisão e "
                         "Perguntar funcionam depois do duelo.",
                  err_t="EU Central · Competitivo não respondeu",
                  err_d="Sem resposta após 8 s. Verifique sua conexão com a internet ou escolha outro servidor.",
                  retry="Tentar de novo", other="Outros servidores",
                  srv_list=["EU Central · Casual", "US West · Competitivo", "US West · Casual", "Asia Central"]),
}

CSS = """
.olchips { display:flex; gap:8px; flex-wrap:wrap; }
.olchip { min-height:36px; padding:0 14px; border-radius:999px; border:1px solid var(--line-2); background:transparent;
  color:var(--muted); font:inherit; font-size:13px; }
.olchip[aria-pressed="true"] { color:var(--text); border-color:var(--accent); }
.olstat { display:flex; align-items:center; justify-content:space-between; gap:10px; color:var(--muted); font-size:13px; }
.nearby .why { grid-column:1; font-size:12px; color:var(--muted); }
.nearby .why.olnote { color:var(--text); font-size:13px; }
.nearby .go.muted { color:var(--muted); }
.nearby .go { white-space:nowrap; display:inline-flex; align-items:center; }
.olrules { display:grid; grid-template-columns:auto 1fr; gap:6px 16px; margin:0; font-size:14px; }
.olrules dt { color:var(--muted); } .olrules dd { margin:0; color:var(--text); }
.olsec { display:grid; gap:8px; margin-top:14px; } .olsec h3 { font-size:13px; color:var(--muted); font-weight:500;
  letter-spacing:.12em; text-transform:uppercase; margin:0; }
.olnotes { color:var(--text); font-size:14px; margin:4px 0 0; }
.olok { color:var(--text); font-size:14px; } .olok::before { content:"✓ "; color:var(--accent); }
.olfair { font-size:13px; color:var(--muted); margin:12px 0 0; }
.olerr { border:1px solid var(--line-2); border-radius:12px; padding:14px; display:grid; gap:8px; background:var(--sheet); }
.olerr b { font-weight:500; color:var(--text); } .olerr p { margin:0; color:var(--muted); font-size:14px; }
.olsrv { display:grid; gap:6px; } .olsrv button { align-items:center; } .olsrv .go { grid-row:1; }
"""


def list_html(s, state):
    h = ('<div class="seg" role="tablist" style="margin-top:4px"><button class="sel" role="tab" aria-selected="true">' +
         s["online"] + '</button><button role="tab" aria-selected="false">' + s["local"] + "</button></div>")
    h += ('<section class="rsec"><h3>' + s["server"] + '</h3><button class="pickbtn" aria-haspopup="listbox">'
          '<span class="nm">' + s["srv"] + '</span><span class="g">' + (s["nrooms"] if state == "list" else "") +
          "</span>" + CHEV + "</button></section>")
    if state == "error":
        h += ('<section class="rsec"><div class="olerr" role="alert"><b>' + s["err_t"] + "</b><p>" + s["err_d"] +
              '</p><div><button class="rbtn small">' + s["retry"] + "</button></div></div>"
              '<h3 style="margin-top:10px">' + s["other"] + '</h3><div class="nearby olsrv">' +
              "".join('<button><span class="nm">' + n + '</span><span class="go" aria-hidden="true">›</span></button>'
                      for n in s["srv_list"]) + "</div></section>")
        return h
    h += ('<section class="rsec"><div class="olchips"><button class="olchip" aria-pressed="true">' + s["waiting"] +
          '</button><button class="olchip" aria-pressed="false">' + s["joinable"] + "</button></div>"
          '<div class="olstat"><span>' + s["status"] + '</span><button class="iconbtn" aria-label="refresh">' + RESCAN +
          "</button></div>")
    rows = []
    for name, meta, kind, why in s["rows"]:
        if why:
            rows.append('<div role="listitem"><button disabled><span class="nm">' + name + '</span><span class="meta">' +
                        meta + '</span><span class="why">' + why + "</span></button></div>")
        elif kind == "started":
            rows.append('<div role="listitem"><button disabled><span class="nm">' + name + '</span><span class="meta">' +
                        meta + '</span><span class="go muted">' + s["induel"] + "</span></button></div>")
        else:
            go = (LOCK if kind == "lock" else "") + s["join"]
            note, _, meta = meta.rpartition("|")
            if note:
                name += '</span><span class="why olnote">' + note
            rows.append('<div role="listitem"><button><span class="nm">' + name + '</span><span class="meta">' + meta +
                        '</span><span class="go" aria-hidden="true">' + go + "</span></button></div>")
    h += '<div class="nearby" role="list">' + "".join(rows) + "</div></section>"
    return h


def sheet_html(s):
    rules = "".join("<dt>" + k + "</dt><dd>" + v + "</dd>" for k, v in s["d_rule_rows"])
    return ('<div class="ak-scrim"></div><div class="ak-bsheet" role="dialog" aria-modal="true"><div class="grab"></div>'
            "<h2>" + s["d_title"] + "</h2>" + '<p class="olnotes">' + s["d_notes"] + "</p>"
            '<div class="olsec"><h3>' + s["d_host"] + '</h3><span class="olnotes" style="margin:0">Kaito · 1/2</span></div>'
            '<div class="olsec"><h3>' + s["d_rules"] + '</h3><dl class="olrules">' + rules + "</dl></div>"
            '<div class="olsec"><h3>' + s["d_deck"] + '</h3><span class="olok">' + s["d_deck_v"] + "</span></div>"
            '<div class="olsec"><h3>' + s["d_pw"] + '</h3><div class="pwrow"><div class="pwbox">'
            '<input class="rinput" type="password" placeholder="' + s["d_pw_ph"] + '"><button class="pwshow">' +
            s["d_show"] + '</button></div><button class="rbtn">' + s["join"] + "</button></div></div>"
            '<p class="olfair">' + s["d_fair"] + "</p></div>")


h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=web)
h.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
INJECT = """([css, body, sheet]) => {
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  const intro = document.querySelector('.tabintro'); const parent = intro.parentElement;
  let n = intro; while (n) { const next = n.nextSibling; n.remove(); n = next; }
  parent.insertAdjacentHTML('beforeend', body);
  if (sheet) { const lob = document.getElementById('lobby'); lob.insertAdjacentHTML('beforeend', sheet);
    const sc = lob.querySelector('.ak-bsheet'); if (sc) { sc.style.position='fixed'; } }
}"""
with sync_playwright() as p:
    b = p.chromium.launch()
    for lang, s in S.items():
        for name, state, sheet in [("1-list", "list", False), ("2-room", "list", True), ("3-error", "error", False)]:
            pg = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2)
            pg.goto(f"http://127.0.0.1:{PORT}/index.html?mock=1&i=0&ltab=people&lang={lang}")
            pg.wait_for_timeout(1800)
            pg.evaluate(INJECT, [CSS, list_html(s, state), sheet_html(s) if sheet else ""])
            pg.wait_for_timeout(300)
            pg.screenshot(path=str(out / f"{name}-{lang}.png"))
            pg.close()
    b.close()
print("mocks", sorted(x.name for x in out.glob("*.png")))
