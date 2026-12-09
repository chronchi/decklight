// Deck builder feature (docs/design/deck-builder.md): the Decks lobby tab and the deck editor. It owns its state, talks to the
// server through ctx.send (docs/design/api/cards-and-decks.md), and plugs into app.js through the feature registry hooks:
// tab panel, full-screen view, sheet, actions (`db:*`), messages (`req` = "db:…"), Android back.
import {parseYdk, toYdk, toYdke} from "../../lib/ydk.js";
import {FORMATS, validate, counts, isExtraDeckType} from "../../lib/deck.js";
import {searchState, searchRequest} from "../cards/search.js";
import {listHTML, editorHTML, sheetHTML} from "./view.js";
import {deckState} from "../../render/decks.js";
import {mockBackend} from "./mock.js";
import {liveImport} from "./liveimport.js";

const FORMAT = FORMATS.standard;
const SAVE_MS = 600;     // autosave after the last edit
const SEARCH_MS = 160;   // names & text search while typing

export function deckBuilder(ctx) {
  // ctx = {send(msg), render(), say(text), mock: bool, openSettings(), liveImport?}
  const send = ctx.mock ? mockBackend((m) => onMessage(m)) : ctx.send;
  const builtInLive = liveImport();
  const st = {
    decks: null,          // [{id, name, state, rev, counts, legal, sections}] from deck_list, newest first
    names: {},            // code -> name from the deck_list frame: the library's card search, no per-card request
    decksErr: null,       // deck_list failed: shown in place of the list, with a reload action
    listReq: null,        // the deck_list request in flight (only its error is shown)
    seg: "ready",         // Ready is the default on normal tab entry (never reset by enter(), review B m3)
    libq: "",             // the one in-memory library query; it survives switching segments
    edit: null,           // {id, name, main, extra, side, cover, rev, state, dirty, saving, …, conflict}
    view: "deck",         // editor body: "deck" | "add"
    sel: null,            // {sec, code}: the picked card in the deck grid
    sheet: null,          // {kind: export|import|menu|delete|card, ...}
    search: searchState(),
    cards: new Map(),     // code -> {code, name, kind, line, extra, type?, text?, alias?}
    canShare: !!(window.DecklightShare && window.DecklightShare.shareYdk),
    // Live tournament import (the third source beside paste and file). The built-in sheet is the
    // default; a host may replace it with its own handler through setLiveImport.
    liveImport: ctx.liveImport && typeof ctx.liveImport.open === "function" ? ctx.liveImport : builtInLive,
    cardRetry: new Set(), // card codes whose card_get answered "loading" (Cards stage): asked again when it is ready
  };
  let seq = 0;
  let afterLoad = null;   // screenshot hook: what to open once the deck arrives
  let saveTimer = 0;
  let searchTimer = 0;
  const pending = new Set();    // card_get codes in flight
  const cardReq = new Map();    // card_get request id -> code (a loading reply carries no code)
  let describeReady = false;    // "Describe a card" model installed (Settings tells us; kept across decks)

  function req(kind) { seq += 1; return "db:" + kind + ":" + seq; }
  function card(code) {
    const c = st.cards.get(code);
    // Search rows are cached without text, so a row alone does not count as loaded.
    if ((!c || c.text == null) && !pending.has(code)) {
      pending.add(code);
      const r = req("card");
      cardReq.set(r, code);
      send({t: "card_get", code, req: r});
    }
    return c || null;
  }
  const kindOf = (code) => (st.cards.get(code) || {}).kind || "monster";
  // Alternate artworks are one card: search rows carry the original code, a deck may hold an alt-art code.
  const rootOf = (code) => (st.cards.get(code) || {}).alias || code;
  const deckCodes = () => (st.edit ? [...st.edit.main, ...st.edit.extra, ...st.edit.side] : []);
  // Names for the library search: the frame's names map first, then cards already opened in the editor.
  function deckNames() {
    const names = Object.assign({}, st.names);
    for (const [code, c] of st.cards) if (c && c.name && names[code] == null) names[code] = c.name;
    return names;
  }
  const copies = (code) => {
    const r = rootOf(code);
    return deckCodes().filter((c) => rootOf(c) === r).length;
  };
  const copiesIn = (code, sec) => (st.edit ? st.edit[sec].filter((c) => rootOf(c) === rootOf(code)).length : 0);
  // The code the deck already uses for this card (keeps alt-art copies on one tile), else the code itself.
  const inDeckCode = (code) => deckCodes().find((c) => rootOf(c) === rootOf(code)) || code;
  function legal() {
    if (!st.edit) return null;
    return validate(st.edit, FORMAT, {
      nameOf: (c) => (st.cards.get(c) || {}).name || String(c),
      aliasOf: (c) => (st.cards.get(c) || {}).alias || c,
    });
  }
  const viewState = () => Object.assign({}, st, {names: deckNames(), card, kindOf, copies, copiesIn, isExtra, counts, legal: legal()});

  // ---- editing ----
  // The autosave is serialized against the revision the last reply acknowledged: one request in flight at a time,
  // each carrying the newest `rev` (review B B1/F12). A stale refusal keeps the local list and halts autosave.
  function touch() {
    const d = st.edit;
    if (!d) return;
    d.dirty = true;
    d.saveErr = null;
    d.stateErr = null;
    clearTimeout(saveTimer);
    if (d.conflict) return;   // the text stays; Reload or Save as copy decides what happens to it
    saveTimer = setTimeout(save, SAVE_MS);
  }
  function save() {
    const d = st.edit;
    if (!d || !d.dirty || d.conflict || d.saving || d.statePending || d.deleting) return false;
    clearTimeout(saveTimer);
    d.dirty = false;
    d.saving = true;
    const m = {t: "deck_save", name: d.name, main: d.main, extra: d.extra, side: d.side,
      cover: d.cover || undefined, req: req("save")};
    if (d.id) { m.id = d.id; m.expect_rev = d.rev; }   // create has no id and no revision
    d.saveReq = m.req;
    send(m);
    return true;
  }
  // After a write, run what waited for it (a second edit, Mark Ready, delete) against the newest acknowledged rev.
  function afterWrite(d) {
    if (d.dirty) { save(); return; }
    if (d.pendingAction) { const a = d.pendingAction; d.pendingAction = null; runAction(a); }
  }
  function runAction(a) {
    if (!st.edit || !a) return false;
    if (a.kind === "ready") return sendState();
    if (a.kind === "delete") {
      const d = st.edit;
      if (!d.id || d.deleting) return false;
      d.deleting = true;
      d.deleteReq = req("delete");
      send({t: "deck_delete", id: d.id, expect_rev: d.rev, req: d.deleteReq});
      return true;
    }
    return false;
  }
  function sendState() {
    const d = st.edit;
    if (!d || !d.id || d.statePending) return false;
    d.statePending = true;
    d.stateReq = req("state");
    send({t: "deck_state", id: d.id, state: "ready", expect_rev: d.rev, req: d.stateReq});
    return true;
  }
  // Mark Ready: the server runs the structural check on the committed revision (review B M5). A pending or queued
  // write goes first, so Ready never carries a revision the user's last keystroke has already replaced.
  function markReady() {
    const d = st.edit;
    if (!d || !d.id || deckState(d) === "ready" || d.statePending || d.deleting) return false;
    if (d.conflict) { ctx.say("This deck changed elsewhere. Reload it before marking it Ready."); return false; }
    st.sheet = null;
    if (d.dirty || d.saving) {
      d.pendingAction = {kind: "ready"};
      if (!d.saving) save();
      ctx.say("Saving your changes first…");
      return true;
    }
    return sendState();
  }
  function deleteDeck() {
    const d = st.edit;
    if (!d || !d.id || d.deleting) return false;
    if (d.conflict) { st.sheet = {kind: "delete", err: "This deck changed elsewhere. Reload it before deleting."}; return false; }
    if (d.dirty || d.saving || d.statePending) {
      d.pendingAction = {kind: "delete"};
      if (!d.saving) save();
      ctx.say("Saving your changes first…");
      return true;
    }
    return runAction({kind: "delete"});
  }
  function isExtra(code) {
    const c = st.cards.get(code);
    return !!(c && (c.extra || (c.type != null && isExtraDeckType(c.type))));
  }
  function add(code, sec) {
    code = inDeckCode(code);
    const d = st.edit;
    const to = sec || (isExtra(code) ? "extra" : "main");
    d[to].push(code);
    if (!d.cover && to !== "side") d.cover = code;
    touch();
    const c = st.cards.get(code);
    ctx.say("Added " + (c ? c.name : "card") + " to the " + (to === "main" ? "Main" : to === "extra" ? "Extra" : "Side") +
      " Deck, " + copies(code) + " in the deck.");
  }
  function removeOne(code, sec) {
    code = inDeckCode(code);
    const d = st.edit;
    const secs = sec ? [sec] : ["side", "extra", "main"];
    for (const s of secs) {
      const i = d[s].lastIndexOf(code);
      if (i >= 0) {
        d[s].splice(i, 1);
        if (st.sel && st.sel.code === code && !d[s].includes(code)) st.sel = null;
        // The cover must stay a card in the deck: the last copy gone, the first Main (or Extra) card takes over.
        if (d.cover === code && !d.main.includes(code) && !d.extra.includes(code)) d.cover = d.main[0] || d.extra[0] || 0;
        touch();
        return true;
      }
    }
    return false;
  }
  function openDeck(id, opts) {
    st.edit = {id, name: "", main: [], extra: [], side: [], cover: 0, rev: 0, state: (opts && opts.state) || "ready",
      dirty: false, saving: false, deleting: false, statePending: false, saveErr: null, stateErr: null, conflict: null,
      loading: true, loadErr: null, retryLoad: false};
    st.view = "deck";
    st.sel = null;
    st.edit.getReq = req("get");
    send({t: "deck_get", id, req: st.edit.getReq});
  }
  function requestList() {
    st.listReq = req("list");
    send({t: "deck_list", req: st.listReq});
  }
  // What the live-import handler may do: replace this feature's sheet with its own, or open a record it imported.
  // The built-in handler sends deck_import_live_search/show/import; a host may replace it, but the feature always
  // offers the row and the record opener.
  const liveContext = () => ({
    openSheet(sheet) { st.sheet = sheet; ctx.render(); },
    close() { st.sheet = null; ctx.render(); },
    render: ctx.render,
    send,
    say: ctx.say,
    openImported: openImportedRecord,
  });
  // Every import and every new deck opens its saved record, whatever the active segment is; the Drafts segment is
  // selected so the list shows it again when the editor closes.
  function openImportedRecord(id) {
    st.seg = "drafts";
    openDeck(id, {state: "draft"});
  }
  function newDeck(name, deck) {
    st.edit = Object.assign({id: null, name: name || "New deck", main: [], extra: [], side: [], cover: 0,
      rev: 0, state: "draft", dirty: false, saving: false, deleting: false, statePending: false,
      saveErr: null, stateErr: null, conflict: null}, deck || {});
    st.view = deck ? "deck" : "add";
    st.seg = "drafts";
    st.sel = null;
    st.search = Object.assign(searchState(), {describeReady});  // the model's state outlives a deck
    touch();
  }
  function runSearch() {
    const m = searchRequest(st.search);
    if (!m) { st.search.rows = null; st.search.loading = false; return; }
    if (st.search.mode === "describe" && !st.search.describeReady) return;
    st.search.loading = true;
    st.search.retry = false;
    st.search.sent = req("search");
    send(Object.assign(m, {req: st.search.sent}));
  }
  function exportSheet(note) {
    st.sheet = {kind: "export", ydk: toYdk(st.edit), note: note || ""};
  }
  async function copyText(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch (e) { /* fall through */ }
    const ta = document.querySelector(".dbydk");
    if (ta) { ta.select(); try { return document.execCommand("copy"); } catch (e) { return false; } }
    return false;
  }
  function fileName() { return (st.edit.name || "deck").replace(/[^\w .-]+/g, "").trim().replace(/\s+/g, "-") + ".ydk"; }

  // ---- actions ----
  function act(kind, el) {
    const a = kind.slice(3);
    const code = el && el.dataset.code ? Number(el.dataset.code) : 0;
    if (a.startsWith("live") && st.liveImport && st.liveImport.act && st.liveImport.act(kind, el)) {
      ctx.render();
      return;
    }
    if (a === "new") { st.sheet = null; newDeck(); }
    else if (a === "add" || a === "import") st.sheet = {kind: "import", view: "menu", name: "", text: "", note: ""};
    else if (a === "importpaste") { if (st.sheet) { st.sheet.view = "paste"; st.sheet.note = ""; } }
    else if (a === "importback") { if (st.sheet) { st.sheet.view = "menu"; st.sheet.note = ""; } }
    else if (a === "importlive") { if (st.liveImport) st.liveImport.open(liveContext()); }
    else if (a === "seg") st.seg = el && el.dataset.seg === "drafts" ? "drafts" : "ready";
    else if (a === "reloadlist") { st.decksErr = null; st.decks = null; requestList(); }
    else if (a === "reload") { if (st.edit && st.edit.id) { const id = st.edit.id; openDeck(id); } }
    else if (a === "savecopy") {
      const d = st.edit;
      if (d) {
        newDeck((d.name || "Deck") + " (copy)", {main: [...d.main], extra: [...d.extra], side: [...d.side], cover: d.cover});
        ctx.say("Saved your version as a copy draft.");
      }
    } else if (a === "ready") markReady();
    else if (a === "open") {
      const known = (st.decks || []).find((x) => x.id === el.dataset.id);
      openDeck(el.dataset.id, known ? {state: deckState(known)} : undefined);
    } else if (a === "close") {
      if (st.edit && st.edit.conflict) {
        ctx.say("This deck changed elsewhere. Reload it, or save your version as a copy, before leaving.");
        return;
      }
      if (st.edit && st.edit.dirty) {
        clearTimeout(saveTimer);
        if (!save() && !st.edit.saving) {
          ctx.say("Not saved yet. Try again in a moment.");
          return;
        }
      }
      st.edit = null; st.sheet = null; st.sel = null;
      requestList();
    } else if (a === "view") {
      // The search bar is shared: its query and chips carry over (Deck filters the deck, Add cards searches all cards).
      st.view = el.dataset.view; st.sel = null; st.search.menu = false;
      if (st.view === "add" && st.search.mode === "names_text") runSearch();
    }
    else if (a === "pick") {
      const s = {sec: el.dataset.sec, code};
      st.sel = st.sel && st.sel.sec === s.sec && st.sel.code === s.code ? null : s;
    } else if (a === "minus" && st.sel) removeOne(st.sel.code, st.sel.sec);
    else if (a === "plus" && st.sel) add(st.sel.code, st.sel.sec);
    else if (a === "move" && st.sel) {
      const {sec, code: c} = st.sel;
      const to = sec === "side" ? (isExtra(c) ? "extra" : "main") : "side";
      removeOne(c, sec);
      st.edit[to].push(c);
      st.sel = {sec: to, code: c};
      touch();
    } else if (a === "details" && st.sel) { st.sheet = {kind: "card", code: st.sel.code}; card(st.sel.code); }
    else if (a === "export") exportSheet();
    else if (a === "menu") st.sheet = {kind: "menu"};
    else if (a === "askdelete") st.sheet = {kind: "delete"};
    else if (a === "delete") {
      if (st.edit && !st.edit.id) {       // an unsaved new deck is discarded, not sent to the server
        st.edit = null; st.sheet = null; st.sel = null;
        requestList();
        ctx.say("Discarded the unsaved deck.");
      } else if (deleteDeck()) st.sheet = null;
    } else if (a === "duplicate") {
      const d = st.edit;
      st.sheet = null;
      newDeck(d.name + " (copy)", {main: [...d.main], extra: [...d.extra], side: [...d.side], cover: d.cover});
      ctx.say("Duplicated. You are now editing the copy.");
    } else if (a === "closesheet") {
      if (st.liveImport && st.liveImport.busy && st.liveImport.busy()) {
        ctx.say("The import is still running.");
        return;
      }
      st.sheet = null;
      if (st.liveImport && st.liveImport.dismiss) st.liveImport.dismiss();
    } else if (a === "copy" || a === "copyydke") {
      const text = a === "copy" ? st.sheet.ydk : toYdke(st.edit);
      copyText(text).then((ok) => {
        if (st.sheet && st.sheet.kind === "export") st.sheet.note = ok ? (a === "copy" ? "Copied the deck list." : "Copied the ydke:// link.")
          : "Could not copy. Select the text and copy it by hand.";
        ctx.say(st.sheet ? st.sheet.note : "");
        ctx.render();
      });
      return;
    } else if (a === "share") {
      const text = st.sheet.ydk;
      if (st.canShare) window.DecklightShare.shareYdk(fileName(), text);
      else {
        const url = URL.createObjectURL(new Blob([text], {type: "text/plain"}));
        const link = Object.assign(document.createElement("a"), {href: url, download: fileName()});
        document.body.appendChild(link); link.click(); link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        st.sheet.note = "Saved " + fileName() + " to your downloads.";
      }
    } else if (a === "pickfile") { const f = document.getElementById("dbfile"); if (f) f.click(); return; }
    else if (a === "doimport") {
      const s = st.sheet;
      const p = parseYdk(s.text || "");
      if (!p.main.length && !p.extra.length && !p.side.length) { s.note = "No card codes found in that text."; ctx.render(); return; }
      send({t: "deck_import", ydk: s.text, name: (s.name || "").trim() || undefined, req: req("import")});
      s.note = "Importing…";
    } else if (a === "cplus") { if (copies(code) < 3) add(code, el.dataset.sec); }
    else if (a === "cminus") removeOne(code, el.dataset.sec);
    // search component (prefix db:s-)
    else if (a === "s-add") { if (copies(code) < 3) add(code, el.dataset.sec); }
    else if (a === "s-card") { st.sheet = {kind: "card", code}; card(code); }
    else if (a === "s-chip") {
      const k = el.dataset.chip;
      const ch = st.search.chips;
      st.search.chips = ch.includes(k) ? ch.filter((x) => x !== k) : [...ch, k];
      if (st.view === "add" && st.search.mode === "names_text") runSearch();
    } else if (a === "s-clear") {
      st.search.q = ""; st.sel = null;
      if (st.view === "add") runSearch();
    } else if (a === "s-modemenu") st.search.menu = !st.search.menu;
    else if (a === "s-mode") {
      st.search.mode = el.dataset.smode; st.search.menu = false; st.search.rows = null;
      if (st.search.mode === "names_text") runSearch();
    } else if (a === "s-go") runSearch();
    else if (a === "s-filters") st.sheet = {kind: "filters"};
    else if (a === "s-f") {
      const k = el.dataset.fk, v = el.dataset.fv, f = st.search.f;
      const cur = f[k] || [];
      f[k] = cur.includes(v) ? cur.filter((x) => x !== v) : [...cur, v];
    } else if (a === "s-fclear") st.search.f = {};
    else if (a === "s-fapply") { st.sheet = null; if (st.view === "add") runSearch(); }
    else if (a === "s-ex") { st.search.q = el.dataset.q || ""; runSearch(); }
    else if (a === "s-stop") { st.search.loading = false; st.search.sent = null; }  // the late reply is ignored
    else if (a === "s-getdescribe") { ctx.openSettings(); return; }
    ctx.render();
  }

  // Inputs: deck name, search text, import fields and the file picker.
  function onInput(ev) {
    const t = ev.target;
    const k = t && t.dataset && t.dataset.dbinput;
    if (!k) return;
    if (k.startsWith("live") && st.liveImport && st.liveImport.input) {
      if (st.liveImport.input(ev)) ctx.render();
      return;
    }
    if (k === "name" && st.edit) {
      if (ev.type === "change") { st.edit.name = t.value.trim() || "Untitled deck"; touch(); ctx.render(); }
    } else if (k === "libq") {
      st.libq = t.value;      // in memory only: one query, no request; it survives switching segments
      ctx.render();
    } else if (k === "q") {
      st.search.q = t.value;
      if (st.view === "deck") { st.sel = null; ctx.render(); }
      else if (st.search.mode === "names_text") { clearTimeout(searchTimer); searchTimer = setTimeout(() => { runSearch(); ctx.render(); }, SEARCH_MS); }
    } else if (k.startsWith("f:")) {
      const [, rk, ix] = k.split(":");
      const r = (st.search.f[rk] || [null, null]).slice();
      r[Number(ix)] = t.value === "" ? null : Math.max(0, Number(t.value));
      st.search.f[rk] = r;
      if (ev.type === "change") ctx.render();
    } else if (k === "impname" && st.sheet) st.sheet.name = t.value;
    else if (k === "imptext" && st.sheet) {
      const had = !!(st.sheet.text || "").trim();
      st.sheet.text = t.value;
      if (had !== !!t.value.trim()) ctx.render();
    } else if (k === "file" && t.files && t.files[0] && ev.type === "change") {
      const f = t.files[0];
      f.text().then((text) => {
        if (!st.sheet || st.sheet.kind !== "import") return;
        st.sheet.text = text;
        if (!st.sheet.name) st.sheet.name = f.name.replace(/\.ydk$/i, "").replace(/[-_]+/g, " ");
        st.sheet.view = "paste";     // one submit path: the sheet shows what will be imported
        st.sheet.note = "";
        ctx.render();
      });
    }
  }
  document.addEventListener("input", onInput);
  document.addEventListener("change", onInput);
  document.addEventListener("keydown", (ev) => {
    const t = ev.target;
    if (ev.key === "Enter" && t && t.dataset && t.dataset.dbinput === "liveq" && st.liveImport && st.liveImport.enter) {
      if (st.liveImport.enter()) ctx.render();
      return;
    }
    if (ev.key === "Enter" && t && t.dataset && t.dataset.dbinput === "q" && st.search.mode === "describe") {
      runSearch(); ctx.render();
    }
  });

  // ---- messages (true when consumed) ----
  function stale(m, d) {
    // A stale refusal never rewrites the user's text: the editor keeps it and offers Reload or Save as copy.
    clearTimeout(saveTimer);
    d.dirty = true;
    d.pendingAction = null;
    d.conflict = {error: m.error || "This deck changed elsewhere. Reload to see the latest.",
      id: m.id || d.id, rev: Number.isInteger(m.rev) ? m.rev : null, state: m.state || null};
  }
  function saveAcked(m) {
    const d = st.edit;
    if (!d || m.req !== d.saveReq) return;
    const created = !d.id;
    d.id = m.id || d.id;
    d.rev = Number.isInteger(m.rev) ? m.rev : d.rev;
    d.state = m.state === "draft" || m.state === "ready" ? m.state : (created ? "draft" : deckState(d));
    d.saving = false;
    d.saveReq = null;
    d.saveErr = null;
    if (created) st.seg = "drafts";
    afterWrite(d);
  }
  function stateAcked(m) {
    const d = st.edit;
    if (!d || m.req !== d.stateReq) return;
    d.statePending = false;
    d.stateReq = null;
    d.rev = Number.isInteger(m.rev) ? m.rev : d.rev;
    d.state = m.state === "draft" || m.state === "ready" ? m.state : d.state;
    d.stateErr = null;
    ctx.say((d.name || "Deck") + (deckState(d) === "ready" ? " is Ready." : " is a Draft."));
    afterWrite(d);
  }
  function onMessage(m) {
    if (st.liveImport && st.liveImport.onMessage && st.liveImport.onMessage(m)) {
      ctx.render();
      return true;
    }
    const mine = typeof m.req === "string" && m.req.startsWith("db:");
    if (m.t === "error" && mine && m.req.startsWith("db:live:")) return true;   // a late live reply after close
    if (m.t === "error" && mine) {
      if (m.req.startsWith("db:save") && st.edit) {
        const d = st.edit;
        d.saving = false;
        d.saveReq = null;
        if (m.code === "stale_deck") stale(m, d);
        else { d.saveErr = m.error; d.dirty = true; d.pendingAction = null; }
      } else if (m.req.startsWith("db:state") && st.edit) {
        const d = st.edit;
        d.statePending = false;
        d.stateReq = null;
        d.pendingAction = null;
        if (m.code === "stale_deck") stale(m, d);
        else {
          // deck_not_ready: the server's structural check refused Mark Ready; the state is unchanged.
          const p = (Array.isArray(m.problems) ? m.problems : []).map((x) => (typeof x === "string" ? x : (x && x.text) || ""))
            .filter(Boolean);
          d.stateErr = p.length ? "Mark Ready refused: " + p[0] + (p.length > 1 ? " · " + (p.length - 1) + " more" : "")
            : m.error || "Mark Ready was refused.";
        }
      } else if (m.req.startsWith("db:delete") && st.edit) {
        const d = st.edit;
        d.deleting = false;
        d.deleteReq = null;
        d.pendingAction = null;
        if (m.code === "stale_deck") { stale(m, d); st.sheet = null; }
        else st.sheet = {kind: "delete", err: m.error};
      } else if (m.req.startsWith("db:search")) {
        st.search.loading = false;
        st.search.err = m.error;
        // The Cards stage: keep the server's loading text and ask again once when /__ready.cards turns true.
        st.search.retry = m.code === "loading";
      } else if (m.req.startsWith("db:card")) {
        // A card sheet answered "loading" (the search index is still being built): stay in the editor/sheet and
        // re-request the card once Cards is ready. It is not a failure of the request.
        const code = cardReq.get(m.req);
        cardReq.delete(m.req);
        if (code != null) {
          pending.delete(code);
          if (m.code === "loading") st.cardRetry.add(code);
        }
        if (m.code !== "loading") ctx.say(m.error);
      }
      else if (m.req.startsWith("db:import") && st.sheet) st.sheet.note = m.error;
      else if (m.req.startsWith("db:get") && st.edit && m.req === st.edit.getReq) {
        if (m.code === "loading") {
          // Staged start, Cards not ready yet: the editor stays open with a small inline note; the record is asked
          // for again once when /__ready.cards turns true (never through the "record is gone" path below).
          st.edit.getReq = null;
          st.edit.loadErr = m.error || "The card library is still preparing…";
          st.edit.retryLoad = true;
        } else {
          // The record does not exist (deleted elsewhere) or cannot be read: leave the editor, tell the user.
          st.edit = null; st.sheet = null; st.sel = null;
          st.decksErr = null;
          requestList();
          ctx.say(m.error);
        }
      } else if (m.req.startsWith("db:list") && m.req === st.listReq) {
        st.decks = [];
        st.decksErr = m.error;
      } else ctx.say(m.error);
      ctx.render();
      return true;
    }
    if (mine && m.req.startsWith("db:import")) {
      // deck_import replies like deck_saved, plus unknown codes and lines; every import opens its new Draft.
      const unknown = m.unknown || [];
      st.sheet = null;
      openImportedRecord(m.id);
      ctx.say("Imported as a draft." + (unknown.length ? " " + unknown.length + " unknown card codes were kept: " + unknown.join(", ") + "." : ""));
      ctx.render();
      return true;
    }
    if (m.t === "user_decks") {
      st.decks = m.decks || [];
      st.decksErr = null;
      st.names = Object.assign({}, st.names, m.names || {});   // frame names: the library's card search
      for (const d of st.decks) if (d.cover) card(d.cover);
    } else if (m.t === "user_deck") {
      if (!st.edit || st.edit.id !== m.deck.id) return true;
      const fallback = st.edit.state;   // an import opens a Draft even from a server without states yet
      Object.assign(st.edit, {
        name: m.deck.name, main: m.deck.main, extra: m.deck.extra, side: m.deck.side,
        cover: m.deck.cover, updated: m.deck.updated,
        rev: Number.isInteger(m.deck.rev) ? m.deck.rev : 0,
        state: deckState(m.deck, fallback),
        sources: Array.isArray(m.deck.sources) ? m.deck.sources : [],
        loading: false, dirty: false, saving: false, deleting: false, statePending: false, getReq: null,
        loadErr: null, retryLoad: false,
        saveErr: null, stateErr: null, conflict: null,
      });
      for (const c of new Set([...m.deck.main, ...m.deck.extra, ...m.deck.side])) card(c);
      if (afterLoad) { const f = afterLoad; afterLoad = null; f(); }
    } else if (m.t === "deck_saved") {
      if (!st.edit) { st.decks = null; requestList(); return true; }   // saved elsewhere: refresh the list
      const d = st.edit;
      if (m.req === d.stateReq) stateAcked(m);
      else if (m.req === d.saveReq) saveAcked(m);
      else if (d.id && m.id === d.id) {
        // Another writer saved this deck (Ask, the CLI, a second tab): keep our text and say so.
        stale({error: "This deck changed elsewhere. Reload to see the latest, or save your version as a copy.",
          id: m.id, state: m.state, rev: m.rev}, d);
      }
    } else if (m.t === "deck_deleted") {
      if (!st.edit || m.req !== st.edit.deleteReq) { st.decks = null; requestList(); return true; }
      const name = st.edit.name;
      st.edit = null; st.sheet = null; st.sel = null;
      requestList();
      ctx.say("Deleted " + name + ".");
    } else if (m.t === "card") {
      pending.delete(m.code);
      st.cards.set(m.code, m);
    } else if (m.t === "cards") {
      if (m.req !== st.search.sent) return true;
      st.search.loading = false;
      st.search.err = null;
      st.search.retry = false;
      st.search.rows = m.rows || [];
      st.search.total = m.total || 0;
      for (const r of st.search.rows) if (!st.cards.has(r.code)) st.cards.set(r.code, r);
    } else if (m.t === "deck_ydk") {
      return true;
    } else if (!mine) return false;
    ctx.render();
    return true;
  }

  return {
    id: "db",
    tab: {key: "decks", label: "Decks"},
    // Lobby hooks
    enter() { if (st.decks === null) requestList(); },
    // One-shot prefetch on the first lobby of a connection: only when no list is held (never replaces a list the
    // user is already viewing; its reply arrives through onMessage as usual). A duplicate request is harmless and
    // keeps a lost prefetch/first reply recoverable after a reconnect.
    prefetch() { if (st.decks === null) requestList(); },
    // `/__ready.cards` turned true: retry the one search and the one deck load that were told "loading", and ask
    // again for any card sheet that answered the same. One shot each (the retry flags are cleared here).
    cardsReady() {
      const d = st.edit;
      if (d && d.retryLoad && d.id && !d.getReq) {
        d.retryLoad = false;
        d.loadErr = null;
        d.getReq = req("get");
        send({t: "deck_get", id: d.id, req: d.getReq});
      }
      if (st.search.retry) { st.search.retry = false; runSearch(); }
      for (const code of st.cardRetry) card(code);
      st.cardRetry.clear();
      ctx.render();
    },
    panelHTML: () => listHTML(viewState()),
    fullView: () => (st.edit ? editorHTML(viewState()) : null),
    sheetOpen: () => !!st.sheet,
    sheetHTML: () => (st.sheet && st.sheet.kind === "live" && st.liveImport && typeof st.liveImport.sheetHTML === "function"
      ? st.liveImport.sheetHTML(st.sheet)
      : sheetHTML(viewState())),
    editing: () => !!st.edit,
    // Open a saved record by id (the chat block's "Open in Decks" and the import seam use this): the editor fetches
    // the current bytes and revision; the active segment does not gate opening.
    open: openDeck,
    // The live tournament import seam: the built-in sheet is the default; a host may pass {open()} to replace it.
    setLiveImport(handler) { st.liveImport = handler && typeof handler.open === "function" ? handler : builtInLive; },
    openImported: openImportedRecord,
    // Read-only state for tests and embedding; the feature still owns it.
    edit: () => st.edit,
    // Tests and screenshots: run the pending autosave now instead of waiting SAVE_MS.
    flush() { clearTimeout(saveTimer); return save(); },
    input: onInput,
    // Android back: the sheet first, then the editor.
    back(name) {
      if (name === "dbsheet") {
        if (st.liveImport && st.liveImport.busy && st.liveImport.busy()) { ctx.say("The import is still running."); return; }
        st.sheet = null;
        if (st.liveImport && st.liveImport.dismiss) st.liveImport.dismiss();
      } else if (name === "dbedit") act("db:close", null);
    },
    act,
    onMessage,
    // Android back: the open search-mode menu is the top layer.
    menuOpen: () => !!st.search.menu,
    closeMenu(rerender = true) { if (!st.search.menu) return false; st.search.menu = false; if (rerender) ctx.render(); return true; },
    setDescribeReady(v) { describeReady = st.search.describeReady = !!v; },
    // Screenshot hooks (?ltab=decks&dbopen=<id>&dbview=add&dbq=<text>&dbmode=describe&dbchip=trap&dbsheet=…&dbcard=<code>&dbpick=main:<code>&dbseg=drafts&dblibq=<text>).
    mockInit(q) {
      if (st.decks === null) requestList();
      if (q.get("dbseg")) st.seg = q.get("dbseg") === "drafts" ? "drafts" : "ready";
      if (q.get("dblibq") != null) st.libq = q.get("dblibq");
      const sheet = q.get("dbsheet");
      if (sheet === "import") st.sheet = {kind: "import", view: q.get("dbimpview") || "menu", name: "", text: "", note: ""};
      const id = q.get("dbopen");
      if (!id) return;
      openDeck(id);
      afterLoad = () => {
        if (q.get("dbview")) st.view = q.get("dbview");
        if (q.get("dbmode")) st.search.mode = q.get("dbmode");
        if (q.get("dbchip")) st.search.chips = q.get("dbchip").split(",");
        if (q.get("dbq") || q.get("dbchip")) { st.search.q = q.get("dbq") || ""; runSearch(); }
        const pk = q.get("dbpick");
        if (pk) { const [sec, c] = pk.split(":"); st.sel = {sec, code: Number(c)}; }
        if (sheet === "export") exportSheet();
        else if (sheet === "menu") st.sheet = {kind: "menu"};
        else if (sheet === "delete") st.sheet = {kind: "delete"};
        else if (sheet === "filters") st.sheet = {kind: "filters"};
        else if (sheet === "card") { const c = Number(q.get("dbcard")); st.sheet = {kind: "card", code: c}; card(c); }
        ctx.render();
      };
    },
  };
}
