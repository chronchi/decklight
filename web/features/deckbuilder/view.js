// Deck builder views (docs/design/deck-builder.md): the Decks tab list, the editor and its sheets. Pure builders: state in,
// HTML out. Actions are `db:*` (index.js handles them); inputs carry data-dbinput.
import {esc, artImg} from "../../render/card.js";
import {searchBarHTML, resultsHTML, localMatcher, filterSheetHTML, filterCount} from "../cards/search.js";
import {matchDeck, deckState} from "../../render/decks.js";
import {deckTileHTML} from "../../render/deck-tiles.js";
import {asText, t} from "../../lib/i18n.js";
import {
  PICKER_ORDER, listLabel, summaryText, stripText, listLine, badgeOf, problemText, problemsTitle,
  problemsNote, fixText,
} from "./banlist.js";

const SECTIONS = [["main", "decks.section.main"], ["extra", "decks.section.extra"], ["side", "decks.section.side"]];
const I = {
  back: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12 4 6 10l6 6"/></svg>',
  more: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="4.5" cy="10" r="1.3"/><circle cx="10" cy="10" r="1.3"/><circle cx="15.5" cy="10" r="1.3"/></svg>',
  close: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5 5 15"/></svg>',
  plus: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>',
  minus: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12"/></svg>',
  chev: '<svg class="dbchev" viewBox="0 0 20 20" aria-hidden="true"><path d="m8 4 6 6-6 6"/></svg>',
  down: '<svg class="blchev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>',
  search: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4.5 4.5"/></svg>',
};

export function countsText(c) {
  const n = (x) => (Number.isFinite(x) ? x : 0);
  const d = c || {};
  return t("decks.counts", {main: n(d.main), extra: n(d.extra), side: n(d.side)});
}

// One workflow state, in words, next to the legality check (plan M4: "Ready" is never the legality line).
export function stateHTML(deck) {
  const s = deckState(deck);
  return '<span class="dbstate" data-state="' + s + '">' + t(s === "ready" ? "decks.state.ready" : "decks.state.draft") + "</span>";
}

// One legality line: "Legal" or the first problem (+ how many more), always as text. The structural check is not the
// Ready/Draft state (review B M4).
export function legalLine(legal) {
  if (!legal) return "";
  if (legal.ok) return '<span class="dbok">' + t("decks.legal.ok") + "</span>";
  const p = legal.problems || [];
  const first = typeof p[0] === "string" ? p[0] : (p[0] && p[0].text) || t("decks.legal.not_legal");
  return '<span class="dbbad">' + esc(first) + (p.length > 1 ? " · " + t("decks.legal.more", {n: p.length - 1}) : "") + "</span>";
}

function cover(code, kind) {
  return '<span class="dbcover k-' + esc(kind || "monster") + '">' + (code ? artImg(code, "small", 'alt="" loading="lazy"') : "") + "</span>";
}

// The decks of the selected segment that match the in-memory query (no request, no network). A card hit carries the
// card name, its section and its copy count from the same matcher the lobby picker uses.
export function libraryRows(decks, st) {
  const want = st.seg === "drafts" ? "draft" : "ready";
  const q = st.libq || "";
  const names = st.names || {};
  const rows = [];
  for (const d of decks || []) {
    if (deckState(d) !== want) continue;
    const m = matchDeck(d, names, q);
    if (m.ok) rows.push({d, hit: m.by === "card" ? m : null});
  }
  return rows;
}

// The Decks tab (inside the lobby scroller): one search field, Ready | Drafts as one segmented control, the decks of the
// selected state, and a floating New deck button that opens the Add a deck sheet (new, paste, tournament, file;
// approved mock docs/ui/mocks/decks/decks-top-B.png).
export function listHTML(st) {
  return libraryHTML(st) + '<button class="dbfab" data-act="db:add" aria-haspopup="dialog">' + I.plus +
    "<span>" + t("decks.list.new") + "</span></button>";
}

function libraryHTML(st) {
  const decks = st.decks;
  const ready = decks ? decks.filter((d) => deckState(d) === "ready").length : 0;
  const drafts = decks ? decks.filter((d) => deckState(d) === "draft").length : 0;
  const seg = st.seg === "drafts" ? "drafts" : "ready";
  const q = (st.libq || "").trim();
  let h = '<h2 class="sr-only">' + t("decks.list.heading") + '</h2><p class="tabintro">' + t("decks.list.intro") + "</p>" +
    '<div class="dbsearch">' + I.search + '<input class="dbsearchin" type="search" data-dbinput="libq" ' +
    'aria-label="' + t("decks.list.search") + '" placeholder="' + t("decks.list.search") + '" autocomplete="off" spellcheck="false" value="' +
    esc(st.libq || "") + '"></div>' +
    '<div class="dbseg dblibseg" role="tablist" aria-label="' + t("decks.list.state_head") + '">' +
    [["ready", "decks.state.ready", ready], ["drafts", "decks.list.drafts", drafts]].map(([k, label, n]) =>
      '<button role="tab" aria-selected="' + (seg === k) + '"' + (seg === k ? ' class="sel"' : "") +
      ' data-act="db:seg" data-seg="' + k + '">' + t(label) + ' <span class="dbn2">' + n + "</span></button>").join("") +
    "</div>";
  if (st.decksErr) {
    return h + '<p class="emptytx" role="alert">' + esc(st.decksErr) + '</p>' +
      '<div class="dbtop"><button class="bigbtn" data-act="db:reloadlist">' + t("decks.list.reload_list") + "</button></div>";
  }
  if (decks === null) return h + '<p class="emptytx" role="status">' + t("decks.list.loading") + "</p>";
  if (!decks.length) {
    return h + '<p class="emptytx">' + t("decks.list.none") + "</p>";
  }
  const rows = libraryRows(decks, st);
  const total = seg === "drafts" ? drafts : ready;
  h += '<p class="csch-status" role="status">' + (q
    ? t(total === 1 ? "decks.list.matches_one" : "decks.list.matches", {n: rows.length, total})
    : t(rows.length === 1 ? "decks.list.count_one" : "decks.list.count", {n: rows.length})) + "</p>";
  if (!rows.length) {
    if (q) {
      return h + '<p class="emptytx">' + esc(t("decks.list.no_match", {q})) + "</p>";
    }
    if (seg === "ready") {
      return h + '<p class="emptytx">' + t("decks.list.no_ready") + (drafts ? " " + t(drafts === 1 ? "decks.list.drafts_one" : "decks.list.drafts_more", {n: drafts}) : "") +
        '</p><div class="dbtop"><button class="bigbtn" data-act="db:seg" data-seg="drafts">' + t("decks.list.show_drafts") + "</button></div>";
    }
    return h + '<p class="emptytx">' + t("decks.list.no_drafts") + "</p>" +
      (ready ? '<div class="dbtop"><button class="bigbtn" data-act="db:seg" data-seg="ready">' + t("decks.list.show_ready") + "</button></div>" : "");
  }
  return h + '<ul class="dbrows">' + rows.map(({d, hit}) =>
    '<li><button class="dbrow" data-act="db:open" data-id="' + esc(d.id) + '">' + cover(d.cover, st.kindOf(d.cover)) +
    '<span class="dbtx"><span class="nm">' + esc(d.name) + '</span><span class="ln">' + countsText(d.counts) +
    "</span>" + (hit ? '<span class="hit">' + esc(t("decks.list.hit", {
      card: hit.name, n: hit.n, section: hit.sectionKey ? t("render.deck.section_" + hit.sectionKey) : hit.section,
    })) + "</span>" : "") +
    '<span class="lg">' + deckListStatus(d, st) + "</span></span>" + I.chev + "</button></li>").join("") + "</ul>";
}

// Unique cards of one section in deck order, with their copy counts.
function groups(codes) {
  const seen = new Map();
  for (const c of codes) seen.set(c, (seen.get(c) || 0) + 1);
  return [...seen.entries()];
}

// One tile in the deck grid, drawn by the shared renderer the chat's saved-deck card also uses. The banlist badge is
// added beside that renderer's button (the shared tile stays one implementation); an over card gets the danger
// outline as well as the "! " prefix, never colour alone.
function tileHTML(sec, code, n, st) {
  const c = st.card(code);
  const badge = st.edit && st.edit.banlist ? badgeOf(st.edit.banlist, code) : null;
  let h = deckTileHTML({code, name: c ? c.name : t("decks.card_n", {code}), count: n, kind: c ? c.kind : "unknown",
    act: "db:s-card", data: {sec, code}, haspopup: true});
  if (!badge) return h;
  h = h.replace('<li class="dbtile', '<li class="dbtile' + (badge.over ? " over" : ""));
  const text = (badge.over && badge.limit > 0 ? "! " : "") + badge.word;
  return h.replace(/<\/button><\/li>$/, "</button>" +
    '<span class="blb' + (badge.over ? " over" : "") + '">' + esc(text) + "</span></li>");
}

// The Decks list's legality line: a structural problem first (the deck cannot be marked Ready), then the list a room
// will check it against. A missing list is said, with what the user can do; a summary still on its way says so.
function deckListStatus(d, st) {
  if (d.legal && d.legal.ok === false) return legalLine(d.legal);
  const id = d.banlist_id;
  if (!id) return legalLine(d.legal);
  if (id === "none") return '<span class="dbok">' + t("decks.banlist.none") + "</span>";
  const s = st.bl && st.bl.get(d.id);
  const err = st.blErr && st.blErr.get(d.id);
  if (err) return '<span class="dbbad">' + esc(t("decks.banlist.check_failed", {detail: err})) + "</span>";
  if (!s || s.id !== id) return '<span class="dbnote">' + t("decks.banlist.checking") + "</span>";
  const cls = s.over || s.status === "asset_missing" ? "dbbad" : "dbok";
  return '<span class="' + cls + '">' + esc(listLine(s)) + "</span>";
}

// The deck grid. With a query or chips from the shared search bar, only matching cards show (counts stay the deck's).
function deckViewHTML(st) {
  const d = st.edit;
  const match = localMatcher(st.search);
  let h = "", shown = 0, all = 0;
  for (const [sec, title] of SECTIONS) {
    const g0 = groups(d[sec]);
    const g = match ? g0.filter(([code]) => match(st.card(code))) : g0;
    for (const [, n] of g0) all += n;
    for (const [, n] of g) shown += n;
    if (match && !g.length) continue;
    h += '<section class="dbsec" aria-labelledby="dbh-' + sec + '"><h3 id="dbh-' + sec + '">' + t(title) +
      ' <span class="dbcount">' + d[sec].length + "</span></h3>";
    if (!g0.length) {
      h += '<p class="dbempty">' + t(sec === "side" ? "decks.deck.empty_side" : sec === "extra" ? "decks.deck.empty_extra" : "decks.deck.empty_main") + "</p>";
    } else {
      h += '<ul class="dbgrid">' + g.map(([code, n]) => tileHTML(sec, code, n, st)).join("") + "</ul>";
    }
    h += "</section>";
  }
  if (!match) return h;
  const status = shown ? t(all === 1 ? "decks.deck.matches_one" : "decks.deck.matches", {shown, all})
    : t("decks.deck.no_match");
  return '<p class="csch-status" role="status">' + status + "</p>" + h;
}

// The deck page's list row: the pill opens the Banlist sheet, the count says what the list means for this deck and
// See all opens every card over it (banlist/02). A missing asset is an error line, not a count.
// The server's localized error for a missing list is `text` (a `msg` key may or may not be in the client catalog).
const banlistError = (e) => (typeof e === "string" ? e : e && e.text ? e.text : asText(e));

function banlistRowHTML(st) {
  const d = st.edit;
  const b = d && d.banlist;
  if (!b) return "";
  const id = d.viewList || b.id;
  const s = b.id === id ? b : (b.lists || []).find((x) => x.id === id) || b;
  const label = listLabel(s.name, s.id);
  const pill = '<button class="blpill" data-act="db:banlist" aria-haspopup="dialog" aria-label="' +
    esc(t("decks.banlist.pill_aria", {list: label})) + '">' + esc(label) + I.down + "</button>";
  if (s.status === "asset_missing") {
    const why = banlistError(s.error || b.error) || t("decks.banlist.missing_line", {list: label});
    return '<div class="blrow">' + pill + '<span class="dbbad">' + esc(why) + "</span></div>";
  }
  if (b.id !== id) {   // the newly picked list is still being checked
    return '<div class="blrow">' + pill + '<span class="dbnote">' + t("decks.banlist.checking") + "</span></div>";
  }
  const bad = s.over > 0;
  const text = bad ? stripText(s) : t("decks.banlist.legal");
  const see = bad && (b.problems || []).length
    ? '<button class="see" data-act="db:problems">' + t("decks.banlist.see_all") + "</button>" : "";
  return '<div class="blrow">' + pill + '<span class="' + (bad ? "dbbad" : "dbok") + '">' + esc(text) + "</span>" + see + "</div>";
}

// The Banlist sheet (banlist/03): the five offered lists and no list, each row saying what that list means for this
// deck. Real radio inputs, so arrow keys move between rows and the checked state is native. A missing list is an
// error row and cannot be chosen.
function banlistSheetHTML(st) {
  const d = st.edit;
  const b = d.banlist;
  const rows = b ? ((b.lists && b.lists.length ? b.lists : [b])) : [];
  const byId = new Map(rows.map((x) => [x.id, x]));
  const chosen = d.viewList || (b && b.id);
  let h = "";
  if (d.banlistErr) h += '<p class="blalert" role="alert">' + esc(d.banlistErr) + "</p>";
  h += '<div role="radiogroup" aria-label="' + esc(t("decks.banlist.title")) + '">';
  for (const id of PICKER_ORDER) {
    // The selected list's own result wins over the summary copy in `lists` (it alone carries a missing asset's error).
    const s = id === b.id ? b : byId.get(id);
    if (!s) continue;
    const missing = s.status === "asset_missing";
    const label = listLabel(s.name, s.id);
    const status = missing ? banlistError(s.error || b.error) || t("decks.banlist.missing") : summaryText(s);
    const cls = missing || s.over ? " bad" : " ok";
    h += '<label class="blopt"' + (missing ? ' aria-disabled="true"' : "") + '>' +
      '<input type="radio" name="dbbl" value="' + esc(id) + '" data-act="db:listpick" data-list="' + esc(id) + '"' +
      (id === chosen ? " checked" : "") + (missing ? " disabled" : "") + ">" +
      '<span class="r" aria-hidden="true"></span><span class="tx"><span class="nm">' + esc(label) +
      '</span><span class="s' + cls + '">' + esc(status) + "</span></span></label>";
  }
  h += "</div>" + '<p class="blnote">' + t("decks.banlist.note") + "</p>";
  return sheet("banlist", t("decks.banlist.title"), h, "");
}

// The Problems sheet (banlist/04): every violating card, with Remove or Keep N. Each button is one revision-checked
// deck_keep; the sheet stays open and the rows shrink as the server acknowledges each edit.
function problemsSheetHTML(st) {
  const d = st.edit;
  const b = d.banlist;
  if (!b) return "";
  const list = listLabel(b.name, b.id);
  let h = "";
  if (d.banlistErr) h += '<p class="blalert" role="alert">' + esc(d.banlistErr) + "</p>";
  const problems = b.problems || [];
  if (!problems.length) {
    h += '<p class="blnote" style="margin-top:0">' + esc(t("decks.banlist.problems_none", {list})) + "</p>";
    return sheet("problems", problemsTitle(b), h, "");
  }
  h += '<p class="blnote" style="margin-top:0">' + esc(problemsNote(b)) + "</p>";
  for (const p of problems) {
    const card = st.card(p.code) || (st.names && st.names[p.code] ? {name: st.names[p.code]} : null);
    const name = card ? card.name : t("decks.card_n", {code: p.code});
    const fix = fixText(p);
    const aria = p.limit == null || p.limit === 0
      ? t("decks.banlist.remove_aria", {card: name})
      : t("decks.banlist.keep_aria", {n: p.limit, card: name});
    h += '<div class="blprob"><span class="tx"><span class="nm">' + esc(name) +
      '</span><span class="s">' + esc(problemText(p, b)) + "</span></span>" +
      '<button class="fix" data-act="db:keep" data-code="' + p.code + '" aria-label="' + esc(aria) + '">' +
      esc(fix) + "</button></div>";
  }
  return sheet("problems", problemsTitle(b), h, "");
}

// The editor: header, counts + legality, the Deck / Add cards switch, the body and (Add cards) the search bar.
export function editorHTML(st) {
  const d = st.edit;
  const c = st.counts(d);
  const total = c.main + c.extra + c.side;
  // Saving takes well under a second, so only a failure is shown (the row no longer shifts while adding).
  const save = d.saveErr ? t("decks.edit.not_saved", {detail: d.saveErr}) : "";
  const conflict = d.conflict
    ? '<div class="dbconflict" role="alert"><p>' + esc(d.conflict.error) +
      '</p><div class="row"><button class="bigbtn" data-act="db:reload">' + t("decks.edit.reload") + '</button>' +
      '<button class="bigbtn" data-act="db:savecopy">' + t("decks.edit.save_copy") + "</button></div></div>"
    : "";
  let h = '<div id="lobby" class="dbedit" data-feature="deckbuilder"><header class="dbhead">' +
    '<button class="iconbtn" data-act="db:close" aria-label="' + t("decks.edit.back") + '">' + I.back + "</button>" +
    '<input class="dbtitle" data-dbinput="name" value="' + esc(d.name) + '" aria-label="' + t("decks.edit.name") + '" maxlength="60" spellcheck="false">' +
    '<button class="dbexport" data-act="db:export">' + t("decks.edit.export") + '</button>' +
    '<button class="iconbtn" data-act="db:menu" aria-label="' + t("decks.edit.more") + '" aria-haspopup="menu">' + I.more + "</button></header>" +
    '<div class="dbsub">' + stateHTML(d) + '<span class="ct">' + countsText(c) + "</span>" +
    // Structural legality is not Ready and not the list check: it is said only when it fails (plan M4, Rev 2 #7).
    (st.legal && st.legal.ok === false ? legalLine(st.legal) : "") +
    (d.stateErr ? '<span class="dbstateerr" role="alert">' + esc(d.stateErr) + "</span>" : "") +
    (d.loadErr ? '<span class="dbload" role="status">' + esc(d.loadErr) + "</span>" : "") +
    '<span class="sv' + (d.saveErr ? " bad" : "") + '" role="status">' + esc(save) + "</span>" +
    banlistRowHTML(st) + "</div>" + conflict +
    '<div class="dbseg" role="tablist" aria-label="' + t("decks.edit.view_head") + '">' +
    ['deck', 'add'].map((k) => '<button role="tab" aria-selected="' + (st.view === k) + '"' + (st.view === k ? ' class="sel"' : "") +
      ' data-act="db:view" data-view="' + k + '">' + (k === "deck" ? t("decks.edit.tab_deck", {n: total}) : t("decks.edit.tab_add")) + "</button>").join("") +
    "</div>";
  if (st.view === "deck") {
    h += '<div class="lscroll dbbody dbresults">' + deckViewHTML(st) + "</div>" +
      searchBarHTML(st.search, "db:s-", {local: true, placeholder: t("decks.edit.find")});
  } else {
    h += '<div class="lscroll dbbody dbresults">' + resultsHTML(st.search, {p: "db:s-", add: true, countOf: st.copies, countIn: st.copiesIn}) +
      "</div>" + searchBarHTML(st.search, "db:s-");
  }
  return h + "</div>";
}

function sheet(key, title, body, foot) {
  return '<div class="dbscrim" data-feature="deckbuilder" data-key="dbscrim" data-act="db:closesheet"></div>' +
    '<div class="dbsheet" data-feature="deckbuilder" data-key="dbsheet-' + key + '" role="dialog" aria-modal="true" tabindex="-1" data-close="db:closesheet" aria-label="' + esc(title) + '">' +
    '<div class="grab" aria-hidden="true"></div><div class="mhead"><span class="mtitle">' + esc(title) + '</span><button class="iconbtn" data-act="db:closesheet" aria-label="' + t("decks.sheet.close") + '">' +
    I.close + "</button></div>" + '<div class="mbody">' + body + "</div>" + (foot ? '<div class="dbfoot">' + foot + "</div>" : "") + "</div>";
}

// One row per deck part the card may go in (Main or Extra, and Side): name, − count +. Max 3 copies in all.
function secStepper(st, code, sec) {
  const n = st.copiesIn(code, sec);
  const nm = t("decks.section." + sec);
  const full = st.copies(code) >= 3;
  return '<div class="dbsecrow" role="group" aria-label="' + esc(nm) + '"><span class="nm">' + esc(nm) + "</span>" +
    '<button class="iconbtn" data-act="db:cminus" data-sec="' + sec + '" data-code="' + code + '" aria-label="' + esc(t("decks.card.remove_one", {section: nm})) +
    '"' + (n ? "" : " disabled") + ">" + I.minus + "</button>" +
    '<span class="n" aria-live="polite" aria-label="' + esc(t("decks.card.count_in", {n, section: nm})) + '">' + n + "</span>" +
    '<button class="iconbtn" data-act="db:cplus" data-sec="' + sec + '" data-code="' + code + '" aria-label="' + esc(t("decks.card.add_one", {section: nm})) +
    '"' + (full ? " disabled" : "") + ">" + I.plus + "</button></div>";
}

// The open sheet (export, import, menu, delete confirm, card details), or "".
export function sheetHTML(st) {
  const s = st.sheet;
  if (!s) return "";
  if (s.kind === "banlist") return banlistSheetHTML(st);
  if (s.kind === "problems") return problemsSheetHTML(st);
  if (s.kind === "export") {
    return sheet("export", t("decks.export.title", {name: st.edit.name}),
      '<p class="dbhelp">' + t("decks.export.help") + "</p>" +
      '<textarea class="dbydk" readonly aria-label="' + t("decks.export.list_aria") + '" spellcheck="false">' + esc(s.ydk) + "</textarea>" +
      (s.note ? '<p class="dbnote" role="status">' + esc(s.note) + "</p>" : '<p class="dbnote" role="status"></p>'),
      '<button class="primary" data-act="db:copy">' + t("decks.export.copy") + "</button>" +
      '<button class="bigbtn" data-act="db:share">' + t(st.canShare ? "decks.export.share" : "decks.export.download") + "</button>" +
      '<button class="linkbtn" data-act="db:copyydke">' + t("decks.export.copy_ydke") + "</button>");
  }
  if (s.kind === "import") {
    const file = '<input type="file" id="dbfile" accept=".ydk,text/plain" hidden data-dbinput="file">';
    if ((s.view || "menu") === "menu") {
      // Add a deck (docs/ui/mocks/decks/decks-top-A-sheet.png, from the import sheet docs/ui/mocks/ask/deck-import.png):
      // a new empty deck, paste, the live tournament list, or a file. The live row appears only when the host has wired
      // the seam; no inert control ships.
      const rows = [
        ["db:new", "decks.import.new", "decks.import.new_note"],
        ["db:importpaste", "decks.import.paste", "decks.import.paste_note"],
        ...(st.liveImport ? [["db:importlive", "decks.import.live", "decks.import.live_note"]] : []),
        ["db:pickfile", "decks.import.file", "decks.import.file_note"],
      ];
      return sheet("import", t("decks.import.title"),
        '<div class="dbimport">' + rows.map(([act, title, sub]) =>
          '<button class="dbimportrow" data-act="' + act + '"><span class="tx"><span class="tt">' + esc(t(title)) +
          '</span><span class="ts">' + esc(t(sub)) + "</span></span>" + I.chev + "</button>").join("") + "</div>" +
        '<p class="dbhelp">' + t("decks.import.drafts_note") + "</p>" + file,
        "");
    }
    return sheet("import", t("decks.import.paste_title"),
      '<label class="dblabel" for="dbimpname">' + t("decks.import.name") + '</label><input id="dbimpname" class="dbfield" data-dbinput="impname" ' +
      'maxlength="60" placeholder="' + t("decks.import.name_ph") + '" value="' + esc(s.name || "") + '">' +
      '<label class="dblabel" for="dbimptext">' + t("decks.import.list_label") + '</label>' +
      '<textarea id="dbimptext" class="dbydk" data-dbinput="imptext" spellcheck="false" placeholder="#main&#10;14558128&#10;…">' +
      esc(s.text || "") + "</textarea>" + file +
      (s.note ? '<p class="dbnote" role="alert">' + esc(s.note) + "</p>" : ""),
      '<button class="primary" data-act="db:doimport"' + ((s.text || "").trim() ? "" : " disabled") + ">" + t("decks.import.do") + "</button>" +
      '<button class="bigbtn" data-act="db:pickfile">' + t("decks.import.open_file") + "</button>" +
      '<button class="linkbtn" data-act="db:importback">' + t("decks.import.back") + "</button>");
  }
  if (s.kind === "menu") {
    // Mark Ready needs a saved record: a new, unsaved deck gets its id from the autosave first.
    const draft = deckState(st.edit) === "draft" && !!st.edit.id;
    return sheet("menu", st.edit.name,
      '<div class="dbmenu" role="menu">' +
      (draft ? '<button role="menuitem" data-act="db:ready"' + (st.edit.statePending ? " disabled" : "") + ">" + t("decks.menu.ready") + "</button>" : "") +
      '<button role="menuitem" data-act="db:duplicate">' + t("decks.menu.duplicate") + "</button>" +
      '<button role="menuitem" data-act="db:export">' + t("decks.menu.export") + "</button>" +
      '<button role="menuitem" class="danger" data-act="db:askdelete">' + t("decks.menu.delete") + "</button></div>" +
      (draft ? '<p class="dbhelp">' + t("decks.menu.ready_note") + "</p>" : ""));
  }
  if (s.kind === "delete") {
    return sheet("delete", t("decks.delete.title", {name: st.edit.name}),
      '<p class="dbhelp">' + t("decks.delete.help") + "</p>" +
      (s.err ? '<p class="dbnote" role="alert">' + esc(s.err) + "</p>" : ""),
      '<button class="primary danger" data-act="db:delete"' + (st.edit.deleting ? " disabled" : "") + ">" + t("decks.delete.do") + "</button>" +
      '<button class="bigbtn" data-act="db:closesheet">' + t("decks.delete.keep") + "</button>");
  }
  if (s.kind === "filters") {
    const n = filterCount(st.search);
    return sheet("filters", t("decks.search.filters"), filterSheetHTML(st.search, "db:s-"),
      '<button class="bigbtn" data-act="db:s-fclear"' + (n ? "" : " disabled") + ">" + t("decks.filters.clear") + "</button>" +
      '<button class="primary" data-act="db:s-fapply">' + (n ? t(n === 1 ? "decks.filters.show_one" : "decks.filters.show", {n}) : t("decks.filters.show_none")) +
      "</button>");
  }
  if (s.kind === "card") {
    const c = st.card(s.code);
    const name = c ? c.name : t("decks.card_n", {code: s.code});
    const inMain = st.copies(s.code);
    return sheet("card", name,
      '<div class="dbcd"><span class="dbcdart k-' + esc(c ? c.kind : "unknown") + '">' + artImg(s.code, "small", 'alt=""') + "</span>" +
      '<div><p class="ln">' + esc(c ? c.line : "") + (c && c.extra ? " · " + t("decks.kind.extra") : "") + "</p>" +
      '<p class="dbinmain">' + (inMain ? t(inMain === 1 ? "decks.card.in_deck_one" : "decks.card.in_deck", {n: inMain}) : t("decks.card.not_in_deck")) +
      "</p></div></div>" + '<p class="dbcdtext">' + esc(c && c.text ? c.text : t("decks.card.loading_text")) + "</p>",
      secStepper(st, s.code, st.isExtra(s.code) ? "extra" : "main") + secStepper(st, s.code, "side"));
  }
  return "";
}
