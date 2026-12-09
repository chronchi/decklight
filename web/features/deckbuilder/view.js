// Deck builder views (docs/design/deck-builder.md): the Decks tab list, the editor and its sheets. Pure builders: state in,
// HTML out. Actions are `db:*` (index.js handles them); inputs carry data-dbinput.
import {esc, artImg} from "../../render/card.js";
import {searchBarHTML, resultsHTML, localMatcher, filterSheetHTML, filterCount} from "../cards/search.js";
import {matchDeck, deckState} from "../../render/decks.js";
import {deckTileHTML} from "../../render/deck-tiles.js";

const SECTIONS = [["main", "Main Deck"], ["extra", "Extra Deck"], ["side", "Side Deck"]];
const I = {
  back: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12 4 6 10l6 6"/></svg>',
  more: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="4.5" cy="10" r="1.3"/><circle cx="10" cy="10" r="1.3"/><circle cx="15.5" cy="10" r="1.3"/></svg>',
  close: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5 5 15"/></svg>',
  plus: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>',
  minus: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 10h12"/></svg>',
  chev: '<svg class="dbchev" viewBox="0 0 20 20" aria-hidden="true"><path d="m8 4 6 6-6 6"/></svg>',
  search: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4.5 4.5"/></svg>',
};

export function countsText(c) {
  const n = (x) => (Number.isFinite(x) ? x : 0);
  const d = c || {};
  return "Main " + n(d.main) + " · Extra " + n(d.extra) + " · Side " + n(d.side);
}

// One workflow state, in words, next to the legality check (plan M4: "Ready" is never the legality line).
export function stateHTML(deck) {
  const s = deckState(deck);
  return '<span class="dbstate" data-state="' + s + '">' + (s === "ready" ? "Ready" : "Draft") + "</span>";
}

// One legality line: "Legal" or the first problem (+ how many more), always as text. The structural check is not the
// Ready/Draft state (review B M4).
export function legalLine(legal) {
  if (!legal) return "";
  if (legal.ok) return '<span class="dbok">Legal</span>';
  const p = legal.problems || [];
  const first = typeof p[0] === "string" ? p[0] : (p[0] && p[0].text) || "Not legal";
  return '<span class="dbbad">' + esc(first) + (p.length > 1 ? " · " + (p.length - 1) + " more" : "") + "</span>";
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
    "<span>New deck</span></button>";
}

function libraryHTML(st) {
  const decks = st.decks;
  const ready = decks ? decks.filter((d) => deckState(d) === "ready").length : 0;
  const drafts = decks ? decks.filter((d) => deckState(d) === "draft").length : 0;
  const seg = st.seg === "drafts" ? "drafts" : "ready";
  const q = (st.libq || "").trim();
  let h = '<h2 class="sr-only">Your decks</h2><p class="tabintro">Build decks, then play them against the bot or people.</p>' +
    '<div class="dbsearch">' + I.search + '<input class="dbsearchin" type="search" data-dbinput="libq" ' +
    'aria-label="Search decks or cards" placeholder="Search decks or cards" autocomplete="off" spellcheck="false" value="' +
    esc(st.libq || "") + '"></div>' +
    '<div class="dbseg dblibseg" role="tablist" aria-label="Deck state">' +
    [["ready", "Ready", ready], ["drafts", "Drafts", drafts]].map(([k, t, n]) =>
      '<button role="tab" aria-selected="' + (seg === k) + '"' + (seg === k ? ' class="sel"' : "") +
      ' data-act="db:seg" data-seg="' + k + '">' + t + ' <span class="dbn2">' + n + "</span></button>").join("") +
    "</div>";
  if (st.decksErr) {
    return h + '<p class="emptytx" role="alert">' + esc(st.decksErr) + '</p>' +
      '<div class="dbtop"><button class="bigbtn" data-act="db:reloadlist">Reload the deck list</button></div>';
  }
  if (decks === null) return h + '<p class="emptytx" role="status">Loading your decks…</p>';
  if (!decks.length) {
    return h + '<p class="emptytx">No decks yet. Start a new one, or import a .ydk file or a copied deck list.</p>';
  }
  const rows = libraryRows(decks, st);
  const total = seg === "drafts" ? drafts : ready;
  h += '<p class="csch-status" role="status">' + (q
    ? rows.length + " of " + total + (total === 1 ? " deck matches" : " decks match")
    : rows.length + (rows.length === 1 ? " deck" : " decks")) + "</p>";
  if (!rows.length) {
    if (q) {
      return h + '<p class="emptytx">No decks match “' + esc(q) + '”. Search a deck name, or a card in Main, Extra or Side.</p>';
    }
    if (seg === "ready") {
      return h + '<p class="emptytx">No ready decks yet.' + (drafts ? " " + drafts + (drafts === 1 ? " draft" : " drafts") + "." : "") +
        '</p><div class="dbtop"><button class="bigbtn" data-act="db:seg" data-seg="drafts">Show drafts</button></div>';
    }
    return h + '<p class="emptytx">No drafts yet. New decks and imports start here.</p>' +
      (ready ? '<div class="dbtop"><button class="bigbtn" data-act="db:seg" data-seg="ready">Show ready decks</button></div>' : "");
  }
  return h + '<ul class="dbrows">' + rows.map(({d, hit}) =>
    '<li><button class="dbrow" data-act="db:open" data-id="' + esc(d.id) + '">' + cover(d.cover, st.kindOf(d.cover)) +
    '<span class="dbtx"><span class="nm">' + esc(d.name) + '</span><span class="ln">' + countsText(d.counts) +
    "</span>" + (hit ? '<span class="hit">Has ' + esc(hit.name) + " ×" + hit.n + " · " + esc(hit.section) + "</span>" : "") +
    '<span class="lg">' + legalLine(d.legal) + "</span></span>" + I.chev + "</button></li>").join("") + "</ul>";
}

// Unique cards of one section in deck order, with their copy counts.
function groups(codes) {
  const seen = new Map();
  for (const c of codes) seen.set(c, (seen.get(c) || 0) + 1);
  return [...seen.entries()];
}

// One tile in the deck grid, drawn by the shared renderer the chat's saved-deck card also uses.
function tileHTML(sec, code, n, st) {
  const c = st.card(code);
  return deckTileHTML({code, name: c ? c.name : "Card " + code, count: n, kind: c ? c.kind : "unknown",
    act: "db:s-card", data: {sec, code}, haspopup: true});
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
    h += '<section class="dbsec" aria-labelledby="dbh-' + sec + '"><h3 id="dbh-' + sec + '">' + title +
      ' <span class="dbcount">' + d[sec].length + "</span></h3>";
    if (!g0.length) {
      h += '<p class="dbempty">' + (sec === "side" ? "Empty. Tap a card, then + Side."
        : sec === "extra" ? "Empty. Fusion, Synchro, Xyz and Link monsters land here." : "Empty. Add cards to start.") + "</p>";
    } else {
      h += '<ul class="dbgrid">' + g.map(([code, n]) => tileHTML(sec, code, n, st)).join("") + "</ul>";
    }
    h += "</section>";
  }
  if (!match) return h;
  const status = shown ? shown + " of " + all + (all === 1 ? " card matches" : " cards match")
    : "No cards in this deck match. Try Add cards to search every card.";
  return '<p class="csch-status" role="status">' + status + "</p>" + h;
}

// The editor: header, counts + legality, the Deck / Add cards switch, the body and (Add cards) the search bar.
export function editorHTML(st) {
  const d = st.edit;
  const c = st.counts(d);
  const total = c.main + c.extra + c.side;
  // Saving takes well under a second, so only a failure is shown (the row no longer shifts while adding).
  const save = d.saveErr ? "Not saved: " + d.saveErr : "";
  const conflict = d.conflict
    ? '<div class="dbconflict" role="alert"><p>' + esc(d.conflict.error) +
      '</p><div class="row"><button class="bigbtn" data-act="db:reload">Reload</button>' +
      '<button class="bigbtn" data-act="db:savecopy">Save as copy</button></div></div>'
    : "";
  let h = '<div id="lobby" class="dbedit" data-feature="deckbuilder"><header class="dbhead">' +
    '<button class="iconbtn" data-act="db:close" aria-label="Back to your decks">' + I.back + "</button>" +
    '<input class="dbtitle" data-dbinput="name" value="' + esc(d.name) + '" aria-label="Deck name" maxlength="60" spellcheck="false">' +
    '<button class="dbexport" data-act="db:export">Export</button>' +
    '<button class="iconbtn" data-act="db:menu" aria-label="More deck actions" aria-haspopup="menu">' + I.more + "</button></header>" +
    '<div class="dbsub">' + stateHTML(d) + '<span class="ct">' + countsText(c) + '</span><span class="lg">' + legalLine(st.legal) + "</span>" +
    (d.stateErr ? '<span class="dbstateerr" role="alert">' + esc(d.stateErr) + "</span>" : "") +
    (d.loadErr ? '<span class="dbload" role="status">' + esc(d.loadErr) + "</span>" : "") +
    '<span class="sv' + (d.saveErr ? " bad" : "") + '" role="status">' + esc(save) + "</span></div>" + conflict +
    '<div class="dbseg" role="tablist" aria-label="Editor view">' +
    ['deck', 'add'].map((k) => '<button role="tab" aria-selected="' + (st.view === k) + '"' + (st.view === k ? ' class="sel"' : "") +
      ' data-act="db:view" data-view="' + k + '">' + (k === "deck" ? "Deck (" + total + ")" : "Add cards") + "</button>").join("") +
    "</div>";
  if (st.view === "deck") {
    h += '<div class="lscroll dbbody dbresults">' + deckViewHTML(st) + "</div>" +
      searchBarHTML(st.search, "db:s-", {local: true, placeholder: "Find in this deck…"});
  } else {
    h += '<div class="lscroll dbbody dbresults">' + resultsHTML(st.search, {p: "db:s-", add: true, countOf: st.copies, countIn: st.copiesIn}) +
      "</div>" + searchBarHTML(st.search, "db:s-");
  }
  return h + "</div>";
}

function sheet(key, title, body, foot) {
  return '<div class="dbscrim" data-feature="deckbuilder" data-key="dbscrim" data-act="db:closesheet"></div>' +
    '<div class="dbsheet" data-feature="deckbuilder" data-key="dbsheet-' + key + '" role="dialog" aria-modal="true" tabindex="-1" data-close="db:closesheet" aria-label="' + esc(title) + '">' +
    '<div class="grab" aria-hidden="true"></div><div class="mhead"><span class="mtitle">' + esc(title) + '</span><button class="iconbtn" data-act="db:closesheet" aria-label="Close">' +
    I.close + "</button></div>" + '<div class="mbody">' + body + "</div>" + (foot ? '<div class="dbfoot">' + foot + "</div>" : "") + "</div>";
}

// One row per deck part the card may go in (Main or Extra, and Side): name, − count +. Max 3 copies in all.
function secStepper(st, code, sec) {
  const n = st.copiesIn(code, sec);
  const nm = sec === "main" ? "Main Deck" : sec === "extra" ? "Extra Deck" : "Side Deck";
  const full = st.copies(code) >= 3;
  return '<div class="dbsecrow" role="group" aria-label="' + nm + '"><span class="nm">' + nm + "</span>" +
    '<button class="iconbtn" data-act="db:cminus" data-sec="' + sec + '" data-code="' + code + '" aria-label="Remove one from ' +
    nm + '"' + (n ? "" : " disabled") + ">" + I.minus + "</button>" +
    '<span class="n" aria-live="polite" aria-label="' + n + " in " + nm + '">' + n + "</span>" +
    '<button class="iconbtn" data-act="db:cplus" data-sec="' + sec + '" data-code="' + code + '" aria-label="Add one to ' +
    nm + '"' + (full ? " disabled" : "") + ">" + I.plus + "</button></div>";
}

// The open sheet (export, import, menu, delete confirm, card details), or "".
export function sheetHTML(st) {
  const s = st.sheet;
  if (!s) return "";
  if (s.kind === "export") {
    return sheet("export", "Export " + st.edit.name,
      '<p class="dbhelp">A .ydk deck list works in EDOPro, YGO Omega and most deck sites.</p>' +
      '<textarea class="dbydk" readonly aria-label="Deck list (.ydk)" spellcheck="false">' + esc(s.ydk) + "</textarea>" +
      (s.note ? '<p class="dbnote" role="status">' + esc(s.note) + "</p>" : '<p class="dbnote" role="status"></p>'),
      '<button class="primary" data-act="db:copy">Copy</button>' +
      '<button class="bigbtn" data-act="db:share">' + (st.canShare ? "Share or save file" : "Download .ydk") + "</button>" +
      '<button class="linkbtn" data-act="db:copyydke">Copy as ydke:// link</button>');
  }
  if (s.kind === "import") {
    const file = '<input type="file" id="dbfile" accept=".ydk,text/plain" hidden data-dbinput="file">';
    if ((s.view || "menu") === "menu") {
      // Add a deck (docs/ui/mocks/decks/decks-top-A-sheet.png, from the import sheet docs/ui/mocks/ask/deck-import.png):
      // a new empty deck, paste, the live tournament list, or a file. The live row appears only when the host has wired
      // the seam; no inert control ships.
      const rows = [
        ["db:new", "New deck", "Start empty and add cards"],
        ["db:importpaste", "Paste a list", "Paste deck text or .ydk content"],
        ...(st.liveImport ? [["db:importlive", "Find a tournament deck", "Search and import a live decklist"]] : []),
        ["db:pickfile", "Open a file", "Choose a .ydk file from your device"],
      ];
      return sheet("import", "Add a deck",
        '<div class="dbimport">' + rows.map(([act, t, sub]) =>
          '<button class="dbimportrow" data-act="' + act + '"><span class="tx"><span class="tt">' + esc(t) +
          '</span><span class="ts">' + esc(sub) + "</span></span>" + I.chev + "</button>").join("") + "</div>" +
        '<p class="dbhelp">New and imported decks open as drafts.</p>' + file,
        "");
    }
    return sheet("import", "Paste a deck list",
      '<label class="dblabel" for="dbimpname">Name</label><input id="dbimpname" class="dbfield" data-dbinput="impname" ' +
      'maxlength="60" placeholder="Imported deck" value="' + esc(s.name || "") + '">' +
      '<label class="dblabel" for="dbimptext">Deck list (.ydk text or a ydke:// link)</label>' +
      '<textarea id="dbimptext" class="dbydk" data-dbinput="imptext" spellcheck="false" placeholder="#main&#10;14558128&#10;…">' +
      esc(s.text || "") + "</textarea>" + file +
      (s.note ? '<p class="dbnote" role="alert">' + esc(s.note) + "</p>" : ""),
      '<button class="primary" data-act="db:doimport"' + ((s.text || "").trim() ? "" : " disabled") + ">Import</button>" +
      '<button class="bigbtn" data-act="db:pickfile">Open a .ydk file</button>' +
      '<button class="linkbtn" data-act="db:importback">Back to import options</button>');
  }
  if (s.kind === "menu") {
    // Mark Ready needs a saved record: a new, unsaved deck gets its id from the autosave first.
    const draft = deckState(st.edit) === "draft" && !!st.edit.id;
    return sheet("menu", st.edit.name,
      '<div class="dbmenu" role="menu">' +
      (draft ? '<button role="menuitem" data-act="db:ready"' + (st.edit.statePending ? " disabled" : "") + ">Mark Ready</button>" : "") +
      '<button role="menuitem" data-act="db:duplicate">Duplicate</button>' +
      '<button role="menuitem" data-act="db:export">Export</button>' +
      '<button role="menuitem" class="danger" data-act="db:askdelete">Delete…</button></div>' +
      (draft ? '<p class="dbhelp">Mark Ready runs the structural deck check on this list: counts and copies, no banlist.</p>' : ""));
  }
  if (s.kind === "delete") {
    return sheet("delete", "Delete " + st.edit.name + "?",
      '<p class="dbhelp">The deck leaves your list. Its file is kept in the app’s trash folder, so it can be recovered.</p>' +
      (s.err ? '<p class="dbnote" role="alert">' + esc(s.err) + "</p>" : ""),
      '<button class="primary danger" data-act="db:delete"' + (st.edit.deleting ? " disabled" : "") + ">Delete deck</button>" +
      '<button class="bigbtn" data-act="db:closesheet">Keep it</button>');
  }
  if (s.kind === "filters") {
    const n = filterCount(st.search);
    return sheet("filters", "Filters", filterSheetHTML(st.search, "db:s-"),
      '<button class="bigbtn" data-act="db:s-fclear"' + (n ? "" : " disabled") + ">Clear all</button>" +
      '<button class="primary" data-act="db:s-fapply">' + (n ? "Show results · " + n + (n === 1 ? " filter" : " filters") : "Show results") +
      "</button>");
  }
  if (s.kind === "card") {
    const c = st.card(s.code);
    const name = c ? c.name : "Card " + s.code;
    const inMain = st.copies(s.code);
    return sheet("card", name,
      '<div class="dbcd"><span class="dbcdart k-' + esc(c ? c.kind : "unknown") + '">' + artImg(s.code, "small", 'alt=""') + "</span>" +
      '<div><p class="ln">' + esc(c ? c.line : "") + (c && c.extra ? " · Extra Deck" : "") + "</p>" +
      '<p class="dbinmain">' + (inMain ? inMain + (inMain === 1 ? " copy" : " copies") + " in this deck" : "Not in this deck") +
      "</p></div></div>" + '<p class="dbcdtext">' + esc(c && c.text ? c.text : "Loading the card text…") + "</p>",
      secStepper(st, s.code, st.isExtra(s.code) ? "extra" : "main") + secStepper(st, s.code, "side"));
  }
  return "";
}
