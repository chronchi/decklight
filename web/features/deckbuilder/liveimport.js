// Live tournament import for the Decks tab (docs/ui/mocks/ask/deck-import.png, third source beside
// paste and file). It owns only its sheet: the deck builder routes `db:live*` actions, `live*`
// inputs and the `deck_import_live_*` / `deck_saved` replies here while its sheet is open.
//
// The server is the authority. This module sends the trimmed query, shows only the bounded rows the
// server returned, keeps the selected list's provider id + `list_sha256`, and imports by asking the
// server to re-fetch and hash-check that list. A late, cancelled or unrelated reply is ignored.
import {esc} from "../../render/card.js";
import {asText, t} from "../../lib/i18n.js";

const I = {
  back: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12 4 6 10l6 6"/></svg>',
  close: '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5 5 15"/></svg>',
  chev: '<svg class="dbchev" viewBox="0 0 20 20" aria-hidden="true"><path d="m8 4 6 6-6 6"/></svg>',
  search: '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4.5 4.5"/></svg>',
};

const SECTIONS = [["main", "decks.section.main"], ["extra", "decks.section.extra"], ["side", "decks.section.side"]];
const DEFAULT_TIMEOUT_MS = 15000;

function text(value) {
  return typeof value === "string" ? value.trim() : "";
}

function when(parts) {
  return parts.filter(Boolean).join(" · ");
}

function listMeta(record) {
  return when([
    "YGOPRODeck",
    record.event,
    record.event_date,
    record.placement,
    record.format ? String(record.format).toUpperCase() : "",
  ]);
}

function shortHash(hash) {
  const h = text(hash);
  return h.length > 14 ? h.slice(0, 8) + "…" + h.slice(-4) : h;
}

function sheet(title, body, foot, backAct) {
  return '<div class="dbscrim" data-feature="deckbuilder" data-key="dbscrim" data-act="db:closesheet"></div>' +
    '<div class="dbsheet" data-feature="deckbuilder" data-key="dbsheet-live" role="dialog" aria-modal="true" tabindex="-1" ' +
    'data-close="db:closesheet" aria-label="' + esc(title) + '">' +
    '<div class="grab" aria-hidden="true"></div><div class="mhead">' +
    (backAct ? '<button class="iconbtn" data-act="' + backAct + '" aria-label="' + t("decks.sheet.back") + '">' + I.back + "</button>" : "") +
    '<span class="mtitle">' + esc(title) + '</span><button class="iconbtn" data-act="db:closesheet" aria-label="' + t("decks.sheet.close") + '">' +
    I.close + "</button></div>" + '<div class="mbody">' + body + "</div>" +
    (foot ? '<div class="dbfoot">' + foot + "</div>" : "") + "</div>";
}

export function liveImport(opts) {
  const timeoutMs = (opts && opts.timeoutMs) || DEFAULT_TIMEOUT_MS;
  let ctx = null;
  let seq = 0;
  let timer = 0;
  const st = {
    view: "search",        // "search" | "list"
    q: "",
    searching: false,
    searchReq: null,
    results: null,         // [{id, name, event, event_date, placement, format, url, counts, list_sha256}]
    searchMeta: null,      // {provider, fetched_at, matched, returned, complete, note}
    showReq: null,
    showing: false,
    selected: null,        // the deck_import_live_list payload
    importReq: null,
    importing: false,
    importId: null,
    note: "",
    error: "",
  };

  function next(kind) {
    seq += 1;
    return "db:live:" + kind + ":" + seq;
  }
  function render() {
    if (ctx && typeof ctx.render === "function") ctx.render();
  }
  function closeTimer() {
    if (timer) clearTimeout(timer);
    timer = 0;
  }
  function arm(req, onTimeout) {
    closeTimer();
    timer = setTimeout(() => {
      timer = 0;
      if (!ctx) return;
      onTimeout(req);
      render();
    }, timeoutMs);
  }
  function reset() {
    closeTimer();
    st.view = "search";
    st.q = "";
    st.searching = false;
    st.searchReq = null;
    st.results = null;
    st.searchMeta = null;
    st.showReq = null;
    st.showing = false;
    st.selected = null;
    st.importReq = null;
    st.importing = false;
    st.importId = null;
    st.note = "";
    st.error = "";
  }

  function open(context) {
    ctx = context;
    reset();
    ctx.openSheet({kind: "live"});
  }

  // The deck builder may close the sheet (tap outside, Escape, Android back). Search/show can be
  // abandoned; an import in flight is not silently abandoned, so the caller checks busy() first.
  function dismiss() {
    closeTimer();
    st.searchReq = null;
    st.showReq = null;
    st.searching = false;
    st.showing = false;
    ctx = null;
  }
  const busy = () => !!st.importing;

  function search() {
    if (!ctx || st.importing) return false;
    const q = st.q.trim().replace(/\s+/g, " ");
    if (!q) {
      st.error = t("decks.live.err_empty");
      st.note = "";
      return true;
    }
    if (q.length > 80) {
      st.error = t("decks.live.err_long");
      st.note = "";
      return true;
    }
    closeTimer();
    st.q = q;
    st.view = "search";
    st.searching = true;
    st.showing = false;
    st.showReq = null;
    st.selected = null;
    st.results = null;
    st.searchMeta = null;
    st.error = "";
    st.note = t("decks.live.searching");
    const req = next("search");
    st.searchReq = req;
    ctx.send({t: "deck_import_live_search", q, limit: 5, req});
    arm(req, (timedOut) => {
      if (st.searchReq !== timedOut) return;
      st.searchReq = null;
      st.searching = false;
      st.note = "";
      st.error = t("decks.live.err_search_timeout");
    });
    return true;
  }

  function stop() {
    if (!ctx || st.importing) return false;
    const was = st.searching || st.showing;
    closeTimer();
    st.searchReq = null;
    st.showReq = null;
    st.searching = false;
    st.showing = false;
    if (was) {
      st.note = "";
      st.error = t("decks.live.err_stopped");
    }
    return was;
  }

  function show(id) {
    const found = id ? String(id).trim() : "";
    if (!ctx || !found || st.importing || st.showing) return false;
    closeTimer();
    st.showing = true;
    st.selected = null;
    st.error = "";
    st.note = t("decks.live.loading_list");
    const req = next("show");
    st.showReq = req;
    ctx.send({t: "deck_import_live_show", id: found, req});
    arm(req, (timedOut) => {
      if (st.showReq !== timedOut) return;
      st.showReq = null;
      st.showing = false;
      st.note = "";
      st.error = t("decks.live.err_list_timeout");
    });
    return true;
  }

  function importList() {
    const list = st.selected;
    if (!ctx || !list || st.importing) return false;
    closeTimer();
    st.importing = true;
    st.error = "";
    st.note = t("decks.live.importing_note");
    st.importId = st.importId || "live-import-" + Date.now().toString(36) + "-" + seq;
    const req = next("import");
    st.importReq = req;
    ctx.send({
      t: "deck_import_live",
      id: list.id,
      list_sha256: list.list_sha256,
      op: st.importId,
      req,
    });
    return true;
  }

  function back() {
    if (!ctx || st.importing) return false;
    if (st.view === "list") {
      st.view = "search";
      st.selected = null;
      st.showing = false;
      st.showReq = null;
      closeTimer();
      st.error = "";
      st.note = "";
      return true;
    }
    // From the live search back to the import options: paste and file stay where they were.
    closeTimer();
    ctx.openSheet({kind: "import", view: "menu", name: "", text: "", note: ""});
    ctx = null;
    return true;
  }

  function act(kind, el) {
    if (!ctx) return false;
    const a = String(kind || "").slice(3);   // db:live…
    if (a === "livesearch") return search();
    if (a === "livestop") return stop();
    if (a === "liveselect") return show(el && el.dataset ? el.dataset.id : "");
    if (a === "liveimport") return importList();
    if (a === "liveback") return back();
    return false;
  }

  function input(ev) {
    const target = ev && ev.target;
    const k = target && target.dataset && target.dataset.dbinput;
    if (!k || !k.startsWith("live")) return false;
    if (k === "liveq") {
      st.q = target.value;
      return false;   // the input already shows the text; no rerender while typing
    }
    if (k === "livename") {
      if (st.selected) st.selected.name = target.value;
      return false;
    }
    return false;
  }

  function enter() {
    return search();
  }

  // A reply is ours only when it echoes the request currently in flight. A cancelled/search-
  // superseded reply is consumed and ignored; an unrelated frame is left to the deck builder.
  function onMessage(m) {
    if (!ctx || !m || typeof m !== "object") return false;
    const req = typeof m.req === "string" ? m.req : null;
    if (!req || !req.startsWith("db:live:")) return false;
    const mine = req === st.searchReq || req === st.showReq || req === st.importReq;
    if (!mine) return true;

    if (m.t === "deck_import_live_results") {
      if (req !== st.searchReq) return true;
      closeTimer();
      st.searching = false;
      st.searchReq = null;
      st.note = "";
      st.error = "";
      st.results = Array.isArray(m.results) ? m.results : [];
      st.searchMeta = {
        provider: m.provider || "YGOPRODeck",
        fetched_at: m.fetched_at || "",
        matched: Number.isFinite(m.matched) ? m.matched : st.results.length,
        returned: Number.isFinite(m.returned) ? m.returned : st.results.length,
        complete: m.complete !== false,
        note: m.note || "",
      };
      return true;
    }
    if (m.t === "deck_import_live_list") {
      if (req !== st.showReq) return true;
      closeTimer();
      st.showing = false;
      st.showReq = null;
      st.note = "";
      st.error = "";
      st.selected = m.list || null;
      st.importId = null;
      if (!st.selected) {
        st.error = t("decks.live.err_no_list");
        return true;
      }
      st.view = "list";
      return true;
    }
    if (m.t === "deck_saved") {
      if (req !== st.importReq) return true;
      closeTimer();
      st.importing = false;
      st.importReq = null;
      const id = m.id;
      if (!id) {
        st.note = "";
        st.error = t("decks.live.err_no_saved");
        return true;
      }
      const name = st.selected ? st.selected.name : t("decks.live.the_deck");
      st.selected = null;
      st.view = "search";
      ctx.close();
      ctx.openImported(id);
      ctx.say(t("decks.live.imported", {name}));
      ctx = null;
      return true;
    }
    if (m.t === "error") {
      closeTimer();
      if (req === st.searchReq) {
        st.searchReq = null;
        st.searching = false;
        st.note = "";
        st.error = asText(m.error) || t("decks.live.err_provider");
      } else if (req === st.showReq) {
        st.showReq = null;
        st.showing = false;
        st.note = "";
        st.error = asText(m.error) || t("decks.live.err_provider_list");
      } else if (req === st.importReq) {
        st.importReq = null;
        st.importing = false;
        st.note = "";
        if (m.code === "live_list_changed") {
          st.selected = null;
          st.view = "search";
          st.importId = null;
          st.error = t("decks.live.err_changed");
        } else {
          st.error = asText(m.error) || t("decks.live.err_import");
        }
      }
      return true;
    }
    return false;
  }

  function searchHTML() {
    let h = '<label class="dblabel" for="dbliveq">' + t("decks.live.name_label") + '</label>' +
      '<div class="dbsearch">' + I.search +
      '<input id="dbliveq" class="dbsearchin" type="search" data-dbinput="liveq" aria-label="' + t("decks.live.name_label") + '" ' +
      'placeholder="' + t("decks.live.name_ph") + '" autocomplete="off" spellcheck="false" value="' + esc(st.q) + '"></div>';
    if (st.note && st.searching) {
      h += '<div class="csch-busy" role="status"><span class="csch-spin"></span><span>' + esc(st.note) + "</span></div>";
    }
    if (st.error) {
      h += '<p class="dbnote dbliveerr" role="alert">' + esc(st.error) + "</p>";
    }
    if (st.searching) {
      h += '<div class="dbtop"><button class="bigbtn" data-act="db:livestop">' + t("decks.live.stop") + "</button></div>";
    }
    if (st.results) {
      if (!st.results.length) {
        h += '<p class="emptytx">' + esc(t("decks.live.no_match", {q: st.q})) + "</p>" +
          '<p class="dbhelp">' + esc(st.searchMeta && st.searchMeta.note
            ? st.searchMeta.note : t("decks.live.try_another")) + "</p>";
      } else {
        const meta = st.searchMeta || {};
        const shown = meta.returned != null ? meta.returned : st.results.length;
        const matched = meta.matched != null ? meta.matched : shown;
        const key = meta.fetched_at
          ? (meta.complete === false ? "decks.live.matches_fetched_bounded" : "decks.live.matches_fetched")
          : (meta.complete === false ? "decks.live.matches_bounded" : "decks.live.matches");
        h += '<p class="dbhelp dblivemeta" role="status">' + esc(t(key, {
          shown, matched, provider: meta.provider || "YGOPRODeck", fetched: meta.fetched_at || "",
        })) + "</p>";
        h += '<div class="dblive">' + st.results.map((r) =>
          '<button class="dbimportrow dbliverow" data-act="db:liveselect" data-id="' + esc(r.id) + '">' +
          '<span class="tx"><span class="tt">' + esc(r.name || r.id) + "</span>" +
          '<span class="ts">' + esc(listMeta(r)) + "</span>" +
          '<span class="ts">' + esc(countsText(r.counts)) + "</span></span>" + I.chev + "</button>").join("") + "</div>";
        if (meta.note) h += '<p class="dbhelp">' + esc(meta.note) + "</p>";
      }
    }
    if (st.showing) {
      h += '<div class="csch-busy" role="status"><span class="csch-spin"></span><span>' + esc(st.note || t("decks.live.loading_list")) + "</span></div>" +
        '<div class="dbtop"><button class="bigbtn" data-act="db:livestop">' + t("decks.live.stop") + "</button></div>";
    }
    return h;
  }

  function countsText(c) {
    const n = (x) => (Number.isFinite(x) ? x : 0);
    const d = c || {};
    return t("decks.counts", {main: n(d.main), extra: n(d.extra), side: n(d.side)});
  }

  function listHTML() {
    const list = st.selected;
    if (!list) return '<p class="emptytx">' + t("decks.live.loading_list") + "</p>";
    const names = list.names || {};
    let h = '<h3 class="dblivename">' + esc(list.name || list.id) + "</h3>" +
      '<p class="dbhelp dblivesrc">' + esc(listMeta(list)) + "</p>" +
      '<p class="dbhelp dbliveurl">' + esc(list.url || "") + "</p>" +
      '<p class="ct dblivecounts">' + esc(countsText(list.counts)) + "</p>" +
      '<p class="dbhelp">' + t("decks.live.hash", {hash: shortHash(list.list_sha256)}) + "</p>";
    for (const [key, title] of SECTIONS) {
      const section = (list.sections || {})[key] || {};
      const cards = Array.isArray(section.cards) ? section.cards : [];
      if (!cards.length) continue;
      h += '<h4 class="dblivehead">' + esc(t(title)) + ' <span>' + (section.count != null ? section.count : "") + "</span></h4>" +
        '<ul class="dblivecards">' + cards.map(([code, n]) =>
          '<li><span>' + esc(names[code] || t("decks.card_n", {code})) + "</span><span>×" + n + "</span></li>").join("") + "</ul>";
    }
    if (st.error) h += '<p class="dbnote dbliveerr" role="alert">' + esc(st.error) + "</p>";
    if (st.note && st.importing) h += '<p class="dbnote" role="status">' + esc(st.note) + "</p>";
    return h;
  }

  function sheetHTML() {
    if (st.view === "list") {
      return sheet(t("decks.live.list_title"), listHTML(),
        '<button class="bigbtn" data-act="db:liveback"' + (st.importing ? " disabled" : "") + ">" + t("decks.sheet.back") + "</button>" +
        '<button class="primary" data-act="db:liveimport"' + (st.importing ? " disabled" : "") + ">" +
        (st.importing ? t("decks.live.importing") : t("decks.live.import_draft")) + "</button>", "db:liveback");
    }
    return sheet(t("decks.live.find_title"), searchHTML(),
      '<button class="bigbtn" data-act="db:liveback">' + t("decks.sheet.back") + "</button>" +
      '<button class="primary" data-act="db:livesearch"' + (st.searching ? " disabled" : "") + ">" +
      (st.searching ? t("decks.live.searching_button") : t("decks.live.search")) + "</button>", null);
  }

  return {open, dismiss, busy, act, input, enter, onMessage, sheetHTML};
}
