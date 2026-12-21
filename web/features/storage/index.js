// Settings > Storage (docs/plans/2026-12-11-storage.md rev 7 §4; mocks docs/ui/mocks/storage/, approved
// 2026-12-12). One screen for every owned kind, with the reviewed delete/rebuild/restore/cap flow shared with
// Games (./flow.js, ./sheet.js). The server (rust/crates/decklight-server/src/storage.rs) owns every check; this
// screen only shows its usage, items, previews, reports and localized errors.
import {esc} from "../../render/card.js";
import {asText, fmtDate, fmtNum, t} from "../../lib/i18n.js";
import {createFlow} from "./flow.js";
import {capValueLabel, dateText, mb, mbTotal, noticeHTML, noticeHTMLRaw, reportCardHTML, ageSheetHTML} from "./sheet.js";

const PAGE = 30;
const ITEM_PAGE = 100;
const FILTERS = [["all", "storage.filter.all"], ["hosted", "storage.filter.hosted"],
  ["bot", "storage.filter.bot"], ["people", "storage.filter.people"]];
const LIST_KINDS = new Set(["logs", "analysis", "art", "models"]);
const STAR = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.6-5 2.6.9-5.6-4-3.9 5.6-.8z"/></svg>';
const TICK = '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 12.5 4 4 8-9"/></svg>';
const CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M8 5l5 5-5 5"/></svg>';
const BACK = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5"/></svg>';

const sum = (rows, key) => (rows || []).reduce((n, row) => n + (Number(row[key]) || 0), 0);

export function storageFeature(ctx) {
  const st = {
    view: "overview",
    usage: null,
    usageLoading: false,
    usageError: null,
    games: null,             // {key, pending} | {key, error} | {key, data}
    items: new Map(),        // kind -> {pending} | {error} | {items, total, managed_outside, notice}
    filter: "all",
    q: "",
    limit: PAGE,
    selecting: false,
    selAll: false,
    sel: new Set(),
    lanOpen: false,
    lanSel: new Set(),
    ageOpen: false,
    ageDate: "",
    journal: null,           // {id, pending} | {id, error} | {id, data}
    report: null,
    reportKind: null,
    reportFresh: false,
    error: null,
  };
  const flow = createFlow({
    send: (m) => { if (!ctx.mock) ctx.send(m); },
    onDone(report, kind) {
      st.report = report;
      st.reportKind = kind;
      st.reportFresh = true;
      st.selecting = false;
      st.selAll = false;
      st.sel.clear();
      st.lanSel.clear();
      st.lanOpen = false;
      st.ageOpen = false;
      st.items.clear();
      st.games = null;
      st.journal = null;
      if (kind === "delete" || kind === "rebuild" || kind === "restore" || kind === "cap") {
        // A list stays on its own list; a delete from the overview (Trash) returns there.
        if (st.view === "overview" && kind !== "delete") st.view = "games";
      }
      loadUsage(true);
      if (ctx.onChanged) ctx.onChanged();
    },
  });
  let seq = 0;
  const waiters = new Map();

  const send = (m) => { if (!ctx.mock) ctx.send(m); };
  function cmd(command, args, done) {
    const req = "storage-ui:" + (++seq);
    if (done) waiters.set(req, done);
    send({t: command, args: args || {}, req});
    return req;
  }

  // ---- server messages -----------------------------------------------------------------------------------------
  function onMessage(m) {
    if (!m) return false;
    if (flow.onMessage(m)) { ctx.render(); return true; }
    if (m.t === "storage_status") {
      // Automatic cap enforcement or another client's cleanup: refresh everything that is on screen.
      st.items.clear();
      st.games = null;
      loadUsage(true);
      ctx.render();
      return true;
    }
    if (m.req && String(m.req).startsWith("storage-ui:")) {
      const done = waiters.get(m.req);
      if (!done) return true;
      waiters.delete(m.req);
      done(m);
      ctx.render();
      return true;
    }
    if ((m.t === "ask_data" || m.t === "ask_data_pending") && typeof m.key === "string" && m.key.startsWith("storage:list:")) {
      if (m.t === "ask_data_pending") return true;
      if (st.games && st.games.key === m.key) {
        st.games = m.error ? {key: m.key, error: m.error} : {key: m.key, data: m.result};
      }
      ctx.render();
      return true;
    }
    return false;
  }

  // ---- loading -------------------------------------------------------------------------------------------------
  function loadUsage(force) {
    if (st.usageLoading) return;
    if (!force && st.usage) return;
    st.usageLoading = true;
    if (!st.usage) st.usage = {pending: true};
    st.usageError = null;
    cmd("storage_usage", {}, (m) => {
      st.usageLoading = false;
      if (m.error) { st.usage = null; st.usageError = m.error; return; }
      st.usage = m.result;
      if (m.result && m.result.last_report && !st.report) {
        st.report = m.result.last_report;
        st.reportKind = "cap";
        st.reportFresh = false;
      }
    });
  }

  const gameKey = () => st.filter + ":" + st.limit + ":" + st.q;
  function loadGames(force) {
    const key = "storage:list:" + gameKey();
    if (!force && st.games && st.games.key === key) return;
    st.games = {key, pending: true};
    send({t: "ask_data", key, what: "list", args: {filter: st.filter, limit: st.limit, q: st.q}});
  }

  function loadItems(kind, force, offset = 0) {
    const cur = st.items.get(kind);
    if (!force && offset === 0 && cur && (cur.pending || cur.items)) return;
    const prior = offset > 0 && cur && cur.items ? cur.items : [];
    if (offset === 0) st.items.set(kind, {pending: true});
    cmd("storage_items", {kind, limit: ITEM_PAGE, offset}, (m) => {
      if (m.error) { st.items.set(kind, {error: m.error}); return; }
      const entry = {items: prior.concat(m.result.items || []), total: m.result.total || 0,
        managed_outside: !!m.result.managed_outside, notice: m.result.notice || null};
      st.items.set(kind, entry);
      // Saved games are stored oldest-first by ID; the newest page is the end. The Games list drives the order,
      // this only supplies each row's exact bytes and star/protected flag.
      if (kind === "games" && entry.total > ITEM_PAGE && !force) {
        cmd("storage_items", {kind, limit: ITEM_PAGE, offset: Math.max(0, entry.total - ITEM_PAGE)}, (more) => {
          if (more.error) return;
          const byId = new Map(entry.items.map((row) => [row.id, row]));
          for (const row of more.result.items || []) byId.set(row.id, row);
          entry.items = [...byId.values()];
          st.items.set(kind, entry);
        });
      }
    });
  }

  function loadJournal(id) {
    st.journal = {id, pending: true};
    cmd("storage_journal", {id}, (m) => {
      if (m.error) st.journal = {id, error: m.error};
      else st.journal = {id, data: m.result};
    });
  }

  function itemMap(kind) {
    const entry = st.items.get(kind);
    return entry && entry.items ? new Map(entry.items.map((row) => [row.id, row])) : new Map();
  }
  function gameMap() {
    const list = st.games && st.games.data;
    return list && list.games ? new Map(list.games.map((g) => [g.id, g])) : new Map();
  }
  function gameBytes(id) {
    const item = itemMap("games").get(id);
    return item ? item.bytes : null;
  }

  // ---- text helpers ---------------------------------------------------------------------------------------------
  const count = (key, n) => t(key, {n});
  function sizeOrEmpty(bytes) { return bytes == null ? "" : mb(bytes); }
  function rowMeta(date, bytes) {
    const parts = [date, sizeOrEmpty(bytes)].filter(Boolean);
    return parts.join(" · ");
  }

  function usedBytes(usage) {
    const owned = usage.owned || {};
    const ownedBytes = Object.values(owned).reduce((n, u) => n + (Number(u && u.bytes) || 0), 0);
    return ownedBytes + (usage.games.bytes || 0) + (usage.logs.bytes || 0) + (usage.lan.bytes || 0) +
      (usage.trash.bytes || 0) + (usage.analysis.bytes || 0);
  }

  // ---- notices --------------------------------------------------------------------------------------------------
  function noticeCard(n, usage) {
    const title = asText(n);
    const key = n.msg || "";
    if (key === "server.storage.recovered") {
      return noticeHTML(title, t("storage.recovered.body"), [["storage:opengames", t("storage.recovered.button")],]) +
        recoveredRows(n, usage);
    }
    if (key === "server.storage.interrupted") {
      return noticeHTML(title, t("storage.interrupted.body"), [["storage:opengames", t("storage.interrupted.button")]], true);
    }
    if (key === "server.storage.backup") {
      return noticeHTML(title, t("storage.restored.body"), [["storage:capopen", t("storage.restored.button")]]);
    }
    if (key === "server.storage.lan_found") {
      return noticeHTML(title, t("storage.lan.body", {size: mb(usage.lan.bytes)}),
        [["storage:openlan", t("storage.lan.review")]]);
    }
    if (key === "server.storage.check_log" || key === "server.storage.slim_sync") {
      return noticeHTML(title, null, null, true);
    }
    if (key === "server.storage.reset" || key === "server.storage.state_unavailable") {
      return noticeHTML(title, null, null, true);
    }
    if (key === "server.storage.over_limit") return "";
    return noticeHTML(title, null, null);
  }

  function recoveredRows(n, usage) {
    if (!n.ids || !n.ids.length) return "";
    const games = gameMap();
    const items = itemMap("games");
    return '<section><h2>' + t("storage.recovered.section") + '</h2><div class="stlist">' +
      n.ids.map((id) => {
        const g = games.get(id), item = items.get(id);
        const title = g ? esc(g.your_deck + " vs " + g.opponent_deck) : esc(id);
        const meta = rowMeta(item ? dateText(item.when) : "", item ? item.bytes : null);
        return '<div class="st-lrow"><span class="st-tx"><span class="st-ti">' + title + "</span>" +
          (meta ? '<span class="st-mi2">' + esc(meta) + "</span>" : "") + "</span></div>";
      }).join("") + "</div></section>";
  }

  function busy(usage) {
    const a = usage && usage.asset_status;
    return !!a && !a.locked && (a.art || a.models);
  }

  // ---- overview -------------------------------------------------------------------------------------------------
  function kindRow(opts) {
    const notes = (opts.notes || []).filter(Boolean);
    const state = opts.state || "";
    const cls = "stkind" + (notes.length || state ? " hasnotes" : "");
    const label = [opts.name, opts.size, opts.count, opts.why, state, ...notes].filter(Boolean).join(". ");
    return '<button class="' + cls + '" data-act="storage:open" data-kind="' + opts.kind + '"' +
      (opts.disabled ? ' aria-disabled="true" disabled' : "") + ' aria-label="' + esc(label) + '">' +
      '<span class="nm">' + esc(opts.name) + '</span><span class="sz">' + esc(opts.size) + "</span>" +
      '<span class="go">' + CHEV + '</span><span class="ct">' + esc(opts.count) + "</span>" +
      (state ? '<span class="busyflag">' + esc(state) + "</span>" : "") +
      notes.map((n) => '<span class="kep">' + esc(n) + "</span>").join("") +
      '<span class="why">' + esc(opts.why) + "</span></button>";
  }

  function limitValue(usage) {
    if (usage.suspended) return t("storage.limit.paused");
    return usage.limit_mib == null ? t("storage.limit.off") : capValueLabel(usage.limit_mib);
  }

  function overviewBody() {
    const usage = st.usage;
    if (!usage) return "";
    const full = usage.logs || {};
    const reportActions = st.reportKind === "cap"
      ? [["storage:reportshow", t("storage.report.show")], ["storage:capopen", t("storage.report.change")]]
      : [["storage:reportshow", t("storage.report.show")]];
    let h = st.report ? reportCardHTML(st.report, st.reportKind, reportActions) : "";
    const art = (usage.owned && usage.owned.art) || {};
    const models = (usage.owned && usage.owned.models) || {};
    const a = ctx.artState && ctx.artState();
    const have = a && a.have != null ? a.have : (art.files || 0);
    const totalImages = a && a.total != null ? a.total : have;
    const asset = usage.asset_status || {};
    const off = busy(usage);
    for (const n of (usage.notices || [])) {
      if (!n || typeof n !== "object" || !n.msg) continue;
      h += noticeCard(n, usage);
    }
    if (usage.over_limit_bytes > 0) {
      h += noticeHTML(asText(usage.over_limit) || t("server.storage.over_limit", {size: mb(usage.over_limit_bytes)}),
        t("storage.over.body", {used: mb(usage.budget_bytes), limit: capValueLabel(usage.limit_mib)}),
        [["storage:capopen", t("storage.over.review")]], true);
    }
    if (off) {
      h += noticeHTML(asText({msg: "server.storage.asset_locked"}), t("storage.busy.body"), null);
    }
    h += '<section><h2>' + t("storage.used") + '</h2><div class="st-total">' +
      '<div class="st-used">' + mbTotal(usedBytes(usage)) + '</div><div class="st-usedl">' + t("storage.total_sub") + "</div></div></section>";
    h += '<section><h2>' + t("storage.by_kind") + '</h2><div class="stlist">' +
      kindRow({kind: "games", name: t("storage.kind.games"), size: mb(usage.games.bytes),
        count: count("storage.count.games", usage.games.count), why: t("storage.why.games")}) +
      kindRow({kind: "logs", name: t("storage.kind.logs"), size: mb(full.bytes),
        count: count("storage.count.logs", full.count), why: t("storage.why.logs"),
        notes: [full.protected_count ? t("server.storage.logs_protected", {n: full.protected_count, size: mb(full.protected_bytes)}) : "",
          full.full_count ? t("server.storage.full_kept", {n: full.full_count, size: mb(full.full_bytes)}) : ""]}) +
      kindRow({kind: "art", name: t("storage.kind.art"), size: mb(art.bytes), why: t("storage.why.art"),
        count: t("storage.count.images", {have: fmtNum(have), total: fmtNum(totalImages)}),
        state: off ? t("server.storage.busy") + " · " + t("storage.busy.art")
          : (asset.art === false ? t("server.storage.external") : ""),
        disabled: off || asset.art === false}) +
      kindRow({kind: "models", name: t("storage.kind.models"), size: mb(models.bytes), why: t("storage.why.models"),
        count: count("storage.count.files", models.files || 0),
        state: off ? t("storage.busy.models") : (asset.models === false ? t("server.storage.external") : ""),
        disabled: off || asset.models === false}) +
      kindRow({kind: "analysis", name: t("storage.kind.analysis"), size: mb(usage.analysis.bytes),
        count: count("storage.count.reviews", usage.analysis.count), why: t("storage.why.analysis")}) +
      kindRow({kind: "trash", name: t("storage.kind.trash"), size: mb(usage.trash.bytes),
        count: count("storage.count.files", usage.trash.count), why: t("storage.why.trash")}) +
      "</div></section>";
    if (full.full_count) {
      h += '<section><button class="st-action" data-act="storage:rebuild"><span class="at">' + t("storage.rebuild") +
        '</span><span class="ah">' + t("storage.rebuild.hint") + "</span>" + CHEV + "</button></section>";
    }
    h += '<section><h2>' + t("storage.limit") + '</h2><div class="st-limit">' +
      '<button class="pickbtn" aria-haspopup="dialog" data-act="storage:capopen"><span class="nm">' + esc(limitValue(usage)) +
      "</span>" + CHEV + "</button></div>" +
      (usage.suspended ? '<p class="st-hint">' + t("storage.limit.paused_hint") + "</p>" : "") + "</section>";
    return h;
  }

  // ---- saved games ----------------------------------------------------------------------------------------------
  function gameTitle(g) {
    return (g.your_deck || t("games.your_deck")) + " vs " + (g.opponent_deck || t("games.opponent"));
  }

  function gameRow(g) {
    const hosted = g.you_went === "hosted";
    const res = hosted ? [t("storage.hosted"), "s"] : g.result === "you won" ? [t("games.res_won"), "w"]
      : g.result === "you lost" ? [t("games.res_lost"), "l"] : ["—", "u"];
    const item = itemMap("games").get(g.id);
    const kept = !!(item && (item.starred || item.protected));
    const on = st.selecting && (st.selAll || st.sel.has(g.id));
    const cb = st.selecting ? '<span class="st-cb" aria-hidden="true">' + (on ? TICK : "") + "</span>" : "";
    const meta = rowMeta(dateText(g.when), item ? item.bytes : null);
    const star = kept ? '<span class="st-keep">' + STAR + esc(t("storage.kept")) + "</span>" : "";
    const label = [res[0], gameTitle(g), meta, kept ? t("storage.kept") : ""].filter(Boolean).join(", ");
    const attrs = st.selecting
      ? ' data-act="storage:tick" aria-pressed="' + on + '"'
      : ' data-act="storage:watchgame" data-hold="storage:hold"';
    return '<button class="st-row' + (on ? " sel" : "") + (st.selecting ? "" : " nopick") + '"' + attrs +
      ' data-id="' + esc(g.id) + '" aria-label="' + esc(label) + '">' + cb +
      '<span class="gm-res gm-' + res[1] + '" aria-hidden="true">' + esc(res[0]) + '</span>' +
      '<span class="st-tx"><span class="st-ti">' + esc(gameTitle(g)) + star + "</span>" +
      '<span class="st-mi">' + esc(meta) + "</span></span></button>";
  }

  function gamesBody() {
    const usage = st.usage || {};
    const L = st.games;
    const total = L && L.data ? L.data.total || 0 : 0;
    const reportActions = st.reportKind === "cap"
      ? [["storage:reportshow", t("storage.report.show")], ["storage:capopen", t("storage.report.change")]]
      : [["storage:reportshow", t("storage.report.show")]];
    let h = st.report && st.reportFresh ? reportCardHTML(st.report, st.reportKind, reportActions) : "";
    const lanFound = usage.lan && usage.lan.count ? noticeHTML(asText({msg: "server.storage.lan_found", args: {n: usage.lan.count}}),
      t("storage.lan.body", {size: mb(usage.lan.bytes)}), [["storage:openlan", t("storage.lan.review")]]) : "";
    h += lanFound;
    const chips = '<div class="gm-chips" role="group" aria-label="' + esc(t("storage.filter.all")) + '">' +
      FILTERS.map(([k, key]) => '<button data-act="storage:filter" data-f="' + k + '" aria-pressed="' + (st.filter === k) +
        '"' + (st.filter === k ? ' class="sel"' : "") + ">" + esc(t(key)) + "</button>").join("") + "</div>";
    const select = !st.selecting
      ? '<button class="ak-btn st-select" data-act="storage:select">' + t("storage.select") + "</button>" : "";
    h += '<div class="st-tools">' + chips + select + "</div>";
    if (!st.selecting) h += '<div class="st-ageline"><button class="ak-btn st-age" data-act="storage:ageopen">' +
      t("storage.age") + "</button></div>";
    if (!st.selecting) h += '<p class="st-presshint">' + t("storage.select_hint") + "</p>";
    if (st.selecting) {
      const n = st.selAll ? total : st.sel.size;
      h += '<div class="st-selbar"><button class="ak-ibtn" data-act="storage:selcancel" aria-label="' +
        esc(t("games.stop_selecting")) + '">' + '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7 7 17"/></svg>' +
        '</button><span class="st-selt" role="status">' + esc(t("storage.selected", {n})) + "</span>" +
        (n < total ? '<button class="ak-btn" data-act="storage:selall">' + esc(t("storage.select_all", {n: fmtNum(total)})) + "</button>"
          : '<button class="ak-btn" data-act="storage:selnone">' + esc(t("games.clear")) + "</button>") + "</div>";
    }
    if (!L || L.pending) return h + '<div class="ab-wait" role="status">' + t("games.loading") + "</div>";
    if (L.error) return h + '<div class="ab-fail" role="alert">' + esc(t("storage.error.load", {detail: asText(L.error)})) +
      ' <button class="ak-btn" data-act="storage:reload">' + t("storage.action.retry") + "</button></div>";
    const rows = (L.data.games || []);
    h += '<div class="stlist">' + (rows.length ? rows.map(gameRow).join("")
      : '<p class="st-hint">' + esc(t("games.none_here")) + "</p>") + "</div>";
    if (L.data.more) h += '<button class="ak-btn gm-more" data-act="storage:more">' + esc(t("games.show_more", {n: PAGE})) + "</button>";
    if (st.selecting) {
      const n = st.selAll ? total : st.sel.size;
      const bytes = st.selAll ? null : sum([...st.sel].map((id) => itemMap("games").get(id)).filter(Boolean), "bytes");
      h += '<div class="st-foot"><span class="st-selt">' + esc(t("storage.selected", {n})) +
        (bytes != null ? " · " + esc(mb(bytes)) : "") + '</span><button class="ak-btn pri" data-act="storage:review"' +
        (n ? "" : " disabled") + ">" + t("storage.review_delete") + "</button></div>";
    }
    return h;
  }

  // ---- the other kinds ------------------------------------------------------------------------------------------
  function genericRow(kind, item) {
    const on = st.selecting && st.sel.has(item.id);
    const cb = st.selecting ? '<span class="st-cb" aria-hidden="true">' + (on ? TICK : "") + "</span>" : "";
    const kept = item.protected || item.starred;
    const title = kind === "logs" ? item.id : item.id;
    const meta = rowMeta(dateText(item.when), item.bytes);
    const why = kind === "logs" && item.retention ? asText(item.retention)
      : kept ? t("server.storage.protected") : "";
    const label = [title, meta, why].filter(Boolean).join(", ");
    if (st.selecting) {
      return '<button class="st-row' + (on ? " sel" : "") + '" data-act="storage:tick" data-id="' + esc(item.id) +
        '" aria-pressed="' + on + '" aria-label="' + esc(label) + '">' + cb +
        '<span class="gm-res gm-s" aria-hidden="true">' + (kind === "logs" ? "LOG" : "FILE") + "</span>" +
        '<span class="st-tx"><span class="st-ti">' + esc(title) + "</span>" +
        '<span class="st-mi">' + esc(meta) + "</span>" +
        (why ? '<span class="st-mi">' + esc(why) + "</span>" : "") + "</span></button>";
    }
    const head = kind === "logs"
      ? '<button class="st-row nopick" data-act="storage:log" data-hold="storage:hold" data-id="' + esc(item.id) + '" aria-label="' + esc(label) + '">'
      : '<div class="st-row nopick" data-hold="storage:hold" data-id="' + esc(item.id) + '">';
    const tail = kind === "logs" ? "</button>" : "</div>";
    return head + '<span class="gm-res gm-s" aria-hidden="true">' + (kind === "logs" ? "LOG" : "FILE") + "</span>" +
      '<span class="st-tx"><span class="st-ti">' + esc(title) +
      (kept ? '<span class="st-keep">' + STAR + esc(t("storage.kept")) + "</span>" : "") + "</span>" +
      '<span class="st-mi">' + esc(meta) + "</span>" +
      (why ? '<span class="st-mi">' + esc(why) + "</span>" : "") + "</span>" + tail;
  }

  function genericBody(kind) {
    const entry = st.items.get(kind);
    let h = "";
    if (st.report) h += reportCardHTML(st.report, st.reportKind, null);
    if (!st.selecting) {
      h += '<div class="st-tools"><span class="st-selt"></span><button class="ak-btn st-select" data-act="storage:select">' +
        t("storage.select") + "</button></div>";
    } else {
      h += '<div class="st-selbar"><button class="ak-ibtn" data-act="storage:selcancel" aria-label="' +
        esc(t("games.stop_selecting")) + '"><svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7 7 17"/></svg>' +
        '</button><span class="st-selt" role="status">' + esc(t("storage.selected", {n: st.sel.size})) + "</span></div>";
    }
    if (!entry || entry.pending) return h + '<div class="ab-wait" role="status">' + t("storage.loading") + "</div>";
    if (entry.error) return h + '<div class="ab-fail" role="alert">' + esc(t("storage.error.load", {detail: asText(entry.error)})) +
      ' <button class="ak-btn" data-act="storage:reload" data-kind="' + kind + '">' + t("storage.action.retry") + "</button></div>";
    if (entry.notice) h += noticeHTML(asText(entry.notice), null, null, true);
    h += '<div class="stlist">' + ((entry.items || []).length ? entry.items.map((item) => genericRow(kind, item)).join("")
      : '<p class="st-hint">' + esc(t("storage.list.empty")) + "</p>") + "</div>";
    if ((entry.total || 0) > (entry.items || []).length) {
      h += '<button class="ak-btn gm-more" data-act="storage:moreitems">' + esc(t("games.show_more", {n: ITEM_PAGE})) + "</button>";
    }
    if (st.selecting) {
      const n = st.sel.size;
      const bytes = sum((entry.items || []).filter((item) => st.sel.has(item.id)), "bytes");
      h += '<div class="st-foot"><span class="st-selt">' + esc(t("storage.selected", {n})) +
        (n ? " · " + esc(mb(bytes)) : "") + '</span><button class="ak-btn pri" data-act="storage:review"' +
        (n ? "" : " disabled") + ">" + t("storage.review_delete") + "</button></div>";
    }
    return h;
  }

  // ---- journal detail -------------------------------------------------------------------------------------------
  function journalBody() {
    const j = st.journal;
    if (!j) return "";
    if (j.pending) return '<div class="ab-wait" role="status">' + t("storage.loading") + "</div>";
    if (j.error) return '<div class="ab-fail" role="alert">' + esc(t("storage.error.load", {detail: asText(j.error)})) +
      ' <button class="ak-btn" data-act="storage:reload">' + t("storage.action.retry") + "</button></div>";
    const d = j.data;
    const head = d.head || {};
    const games = gameMap();
    const items = itemMap("games");
    const logItem = itemMap("logs").get(d.id);
    const linked = d.duels || [];
    const available = linked.filter((x) => x.available).length;
    const session = head.session || d.id;
    const when = head.started_at ? fmtDate(head.started_at, {dateStyle: "medium", timeStyle: "short"}) : d.id;
    let h = '<div class="st-jsum"><div class="jt">' + esc(t("storage.journal.session", {date: when})) + "</div>" +
      '<div class="jm">' + esc(d.slim ? (d.settled ? t("storage.journal.meta_slim_clean") : t("storage.journal.meta_slim"))
        : t("storage.journal.meta_full")) + "</div></div>";
    h += '<section><h2>' + t("storage.journal.linked") + '</h2><div class="stlist">' +
      linked.map((duel) => {
        const g = games.get(duel.id), item = items.get(duel.id);
        if (!duel.available) {
          return '<div class="st-lrow ord miss"><span class="st-ord">' + esc(t("storage.journal.duel", {n: duel.duel + 1})) +
            '</span><span class="st-tx"><span class="st-ti">' + t("server.storage.game_missing") + "</span>" +
            (duel.notice ? '<span class="st-mi2">' + esc(asText(duel.notice)) + "</span>" : "") + "</span></div>";
        }
        const title = g ? gameTitle(g) : duel.id;
        const size = item ? mb(item.bytes) : "";
        return '<button class="st-lrow ord" data-act="storage:watchgame" data-id="' + esc(duel.id) +
          '" aria-label="' + esc([t("storage.journal.duel", {n: duel.duel + 1}), title, size].filter(Boolean).join(", ")) + '">' +
          '<span class="st-ord">' + esc(t("storage.journal.duel", {n: duel.duel + 1})) +
          '</span><span class="st-tx"><span class="st-ti">' + esc(title) + "</span></span>" +
          '<span class="st-rt2">' + esc(size) + "</span></button>";
      }).join("") + "</div></section>";
    h += '<section><h2>' + t("storage.journal.facts") + '</h2><div class="stlist">' +
      '<div class="st-lrow"><span class="st-tx">' + t("storage.journal.session", {date: esc(d.id)}) + "</span></div>" +
      '<div class="st-lrow"><span class="st-tx">' + t("storage.journal.started") + '</span><span class="st-rt2">' + esc(when) + "</span></div>" +
      '<div class="st-lrow"><span class="st-tx">' + t("storage.journal.duels") + '</span><span class="st-rt2">' +
      esc(t("storage.journal.duels_value", {started: linked.length, linked: available})) + "</span></div>" +
      '<div class="st-lrow"><span class="st-tx">' + t("storage.journal.log") + '</span><span class="st-rt2">' +
      esc(logItem ? mb(logItem.bytes) : "") + "</span></div></div></section>";
    if (d.retention && d.retention.msg === "server.storage.orphan") {
      h += '<div class="st-orphan"><div class="st-rh">' + '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/>' +
        '<path d="M12 11.2v5M12 8.2v.4"/></svg>' + '<span class="st-rt">' + t("server.storage.orphan") + "</span></div>" +
        '<p class="st-rp">' + t("storage.journal.orphan_body") + "</p>" +
        '<div class="st-racts"><button class="ak-btn" data-act="storage:journalremove">' + t("storage.journal.remove") + "</button></div></div>";
    } else {
      h += '<div class="st-acts"><button class="ak-btn st-dz" data-act="storage:journalremove">' + t("storage.journal.remove") + "</button></div>";
    }
    return h;
  }

  // ---- LAN sheet ------------------------------------------------------------------------------------------------
  function lanSheetHTML() {
    const entry = st.items.get("lan");
    if (!entry || entry.pending) {
      return '<div class="st-scrim" data-act="storage:lanclose"></div><div class="st-sheet" role="dialog" aria-modal="true" ' +
        'aria-labelledby="st-lan-t" data-close="storage:lanclose"><div class="grab"></div><h2 id="st-lan-t">' +
        t("server.storage.lan_found") + "</h2>" + '<div class="st-sub" role="status">' + t("storage.loading") + "</div></div>";
    }
    const items = entry.items || [];
    const selected = items.filter((item) => st.lanSel.has(item.id));
    const bytes = sum(selected, "bytes");
    const limit = st.usage && !st.usage.suspended ? st.usage.limit_mib : null;
    const over = limit != null && st.usage ? st.usage.budget_bytes + bytes - limit * 1024 * 1024 : 0;
    const n = selected.length;
    return '<div class="st-scrim" data-act="storage:lanclose"></div>' +
      '<div class="st-sheet" role="dialog" aria-modal="true" aria-labelledby="st-lan-t" data-close="storage:lanclose">' +
      '<div class="grab"></div><h2 id="st-lan-t">' + t("server.storage.lan_found", {n: items.length}) + "</h2>" +
      '<div class="sh-body"><p class="st-sub">' + t("storage.lan.body", {size: mb(st.usage ? st.usage.lan.bytes : 0)}) + "</p>" +
      '<div class="st-selbar"><span class="st-selt" role="status">' +
      esc(t("storage.lan.selected", {n, size: mb(bytes)})) + "</span></div>" +
      '<div class="st-list">' + items.map((item) => {
        const on = st.lanSel.has(item.id);
        return '<button class="st-row' + (on ? " sel" : "") + '" data-act="storage:lantick" data-id="' + esc(item.id) +
          '" aria-pressed="' + on + '" aria-label="' + esc([item.id, t("storage.lan.meta", {size: mb(item.bytes)})].join(", ")) + '">' +
          '<span class="st-cb" aria-hidden="true">' + (on ? TICK : "") + "</span>" +
          '<span class="gm-res gm-s" aria-hidden="true">LAN</span><span class="st-tx"><span class="st-ti">' + esc(item.id) +
          '</span><span class="st-mi">' + esc(t("storage.lan.meta", {size: mb(item.bytes)})) + "</span></span></button>";
      }).join("") + "</div>" +
      '<div class="st-acts sh-sticky"><button class="ak-btn pri" data-act="storage:lanrestore"' + (n ? "" : " disabled") + ">" +
      esc(t("storage.lan.restore", {n, size: mb(bytes)})) + '</button><button class="ak-btn st-dz" data-act="storage:landelete"' +
      (n ? "" : " disabled") + ">" + esc(t("storage.lan.delete", {n, size: mb(bytes)})) + "</button></div>" +
      (over > 0 ? '<p class="st-cap-note">' + esc(t("storage.lan.over", {over: t("server.storage.over_limit", {size: mb(over)})})) + "</p>" : "") +
      "</div></div>";
  }

  // ---- actions --------------------------------------------------------------------------------------------------
  function openGames() {
    st.view = "games";
    st.selecting = false;
    st.sel.clear();
    st.selAll = false;
    loadGames(false);
    loadItems("games");
  }
  function openList(kind) {
    st.view = kind;
    st.selecting = false;
    st.sel.clear();
    st.selAll = false;
    loadItems(kind);
  }
  function reviewSelection() {
    if (st.view === "games") {
      if (st.selAll) return flow.start("delete", {kind: "games", filter: st.filter, q: st.q});
      return flow.start("delete", {kind: "games", ids: [...st.sel]});
    }
    if (LIST_KINDS.has(st.view)) return flow.start("delete", {kind: st.view, ids: [...st.sel]});
    return false;
  }
  function openTrash() {
    loadItems("trash");
    const entry = st.items.get("trash");
    if (!entry || entry.pending) {
      // Start once the items arrive; the sheet opens with the eligible/kept rows.
      cmd("storage_items", {kind: "trash", limit: ITEM_PAGE, offset: 0}, (m) => {
        if (m.error) { st.error = m.error; return; }
        const items = m.result.items || [];
        st.items.set("trash", {items, total: m.result.total || 0});
        flow.start("delete", {kind: "trash"}, trashRows(items));
      });
      return;
    }
    flow.start("delete", {kind: "trash"}, trashRows(entry.items));
  }
  function trashRows(items) {
    return items.map((item) => ({id: item.id, title: esc(item.id), meta: dateText(item.when),
      size: mb(item.bytes) + (item.protected ? " · " + t("storage.kept") : ""), protected: item.protected || item.starred}));
  }
  function openCap() {
    if (!st.usage) return;
    flow.openCap(st.usage);
  }
  function rebuild() {
    loadItems("logs");
    const entry = st.items.get("logs");
    if (!entry || entry.pending) {
      cmd("storage_items", {kind: "logs", limit: ITEM_PAGE, offset: 0}, (m) => {
        if (m.error) { st.error = m.error; return; }
        st.items.set("logs", {items: m.result.items || [], total: m.result.total || 0});
        flow.start("rebuild", {ids: (m.result.items || []).map((item) => item.id)});
      });
      return;
    }
    flow.start("rebuild", {ids: (entry.items || []).map((item) => item.id)});
  }

  function act(kind, el) {
    const a = kind.slice("storage:".length);
    const attr = (k) => el && el.getAttribute(k);
    if (a === "back") {
      if (flow.state.open) { flow.close(); ctx.render(); return; }
      if (st.lanOpen) { st.lanOpen = false; ctx.render(); return; }
      if (st.view !== "overview") { st.view = "overview"; st.selecting = false; st.sel.clear(); ctx.render(); return; }
      if (ctx.close) ctx.close();
      return;
    }
    if (a === "open") {
      const which = attr("data-kind");
      if (which === "games") openGames();
      else if (which === "trash") openTrash();
      else if (LIST_KINDS.has(which)) openList(which);
      ctx.render();
      return;
    }
    if (a === "opengames") { openGames(); ctx.render(); return; }
    if (a === "reload") {
      st.error = null;
      st.usageError = null;
      st.games = null;
      if (attr("data-kind")) st.items.delete(attr("data-kind")); else st.items.clear();
      loadUsage(true);
      if (st.view === "games") loadGames(true);
      if (LIST_KINDS.has(st.view)) loadItems(st.view, true);
      if (st.view === "journal" && st.journal) loadJournal(st.journal.id);
      ctx.render();
      return;
    }
    if (a === "filter") {
      st.filter = attr("data-f") || "all";
      st.limit = PAGE;
      st.sel.clear();
      st.selAll = false;
      loadGames(true);
      ctx.render();
      return;
    }
    if (a === "more") { st.limit += PAGE; loadGames(true); ctx.render(); return; }
    if (a === "moreitems") {
      const entry = st.items.get(st.view);
      if (entry && entry.items) loadItems(st.view, false, entry.items.length);
      ctx.render();
      return;
    }
    if (a === "select" || a === "hold") {
      st.selecting = true;
      st.selAll = false;
      st.sel.clear();
      if (a === "hold") st.sel.add(attr("data-id"));
      ctx.render();
      return;
    }
    if (a === "selcancel") { st.selecting = false; st.sel.clear(); st.selAll = false; ctx.render(); return; }
    if (a === "selnone") { st.sel.clear(); st.selAll = false; ctx.render(); return; }
    if (a === "selall") { st.selAll = true; st.sel.clear(); ctx.render(); return; }
    if (a === "tick") {
      const id = attr("data-id");
      if (st.selAll) {
        // "All N" covers the whole filter server-side. Unticking one row now means an explicit set: start from the
        // visible page and drop that id (the footer then shows the explicit count).
        st.selAll = false;
        st.sel = new Set(((st.games && st.games.data && st.games.data.games) || []).map((g) => g.id));
        st.sel.delete(id);
      } else if (st.sel.has(id)) st.sel.delete(id);
      else st.sel.add(id);
      ctx.render();
      return;
    }
    if (a === "review") {
      if (st.ageOpen) {
        const input = typeof document !== "undefined" ? document.getElementById("stage") : null;
        const date = (input && input.value) || st.ageDate;
        if (!/^\d{4}-\d{2}-\d{2}$/.test(date || "")) return;
        st.ageDate = date;
        st.ageOpen = false;
        flow.start("delete", {kind: "games", before: date});
      } else reviewSelection();
      ctx.render();
      return;
    }
    if (a === "ageopen") { st.ageOpen = true; st.ageDate = ""; ctx.render(); return; }
    if (a === "ageclose") { st.ageOpen = false; ctx.render(); return; }
    if (a === "watchgame") { if (ctx.watch) ctx.watch(attr("data-id")); return; }
    if (a === "log") {
      const id = attr("data-id");
      st.view = "journal";
      loadGames(false);
      loadItems("games");
      loadJournal(id);
      ctx.render();
      return;
    }
    if (a === "journalremove") {
      const id = st.journal && st.journal.id;
      if (id) flow.start("delete", {kind: "logs", ids: [id]});
      ctx.render();
      return;
    }
    if (a === "journalback") { st.view = "overview"; ctx.render(); return; }
    if (a === "openlan") { st.lanOpen = true; st.lanSel.clear(); loadItems("lan"); ctx.render(); return; }
    if (a === "lanclose") { st.lanOpen = false; ctx.render(); return; }
    if (a === "lantick") {
      const id = attr("data-id");
      if (st.lanSel.has(id)) st.lanSel.delete(id); else st.lanSel.add(id);
      ctx.render();
      return;
    }
    if (a === "lanrestore") {
      if (!st.lanSel.size) return;
      st.lanOpen = false;
      flow.start("restore", {ids: [...st.lanSel]});
      ctx.render();
      return;
    }
    if (a === "landelete") {
      if (!st.lanSel.size) return;
      st.lanOpen = false;
      flow.start("delete", {kind: "lan", ids: [...st.lanSel]});
      ctx.render();
      return;
    }
    if (a === "capopen") { openCap(); ctx.render(); return; }
    if (a === "capset") { flow.capset(attr("data-v")); ctx.render(); return; }
    if (a === "rebuild") { rebuild(); ctx.render(); return; }
    if (a === "reportshow") { openGames(); ctx.render(); return; }
    if (a === "retry") { flow.retry(); ctx.render(); return; }
    if (a === "close") { flow.close(); ctx.render(); return; }
    if (a === "confirm") {
      if (flow.state.kind === "cap" && flow.state.capChoice === "custom" && typeof document !== "undefined") {
        const input = document.getElementById("stcapcustom");
        if (input) flow.setCustom(input.value);
      }
      flow.confirm();
      ctx.render();
      return;
    }
    if (a === "lanopen") { st.lanOpen = true; ctx.render(); return; }
  }

  function setCustom(value) {
    flow.setCustom(value);
  }
  function setAge(value) {
    st.ageDate = value || "";
    ctx.render();
  }

  function title() {
    if (st.view === "games") return t("storage.games.title");
    if (st.view === "journal") return t("storage.journal.title");
    if (st.view === "logs" || st.view === "analysis" || st.view === "art" || st.view === "models") {
      return t("storage.list.title." + st.view);
    }
    return t("storage.title");
  }

  function body() {
    if (!st.usage || st.usage.pending) {
      if (st.usageError) {
        return '<div class="ab-fail" role="alert">' + esc(t("storage.error.load", {detail: asText(st.usageError)})) +
          ' <button class="ak-btn" data-act="storage:reload">' + t("storage.action.retry") + "</button></div>";
      }
      return '<div class="ab-wait" role="status">' + t("storage.loading") + "</div>";
    }
    if (st.view === "games") return gamesBody();
    if (st.view === "journal") return journalBody();
    if (st.view === "logs" || st.view === "analysis" || st.view === "art" || st.view === "models") return genericBody(st.view);
    return overviewBody() + (st.error ? '<div class="ab-fail" role="alert">' + esc(t("storage.error.action", {detail: asText(st.error)})) + "</div>" : "");
  }

  function html() {
    if (!st.usage || st.usage.pending) loadUsage(false);
    if (st.view === "games") { loadGames(false); loadItems("games"); }
    if (LIST_KINDS.has(st.view)) loadItems(st.view);
    const sheet = st.lanOpen ? lanSheetHTML() : st.ageOpen ? ageSheetHTML(st, "storage") : flow.html(st.usage);
    return '<div id="settings" role="dialog" aria-modal="true" aria-labelledby="settings-title" tabindex="-1">' +
      '<header class="shead"><button class="iconbtn" data-act="storage:back" aria-label="' + esc(t("storage.back_aria")) +
      '">' + BACK + '</button><h1 id="settings-title" tabindex="-1" data-autofocus>' + esc(title()) + "</h1></header>" +
      '<div class="sbody st-body">' + body() + "</div>" + sheet + "</div>";
  }

  return {
    html,
    onMessage,
    act,
    setCustom,
    setAge,
    enter() {
      waiters.clear();
      st.usageLoading = false;
      loadUsage(true);
      st.view = "overview";
      st.selecting = false;
      st.sel.clear();
      st.selAll = false;
      st.lanOpen = false;
      st.lanSel.clear();
      st.ageOpen = false;
      st.ageDate = "";
      st.report = null;
      st.reportKind = null;
      st.reportFresh = false;
      st.items.clear();
      st.games = null;
      st.journal = null;
    },
    close() {
      flow.close();
      st.lanOpen = false;
      st.ageOpen = false;
      st.selecting = false;
      st.sel.clear();
      st.selAll = false;
      waiters.clear();
      st.usageLoading = false;
      st.view = "overview";
      st.journal = null;
    },
    back() {
      if (flow.state.open) { flow.close(); return true; }
      if (st.lanOpen) { st.lanOpen = false; return true; }
      if (st.ageOpen) { st.ageOpen = false; return true; }
      if (st.view !== "overview") { st.view = "overview"; st.selecting = false; st.sel.clear(); return true; }
      return false;
    },
    get state() { return st; },
    get flow() { return flow.state; },
  };
}
