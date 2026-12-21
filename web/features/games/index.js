// Games (Play > Games; mocks docs/ui/mocks/ask/mocks.html games, games-empty, game, game-decision, approved 2026-11-15):
// the user's saved games, their stats, each game's turns and the bot's view of every decision, without asking (user
// 2026-11-15: "whatever the llm has access to the user should also have access without having to ask"). The data
// comes from the server's ask_data (rust/crates/decklight-server/src/ask/games.rs: the same reads as the replay, bot_view and
// my_stats tools) and ask_frames (the boards); the blocks are the chat's (../ask/blocks.js) under `games:` actions.
import {esc} from "../../render/card.js";
import {reviewPanelHTML, MARK_META, MARK_ORDER, markInfo, markKey, markWord, markCount} from "../../render/stats.js";
import {gameHTML, seqHTML, stepSeqs, seqAct, botHTML, grade, miniCard, phaseName, keyTurnsHTML, terminationText, playNumbers, cardRowHTML, stillHTML, decisionOptionName, KEY_WORDS} from "../ask/blocks.js";
import {logHTML} from "../../render/log.js";
import {retryStill} from "../../lib/stills.js";
import {exportSheet, SHARE} from "./export.js";
import {watchView} from "./watch.js";
import {morph} from "../../render/morph.js";
import {asText, fieldText, fmtDate, fmtNum, t} from "../../lib/i18n.js";
import {createFlow} from "../storage/flow.js";
import {reportCardHTML} from "../storage/sheet.js";

const FILTERS = [["all", "games.filter_all"], ["hosted", "games.filter_hosted"], ["bot", "games.filter_bot"], ["people", "games.filter_people"], ["practice", "games.filter_practice"]];
const PAGE = 30;
// The most rows the analysis tools return for one list (analysis.rs MAX_ROWS): the page asks for a turn's own
// count so a long turn is shown whole, never above this.
const MAX_ROWS = 2000;
const ANALYSIS_PAGE = 12;
const ANALYSIS_SECTIONS = [["overview", "games.sec_overview"], ["turns", "games.sec_turns"], ["stats", "games.sec_stats"], ["review", "games.sec_review"]];
// Zone and position choices: listed under a turn only on request (or when the check marked them).
const MINOR = new Set(["place", "position"]);
const STEP_MS = 1600;
const SAMPLES_KEY = "ygo-games-samples";
const KEY = "games:";      // ask_data keys
const FKEY = "games|";     // ask_frames keys (the Ask tab keeps its own)
// C21/C22: error frames carry a Text object; an old string is the Phase 0 fallback.
const noTurnError = (e) => (typeof e === "string" ? e.includes("no decisions") : !!e && e.msg === "ask.analysis.err.no_turn");
const stoppedError = (e) => (typeof e === "string" ? e === "stopped" : !!e && e.msg === "server.export.err.stopped");
const ICO = (d) => '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
const TRASH = ICO('<path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/>'), TICK = ICO('<path d="m6 12.5 4 4 8-9"/>');
const SEARCH_MS = 250;
const PLAYI = ICO('<path d="M8 5.5v13l10-6.5z"/>'), CHECKI = ICO('<circle cx="11" cy="11" r="6"/><path d="m15.5 15.5 4 4M8.5 11l2 2 3.5-4"/>');
const ASKI = ICO('<path d="M5 6h14v9H10l-4 3.5V15H5z"/>');
const ANALYSI = ICO('<path d="M4 19V5M4 19h16M8 16v-5M12 16V8M16 16v-3"/>');const BACK = ICO('<path d="m14.5 6-6 6 6 6"/>'), CH = ICO('<path d="m9.5 6 6 6-6 6"/>'), CD = ICO('<path d="m6 9.5 6 6 6-6"/>');
const STAR = ICO('<path d="M12 3.6l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.6-5 2.6.9-5.6-4-3.9 5.6-.8z"/>');

function ago(when) {
  const ms = Date.parse(when);
  if (!isFinite(ms)) return "";
  const s = (Date.now() - ms) / 1000;
  if (s < 90) return t("games.ago_now");
  if (s < 3600) return t("games.ago_min", {n: Math.round(s / 60)});
  if (s < 86400) return t("games.ago_hours", {n: Math.round(s / 3600)});
  if (s < 172800) return t("games.ago_yesterday");
  return fmtDate(ms, {month: "short", day: "numeric"});
}
const went = (w) => (w === "first" ? t("games.went_first") : w === "second" ? t("games.went_second") : "");
const vs = (g) => t("games.vs", {you: g.your_deck || t("games.your_deck"), them: g.opponent_deck || t("games.opponent")});
const kindWord = (g) => t(g.kind === "practice" ? "games.kind_practice" : g.kind === "puzzle" ? "games.kind_puzzle" : "games.kind_duel");
const oppWord = (g) => t(g.opponent === "remote" ? "games.kind_multiplayer" : "games.kind_bot");
const lostPp = (d) => "−" + Math.abs(Math.round(d));

// The review's model key is a 64-character sha256 (rust/crates/decklight-server/src/server.rs review_model_key). A
// full hash has no word breaks and widened the page (user 2026-12-09, bug 2): show a short form and keep the full
// key in the title.
function shortModel(m) {
  const s = String(m == null ? "" : m);
  return s.length > 12 ? s.slice(0, 12) + "…" : s;
}

// The small LP chart of a list row: you solid, the opponent dashed (the chat's game card in miniature).
function lpMini(lp) {
  if (!Array.isArray(lp) || lp.length < 2) return '<span class="gm-nolp"></span>';
  const top = Math.max(8000, ...lp.map((p) => Math.max(p[0] || 0, p[1] || 0)));
  const x = (i) => 2 + i * (60 / (lp.length - 1)), y = (v) => 2 + (1 - Math.max(0, v || 0) / top) * 22;
  const path = (k) => "M" + lp.map((p, i) => x(i).toFixed(1) + " " + y(p[k]).toFixed(1)).join(" L");
  return '<svg viewBox="0 0 64 26" aria-hidden="true"><path class="gm-o" d="' + path(1) + '"/><path class="gm-y" d="' + path(0) + '"/></svg>';
}

// Two panes from the expanded width class up (840 px + the 84 px rail).
const TWO = typeof matchMedia === "function" ? matchMedia("(min-width: 924px)") : {matches: false, addEventListener() {}};

export function gamesFeature(ctx) {
  TWO.addEventListener("change", () => ctx.render());
  // ctx = {send(msg), render(), mock: bool, play(), ask(text)}
  const st = {
    filter: "all",
    limit: PAGE,
    list: new Map(),     // "<filter>:<limit>" -> {pending} | {error} | result
    pages: new Map(),    // game id -> {pending} | {error} | page
    checks: new Map(),   // game id -> {progress} | {error} | result
    reviews: new Map(),  // game id -> {progress} | {error} | the review payload
    bots: new Map(),     // "<id>:<n>" -> {pending} | {error} | bot_view
    frames: new Map(),   // FKEY + "t:<id>:<turn>" | FKEY + "d:<id>:<n>" -> {pending} | {error} | ask_frames
    am: new Map(),       // analysis subkey -> {pending} | {error} | the tool's result
    analysis: null,      // the open analysis page and its navigation, or null
    waiters: new Map(),  // analysis subkey -> promises waiting for its reply (Export reads the whole page)
    ui: new Map(),       // a sequence's play state by frames key: {i, playing}
    game: null,          // the open game's id
    turn: null,          // its open turn
    minor: false,        // the open turn lists zone and position choices too
    decision: null,      // the open decision (1-based) or null
    hideSamples: false,
    q: "",               // the search applied to the list (deck names)
    qInput: "",          // the search box as typed (applied after a pause)
    selecting: false,    // Select mode: rows tick instead of opening
    sel: new Set(),      // ticked game ids
    selAll: false,       // the whole current filter is selected (the preview expands it server-side)
    flowReport: null,    // {report, kind} from the shared preview/confirm flow
    keepError: null,     // a refused star/unstar ({msg} or a string)
  };
  // The shared delete flow (docs/plans/2026-12-11-storage.md §4): preview -> reviewed confirm -> report.
  const flow = createFlow({
    send: (m) => { if (!ctx.mock) ctx.send(m); },
    onDone(report, kind) {
      st.flowReport = {report, kind};
      st.sel.clear();
      st.selAll = false;
      st.selecting = false;
      st.list.clear();
      focusSoon(".gm-done");
    },
  });
  let qTimer = 0, seq = 0;
  const xp = exportSheet({send: (m) => ctx.send(m), render: () => ctx.render(), mock: ctx.mock});
  // Watch (watch.js) sits over every tab; its Export opens the sheet inside Watch's own layer.
  const wv = watchView({send: (m) => ctx.send(m), mock: ctx.mock, act: (k, el) => act(k, el), openCard: (code) => ctx.openCard && ctx.openCard(code),
    artState: () => ctx.artState && ctx.artState(), artOn: () => ctx.artOn && ctx.artOn(),
    exportFrom: (info) => { xp.open({ids: [info.id], info, turn: info.turn, play: info.play, what: "turn"}); ctx.render(); focusSoon(".gx h2"); }});
  try { st.hideSamples = localStorage.getItem(SAMPLES_KEY) === "hide"; } catch (e) { /* ignore */ }
  let timer = 0;
  const send = (m) => { if (!ctx.mock) queueMicrotask(() => ctx.send(m)); };
  const reduced = () => { try { return matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { return false; } };
  const ui = (k) => { if (!st.ui.has(k)) st.ui.set(k, {i: 0, playing: false}); return st.ui.get(k); };

  function data(map, mkey, what, args) {
    if (map.has(mkey)) return map.get(mkey);
    map.set(mkey, {pending: true});
    send({t: "ask_data", key: KEY + what + ":" + mkey, what, args});
    return map.get(mkey);
  }
  const listNow = () => data(st.list, st.filter + ":" + st.limit + ":" + st.q, "list", {filter: st.filter, limit: st.limit, q: st.q});
  const pageOf = (id) => data(st.pages, id, "game", {record: id});
  // A game row the open screen already holds (the list carries `starred`; a page does not).
  function gameById(id) {
    for (const L of st.list.values()) {
      const g = L && L.games && L.games.find((x) => String(x.id) === String(id));
      if (g) return g;
    }
    return null;
  }
  // The star shown in Games and Watch (game_keep). Games Select offers the batch form; a single id is the same call.
  function keep(ids, starred) {
    if (!ids || !ids.length) return;
    st.keepError = null;
    send({t: "game_keep", args: {ids, keep: !!starred}, req: "games:keep:" + (++seq)});
  }
  // Watch shows the same star as its row (the list row carries `starred`).
  function watchOptions(id) {
    const g = gameById(id);
    return {starred: !!(g && g.starred), onKeep: (next) => keep([id], next)};
  }
  function frames(key, req) {
    if (!st.frames.has(key)) {
      st.frames.set(key, {pending: true});
      send(Object.assign({t: "ask_frames", key}, req));
    }
    return st.frames.get(key);
  }
  // One read of the analysis page: ask_data `what: "analysis"` runs the Ask tool named `tool` on this game (the page
  // and the model read one JSON). Replies land in st.am under `sub`.
  function anReq(sub, tool, extra) {
    if (!st.analysis) return {error: t("games.err_analysis_closed")};
    if (st.am.has(sub)) return st.am.get(sub);
    st.am.set(sub, {pending: true});
    send({t: "ask_data", key: KEY + "analysis:" + sub, what: "analysis",
      args: Object.assign({record: st.analysis.id, tool}, extra || {})});
    return st.am.get(sub);
  }
  // The same read as a promise: a reply already here resolves at once, a pending one when its message lands.
  function anWait(sub, entry) {
    if (!entry.pending) return Promise.resolve(entry);
    return new Promise((resolve) => {
      if (!st.waiters.has(sub)) st.waiters.set(sub, []);
      st.waiters.get(sub).push(resolve);
    }).then(() => st.am.get(sub));
  }
  // A reply settles everything waiting on its subkey (Export's whole-page read).
  function settleWaiters(sub, entry) {
    const list = st.waiters.get(sub);
    if (!list) return;
    st.waiters.delete(sub);
    for (const resolve of list) resolve(entry);
  }
  // The analysis reads, one implementation for the page and Export: the metrics, the key turns, the turn list, a
  // turn range after the first 20 turns, one turn's events, and one turn's decisions (every option: options_limit).
  const metricsReq = (id) => anReq("m:" + id, "game_metrics");
  // A saved game's review is its own ask (`what: "review"`), not an Analysis tool: it runs the same estimator as the
  // live review and reports progress/cancel. Asked once per game; a retry deletes the entry first.
  function reviewReq(id) {
    if (!st.analysis) return {error: t("games.err_analysis_closed")};
    const cur = st.reviews.get(id);
    if (!cur || cur.cached === false || cur.cachedRead) {
      st.reviews.set(id, {pending: true});
      send({t: "ask_data", key: KEY + "review:" + id, what: "review", args: {record: id}});
    }
    return st.reviews.get(id);
  }
  // The Turns timeline reads a cached review only (`cached: true`): opening Turns never starts the estimator. A
  // `{cached: false}` entry is the gate; reviewReq (Review button or the Review section) replaces it with the real ask.
  function reviewCachedReq(id) {
    if (!st.analysis) return {error: t("games.err_analysis_closed")};
    if (!st.reviews.has(id)) {
      st.reviews.set(id, {pending: true, cachedRead: true});
      send({t: "ask_data", key: KEY + "reviewcached:" + id, what: "review", args: {record: id, cached: true}});
    }
    return st.reviews.get(id);
  }
  // Every turn's LP, summary line and counts for the chart and the lane (one read; no lines: Raw reads those per turn).
  const laneReq = (id) => anReq("l:" + id, "timeline", {limit: MAX_ROWS, lines: 0});
  const endBoardReq = (id, turn) => anReq("b:" + id + ":" + turn, "board", {turn, when: "end"});
  const keyReq = (id) => anReq("k:" + id, "key_turns");
  const turnsReq = (id) => anReq("t:" + id, "timeline");
  const turnEventsReq = (id, t) => anReq("t:" + id + ":" + t.turn, "timeline", {turn: t.turn, limit: capRows(t.line_count)});
  const decisionsReq = (id, turn, count) => anReq("d:" + id + ":" + turn, "decisions", {turn, limit: capRows(count), options_limit: MAX_ROWS});
  // The turns after the first 20, in the ranges "Show N more turns" reads (also the page's own list).
  function turnsRangeReq(id, from, limit) {
    if (!st.analysis) return {error: t("games.err_analysis_closed")};
    st.analysis.ranges = st.analysis.ranges || [];
    if (!st.analysis.ranges.includes(from)) st.analysis.ranges.push(from);
    return anReq("r:" + id + ":" + from, "timeline", {from_turn: from, to_turn: limit, limit: MAX_ROWS});
  }
  // A turn's own row count, capped by the tools' hard maximum (a screen shows one turn whole, the model keeps 20).
  const capRows = (n) => Math.max(1, Math.min(MAX_ROWS, n || MAX_ROWS));
  // The page opens on a game's analysis: one implementation for the game page's tile, a chat block and the app.
  function openAnalysisAt(id) {
    st.game = id;
    st.turn = null;
    st.decision = null;
    st.analysis = {id, section: "overview", turn: 1, view: "events", page: 0, choice: null, optionPage: 0,
      board: false, allKeyTurns: false, ranges: [], reviewFilter: "all", tsel: null, topen: null, raw: false};
    st.am.clear();
  }
  function resetAnalysisPage() {
    st.analysis.page = 0;
    st.analysis.choice = null;
    st.analysis.optionPage = 0;
  }
  function playTimer() {
    if (timer) return;
    timer = setInterval(() => {
      const any = stepSeqs(st.ui, (k) => st.frames.get(k));
      if (!any) { clearInterval(timer); timer = 0; }
      ctx.render();
    }, STEP_MS);
  }

  // ---- server messages ------------------------------------------------------------------------------------------
  function onMessage(m) {
    if (m && m.t === "game_keep") {
      if (m.error) st.keepError = m.error;
      else if (m.result) {
        const ids = new Set(m.result.ids || []);
        const starred = !!m.result.starred;
        for (const L of st.list.values()) {
          if (!L || !L.games) continue;
          for (const g of L.games) if (ids.has(g.id)) g.starred = starred;
        }
      }
      ctx.render();
      return true;
    }
    if (flow.onMessage(m)) { ctx.render(); return true; }
    if (!m || typeof m.key !== "string") return false;
    if ((m.t === "ask_frames" || m.t === "ask_frames_pending") && m.key.startsWith(FKEY)) {
      if (m.t === "ask_frames") st.frames.set(m.key, m.error ? {error: m.error} : m);
      ctx.render();
      return true;
    }
    if ((m.t !== "ask_data" && m.t !== "ask_data_pending") || !m.key.startsWith(KEY)) return false;
    if (m.t === "ask_data_pending") return true;
    const rest = m.key.slice(KEY.length);
    const what = rest.slice(0, rest.indexOf(":"));
    const mkey = rest.slice(what.length + 1);
    if (what === "export") { xp.onReply(mkey, m); ctx.render(); return true; }
    if (what === "watch") { wv.onReply(mkey, m); ctx.render(); return true; }
    // A cached read has its own key: its reply fills the entry only while nothing else (a real Review) replaced it.
    if (what === "reviewcached") {
      if ((st.reviews.get(mkey) || {}).cachedRead) st.reviews.set(mkey, m.error ? {error: m.error, cachedRead: true} : m.result);
      ctx.render();
      return true;
    }
    if (what === "review") {
      if (m.cancelled !== undefined) {
        // A cancel the server had no running job for (`cancelled:false`) changes nothing: the result may still come.
        if (m.cancelled) {
          const cur = st.reviews.get(mkey) || {};
          st.reviews.set(mkey, Object.assign({}, cur, {canceling: true}));
        }
      } else if (m.progress) {
        const cur = st.reviews.get(mkey);
        st.reviews.set(mkey, Object.assign(cur && cur.canceling ? {canceling: true} : {}, {progress: m.progress}));
      }
      else if (stoppedError(m.error)) st.reviews.set(mkey, {stopped: true});
      else st.reviews.set(mkey, m.error ? {error: m.error} : (m.data !== undefined ? m.data : m.result));
      ctx.render();
      return true;
    }
    if (what === "review_cancel") { ctx.render(); return true; }
    if (what === "analysis") {
      const entry = m.error ? {error: m.error} : m.result;
      st.am.set(mkey, entry);
      settleWaiters(mkey, entry);
      ctx.render();
      return true;
    }
    const map = {list: st.list, game: st.pages, check: st.checks, bot: st.bots}[what];
    if (!map) return true;
    if (m.progress) map.set(mkey, {progress: m.progress});
    else if (m.error) map.set(mkey, {error: m.error});
    else {
      map.set(mkey, m.result);
      // A finished check marks the decisions on the page and fills the bot's views.
      if (what === "check") {
        const p = st.pages.get(mkey);
        if (p && p.id) p.check = m.result;
      }
    }
    ctx.render();
    return true;
  }

  // ---- the list -------------------------------------------------------------------------------------------------
  const errHTML = (e, act, what) => '<div class="ab-fail" role="alert">' + esc(t("games.load_failed", {what})) + ": " + esc(asText(e)) +
    ' <button class="ak-btn" data-act="games:' + act + '">' + esc(t("games.try_again")) + "</button></div>";
  const waitHTML = (t) => '<div class="ab-wait" role="status">' + t + "</div>";

  function row(g, sample) {
    const res = sample ? [t("games.res_sample"), "s"] : g.result === "you won" ? [t("games.res_won"), "w"]
      : g.result === "you lost" ? [t("games.res_lost"), "l"] : ["—", "u"];
    const meta = sample ? [t("games.bot_vs_bot"), t("games.turns", {n: g.turns}), went(g.you_went)]
      : [g.you_went === "hosted" ? t("games.filter_hosted") : oppWord(g), kindWord(g), t("games.turns", {n: g.turns}), went(g.you_went), ago(g.when)].filter(Boolean);
    const tag = !sample && g.kind === "practice" && st.filter !== "practice"
      ? '<span class="gm-tag">' + esc(t("games.practice_tag")) + "</span>" : "";
    const keep = !sample && g.starred ? '<span class="gm-keep" title="' + esc(t("storage.kept")) + '">' + STAR + "</span>" : "";
    const summary = vs(g) + ", " + meta.filter(Boolean).join(", ");
    const label = esc(sample ? t("games.row_sample_aria", {summary}) : t("games.row_aria", {result: res[0], summary}));
    // Select mode: the row ticks (a toggle button) instead of opening the game.
    const on = st.selecting && (st.selAll || st.sel.has(g.id));
    const head = st.selecting && !sample
      ? '<button class="gm-row gm-pick' + (on ? " sel" : "") + '" data-act="games:tick" data-id="' + esc(g.id) + '" aria-pressed="' + on + '" aria-label="' + label + '">' +
        '<span class="gm-cb" aria-hidden="true">' + (on ? TICK : "") + "</span>"
      : '<button class="gm-row' + (String(g.id) === String(st.game) ? " cur" : "") + '" data-act="games:open"' + (sample ? "" : ' data-hold="games:hold"') +
        ' data-id="' + esc(g.id) + '" aria-label="' + label + '"' + (String(g.id) === String(st.game) ? ' aria-current="true"' : "") + ">";
    return head + '<span class="gm-res gm-' + res[1] + '" aria-hidden="true">' + res[0] + '</span><span class="gm-tx"><span class="gm-ti">' + esc(vs(g)) + tag + keep +
      '</span><span class="gm-mi">' + esc(meta.filter(Boolean).join(" · ")) + "</span></span>" + lpMini(g.lp) + "</button>";
  }
  function statRow(label, row) {
    const pct = row.win_rate == null ? 0 : row.win_rate;
    return '<div class="gm-sr"><span>' + esc(label) + '</span><span class="gm-n">' + row.wins + "–" + row.losses + '</span><span class="gm-bar" role="img" aria-label="' +
      esc(row.win_rate == null ? t("games.no_decided") : t("games.pct_won", {pct})) + '"><i style="width:' + pct + '%"></i></span></div>';
  }
  function statsHTML(s) {
    const total = s.total || {};
    const kind = t(st.filter === "practice" ? "games.kind_practice_games" : "games.not_counted");
    let h = '<div class="gm-stat"><div class="gm-big"><b>' + (total.wins || 0) + "–" + (total.losses || 0) + "</b><span>" +
      esc([total.win_rate != null ? t("games.pct_won", {pct: total.win_rate}) : "", t("games.last_days", {n: s.days}), kind].filter(Boolean).join(" · ")) + "</span></div>";
    const group = (title, rows, name) => {
      const r = (rows || []).filter((x) => x.games > 0).sort((a, b) => b.games - a.games).slice(0, 5);
      if (!r.length) return "";
      return '<div class="gm-sub">' + title + "</div>" + r.map((x) => statRow(name(x.key), x)).join("");
    };
    h += group(t("games.group_turn_order"), s.first, (k) => t(k === "first" ? "games.going_first" : k === "second" ? "games.going_second" : "games.not_known"));
    h += group(t("games.group_your_decks"), s.deck, (k) => k);
    h += group(t("games.group_opponents"), s.opponent_deck, (k) => k);
    return h + "</div>";
  }
  function samplesHTML(samples) {
    if (!samples || !samples.length) return "";
    if (st.hideSamples) return '<button class="ak-link gm-show" data-act="games:samples">' + esc(t("games.show_samples")) + "</button>";
    return '<h3 class="gm-lbl">' + esc(t("games.sample_games")) + '</h3><p class="gm-note">' + esc(t("games.samples_note")) + "</p>" +
      samples.map((g) => row(g, true)).join("") + '<button class="ak-btn gm-hide" data-act="games:samples">' + esc(t("games.hide_samples")) + "</button>";
  }
  // The search box and Select (mock games-search), or the selection bar in Select mode (mock games-select).
  function toolsHTML(L) {
    if (st.selecting) {
      const n = st.selAll ? (L && L.total || 0) : st.sel.size, total = L && L.total || 0;
      const allBtn = n >= total ? '<button class="ak-btn" data-act="games:selnone">' + esc(t("games.clear")) + "</button>"
        : '<button class="ak-btn" data-act="games:selall">' + esc(t("games.select_all", {n: fmtNum(total)})) + "</button>";
      return '<div class="gm-selbar"><button class="ak-ibtn" data-act="games:selcancel" aria-label="' + esc(t("games.stop_selecting")) + '">' + ICO('<path d="M7 7l10 10M17 7 7 17"/>') +
        '</button><span class="gm-selt" role="status">' + esc(t("games.selected", {n})) + "</span>" + allBtn + "</div>";
    }
    return '<div class="gm-tools"><label class="gm-search"><span class="gm-sico" aria-hidden="true">' + ICO('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>') +
      '</span><input id="gsearch" type="search" autocomplete="off" spellcheck="false" enterkeyhint="search" placeholder="' + esc(t("games.search_placeholder")) +
      '" aria-label="' + esc(t("games.search_aria")) + '" value="' +
      esc(st.qInput) + '"></label></div>';
  }
  // Select sits on the "Your games" row, next to what it acts on (user 2026-11-15); a long press on a row also starts it.
  const selectBtn = (L) => (!st.selecting && L.games.length ? '<button class="ak-btn gm-selb" data-act="games:select">' + esc(t("games.select")) + "</button>" : "");
  function deleteHTML(L) {
    if (!st.selecting) return "";
    const n = st.selAll ? (L && L.total || 0) : st.sel.size;
    const word = t(n === 1 ? "games.game_one" : "games.game_n", {n});
    // A batch star covers an explicit selection: Select all is expanded server-side for deletion only.
    const chosen = st.selAll ? [] : [...st.sel].map((id) => gameById(id)).filter(Boolean);
    const allStarred = chosen.length > 0 && chosen.every((g) => g.starred);
    const star = '<button class="ak-btn gm-star" data-act="games:star" aria-pressed="' + allStarred + '"' +
      (chosen.length ? "" : " disabled") + ">" + STAR + " " + esc(t(allStarred ? "games.unstar" : "games.star")) + "</button>";
    return '<div class="gm-delbar">' + star +
      '<button class="ak-btn" data-act="games:xpsel" aria-label="' + esc(t("games.export_aria", {games: word})) + '"' + (n ? "" : " disabled") + ">" + SHARE +
      " " + esc(t("games.export_n", {n})) + "</button>" +
      '<button class="ak-btn gm-dz" data-act="games:delask" aria-label="' + esc(t("games.delete_aria", {games: word})) + '"' + (n ? "" : " disabled") + ">" + TRASH +
      " " + esc(t("games.delete_n", {n})) + "</button></div>";
  }
  function listHTML() {
    const L = listNow();
    const ready = !L.pending && !L.error;
    let h = toolsHTML(ready ? L : null);
    if (!st.selecting) {
      h += '<div class="gm-chips" role="group" aria-label="' + esc(t("games.which_games")) + '">' + FILTERS.map(([k, l]) =>
        '<button data-act="games:filter" data-f="' + k + '" aria-pressed="' + (st.filter === k) + '"' + (st.filter === k ? ' class="sel"' : "") + ">" + esc(t(l)) + "</button>").join("") + "</div>";
    }
    if (st.flowReport) {
      h += '<div class="gm-done" role="status" tabindex="-1">' + reportCardHTML(st.flowReport.report, st.flowReport.kind) + "</div>";
    }
    if (st.keepError) h += '<div class="ab-fail" role="alert">' + esc(t("games.keep_failed", {detail: asText(st.keepError)})) + "</div>";
    if (L.pending) return h + waitHTML(t("games.loading"));
    if (L.error) return h + errHTML(L.error, "reload", t("games.what_your_games"));
    // A search lists the matches only: no stat card, no samples.
    if (st.q) {
      h += '<div class="gm-lblrow"><p class="gm-note" role="status">' +
        esc(t(L.total ? (L.total === 1 ? "games.match_one" : "games.match_n") : "games.match_none", {n: L.total, q: st.q})) + "</p>" + selectBtn(L) + "</div>";
      h += L.games.map((g) => row(g, false)).join("");
      if (L.more) h += '<button class="ak-btn gm-more" data-act="games:more">' + esc(t("games.show_more", {n: PAGE})) + "</button>";
      return h + deleteHTML(L);
    }
    const none = !L.games.length && !(L.stats.total || {}).games;
    if (none && st.filter === "all") {
      h += '<div class="gm-stat"><div class="gm-big"><b>0–0</b><span>' + esc(t("games.no_games_yet")) + '</span></div><p class="gm-note">' +
        esc(t("games.empty_note")) + '</p><div class="gm-acts"><button class="ak-btn pri" data-act="games:play">' + esc(t("games.play_bot")) + "</button></div></div>";
      return h + samplesHTML(L.samples);
    }
    h += statsHTML(L.stats);
    if ((L.stats.total || {}).games) h += '<div class="gm-acts"><button class="ak-btn" data-act="games:askstats">' + esc(t("games.ask_stats")) + "</button></div>";
    h += '<div class="gm-lblrow"><h3 class="gm-lbl">' + esc(t("games.your_games")) + "</h3>" + selectBtn(L) + "</div>";
    h += L.games.length ? L.games.map((g) => row(g, false)).join("") : '<p class="gm-note">' + esc(t("games.none_here")) + "</p>";
    if (L.more) h += '<button class="ak-btn gm-more" data-act="games:more">' + esc(t("games.show_more", {n: PAGE})) + "</button>";
    // Samples come with the app: they can be hidden, not deleted, so Select mode leaves them out.
    return h + (st.selecting ? "" : samplesHTML(L.samples)) + deleteHTML(L);
  }

  // ---- a game ---------------------------------------------------------------------------------------------------
  function headHTML(title, sub, act, extra) {
    return '<div class="gm-head"><button class="ak-ibtn" data-act="games:' + act + '" aria-label="' + esc(t("games.back")) + '">' + BACK + '</button><div class="gm-ht"><h2>' + esc(title) +
      '</h2><div class="gm-hs">' + esc(sub) + "</div></div>" + (extra || "") + "</div>";
  }
  const subOf = (p) => (p.sample ? t("games.sample_vs")
    : [t(p.opponent === "remote" ? "games.kind_multiplayer" : "games.kind_bot"), ago(p.when)].filter(Boolean).join(" · "));
  function plays(t) {
    const ev = t.events || [];
    const last = ev[ev.length - 1];
    const m = typeof last === "string" && /^\.\.\. (\d+) more/.exec(last);
    return m ? ev.length - 1 + +m[1] : ev.length;
  }
  function marks(p) {
    const out = new Map();
    for (const m of (p.check && p.check.decisions) || []) out.set(m.decision, m);
    return out;
  }
  function decRow(d, mk) {
    const bad = mk && grade(mk.win_pts_lost, mk.mark);
    const tag = bad ? '<span class="gm-mk bad">' + lostPp(mk.win_pts_lost) + " · " + bad + "</span>" : mk ? '<span class="gm-mk">' + esc(t("games.ok")) + "</span>" : CH;
    return '<button class="gm-dec" data-act="games:decision" data-n="' + d.decision + '" aria-label="' +
      esc(bad ? t("games.decision_aria_bad", {n: d.decision, what: d.text || d.prompt, you: d.you_picked, mark: bad, lost: lostPp(mk.win_pts_lost)})
        : t("games.decision_aria", {n: d.decision, what: d.text || d.prompt, you: d.you_picked})) + '">' +
      '<span class="gm-dn" aria-hidden="true">D' + d.decision + '</span><span class="gm-tx"><span>' + esc(d.text || phaseName(d.phase)) +
      '</span><span class="gm-pk">' + esc(t("games.you_pick", {pick: d.you_picked})) + "</span></span>" + tag + "</button>";
  }
  // The game's actions as equal tiles under the game card (user 2026-11-16 picked mock D, docs/ui/mocks/watch-button: "you
  // can go from the game to the ask tab at the same time, that's very powerful"): Watch (the accent), Check my decisions
  // (its progress, then done) and Ask about this game. A game with no decisions of yours has no check.
  function actsHTML(p) {
    const c = st.checks.get(p.id);
    const n = (p.decisions || []).length;
    // aria: a longer name that starts with the visible label (WCAG 2.5.3, label in name).
    const tile = (attrs, ico, label, aria, cls) => '<button class="gm-tile' + (cls ? " " + cls : "") + '" ' + attrs +
      (aria ? ' aria-label="' + esc(aria) + '"' : "") + ">" + ico + "<span>" + label + "</span></button>";
    let h = '<div class="gm-tiles">' + tile('data-act="games:watch" data-id="' + esc(p.id) + '" data-turn="1"', PLAYI,
      esc(t("games.tile_watch")), esc(t("games.tile_watch_aria")), "pri");
    if (n && p.check) h += tile("disabled", TICK, esc(t("games.tile_checked")), "");
    else if (n && c && c.progress) {
      h += tile("disabled", CHECKI, esc(t("games.tile_checking")) + " <small>" +
        esc(t("games.tile_progress", {done: c.progress.done, total: c.progress.total})) + "</small>", "");
    } else if (n) h += tile('data-act="games:check"', CHECKI, esc(t("games.tile_check")), "");
    h += tile('data-act="games:analysis" data-id="' + esc(p.id) + '"', ANALYSI, esc(t("games.tile_analysis")), esc(t("games.tile_analysis_aria")));
    h += tile('data-act="games:askgame"', ASKI, esc(t("games.tile_ask")), esc(t("games.tile_ask_aria"))) + "</div>";
    if (c && c.error) h += '<div class="ab-fail" role="alert">' + esc(t("games.check_stopped", {detail: asText(c.error)})) + "</div>";
    if (p.check) {
      const bad = p.check.decisions.filter((m) => grade(m.win_pts_lost, m.mark)).length;
      h += '<p class="gm-note" role="status">' + esc(t(bad ? "games.checked_bad" : "games.checked_good", {bad, n})) + "</p>";
    } else if (n && !(c && c.progress)) {
      h += '<p class="gm-note">' + esc(t("games.check_note", {n})) + "</p>";
    }
    return h;
  }
  function gameHTMLPage() {
    const p = pageOf(st.game);
    if (p.pending) return headHTML(t("games.game_title"), "", "back") + waitHTML(t("games.replaying"));
    if (p.error) return headHTML(t("games.game_title"), "", "back") + errHTML(p.error, "reloadgame", t("games.what_this_game"));
    let h = headHTML(vs(p), subOf(p), "back", '<button class="ak-ibtn gm-xp" data-act="games:xpgame" aria-label="' +
      esc(t("games.export_game_aria")) + '">' + SHARE + "</button>");
    const open = st.turn;
    h += gameHTML({r: p, hot: new Set(open != null ? [open] : [])}, "the open turn");
    // Watch opens the game in the play screen from turn 1 (a turn's still opens it at that play).
    h += actsHTML(p);
    const mk = marks(p);
    h += '<h3 class="gm-lbl">' + esc(t("games.turns_head")) + "</h3>";
    for (const turnRow of p.log || []) {
      const ds = (p.decisions || []).filter((d) => d.turn === turnRow.turn);
      const isOpen = open === turnRow.turn;
      const worst = ds.map((d) => mk.get(d.decision)).filter((m) => m && grade(m.win_pts_lost, m.mark)).length;
      const lp = turnRow.lp_at_start || [];
      h += '<button class="gm-turn' + (isOpen ? " open" : "") + '" data-act="games:turn" data-turn="' + turnRow.turn + '" aria-expanded="' + isOpen + '">' +
        '<span class="gm-tn">T' + turnRow.turn + "</span><span>" + esc(t(turnRow.player === "you" ? "games.you" : "games.opponent")) +
        ' <span class="gm-who">· ' + esc(t("games.plays", {n: plays(turnRow)})) +
        (ds.length ? " · " + esc(ds.length > 1 ? t("games.decisions_range", {a: ds[0].decision, b: ds[ds.length - 1].decision})
          : t("games.decision_n", {n: ds[0].decision})) : "") +
        (worst ? " · " + esc(t("games.marked", {n: worst})) : "") +
        '</span></span><span class="gm-lp">' + lp[0] + " · " + lp[1] + " " + (isOpen ? CD : CH) + "</span></button>";
      if (isOpen) {
        const fk = FKEY + "t:" + p.id + ":" + turnRow.turn;
        const fr = frames(fk, {record: p.id, turn: turnRow.turn});
        h += seqHTML({kind: "seq", key: fk, id: p.id, turn: turnRow.turn, xp: "games:xpturn", xpIcon: SHARE}, fr.pending ? null : fr, ui(fk), "games");
        const shown = st.minor ? ds : ds.filter((d) => !MINOR.has(d.prompt) || grade((mk.get(d.decision) || {}).win_pts_lost || 0, (mk.get(d.decision) || {}).mark));
        const hidden = ds.length - shown.length;
        if (shown.length) h += '<div class="gm-decs">' + shown.map((d) => decRow(d, mk.get(d.decision))).join("") + "</div>";
        if (hidden || st.minor) {
          h += '<button class="ak-link gm-minor" data-act="games:minor">' +
            esc(t(st.minor ? "games.hide_minor" : "games.show_minor", {n: hidden})) + "</button>";
        }
      }
    }
    return h;
  }

  // ---- the analysis page ---------------------------------------------------------------------------------------
  // One page per saved game (docs/design/analysis-screens.md): how it ended, key turns, turns 1 and 2, the LP lost on
  // the user's own turns, the play by the numbers, and every turn's events and decisions. Every read is the Ask tool of
  // that name over `ask_data what: "analysis"`, so the page and the model see one JSON; every step id opens Watch at
  // that step through `analysis step_choice`.
  function startLp(s, tl) {
    const t = tl && tl.turns && tl.turns[0];
    return t && t.lp_start ? t.lp_start : null;
  }
  function stepLink(id, step, what) {
    if (!step || step.k == null) return "";
    return '<button class="ak-btn gm-step" data-act="games:watstep" data-id="' + esc(id) + '" data-k="' + esc(step.k) + '" data-turn="' + esc(step.turn) +
      '" aria-label="' + esc(t("games.step_aria", {what: what || t("games.this_step"), turn: step.turn, k: step.k})) + '">' +
      esc(t("games.watch_step")) + "</button>";
  }
  function anFail(entry, sub, what) {
    return '<div class="ab-fail" role="alert" data-sub="' + esc(sub) + '">' + esc(t("games.load_failed", {what})) + ": " + esc(asText(entry.error)) +
      ' <button class="ak-btn" data-act="games:anretry" data-sub="' + esc(sub) + '">' + esc(t("games.try_again")) + "</button></div>";
  }
  function metricHTML(r, id) {
    if (r.refused) {
      return '<div class="ab-fail" role="alert">' + esc(r.label) + (r.action ? " <span>" + esc(r.action) + "</span>" : "") + "</div>";
    }
    return '<div class="gm-metric"><span>' + esc(r.label) + '</span><b>' + esc(r.value) + '</b><span class="gm-note">' + esc(r.detail || "") +
      "</span>" + (r.step && id ? stepLink(id, r.step, t("games.this_number")) : "") + "</div>";
  }
  function seenWord(seen) {
    return t(seen === "hidden" ? "games.seen_hidden" : seen === "own" ? "games.seen_own"
      : seen === "revealed" ? "games.seen_revealed" : "games.seen_face_up");
  }
  // A hidden option never shows a code or a name, whatever its fields say. Only one with a zone is a card ("a face-down
  // card"); a cardless action (pass, End phase, a position) is also `hidden` and keeps its plain name.
  const optionHidden = (o) => o.hidden === true || o.seen === "hidden" || (!o.code && !o.name);
  const optionName = (o) => !optionHidden(o) ? decisionOptionName(o)
    : (o.loc ? t("games.option_hidden_loc", {name: decisionOptionName({kind: o.kind})}) : decisionOptionName({kind: o.kind}));
  function optionHTML(o, picked) {
    const hidden = optionHidden(o);
    const th = hidden ? '<span class="gm-th none" aria-hidden="true"></span>' : '<span class="gm-th">' + miniCard(o.code, o.name) + "</span>";
    const label = optionName(o);
    return '<div class="gm-opt' + (picked ? " you" : "") + '">' + th + "<span>" + esc(label) +
      '<span class="ab-tags">' + (!hidden || o.loc ? '<span class="ab-tag">' + esc(seenWord(o.seen)) + "</span>" : "") +
      (picked ? '<span class="ab-tag ab-you">' + esc(t("games.decision.your_pick")) + "</span>" : "") + "</span></span>" + (picked ? TICK : "") + "</div>";
  }
  function analysisPager(total, page, action, noun) {
    if (total <= ANALYSIS_PAGE) return "";
    const start = page * ANALYSIS_PAGE;
    const button = (dir, label, disabled) => `<button class="ak-btn" data-act="games:${action}" data-dir="${dir}"
      ${disabled ? "disabled" : ""}>${esc(label)}</button>`;
    return '<div class="gm-anpager" aria-label="' + esc(t("games.pager_aria", {noun})) + '">' + button(-1, t("games.previous"), !page) +
      '<span aria-live="polite">' + esc(t("games.pager_range", {a: start + 1, b: Math.min(total, start + ANALYSIS_PAGE), n: total})) + "</span>" +
      button(1, t("games.next"), start + ANALYSIS_PAGE >= total) + "</div>";
  }
  function decisionsHTML(id, turn, limit) {
    const sub = "d:" + id + ":" + turn;
    const D = decisionsReq(id, turn, limit);
    if (D.pending) return waitHTML(t("games.reading_decisions"));
    if (D.error) {
      if (noTurnError(D.error)) return '<p class="gm-note">' + esc(t("games.no_decisions")) + "</p>";
      return anFail(D, sub, t("games.what_decisions"));
    }
    const rows = ((D.summary && D.summary.rows) || []).filter((r) => r && typeof r === "object");
    const more = ((D.summary && D.summary.rows) || []).find((r) => typeof r === "string");
    if (!rows.length) return '<p class="gm-note">' + esc(t("games.no_decisions")) + "</p>";
    const {page, choice, optionPage} = st.analysis;
    const start = page * ANALYSIS_PAGE;
    let h = analysisPager(rows.length, page, "anpage", t("games.noun_decisions")) + '<div class="gm-decs">' + rows.slice(start, start + ANALYSIS_PAGE).map((r) => {
      const picks = new Set(Array.isArray(r.pick) ? r.pick : [r.pick]);
      const opts = (r.options || []).filter((o) => o && typeof o === "object");
      const label = [...picks].map((i) => opts[i] ? optionName(opts[i]) : "").filter(Boolean).join(", ") || t("games.decision_word");
      const open = choice === r.k;
      let details = "";
      if (open) {
        const offset = optionPage * ANALYSIS_PAGE;
        details = '<div class="gm-opts">' + stepLink(id, r.step, t("games.step_n", {n: r.k})) +
          analysisPager(opts.length, optionPage, "anoptpage", t("games.noun_options")) +
          opts.slice(offset, offset + ANALYSIS_PAGE).map((o, i) => optionHTML(o, picks.has(offset + i))).join("") +
          (r.options || []).filter((o) => typeof o === "string").map((o) => '<p class="gm-note">' + esc(o) + "</p>").join("") + "</div>";
      }
      return '<button class="gm-dec gm-anchoice" data-act="games:anchoice" data-step="' + esc(r.k) + '" aria-expanded="' + open +
        '"><span class="gm-dn">D' + esc(r.k) + '</span><span>' + esc(label) + '<span class="gm-pk">' + esc(r.window) +
        (r.chain ? " · " + esc(t("games.chain_n", {n: r.chain})) : "") + (r.forced ? " · " + esc(t("games.forced")) : "") +
        (r.judgeable === false ? " · " + esc(t("games.record_uncertain")) : "") + "</span></span>" + (open ? CD : CH) + "</button>" + details;
    }).join("") + "</div>";
    if (more) h += '<p class="gm-note">' + esc(t("games.more_than_page", {detail: more, max: MAX_ROWS})) + "</p>";
    return h;
  }
  // The turns read so far: the first summary (capped at 20) and every "Show N more turns" range after it.
  function analysisTurns(id, T) {
    const out = [];
    const add = (list) => {
      for (const t of list || []) {
        if (t && typeof t === "object" && !out.some((x) => x.turn === t.turn)) out.push(t);
      }
    };
    add(T && T.summary && T.summary.turns);
    for (const from of (st.analysis && st.analysis.ranges) || []) {
      const R = st.am.get("r:" + id + ":" + from);
      if (R && R.summary) add(R.summary.turns);
    }
    return out;
  }
  // The "... N more" a list left out: only the newest range's marker counts (the first one is consumed by it).
  function turnsMore(id, T) {
    const ranges = (st.analysis && st.analysis.ranges) || [];
    const holder = ranges.length ? st.am.get("r:" + id + ":" + ranges[ranges.length - 1]) : T;
    return ((holder && holder.summary && holder.summary.turns) || []).find((x) => typeof x === "string") || null;
  }
  function analysisNav(sections, current, action, name) {
    return '<nav class="gm-annav" aria-label="' + esc(name) + '">' + sections.map(([key, label]) =>
      '<button data-act="games:' + action + '" data-view="' + key + '" aria-pressed="' + (key === current) + '">' + esc(t(label)) + "</button>").join("") + "</nav>";
  }
  function eventsHTML(id, turnRow, seat) {
    const TL = turnEventsReq(id, turnRow);
    if (TL.pending) return waitHTML(t("games.reading_events"));
    if (TL.error) return anFail(TL, "t:" + id + ":" + turnRow.turn, t("games.what_events"));
    const row = (TL.summary?.turns || []).find((x) => x?.turn === turnRow.turn);
    const lines = row?.lines || [];
    const events = lines.filter((l) => l && typeof l === "object");
    const page = st.analysis.page;
    const start = page * ANALYSIS_PAGE;
    const shown = events.slice(start, start + ANALYSIS_PAGE)
      .map((l) => ({actor: l.player === seat ? "you" : l.player != null ? "bot" : "system", text: fieldText(l, "text"), card: l.cards?.[0] || null}));
    const more = lines.find((l) => typeof l === "string");
    return analysisPager(events.length, page, "anpage", t("games.noun_events")) +
      '<div class="gm-anev">' + logHTML(shown, false, t("games.opponent_name")) + "</div>" +
      (more ? '<p class="gm-note">' + esc(t("games.beyond_limit", {detail: more, max: MAX_ROWS})) + "</p>" : "");
  }
  function rawTurnsHTML(id) {
    const {turn, view} = st.analysis;
    const T = turnsReq(id);
    if (T.pending) return waitHTML(t("games.reading_turns"));
    if (T.error) return anFail(T, "t:" + id, t("games.what_turns"));
    const {seat, to_turn: last} = T.summary;
    const known = new Map(analysisTurns(id, T).map((t) => [t.turn, t]));
    const options = Array.from({length: last}, (_, i) => {
      const n = i + 1;
      const who = known.get(n)?.turn_player;
      return '<option value="' + n + '"' + (n === turn ? " selected" : "") + ">" + esc(t("games.turn_n", {n})) +
        (who == null ? "" : " · " + esc(t(who === seat ? "games.you" : "games.opponent"))) + "</option>";
    }).join("");
    const turnRow = known.get(turn) || {turn};
    return '<div class="gm-anturns"><select id="ganturn" aria-label="' + esc(t("games.choose_turn")) + '">' + options + '</select>' +
      '<button class="ak-btn gm-step" data-act="games:watch" data-id="' + esc(id) + '" data-turn="' + turn + '">' + esc(t("games.watch_turn")) + "</button></div>" +
      analysisNav([["events", "games.noun_events"], ["decisions", "games.noun_decisions"]], view, "anview", t("games.turn_details")) +
      (view === "events" ? eventsHTML(id, turnRow, seat) : decisionsHTML(id, turn, turnRow.decision_count));
  }
  // ---- Turns: the LP chart, the review marks and the turn lane (mock C, docs/ui/mocks/turns c1-c6) ----------------
  // The chart and the lane read `timeline` (LP, summary line); marks come from a cached Review only; an opened turn
  // reads its end board (`board` at the turn's end). The raw Events/Decisions view stays behind "Raw (for Ask)".
  const markOf = (e) => markInfo(e.mark);
  const marked = (e) => e && e.mark && markKey(e.mark) !== "good" && !e.auto_passed;
  function laneMarks(entries, turn) {
    return entries.filter((e) => e.turn === turn && marked(e));
  }
  function glyphs(list, max) {
    const shown = list.slice(0, max || 3).map((e) => '<span class="gm-tg ' + markOf(e).cls + '" aria-hidden="true">' + markOf(e).glyph + "</span>").join("");
    return shown + (list.length > (max || 3) ? '<span class="gm-tg more" aria-hidden="true">+' + (list.length - (max || 3)) + "</span>" : "");
  }
  function lpText(turn, seat) {
    const you = (a) => a[seat], them = (a) => a[1 - seat];
    const parts = [];
    if (you(turn.lp_start) !== you(turn.lp_end)) parts.push(t("games.lp_you", {a: you(turn.lp_start), b: you(turn.lp_end)}));
    if (them(turn.lp_start) !== them(turn.lp_end)) parts.push(t("games.lp_them", {a: them(turn.lp_start), b: them(turn.lp_end)}));
    if (parts.length) return parts.join(" · ");
    return you(turn.lp_end) === them(turn.lp_end) ? t("games.lp_both", {a: you(turn.lp_end)})
      : t("games.lp_rest", {a: you(turn.lp_end), b: them(turn.lp_end)});
  }
  function chartHTML(turns, seat, entries) {
    const n = turns.length;
    const W = 360, H = 104, L = 30, R = 8, T = 10, B = 8;
    const pts = [turns[0].lp_start].concat(turns.map((t) => t.lp_end));
    const top = Math.max(8000, ...pts.map((p) => Math.max(p[0], p[1])));
    const x = (i) => L + i * (W - L - R) / Math.max(1, n);
    const y = (v) => T + (1 - Math.max(0, v) / top) * (H - T - B);
    const line = (k) => pts.map((p, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(p[k]).toFixed(1)).join(" ");
    // The two largest single-turn losses of either side, ringed with their amount.
    const swings = [];
    turns.forEach((t, i) => [seat, 1 - seat].forEach((k) => {
      const lost = t.lp_start[k] - t.lp_end[k];
      if (lost > 0) swings.push({i: i + 1, k, lost});
    }));
    swings.sort((a, b) => b.lost - a.lost);
    const big = swings.slice(0, 2);
    const sel = st.analysis.tsel;
    const grid = [0, top / 2, top].map((v) => '<line class="g" x1="' + L + '" x2="' + (W - R) + '" y1="' + y(v).toFixed(1) + '" y2="' + y(v).toFixed(1) + '"/>' +
      '<text x="' + (L - 4) + '" y="' + (y(v) + 3).toFixed(1) + '" text-anchor="end">' + Math.round(v) + "</text>").join("");
    // The selected turn's point (index + 1: point 0 is the start), not its number: a record may start after turn 1.
    const sp = turns.findIndex((t) => t.turn === sel) + 1;
    const band = sp ? '<rect class="sb" x="' + (x(sp - 0.5)).toFixed(1) + '" y="' + T + '" width="' + ((W - L - R) / Math.max(1, n)).toFixed(1) +
      '" height="' + (H - T - B) + '"/><line class="sl" x1="' + x(sp).toFixed(1) + '" x2="' + x(sp).toFixed(1) + '" y1="' + T + '" y2="' + (H - B) + '"/>' : "";
    const dots = (k, cls) => pts.map((p, i) => i ? '<circle class="' + cls + '" cx="' + x(i).toFixed(1) + '" cy="' + y(p[k]).toFixed(1) + '" r="' + (n > 16 ? 2 : 3) + '"/>' : "").join("");
    const rings = big.map((s) => {
      const cx = x(s.i), cy = y(pts[s.i][s.k]), right = s.i < n / 2;
      return '<circle class="hit" cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="6"/><text class="big" x="' + (cx + (right ? 10 : -10)).toFixed(1) +
        '" y="' + Math.min(cy + 15, H - 1).toFixed(1) + '" text-anchor="' + (right ? "start" : "end") + '">−' + s.lost + "</text>";
    }).join("");
    // Tap targets per turn (the lane below is the keyboard and screen-reader path to the same turns).
    const hits = turns.map((t, i) => '<rect class="tap" data-act="games:tsel" data-turn="' + t.turn + '" x="' + x(i + 0.5).toFixed(1) + '" y="0" width="' +
      ((W - L - R) / Math.max(1, n)).toFixed(1) + '" height="' + H + '"/>').join("");
    const desc = t("games.chart_aria", {a: pts[0][seat], b: pts[n][seat], c: pts[0][1 - seat], d: pts[n][1 - seat]}) +
      (big.length ? " " + t("games.chart_losses", {
        losses: big.map((s) => t("games.chart_loss", {n: s.lost, who: t(s.k === seat ? "games.chart_you" : "games.chart_opponent"), turn: turns[s.i - 1].turn})).join(", "),
      }) : "");
    const every = Math.ceil(n / 8);
    const pos = (i) => (100 * x(i) / W).toFixed(2) + "%";
    const labels = '<div class="gm-taxis" aria-hidden="true"><span style="left:' + pos(0) + '">' + esc(t("games.chart_start")) + "</span>" +
      turns.map((t, i) => ((i + 1) % every === 0 || i === n - 1) ? '<span style="left:' + pos(i + 1) + '">T' + t.turn + "</span>" : "").join("") + "</div>";
    let marks = "";
    if (entries) {
      const cells = turns.map((t, i) => {
        const m = laneMarks(entries, t.turn);
        return m.length ? '<span style="left:' + pos(i + 1) + '">' + glyphs(m, n > 12 ? 1 : 2) + "</span>" : "";
      }).join("");
      const used = new Set(entries.filter(marked).map((e) => markOf(e).cls));
      const key = MARK_ORDER.filter((k) => used.has(MARK_META[k].cls)).map((k) =>
        '<span><span class="gm-tg ' + MARK_META[k].cls + '" aria-hidden="true">' + MARK_META[k].glyph + "</span>" + esc(markWord(k).toLowerCase()) + "</span>").join("");
      marks = '<div class="gm-tmk" aria-hidden="true">' + cells + "</div>" +
        (key ? '<div class="gm-tkey">' + key + "</div>" : '<p class="gm-note">' + esc(t("games.no_marks")) + "</p>") +
        (key ? '<p class="gm-note">' + esc(t("games.mark_note")) + "</p>" : "");
    }
    return '<svg class="gm-tchart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(desc) + '">' + band + grid +
      '<path class="o" d="' + line(1 - seat) + '"/><path class="y" d="' + line(seat) + '"/>' + dots(1 - seat, "od") + dots(seat, "yd") + rings + hits + "</svg>" + labels + marks;
  }
  function gateHTML(id, R) {
    if (!R || R.pending) return "";
    if (R.cached === false) {
      return '<div class="gm-tgate"><p><b>' + esc(t("games.gate_title")) + "</b> " + esc(t("games.gate_text")) + "</p>" +
        '<button class="ak-btn" data-act="games:treview" data-id="' + esc(id) + '">' + esc(t("games.review")) + "</button></div>";
    }
    if (R.progress || R.canceling) {
      const p = R.progress || {done: 0, total: 0};
      const pct = p.total ? Math.round(100 * p.done / p.total) : 0;
      return '<div class="gm-tgate" role="status" aria-live="polite"><p><b>' +
        esc(t(R.canceling ? "games.stopping" : "games.reviewing_n", {done: p.done, total: p.total})) +
        "</b> " + esc(t("games.gate_leave")) + '<span class=\"gm-tprog\"><i style=\"width:' + pct + '%"></i></span></p>' +
        '<button class="ak-btn" data-act="games:reviewcancel" data-id="' + esc(id) + '">' + esc(t("games.cancel")) + "</button></div>";
    }
    if (R.error && R.cachedRead) {
      return '<div class="ab-fail" role="alert">' + esc(t("games.review_read_failed", {detail: asText(R.error)})) +
        ' <button class="ak-btn" data-act="games:treread" data-id="' + esc(id) + '">' + esc(t("games.try_again")) + "</button></div>";
    }
    if (R.stopped || R.error) {
      return '<div class="ab-fail" role="alert">' + esc(R.stopped ? t("games.review_stopped") : t("games.review_failed", {detail: asText(R.error)})) +
        ' <button class="ak-btn" data-act="games:treview" data-id="' + esc(id) + '">' + esc(t("games.try_again")) + "</button></div>";
    }
    return "";
  }
  function endBoardHTML(id, turnRow, seat) {
    const B = endBoardReq(id, turnRow.turn);
    if (B.pending) return waitHTML(t("games.reading_end_board"));
    if (B.error) return anFail(B, "b:" + id + ":" + turnRow.turn, t("games.what_end_board"));
    const s = B.summary || {};
    const side = turnRow.turn_player === seat ? s.you : s.opponent;
    const cards = side ? (side.monsters || []).concat(side.spells || []).filter((c) => c && typeof c === "object") : [];
    const th = (c) => c.hidden || !c.code ? '<span class="gm-th"><span class="ab-mc ab-back" role="img" aria-label="' + esc(t("render.card.face_down")) + '"></span></span>'
      : '<span class="gm-th" data-act="games:tcard" data-code="' + esc(c.code) + '">' + miniCard(c.code, c.name) + "</span>";
    return '<div class="gm-tend"><span class="gm-tml">' + esc(t("games.end_board")) + "</span>" +
      (cards.length ? cards.slice(0, 8).map(th).join("") + (cards.length > 8 ? '<span class="gm-note">+' + (cards.length - 8) + "</span>" : "")
        : '<span class="gm-note">' + esc(t("games.empty")) + "</span>") +
      (cards.length ? '<span class="gm-note">' + esc(t(turnRow.turn_player === seat ? "games.end_board_you" : "games.end_board_them", {n: cards.length})) + "</span>" : "") + "</div>";
  }
  function tmarkRow(id, e, all) {
    const m = markOf(e);
    const mark = markWord(e.mark);
    const you = fieldText(e.your, "label");
    const best = fieldText(e.agent, "label");
    const d = typeof e.win_pts_lost === "number" ? (e.win_pts_lost <= 0 ? "−" + Math.abs(e.win_pts_lost) : "+" + e.win_pts_lost) : "";
    const mi = all.indexOf(e);
    // A review cached before decisions carried `choice` cannot seek Watch: the row stays, without the action.
    const go = e.choice != null;
    return '<button class="gm-tmrow" data-act="games:tmark" data-id="' + esc(id) + '" data-mi="' + mi + '"' + (go ? "" : " disabled") + ' aria-label="' +
      esc(d ? t("games.mark_row_aria_lost", {mark, turn: e.turn, you, best, d}) : t("games.mark_row_aria", {mark, turn: e.turn, you, best})) +
      esc(go ? " " + t("games.watch_at_decision") : " " + t("games.review_again_watch")) + '">' +
      '<span class="rmk ' + m.cls + '" aria-hidden="true">' + m.glyph + '</span><span class="gm-tmx"><span>' +
      esc(t("games.you")) + " <b>" + esc(you) + "</b></span>" +
      "<span>" + esc(t("games.best")) + " <b>" + esc(best) + "</b></span>" + (e.note_msg || e.note ? '<span class="gm-tmn">' + esc(e.note_msg ? fieldText({msg: e.note_msg, args: e.note_args}, "text") : e.note) + "</span>" : "") + "</span>" +
      '<span class="gm-tmd">' + esc(d) + "<small>" + esc(t("games.pp")) + "</small></span></button>";
  }
  function laneRowHTML(id, turnRow, seat, page, entries, all) {
    const open = st.analysis.topen === turnRow.turn;
    const marks = entries ? laneMarks(entries, turnRow.turn) : [];
    const who = t(turnRow.turn_player === seat ? "games.you" : "games.opponent");
    const deck = page && page.id ? (turnRow.turn_player === seat ? page.your_deck : page.opponent_deck) : "";
    let body = "";
    if (open) {
      body = '<div class="gm-topen">' + endBoardHTML(id, turnRow, seat) +
        (marks.length ? '<div class="gm-tmlist">' + marks.map((e) => tmarkRow(id, e, all)).join("") + "</div>" : "") +
        '<div class="gm-tacts"><button class="ak-btn" data-act="games:watch" data-id="' + esc(id) + '" data-turn="' + turnRow.turn + '">' +
        esc(t("games.watch_turn_n", {n: turnRow.turn})) + "</button>" +
        (page && page.id ? '<button class="ak-btn" data-act="games:txport" data-turn="' + turnRow.turn + '">' + esc(t("games.export_turn")) + "</button>" : "") + "</div></div>";
    }
    return '<div class="gm-trow' + (st.analysis.tsel === turnRow.turn ? " sel" : "") + '"><button class="gm-turn' + (open ? " open" : "") +
      '" data-act="games:topen" data-turn="' + turnRow.turn +
      '" aria-expanded="' + open + '" aria-label="' + esc(t("games.lane_aria", {
        turn: turnRow.turn, who, lp: lpText(turnRow, seat), summary: turnRow.summary || "", marked: marks.length,
      })) + '">' +
      '<span class="gm-tn">T' + turnRow.turn + '</span><span><span>' + esc(who) +
      (deck ? ' <span class="gm-who">· ' + esc(deck) + "</span>" : "") + glyphs(marks) + "</span>" +
      '<span class="gm-tline">' + esc(turnRow.summary || "") + '</span></span><span class="gm-lp">' + esc(lpText(turnRow, seat)) + "</span></button>" + body + "</div>";
  }
  function turnsHTML(id) {
    const T = laneReq(id);
    if (T.pending) return waitHTML(t("games.reading_turns"));
    if (T.error) return anFail(T, "l:" + id, "the turns");
    const seat = T.summary.seat;
    const turns = (T.summary.turns || []).filter((t) => t && typeof t === "object");
    if (!turns.length) return '<p class="gm-note">' + esc(t("games.no_turns")) + "</p>";
    const R = reviewCachedReq(id);
    const ready = R && !R.pending && !R.progress && !R.error && !R.stopped && R.cached !== false && Array.isArray(R.decisions);
    const all = ready ? R.decisions : null;
    const page = pageOf(id);
    const sel = st.analysis.tsel;
    const selT = sel != null ? turns.find((t) => t.turn === sel) : null;
    const tip = selT ? '<div class="gm-ttip" role="status"><div><span>T' + selT.turn + " · " + esc(t(selT.turn_player === seat ? "games.you" : "games.opponent")) + "</span><span>" +
      esc(lpText(selT, seat)) + "</span></div><p>" + esc(selT.summary || "") + "</p></div>" : "";
    const more = (T.summary.turns || []).find((x) => typeof x === "string");
    return '<h3 class="gm-lbl">' + esc(t("games.timeline")) + '</h3><div class="gm-tcard"><div class="gm-tch"><span class="gm-lbl">' +
      esc(t("games.lp_by_turn")) + '</span><span class="gm-tleg"><span><i></i>' + esc(t("games.you")) +
      '</span><span><i class="o"></i>' + esc(t("games.opponent")) + "</span></span></div>" + chartHTML(turns, seat, all) + tip + "</div>" +
      gateHTML(id, R) + '<h3 class="gm-lbl">' + esc(t("games.turns_head")) + "</h3>" + turns.map((t) => laneRowHTML(id, t, seat, page, all, all || [])).join("") +
      (more ? '<p class="gm-note">' + esc(t("games.more_in_list", {detail: more})) + "</p>" : "") +
      '<button class="gm-traw" data-act="games:traw" aria-expanded="' + st.analysis.raw + '"><b>' + esc(t("games.raw")) + "</b><span>" +
      esc(t("games.raw_note")) + "</span>" + (st.analysis.raw ? CD : CH) + "</button>" +
      (st.analysis.raw ? '<div class="gm-trawp">' + rawTurnsHTML(id) + "</div>" : "");
  }
  function t12HTML(s) {
    const m = s.metrics || {};
    const seat = s.seat != null ? s.seat : 0;
    const who = (x) => t(x === seat ? "games.you" : "games.the_opponent");
    const t1 = m.t1_length || {}, plays = m.t1_plays || {}, t2 = m.t2_interaction || {};
    let h = '<h3 class="gm-lbl">' + esc(t("games.turn_1_2")) + "</h3>";
    const pref = (t1.decisions && t1.decisions.refused) || (plays.plays && plays.plays.refused);
    if (pref) {
      h += metricHTML(pref);
    } else {
      const n = t1.decisions && t1.decisions.count != null ? t1.decisions.count : null;
      const pl = plays.plays && plays.plays.plays != null ? plays.plays.plays : null;
      h += '<div class="gm-facts"><div class="gm-fact"><b>' + esc(t("games.turn_1_who", {who: who(t1.turn_player)})) + "</b><span>" +
        esc([n != null ? t("games.n_decisions", {n}) : "", pl != null ? t("games.n_plays", {n: pl}) : "",
          plays.plays && plays.plays.bricked ? t("games.bricked") : ""].filter(Boolean).join(" · ")) +
        "</span></div></div>";
    }
    if (t2.t2 && t2.t2.refused) h += metricHTML(t2.t2);
    else if (t2.t2) {
      h += '<div class="gm-facts"><div class="gm-fact"><b>' + esc(t("games.turn_2_who", {who: who(t1.turn_player)})) + "</b><span>" +
        esc(t("games.windows_used", {used: t2.t2.used != null ? t2.t2.used : 0, windows: t2.t2.windows != null ? t2.t2.windows : 0})) + "</span></div></div>";
    }
    return h;
  }
  function openingBoardHTML(id) {
    const open = st.analysis.board;
    let h = '<div class="gm-anboard"><button class="ak-btn" data-act="games:anboard" aria-expanded="' + open + '">' +
      esc(t(open ? "games.hide_opening" : "games.show_opening")) + "</button>";
    if (!open) return h + "</div>";
    const fk = FKEY + "an:" + id + ":1";
    const fr = frames(fk, {record: id, turn: 1});
    const f = fr.frames?.at(-1);
    if (fr.pending) h += waitHTML(t("games.loading_turn1"));
    else if (fr.error || !f?.screen) {
      h += '<div class="ab-fail" role="alert">' + esc(t("games.turn1_failed", {detail: asText(fr.error || "")})) +
        ' <button class="ak-btn" data-act="games:frames" data-key="' + esc(fk) + '">' + esc(t("games.try_again")) + "</button></div>";
    } else h += stillHTML(fk + ":end", f.screen, t("games.end_of_turn1"), "games", id, f.choice);
    return h + "</div>";
  }
  function lpHTML(s) {
    const lp = s.lp_lost_own_turn || {};
    const rows = ((lp.by_seat && lp.by_seat[s.seat]) || []).filter((r) => r && typeof r === "object");
    let h = '<h3 class="gm-lbl">' + esc(t("games.lp_lost_head")) + "</h3>";
    if (!rows.length) return h + '<p class="gm-note">' + esc(t("games.none")) + "</p>";
    h += rows.map((r) => {
      const losses = (r.losses || []).map((l) => {
        const source = l.source && l.source.name ? l.source.name : null;
        return '<li><span>−' + esc(l.amount) + ' (' + esc(l.before) + " → " + esc(l.after) + ")</span><span>" +
          esc(source || l.text || t("games.no_source")) + " " + stepLink(st.analysis.id, l.step, t("games.this_loss")) + "</span></li>";
      }).join("");
      return '<div class="gm-lprow"><b>' + esc(t("games.lp_row", {turn: r.turn, lost: r.lost})) + "</b>" +
        (losses ? '<ul class="gm-lpl">' + losses + "</ul>" : '<span class="gm-note">' + esc(t("games.no_losses")) + "</span>") + "</div>";
    }).join("");
    return h;
  }
  function reviewHTML(id) {
    const R = reviewReq(id);
    const progress = R && R.progress;
    let h = '<div class="gm-review">';
    if (R && R.stopped) {
      h += '<p class="emptytx" role="status">' + esc(t("games.review_stopped")) + "</p>" +
        '<button class="ak-btn" data-act="games:reviewretry" data-id="' + esc(id) + '">' + esc(t("games.try_again")) + "</button>";
    } else if (R && R.error) {
      h += '<div class="ab-fail" role="alert">' + esc(t("games.review_failed", {detail: asText(R.error)})) +
        ' <button class="ak-btn" data-act="games:reviewretry" data-id="' + esc(id) + '">' + esc(t("games.try_again")) + "</button></div>";
    } else if (!R || R.pending || progress || (R && R.canceling)) {
      const p = progress ? t("games.reviewing_progress", {done: progress.done, total: progress.total}) : t("games.reviewing");
      h += '<div class="ab-wait" role="status" aria-live="polite">' + esc(R && R.canceling ? t("games.stopping") : p) + "</div>" +
        '<button class="ak-btn" data-act="games:reviewcancel" data-id="' + esc(id) + '">' + esc(t("games.cancel")) + "</button>";
    } else {
      const data = R.data || R;
      h += reviewPanelHTML(data, {winChance: true, filter: st.analysis.reviewFilter || "all",
        rowAct: "games:watchat", filterAct: "games:reviewfilter", showResult: false,
        emptyText: t("games.no_review"), autoFlags: data.auto_flags});
      if (data.model) h += '<p class="gm-note" title="' + esc(data.model) + '">' + esc(t("games.reviewed_with", {model: shortModel(data.model)})) + "</p>";
    }
    return h + "</div>";
  }
  function analysisHTML() {
    const {id, section, allKeyTurns} = st.analysis;
    const p = pageOf(id);
    let h = '<div class="gm-analysis">' + headHTML(t("games.tile_analysis"), p.id ? vs(p) : t("games.saved_game"), "backan",
      '<button class="ak-ibtn gm-xp" data-act="games:xpanalysis" data-id="' + esc(id) + '" aria-label="' +
      esc(t("games.export_analysis_aria")) + '">' + SHARE + "</button>") +
      analysisNav(ANALYSIS_SECTIONS, section, "ansection", t("games.analysis_sections"));
    if (section === "turns") return h + turnsHTML(id) + "</div>";
    if (section === "review") return h + reviewHTML(id) + "</div>";
    const M = metricsReq(id);
    const s = M.summary;
    if (M.pending) h += waitHTML(t("games.reading_game"));
    else if (M.error) h += anFail(M, "m:" + id, t("games.what_metrics"));
    if (section === "stats") {
      if (s) h += t12HTML(s) + lpHTML(s) +
        '<h3 class="gm-lbl">' + esc(t("games.by_numbers")) + '</h3><div class="gm-metrics">' + playNumbers(s).map((r) => metricHTML(r, id)).join("") + "</div>";
      return h + "</div>";
    }
    const T = turnsReq(id);
    if (s) h += '<h3 class="gm-lbl">' + esc(t("games.how_ended")) + '</h3><p class="gm-end">' + esc(terminationText(s, startLp(s, T.summary))) + "</p>";
    const K = keyReq(id);
    h += '<h3 class="gm-lbl">' + esc(t("games.key_turns")) + "</h3>";
    if (K.pending) h += waitHTML(t("games.reading_key_turns"));
    else if (K.error) h += anFail(K, "k:" + id, t("games.what_key_turns"));
    else {
      const hits = K.summary.hits || [];
      h += keyTurnsHTML({...K.summary, hits: allKeyTurns ? hits : hits.slice(0, 3)}, id);
      if (hits.length > 3) h += '<button class="ak-btn gm-step" data-act="games:ankeys" aria-expanded="' + allKeyTurns + '">' +
        esc(t(allKeyTurns ? "games.fewer_key_turns" : "games.all_key_turns")) + "</button>";
    }
    if (s?.t1_end_board?.last_step) h += openingBoardHTML(id);
    return h + "</div>";
  }
  // The page's words as plain text (the same strings on screen), for Export > Analysis as text.
  function analysisText(id) {
    id = id || (st.analysis && st.analysis.id);
    const M = st.am.get("m:" + id), K = st.am.get("k:" + id), T = st.am.get("t:" + id);
    const L = [];
    L.push(t("games.txt.title", {id}), "");
    if (!M || !M.summary) return L.concat([t("games.txt.loading")]).join("\n");
    const s = M.summary;
    L.push(t("games.how_ended"), terminationText(s, startLp(s, T && T.summary)), "");
    L.push(t("games.key_turns"), t("games.txt.key_turns_note"));
    for (const hit of ((K && K.summary && K.summary.hits) || [])) {
      if (!hit || typeof hit !== "object") continue;
      L.push(t("games.txt.key_turn", {turn: hit.turn, what: KEY_WORDS[hit.criterion] || hit.note || t("games.txt.key_turn_fallback")}));
    }
    L.push("");
    const m = s.metrics || {};
    const seat = s.seat != null ? s.seat : 0;
    const who = (x) => t(x === seat ? "games.you" : "games.the_opponent");
    const t1 = m.t1_length || {}, plays = m.t1_plays || {}, t2 = m.t2_interaction || {};
    L.push(t("games.turn_1_2"));
    if (!((t1.decisions && t1.decisions.refused) || (plays.plays && plays.plays.refused))) {
      const n = t1.decisions && t1.decisions.count != null ? t1.decisions.count : null;
      const pl = plays.plays && plays.plays.plays != null ? plays.plays.plays : null;
      L.push(t("games.txt.turn_1", {who: who(t1.turn_player), decisions: n != null ? t("games.txt.count_decisions", {n}) : "",
        plays: pl != null ? t("games.txt.count_plays", {n: pl}) : ""}));
    }
    if (t2.t2 && !t2.t2.refused) {
      L.push(t("games.txt.turn_2", {who: who(t1.turn_player), used: t2.t2.used || 0, windows: t2.t2.windows || 0}));
    }
    L.push("");
    const lp = (s.lp_lost_own_turn && s.lp_lost_own_turn.by_seat && s.lp_lost_own_turn.by_seat[seat]) || [];
    L.push(t("games.lp_lost_head"));
    if (!lp.length) L.push(t("games.none"));
    for (const r of lp) {
      L.push(t("games.lp_row", {turn: r.turn, lost: r.lost}));
      for (const l of r.losses || []) {
        L.push(t("games.txt.loss", {amount: l.amount, before: l.before, after: l.after,
          source: (l.source && l.source.name) || l.text || t("games.no_source")}));
      }
    }
    L.push("");
    L.push(t("games.by_numbers"));
    for (const r of playNumbers(s)) L.push("- " + (r.refused ? r.label + (r.action ? " (" + r.action + ")" : "") : r.label + ": " + r.value + (r.detail ? " (" + r.detail + ")" : "")));
    L.push("");
    L.push(t("games.sec_review"));
    const R = st.reviews.get(id);
    const rv = R && (R.decisions ? R : R.data && R.data.decisions ? R.data : null);
    if (!R) {
      L.push(t("games.no_review"));
    } else if (R.error) {
      L.push(t("games.review_failed", {detail: asText(R.error)}));
    } else if (!rv) {
      L.push(t("games.txt.review_unfinished"));
    } else {
      if (typeof rv.winchance_kept === "number") L.push(t("games.txt.kept", {n: rv.winchance_kept}));
      const counts = rv.counts || {};
      L.push(MARK_ORDER.map((k) => markWord(k) + " " + markCount(counts, k)).join(" · "));
      if (rv.auto_flags === false) L.push(t("games.txt.auto_note"));
      for (const d of rv.decisions || []) {
        const lost = typeof d.win_pts_lost === "number"
          ? t("games.txt.lost_pp", {pp: (d.win_pts_lost > 0 ? "+" : "") + d.win_pts_lost}) : "";
        L.push(t("games.txt.decision", {turn: d.turn, mark: markWord(d.mark), lost,
          you: fieldText(d.your, "label") || "?", best: fieldText(d.agent, "label") || "?",
          choice: d.choice != null ? t("games.txt.choice", {n: d.choice}) : ""}));
      }
    }
    L.push("");
    L.push(t("games.txt.turn_by_turn"));
    for (const turnRow of analysisTurns(id, T || {})) {
      L.push(t("games.txt.turn_head", {turn: turnRow.turn, who: t(turnRow.turn_player === seat ? "games.txt.who_you" : "games.txt.who_opponent")}));
      // A turn opened on the page carries every row; one never opened keeps the summary's rows.
      const TL = st.am.get("t:" + id + ":" + turnRow.turn);
      const lines = TL && TL.summary
        ? (((TL.summary.turns || []).find((x) => x && x.turn === turnRow.turn) || turnRow).lines || []) : (turnRow.lines || []);
      for (const l of lines) if (l && typeof l === "object") L.push("  " + fieldText(l, "text"));
      const D = st.am.get("d:" + id + ":" + turnRow.turn);
      const rows = (D && D.summary && D.summary.rows) || [];
      for (const r of rows) {
        if (!r || typeof r !== "object") continue;
        const picks = new Set(Array.isArray(r.pick) ? r.pick : [r.pick]);
        L.push(t("games.txt.decision_head", {k: r.k, window: r.window || t("games.decision_word")}));
        (r.options || []).forEach((o, i) => {
          const hidden = o.hidden === true || (!o.code && !o.name);
          L.push(t(picks.has(i) ? "games.txt.option_picked" : "games.txt.option",
            {name: hidden ? t("render.card.face_down") : (o.name || "#" + o.code), seen: seenWord(o.seen)}));
        });
      }
    }
    return L.join("\n");
  }
  // Every turn of the page, read whole with the page's own per-turn reads (one implementation), before Export builds
  // its text: the first 20 turns come with the summary, the rest in further ranges. A read
  // that fails stops the export with its message and an action; a partial text is never offered as the whole.
  async function readAnalysis(id, progress) {
    const M = await anWait("m:" + id, metricsReq(id));
    if (!M || M.error) throw new Error(asText(M && M.error) || t("games.err_no_metrics"));
    const K = await anWait("k:" + id, keyReq(id));
    if (!K || K.error) throw new Error(asText(K && K.error) || t("games.err_no_key_turns"));
    const Tsp = await anWait("t:" + id, turnsReq(id));
    if (!Tsp || Tsp.error) throw new Error(asText(Tsp && Tsp.error) || t("games.err_no_turns"));
    for (let guard = 0; guard < 100; guard++) {
      const turns = analysisTurns(id, Tsp);
      const more = turnsMore(id, Tsp);
      const n = more ? (+(/^\.\.\. (\d+) more/.exec(more) || [])[1] || 0) : 0;
      if (!n) break;
      const from = (turns.length ? turns[turns.length - 1].turn : 0) + 1;
      progress(t("games.reading_rest"), 0, turns.length + n);
      const R = await anWait("r:" + id + ":" + from, turnsRangeReq(id, from, from + n - 1));
      if (!R || R.error) throw new Error(asText(R && R.error) || t("games.err_no_rest"));
    }
    const turns = analysisTurns(id, Tsp);
    const total = turns.length;
    for (let i = 0; i < total; i++) {
      const turn = turns[i];
      progress(t("games.reading_turn_of", {turn: turn.turn, total}), i, total);
      const TL = await anWait("t:" + id + ":" + turn.turn, turnEventsReq(id, turn));
      if (!TL || TL.error) throw new Error(asText(TL && TL.error) || t("games.err_turn", {turn: turn.turn}));
      const D = await anWait("d:" + id + ":" + turn.turn, decisionsReq(id, turn.turn, turn.decision_count));
      if (D && D.error && !noTurnError(D.error)) throw new Error(asText(D.error));
    }
    progress(t("games.building_text"), total, total);
    return analysisText(id);
  }
  // Export > Analysis as text: open the sheet with its progress, then read every turn before the text is built.
  function startAnalysisExport(id) {
    xp.open({ids: [id], analysis: true, text: null, what: "analysis"});
    // A read that failed on the page is tried again here (the sheet's Try again comes back through this function).
    for (const [k, v] of [...st.am]) if (v && v.error) st.am.delete(k);
    const T = st.am.get("t:" + id);
    const known = T && T.summary ? analysisTurns(id, T).length : 0;
    xp.reading(known ? t("games.reading_turn_1_of", {total: known}) : t("games.reading_analysis"), 0, known);
    readAnalysis(id, (step, done, total) => xp.reading(step, done, total))
      .then((text) => xp.setText(text))
      .catch((e) => xp.readFailed(String((e && e.message) || e)));
  }

  // ---- a decision -----------------------------------------------------------------------------------------------
  function decisionHTML() {
    const p = pageOf(st.game);
    if (!p.id) return gameHTMLPage();
    const ds = p.decisions || [];
    const n = st.decision;
    const d = ds[n - 1];
    if (!d) { st.decision = null; return gameHTMLPage(); }
    let h = headHTML(t("games.decision_n", {n}), t("games.decision_sub", {turn: d.turn, phase: phaseName(d.phase), decks: vs(p)}), "backgame");
    if (d.text) h += '<p class="gm-q">' + esc(d.text) + "</p>";
    const fk = FKEY + "d:" + p.id + ":" + n;
    const fr = frames(fk, {record: p.id, decision: n});
    const fromCheck = marks(p).get(n);
    const bv = fromCheck ? fromCheck.view : data(st.bots, p.id + ":" + n, "bot", {record: p.id, decision: n});
    const acts = '<button class="ak-btn" data-act="games:askwhy">' + esc(t("games.ask_why")) + "</button>";
    if (bv.pending) h += waitHTML(t("games.bot_looking"));
    else if (bv.error) h += errHTML(bv.error, "reloadbot", t("games.what_bot_view"));
    else h += botHTML({key: "gb:" + p.id + ":" + n, r: bv}, fr.pending ? null : fr, {}, null, {ns: "games", acts, key: fk});
    h += '<h3 class="gm-lbl">' + esc(t("games.all_options")) + '</h3><div class="gm-opts">';
    for (const o of d.options || []) {
      const you = o.index === d.picked_index;
      h += '<div class="gm-opt' + (you ? " you" : "") + '"><span class="gm-th' + (o.code ? "" : " none") + '">' + (o.code ? miniCard(o.code, o.label) : CH) + "</span><span>" + esc(o.label) +
        "</span>" + (you ? '<span class="ab-tag ab-you">' + esc(t("games.decision.your_pick")) + "</span>" : "<span></span>") + "</div>";
    }
    h += "</div>";
    h += '<div class="gm-acts gm-nav">' + (n > 1
      ? '<button class="ak-btn" data-act="games:decision" data-n="' + (n - 1) + '">' + esc(t("games.prev_decision", {n: n - 1})) + "</button>"
      : "<span></span>") +
      (n < ds.length ? '<button class="ak-btn" data-act="games:decision" data-n="' + (n + 1) + '">' + esc(t("games.next_decision", {n: n + 1})) + "</button>" : "") + "</div>";
    return h;
  }

  // ---- actions --------------------------------------------------------------------------------------------------
  function act(kind, el) {
    const a = kind.slice(KEY.length);
    const attr = (k) => el && el.getAttribute(k);
    if (a.startsWith("xp")) { exportAct(a, el); ctx.render(); return; }
    // Escape and back on Watch: the export sheet over it first.
    if (a === "wclose") { if (!xp.close()) wv.close(); ctx.render(); return; }
    if (a === "watch" || a === "watchat") {
      const id = attr("data-id") || st.game;
      // A Review row carries the decision's `choice`; an old cache without it falls back to the turn.
      const at = a === "watchat"
        ? (attr("data-choice") != null && attr("data-choice") !== "" ? {choice: +attr("data-choice")}
          : {turn: +attr("data-turn") || 1})
        : {turn: +attr("data-turn") || 1};
      wv.open(id, at, watchOptions(id));
      ctx.render();
      return;
    }
    // An analysis step id's k: Watch asks the server (analysis step_choice) which frame opens there.
    if (a === "watstep") {
      const id = attr("data-id") || st.game;
      wv.open(id, {k: +attr("data-k")}, watchOptions(id));
      ctx.render();
      return;
    }
    if (a === "still") { retryStill(attr("data-key")); ctx.render(); return; }
    if (a === "filter") { st.filter = attr("data-f") || "all"; st.limit = PAGE; seq += 1; st.sel.clear(); st.selAll = false; }
    else if (a === "more") st.limit += PAGE;
    else if (a === "reload") st.list.delete(st.filter + ":" + st.limit + ":" + st.q);
    else if (a === "select" || a === "hold") {
      // A new Select session: an open review from the last one is dismissed.
      flow.close();
      seq += 1;
      st.selecting = true; st.sel.clear(); st.selAll = false; st.flowReport = null;
      if (a === "hold") st.sel.add(attr("data-id"));
    } else if (a === "selcancel") { flow.close(); seq += 1; st.selecting = false; st.sel.clear(); st.selAll = false; }
    else if (a === "tick") {
      const id = attr("data-id");
      if (st.selAll) {
        // All N is the whole filter, expanded server-side at preview time. Untick one row: switch to an explicit
        // set from the visible page without that game.
        st.selAll = false;
        const L = st.list.get(st.filter + ":" + st.limit + ":" + st.q);
        st.sel = new Set(((L && L.games) || []).map((g) => g.id));
        st.sel.delete(id);
      } else if (st.sel.has(id)) st.sel.delete(id); else st.sel.add(id);
    } else if (a === "selall") { st.selAll = true; st.sel.clear(); }
    else if (a === "selnone") { st.sel.clear(); st.selAll = false; }
    else if (a === "star") {
      const chosen = [...st.sel].map((id) => gameById(id)).filter(Boolean);
      const allStarred = chosen.length > 0 && chosen.every((g) => g.starred);
      keep([...st.sel], !allStarred);
    }
    else if (a === "delask") {
      st.flowReport = null;
      // R7-06: Select all sends the filter, never the ids; the server expands it within the preview bounds.
      if (st.selAll) flow.start("delete", {kind: "games", filter: st.filter, q: st.q});
      else flow.start("delete", {kind: "games", ids: [...st.sel]});
    }
    else if (a === "confirm") flow.confirm();
    else if (a === "close") flow.close();
    else if (a === "retry") flow.retry();
    else if (a === "samples") {
      st.hideSamples = !st.hideSamples;
      try { localStorage.setItem(SAMPLES_KEY, st.hideSamples ? "hide" : "show"); } catch (e) { /* ignore */ }
    } else if (a === "open") {
      st.game = attr("data-id");
      st.turn = null;
      st.decision = null;
      st.analysis = null;
    } else if (a === "analysis") {
      // From the game page's tile, or a chat block's "Open the analysis": app.js's ctx.openAnalysis moves to Games
      // through the same navigation its tabs use; a test (no app) only opens the page here.
      const id = attr("data-id") || st.game;
      if (!id) return;
      openAnalysisAt(id);
      if (ctx.openAnalysis) ctx.openAnalysis(id);
    } else if (a === "backan") { st.analysis = null; }
    else if (a === "ansection") { st.analysis.section = attr("data-view"); }
    else if (a === "anboard") { st.analysis.board = !st.analysis.board; }
    else if (a === "ankeys") { st.analysis.allKeyTurns = !st.analysis.allKeyTurns; }
    else if (a === "anview") {
      st.analysis.view = attr("data-view");
      resetAnalysisPage();
    } else if (a === "anpage") {
      const page = st.analysis.page + +attr("data-dir");
      resetAnalysisPage();
      st.analysis.page = page;
    } else if (a === "anchoice") {
      const k = +attr("data-step");
      st.analysis.choice = st.analysis.choice === k ? null : k;
      st.analysis.optionPage = 0;
    } else if (a === "anoptpage") { st.analysis.optionPage += +attr("data-dir"); }
    else if (a === "anretry") { st.am.delete(attr("data-sub")); }
    else if (a === "tsel") {
      const t = +attr("data-turn");
      st.analysis.tsel = st.analysis.tsel === t ? null : t;
      st.analysis.topen = st.analysis.tsel;
    } else if (a === "topen") {
      const t = +attr("data-turn");
      st.analysis.topen = st.analysis.topen === t ? null : t;
      st.analysis.tsel = st.analysis.topen;
    } else if (a === "traw") { st.analysis.raw = !st.analysis.raw; }
    else if (a === "treview") {
      const id = attr("data-id") || st.analysis.id;
      st.reviews.delete(id);
      reviewReq(id);
    } else if (a === "treread") {
      const id = attr("data-id") || st.analysis.id;
      st.reviews.delete(id);
      reviewCachedReq(id);
    } else if (a === "tcard") { if (ctx.openCard) ctx.openCard(+attr("data-code")); return; }
    else if (a === "tmark") {
      // A mark opens Watch at its decision with the decision panel; Previous/Next mark walk the game's marks.
      const id = attr("data-id") || st.analysis.id;
      const R = st.reviews.get(id);
      const marks = ((R && R.decisions) || []).filter(marked);
      const e = ((R && R.decisions) || [])[+attr("data-mi")];
      const mi = marks.indexOf(e);
      if (mi < 0 || e.choice == null) return;
      wv.open(id, {choice: e.choice, marks, mi}, watchOptions(id));
      ctx.render();
      return;
    } else if (a === "txport") {
      const p = pageOf(st.analysis.id);
      if (!p.id) return;
      xp.open({ids: [p.id], game: p, turn: +attr("data-turn"), play: null, what: "turn"});
      focusSoon(".gx h2");
      return;
    }
    else if (a === "reviewretry") { st.reviews.delete(attr("data-id") || (st.analysis && st.analysis.id)); }
    else if (a === "reviewfilter") { st.analysis.reviewFilter = attr("data-filter") || "all"; }
    else if (a === "reviewcancel") {
      const id = attr("data-id") || (st.analysis && st.analysis.id);
      if (!id) return;
      const cur = st.reviews.get(id) || {};
      st.reviews.set(id, Object.assign({}, cur, {canceling: true}));
      // The server matches the running job by the key, so Cancel carries the review's own key.
      ctx.send({t: "ask_data", key: KEY + "review:" + id, what: "review_cancel", args: {record: id}});
    }
    else if (a === "back") { st.game = null; st.decision = null; st.analysis = null; }
    else if (a === "backgame") st.decision = null;
    else if (a === "minor") st.minor = !st.minor;
    else if (a === "reloadgame") st.pages.delete(st.game);
    else if (a === "reloadbot") st.bots.delete(st.game + ":" + st.decision);
    else if (a === "turn") {
      const t = +attr("data-turn");
      st.turn = st.turn === t ? null : t;
      const fk = FKEY + "t:" + st.game + ":" + t;
      const fr = st.frames.get(fk);
      if (st.turn != null && !reduced() && !(fr && fr.error)) {
        // The turn plays as soon as it opens; its frames may still be on their way (any number of plays until then).
        ui(fk).i = 0;
        if (seqAct(st.ui, fk, fr && fr.frames ? fr.frames.length : Infinity, "play")) playTimer();
      }
    } else if (a === "decision") st.decision = +attr("data-n");
    else if (a === "check") {
      st.checks.set(st.game, {progress: {done: 0, total: (pageOf(st.game).decisions || []).length}});
      ctx.send({t: "ask_data", key: KEY + "check:" + st.game, what: "check", args: {record: st.game}});
    } else if (a === "play") { ctx.play(); return; }
    else if (a === "askstats") { ctx.ask(t("games.ask_stats_question")); return; }
    else if (a === "askgame" || a === "askwhy") {
      const game = {kind: "game", id: st.game, label: vs(pageOf(st.game))};
      const question = a === "askgame" ? t("games.ask_game_question") : t("games.ask_why_question", {n: st.decision});
      ctx.ask(question, game);
      return;
    }
    else if (a === "seq" || a === "frames") {
      const key = attr("data-key");
      if (a === "frames") st.frames.delete(key);
      else {
        ui(key);
        const fr = st.frames.get(key);
        if (seqAct(st.ui, key, fr && fr.frames ? fr.frames.length : 0, attr("data-do"))) playTimer();
      }
    }
    ctx.render();
  }

  // Export (export.js): from the game's header (the whole game), the open turn's sequence (that turn, or the play on
  // screen) or Select mode (the ticked games).
  function exportAct(a, el) {
    if (a === "xpsel") { if (st.sel.size) xp.open({ids: [...st.sel]}); focusSoon(".gx h2"); return; }
    if (a === "xpanalysis") {
      if (!st.analysis) return;
      startAnalysisExport(st.analysis.id);
      focusSoon(".gx h2");
      return;
    }
    if (a === "xpgame" || a === "xpturn") {
      const p = pageOf(st.game);
      if (!p.id) return;
      let play = null;
      if (st.turn != null) {
        const fk = FKEY + "t:" + p.id + ":" + st.turn;
        const fr = st.frames.get(fk);
        const u = ui(fk);
        const f = fr && fr.frames && fr.frames[u.i];
        if (f && f.choice != null) { play = {k: u.i, n: fr.frames.length, choice: f.choice, text: f.text}; u.playing = false; }
      }
      xp.open({ids: [p.id], game: p, turn: st.turn, play, what: a === "xpturn" ? "turn" : "game"});
      focusSoon(".gx h2");
      return;
    }
    xp.act(a, el);
  }

  // After the next render, focus moves into the dialog or back to the control that opened it (WCAG 2.4.3).
  function focusSoon(sel) {
    if (typeof document === "undefined") return;
    setTimeout(() => { const el = document.querySelector('[data-feature="games"] ' + sel); if (el) el.focus(); }, 0);
  }

  return {
    onMessage,
    act,
    chooseAnalysisTurn(turn) {
      if (!st.analysis) return;
      st.analysis.turn = +turn;
      resetAnalysisPage();
      ctx.render();
    },
    // The search box (app.js routes its input events here): applied after a short pause, from the first page.
    search(v) {
      st.qInput = v;
      clearTimeout(qTimer);
      qTimer = setTimeout(() => {
        const q = v.trim();
        if (q === st.q) return;
        st.q = q;
        st.limit = PAGE;
        ctx.render();
      }, SEARCH_MS);
    },
    // The tab opened, or the socket came back: anything asked on the old socket is asked again.
    enter() {
      xp.enter();
      wv.enter();
      for (const m of [st.list, st.pages, st.bots, st.frames]) for (const [k, v] of m) if (v && v.pending) m.delete(k);
      for (const [k, v] of st.am) if (v && v.pending) {
        st.am.delete(k);
        // A read Export is waiting on cannot arrive on the new socket: it fails with an action, never hangs.
        settleWaiters(k, {error: t("games.err_connection_analysis")});
      }
      st.list.clear();   // new games may have been saved since
      for (const [k, v] of st.checks) if (v && v.progress) st.checks.delete(k);
      for (const [k, v] of st.reviews) if (v && (v.pending || v.progress || v.canceling)) st.reviews.delete(k);
      // A review asked on the old socket is lost (its preview id no longer exists after a restart).
      flow.close();
      st.sel.clear();
      st.selAll = false;
      st.selecting = false;
      seq += 1;
    },
    // One-shot prefetch on the first lobby of a connection: the default list, only when it is not already held or
    // in flight (data() dedupes by key), so a list being viewed is never cleared.
    prefetch() {
      if (!st.list.has(st.filter + ":" + st.limit + ":" + st.q)) listNow();
    },
    panelHTML() {
      const page = st.game == null ? "" : st.analysis ? analysisHTML() : st.decision ? decisionHTML() : gameHTMLPage();
      // Wide screens show the list beside the open game (docs/plans/responsive.md §4); narrow ones one at a time.
      if (page && TWO.matches) {
        return '<div data-feature="games" class="gm two"><div class="gm-pane gm-plist">' + listHTML() + '</div><div class="gm-pane gm-ppage">' + page +
          "</div>" + (wv.isOpen ? "" : xp.html()) + flow.html(null, "games") + "</div>";
      }
      return '<div data-feature="games" class="gm">' + (page || listHTML()) + (wv.isOpen ? "" : xp.html()) + flow.html(null, "games") + "</div>";
    },
    // Watch over any tab (the chat's stills open it too): opened by app.js for Ask, repainted on every render.
    watch(id, at) { wv.open(id, at, watchOptions(id)); },
    get watching() { return wv.isOpen; },
    paintWatch() {
      if (!wv.isOpen || typeof document === "undefined") return;
      const host = document.querySelector("#watch .w-sheet");
      if (host) morph(host, '<div data-feature="games" class="gm">' + xp.html() + "</div>");
    },
    // Android back: the export sheet, Watch, the delete review, a decision, then the game.
    back() {
      if (xp.close()) return true;
      if (wv.close()) return true;
      if (flow.state.open && flow.close()) return true;
      if (st.selecting) { st.selecting = false; st.sel.clear(); st.selAll = false; return true; }
      if (st.analysis) { st.analysis = null; return true; }
      if (st.decision) { st.decision = null; return true; }
      if (st.game != null) { st.game = null; return true; }
      return false;
    },
    // Another screen deleted games (Storage) or a save arrived: ask for the list again.
    refresh() {
      st.list.clear();
      st.flowReport = null;
    },
  };
}
