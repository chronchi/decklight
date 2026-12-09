// Games (Play > Games; mocks docs/ui/mocks/ask/mocks.html games, games-empty, game, game-decision, approved 2026-11-15):
// the user's saved games, their stats, each game's turns and the bot's view of every decision, without asking (user
// 2026-11-15: "whatever the llm has access to the user should also have access without having to ask"). The data
// comes from the server's ask_data (rust/crates/decklight-server/src/ask/games.rs: the same reads as the replay, bot_view and
// my_stats tools) and ask_frames (the boards); the blocks are the chat's (../ask/blocks.js) under `games:` actions.
import {esc} from "../../render/card.js";
import {reviewPanelHTML, MARK_META} from "../../render/stats.js";
import {gameHTML, seqHTML, stepSeqs, seqAct, botHTML, grade, miniCard, phaseName, keyTurnsHTML, terminationText, playNumbers, cardRowHTML, stillHTML, decisionOptionName, KEY_WORDS} from "../ask/blocks.js";
import {logHTML} from "../../render/log.js";
import {retryStill} from "../../lib/stills.js";
import {exportSheet, SHARE} from "./export.js";
import {watchView} from "./watch.js";
import {morph} from "../../render/morph.js";

const FILTERS = [["all", "All"], ["bot", "Bot"], ["people", "People"], ["practice", "Practice"]];
const PAGE = 30;
// The most rows the analysis tools return for one list (analysis.rs MAX_ROWS): the page asks for a turn's own
// count so a long turn is shown whole, never above this.
const MAX_ROWS = 2000;
const ANALYSIS_PAGE = 12;
const ANALYSIS_SECTIONS = [["overview", "Overview"], ["turns", "Turns"], ["stats", "Stats"], ["review", "Review"]];
// Zone and position choices: listed under a turn only on request (or when the check marked them).
const MINOR = new Set(["place", "position"]);
const STEP_MS = 1600;
const SAMPLES_KEY = "ygo-games-samples";
const KEY = "games:";      // ask_data keys
const FKEY = "games|";     // ask_frames keys (the Ask tab keeps its own)
const ICO = (d) => '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
const TRASH = ICO('<path d="M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12"/>'), TICK = ICO('<path d="m6 12.5 4 4 8-9"/>');
const SEARCH_MS = 250;
const PLAYI = ICO('<path d="M8 5.5v13l10-6.5z"/>'), CHECKI = ICO('<circle cx="11" cy="11" r="6"/><path d="m15.5 15.5 4 4M8.5 11l2 2 3.5-4"/>');
const ASKI = ICO('<path d="M5 6h14v9H10l-4 3.5V15H5z"/>');
const ANALYSI = ICO('<path d="M4 19V5M4 19h16M8 16v-5M12 16V8M16 16v-3"/>');const BACK = ICO('<path d="m14.5 6-6 6 6 6"/>'), CH = ICO('<path d="m9.5 6 6 6-6 6"/>'), CD = ICO('<path d="m6 9.5 6 6 6-6"/>');

function ago(when) {
  const t = Date.parse(when);
  if (!isFinite(t)) return "";
  const s = (Date.now() - t) / 1000;
  if (s < 90) return "just now";
  if (s < 3600) return Math.round(s / 60) + " min ago";
  if (s < 86400) return Math.round(s / 3600) + " h ago";
  if (s < 172800) return "yesterday";
  return new Date(t).toLocaleDateString(undefined, {month: "short", day: "numeric"});
}
const went = (w) => (w === "first" ? "went 1st" : w === "second" ? "went 2nd" : "");
const vs = (g) => (g.your_deck || "Your deck") + " vs " + (g.opponent_deck || "opponent");
const kindWord = (g) => (g.kind === "practice" ? "Practice" : g.kind === "puzzle" ? "Puzzle" : "Duel");
const oppWord = (g) => (g.opponent === "remote" ? "Multiplayer" : "Bot");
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
    confirm: false,      // the "Delete N games?" dialog is open
    del: null,           // {pending} | {error} | {deleted} for the last delete; {pending} | {error} for Select all
    all: null,
  };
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
    if (!st.analysis) return {error: "the analysis page is closed"};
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
    if (!st.analysis) return {error: "the analysis page is closed"};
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
    if (!st.analysis) return {error: "the analysis page is closed"};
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
    if (!st.analysis) return {error: "the analysis page is closed"};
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
    if (what === "ids" || what === "delete") { onSelectReply(what, mkey, m); ctx.render(); return true; }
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
      else if (m.error === "stopped") st.reviews.set(mkey, {stopped: true});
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

  // Replies to Select all (ids) and Delete; only the latest request of each counts.
  function onSelectReply(what, mkey, m) {
    if (mkey !== String(seq)) return;
    if (what === "ids") {
      if (m.error) st.all = {error: m.error};
      else { st.all = null; st.sel = new Set(m.result.ids); }
      return;
    }
    // A delete that stopped midway may have deleted some: the list is asked again and the ticks cleared.
    if (m.error) { st.del = {error: m.error}; st.confirm = false; st.sel.clear(); st.list.clear(); return; }
    for (const id of st.sel) { st.pages.delete(id); st.checks.delete(id); }
    st.del = {deleted: m.result.deleted};
    st.sel.clear();
    st.selecting = false;
    st.confirm = false;
    st.list.clear();
    focusSoon(".gm-done");
  }
  function ask(what, args) {
    seq += 1;
    ctx.send({t: "ask_data", key: KEY + what + ":" + seq, what, args});
  }

  // ---- the list -------------------------------------------------------------------------------------------------
  const errHTML = (e, act, what) => '<div class="ab-fail" role="alert">Could not load ' + what + ": " + esc(e) +
    ' <button class="ak-btn" data-act="games:' + act + '">Try again</button></div>';
  const waitHTML = (t) => '<div class="ab-wait" role="status">' + t + "</div>";

  function row(g, sample) {
    const res = sample ? ["SAMPLE", "s"] : g.result === "you won" ? ["WON", "w"] : g.result === "you lost" ? ["LOST", "l"] : ["—", "u"];
    const meta = sample ? ["Bot vs bot", g.turns + " turns", went(g.you_went)]
      : [oppWord(g), kindWord(g), g.turns + " turns", went(g.you_went), ago(g.when)];
    const tag = !sample && g.kind === "practice" && st.filter !== "practice" ? '<span class="gm-tag">PRACTICE</span>' : "";
    const label = esc((sample ? "Sample game: " : res[0] + ": ") + vs(g) + ", " + meta.filter(Boolean).join(", "));
    // Select mode: the row ticks (a toggle button) instead of opening the game.
    const on = st.selecting && st.sel.has(g.id);
    const head = st.selecting && !sample
      ? '<button class="gm-row gm-pick' + (on ? " sel" : "") + '" data-act="games:tick" data-id="' + esc(g.id) + '" aria-pressed="' + on + '" aria-label="' + label + '">' +
        '<span class="gm-cb" aria-hidden="true">' + (on ? TICK : "") + "</span>"
      : '<button class="gm-row' + (String(g.id) === String(st.game) ? " cur" : "") + '" data-act="games:open"' + (sample ? "" : ' data-hold="games:hold"') +
        ' data-id="' + esc(g.id) + '" aria-label="' + label + '"' + (String(g.id) === String(st.game) ? ' aria-current="true"' : "") + ">";
    return head + '<span class="gm-res gm-' + res[1] + '" aria-hidden="true">' + res[0] + '</span><span class="gm-tx"><span class="gm-ti">' + esc(vs(g)) + tag +
      '</span><span class="gm-mi">' + esc(meta.filter(Boolean).join(" · ")) + "</span></span>" + lpMini(g.lp) + "</button>";
  }
  function statRow(label, t, odds) {
    const pct = t.win_rate == null ? 0 : t.win_rate;
    return '<div class="gm-sr"><span>' + esc(label) + '</span><span class="gm-n">' + t.wins + "–" + t.losses + '</span><span class="gm-bar" role="img" aria-label="' +
      (t.win_rate == null ? "no decided games" : pct + "% won") + '"><i style="width:' + pct + '%"></i></span></div>';
  }
  function statsHTML(s) {
    const t = s.total || {};
    const kind = st.filter === "practice" ? "practice games" : "practice and samples not counted";
    let h = '<div class="gm-stat"><div class="gm-big"><b>' + (t.wins || 0) + "–" + (t.losses || 0) + "</b><span>" +
      esc([t.win_rate != null ? t.win_rate + "% won" : "", "last " + s.days + " days", kind].filter(Boolean).join(" · ")) + "</span></div>";
    const group = (title, rows, name) => {
      const r = (rows || []).filter((x) => x.games > 0).sort((a, b) => b.games - a.games).slice(0, 5);
      if (!r.length) return "";
      return '<div class="gm-sub">' + title + "</div>" + r.map((x) => statRow(name(x.key), x)).join("");
    };
    h += group("Turn order", s.first, (k) => (k === "first" ? "Going first" : k === "second" ? "Going second" : "Not known"));
    h += group("Your decks", s.deck, (k) => k);
    h += group("Opponents", s.opponent_deck, (k) => k);
    return h + "</div>";
  }
  function samplesHTML(samples) {
    if (!samples || !samples.length) return "";
    if (st.hideSamples) return '<button class="ak-link gm-show" data-act="games:samples">Show the sample games</button>';
    return '<h3 class="gm-lbl">Sample games</h3><p class="gm-note">Example games that come with the app, so you can try the replay and the bot\'s view. They never count in your stats.</p>' +
      samples.map((g) => row(g, true)).join("") + '<button class="ak-btn gm-hide" data-act="games:samples">Hide sample games</button>';
  }
  // The search box and Select (mock games-search), or the selection bar in Select mode (mock games-select).
  function toolsHTML(L) {
    if (st.selecting) {
      const n = st.sel.size, total = L && L.total || 0;
      const allBtn = st.all && st.all.pending ? '<button class="ak-btn" disabled>Selecting…</button>'
        : n < total ? '<button class="ak-btn" data-act="games:selall">Select all ' + total + "</button>"
        : '<button class="ak-btn" data-act="games:selnone">Clear</button>';
      return '<div class="gm-selbar"><button class="ak-ibtn" data-act="games:selcancel" aria-label="Stop selecting">' + ICO('<path d="M7 7l10 10M17 7 7 17"/>') +
        '</button><span class="gm-selt" role="status">' + n + " selected</span>" + allBtn + "</div>" +
        (st.all && st.all.error ? '<div class="ab-fail" role="alert">Could not select all: ' + esc(st.all.error) + "</div>" : "");
    }
    return '<div class="gm-tools"><label class="gm-search"><span class="gm-sico" aria-hidden="true">' + ICO('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>') +
      '</span><input id="gsearch" type="search" autocomplete="off" spellcheck="false" enterkeyhint="search" placeholder="Search by deck or opponent" aria-label="Search your games by deck or opponent" value="' +
      esc(st.qInput) + '"></label></div>';
  }
  // Select sits on the "Your games" row, next to what it acts on (user 2026-11-15); a long press on a row also starts it.
  const selectBtn = (L) => (!st.selecting && L.games.length ? '<button class="ak-btn gm-selb" data-act="games:select">Select</button>' : "");
  function deleteHTML() {
    if (!st.selecting) return "";
    const n = st.sel.size;
    const word = n === 1 ? "1 game" : n + " games";
    let h = '<div class="gm-delbar"><button class="ak-btn" data-act="games:xpsel" aria-label="Export ' + word + '"' + (n ? "" : " disabled") + ">" + SHARE + " Export " + n + "</button>" +
      '<button class="ak-btn gm-dz" data-act="games:delask" aria-label="Delete ' + word + '"' + (n ? "" : " disabled") + ">" + TRASH + " Delete " + n + "</button></div>";
    if (st.confirm && n) {
      const busy = st.del && st.del.pending;
      h += '<div class="gm-scrim" data-act="games:delno"></div><div class="gm-dlg" role="alertdialog" aria-modal="true" aria-labelledby="gmdlgt" aria-describedby="gmdlgd" data-close="games:delno">' +
        '<h2 id="gmdlgt">Delete ' + word + "?</h2>" +
        '<p id="gmdlgd" class="gm-note">' + (n === 1 ? "It leaves" : "They leave") + " the list and stop counting in your stats, and Ask can no longer open " + (n === 1 ? "it" : "them") +
        ". The files move to a trash folder in the app's data on this device; they are not sent anywhere.</p>" +
        '<div class="gm-acts"><button class="ak-btn gm-dz" data-act="games:delyes"' + (busy ? " disabled" : "") + ">" + (busy ? "Deleting…" : "Delete") +
        '</button><button class="ak-btn" data-act="games:delno">Cancel</button></div></div>';
    }
    return h;
  }
  function listHTML() {
    const L = listNow();
    const ready = !L.pending && !L.error;
    let h = toolsHTML(ready ? L : null);
    if (!st.selecting) {
      h += '<div class="gm-chips" role="group" aria-label="Which games">' + FILTERS.map(([k, l]) =>
        '<button data-act="games:filter" data-f="' + k + '" aria-pressed="' + (st.filter === k) + '"' + (st.filter === k ? ' class="sel"' : "") + ">" + l + "</button>").join("") + "</div>";
    }
    if (st.del && st.del.deleted != null && !st.selecting) {
      h += '<p class="gm-note gm-done" role="status" tabindex="-1">Deleted ' + (st.del.deleted === 1 ? "1 game" : st.del.deleted + " games") + ".</p>";
    }
    if (st.del && st.del.error) {
      h += '<div class="ab-fail" role="alert">The delete stopped: ' + esc(st.del.error) + ". The list below is up to date: tick what is left and try again.</div>";
    }
    if (L.pending) return h + waitHTML("Loading your games…");
    if (L.error) return h + errHTML(L.error, "reload", "your games");
    // A search lists the matches only: no stat card, no samples.
    if (st.q) {
      h += '<div class="gm-lblrow"><p class="gm-note" role="status">' + (L.total ? (L.total === 1 ? "1 of your games matches" : L.total + " of your games match") : "None of your games match") +
        " “" + esc(st.q) + "” (your deck or the opponent's)." + "</p>" + selectBtn(L) + "</div>";
      h += L.games.map((g) => row(g, false)).join("");
      if (L.more) h += '<button class="ak-btn gm-more" data-act="games:more">Show ' + PAGE + " more</button>";
      return h + deleteHTML();
    }
    const none = !L.games.length && !(L.stats.total || {}).games;
    if (none && st.filter === "all") {
      h += '<div class="gm-stat"><div class="gm-big"><b>0–0</b><span>no games yet</span></div><p class="gm-note">Play the bot or a friend: every game is saved here with its replay, and your win rate by deck, turn order and opponent fills in.</p>' +
        '<div class="gm-acts"><button class="ak-btn pri" data-act="games:play">Play the bot</button></div></div>';
      return h + samplesHTML(L.samples);
    }
    h += statsHTML(L.stats);
    if ((L.stats.total || {}).games) h += '<div class="gm-acts"><button class="ak-btn" data-act="games:askstats">Ask about my stats</button></div>';
    h += '<div class="gm-lblrow"><h3 class="gm-lbl">Your games</h3>' + selectBtn(L) + "</div>";
    h += L.games.length ? L.games.map((g) => row(g, false)).join("") : '<p class="gm-note">No games here yet.</p>';
    if (L.more) h += '<button class="ak-btn gm-more" data-act="games:more">Show ' + PAGE + " more</button>";
    // Samples come with the app: they can be hidden, not deleted, so Select mode leaves them out.
    return h + (st.selecting ? "" : samplesHTML(L.samples)) + deleteHTML();
  }

  // ---- a game ---------------------------------------------------------------------------------------------------
  function headHTML(title, sub, act, extra) {
    return '<div class="gm-head"><button class="ak-ibtn" data-act="games:' + act + '" aria-label="Back">' + BACK + '</button><div class="gm-ht"><h2>' + esc(title) +
      '</h2><div class="gm-hs">' + esc(sub) + "</div></div>" + (extra || "") + "</div>";
  }
  const subOf = (p) => (p.sample ? "Sample game · bot vs bot" : [p.opponent === "remote" ? "Multiplayer" : "Bot", ago(p.when)].filter(Boolean).join(" · "));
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
    const bad = mk && grade(mk.win_pts_lost);
    const tag = bad ? '<span class="gm-mk bad">' + lostPp(mk.win_pts_lost) + " · " + bad + "</span>" : mk ? '<span class="gm-mk">OK</span>' : CH;
    return '<button class="gm-dec" data-act="games:decision" data-n="' + d.decision + '" aria-label="' +
      esc("Decision " + d.decision + ": " + (d.text || d.prompt) + ". You: " + d.you_picked + (bad ? ". " + bad + ", " + lostPp(mk.win_pts_lost) + " pp win chance lost" : "")) + '">' +
      '<span class="gm-dn" aria-hidden="true">D' + d.decision + '</span><span class="gm-tx"><span>' + esc(d.text || phaseName(d.phase)) +
      '</span><span class="gm-pk">You: ' + esc(d.you_picked) + "</span></span>" + tag + "</button>";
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
    let h = '<div class="gm-tiles">' + tile('data-act="games:watch" data-id="' + esc(p.id) + '" data-turn="1"', PLAYI, "Watch", "Watch the replay", "pri");
    if (n && p.check) h += tile("disabled", TICK, "Checked", "");
    else if (n && c && c.progress) h += tile("disabled", CHECKI, "Checking… <small>" + c.progress.done + " / " + c.progress.total + "</small>", "");
    else if (n) h += tile('data-act="games:check"', CHECKI, "Check decisions", "");
    h += tile('data-act="games:analysis" data-id="' + esc(p.id) + '"', ANALYSI, "Analysis", "Analysis: key turns, how the game ended and your play");
    h += tile('data-act="games:askgame"', ASKI, "Ask", "Ask about this game") + "</div>";
    if (c && c.error) h += '<div class="ab-fail" role="alert">The check stopped: ' + esc(c.error) + "</div>";
    if (p.check) {
      const bad = p.check.decisions.filter((m) => grade(m.win_pts_lost)).length;
      h += '<p class="gm-note" role="status">Checked: ' + (bad ? bad + " of your " + n + " decisions lost win chance (marked below)." : "none of your " + n + " decisions lost much win chance.") + "</p>";
    } else if (n && !(c && c.progress)) {
      h += '<p class="gm-note">Check decisions runs the bot\'s view on each of your ' + n + " decisions and marks the ones that lost the most win chance.</p>";
    }
    return h;
  }
  function gameHTMLPage() {
    const p = pageOf(st.game);
    if (p.pending) return headHTML("Game", "", "back") + waitHTML("Replaying the game…");
    if (p.error) return headHTML("Game", "", "back") + errHTML(p.error, "reloadgame", "this game");
    let h = headHTML(vs(p), subOf(p), "back", '<button class="ak-ibtn gm-xp" data-act="games:xpgame" aria-label="Export this game">' + SHARE + "</button>");
    const open = st.turn;
    h += gameHTML({r: p, hot: new Set(open != null ? [open] : [])}, "the open turn");
    // Watch opens the game in the play screen from turn 1 (a turn's still opens it at that play).
    h += actsHTML(p);
    const mk = marks(p);
    h += '<h3 class="gm-lbl">Turns</h3>';
    for (const t of p.log || []) {
      const ds = (p.decisions || []).filter((d) => d.turn === t.turn);
      const isOpen = open === t.turn;
      const worst = ds.map((d) => mk.get(d.decision)).filter((m) => m && grade(m.win_pts_lost)).length;
      const lp = t.lp_at_start || [];
      h += '<button class="gm-turn' + (isOpen ? " open" : "") + '" data-act="games:turn" data-turn="' + t.turn + '" aria-expanded="' + isOpen + '">' +
        '<span class="gm-tn">T' + t.turn + "</span><span>" + (t.player === "you" ? "You" : "Opponent") + ' <span class="gm-who">· ' + plays(t) + " plays" +
        (ds.length ? " · decision" + (ds.length > 1 ? "s " + ds[0].decision + "–" + ds[ds.length - 1].decision : " " + ds[0].decision) : "") +
        (worst ? " · " + worst + " marked" : "") + '</span></span><span class="gm-lp">' + lp[0] + " · " + lp[1] + " " + (isOpen ? CD : CH) + "</span></button>";
      if (isOpen) {
        const fk = FKEY + "t:" + p.id + ":" + t.turn;
        const fr = frames(fk, {record: p.id, turn: t.turn});
        h += seqHTML({kind: "seq", key: fk, id: p.id, turn: t.turn, xp: "games:xpturn", xpIcon: SHARE}, fr.pending ? null : fr, ui(fk), "games");
        const shown = st.minor ? ds : ds.filter((d) => !MINOR.has(d.prompt) || grade((mk.get(d.decision) || {}).win_pts_lost || 0));
        const hidden = ds.length - shown.length;
        if (shown.length) h += '<div class="gm-decs">' + shown.map((d) => decRow(d, mk.get(d.decision))).join("") + "</div>";
        if (hidden || st.minor) {
          h += '<button class="ak-link gm-minor" data-act="games:minor">' + (st.minor ? "Hide zone and position choices"
            : "Show " + hidden + " zone and position choice" + (hidden > 1 ? "s" : "")) + "</button>";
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
      '" aria-label="' + esc("Watch " + (what || "this step") + ", turn " + step.turn + ", step " + step.k) + '">Watch at this step</button>';
  }
  function anFail(entry, sub, what) {
    return '<div class="ab-fail" role="alert" data-sub="' + esc(sub) + '">Could not load ' + what + ": " + esc(entry.error) +
      ' <button class="ak-btn" data-act="games:anretry" data-sub="' + esc(sub) + '">Try again</button></div>';
  }
  function metricHTML(r, id) {
    if (r.refused) {
      return '<div class="ab-fail" role="alert">' + esc(r.label) + (r.action ? " <span>" + esc(r.action) + "</span>" : "") + "</div>";
    }
    return '<div class="gm-metric"><span>' + esc(r.label) + '</span><b>' + esc(r.value) + '</b><span class="gm-note">' + esc(r.detail || "") +
      "</span>" + (r.step && id ? stepLink(id, r.step, "this number") : "") + "</div>";
  }
  function seenWord(seen) {
    return seen === "hidden" ? "not known" : seen === "own" ? "your hand" : seen === "revealed" ? "shown to you" : "face up";
  }
  // A hidden option never shows a code or a name, whatever its fields say. Only one with a zone is a card ("a face-down
  // card"); a cardless action (pass, End phase, a position) is also `hidden` and keeps its plain name.
  const optionHidden = (o) => o.hidden === true || o.seen === "hidden" || (!o.code && !o.name);
  const optionName = (o) => !optionHidden(o) ? decisionOptionName(o) :
    decisionOptionName({kind: o.kind}) + (o.loc ? " · a face-down card" : "");
  function optionHTML(o, picked) {
    const hidden = optionHidden(o);
    const th = hidden ? '<span class="gm-th none" aria-hidden="true"></span>' : '<span class="gm-th">' + miniCard(o.code, o.name) + "</span>";
    const label = optionName(o);
    return '<div class="gm-opt' + (picked ? " you" : "") + '">' + th + "<span>" + esc(label) +
      '<span class="ab-tags">' + (!hidden || o.loc ? '<span class="ab-tag">' + esc(seenWord(o.seen)) + "</span>" : "") +
      (picked ? '<span class="ab-tag ab-you">YOUR PICK</span>' : "") + "</span></span>" + (picked ? TICK : "") + "</div>";
  }
  function analysisPager(total, page, action, noun) {
    if (total <= ANALYSIS_PAGE) return "";
    const start = page * ANALYSIS_PAGE;
    const button = (dir, label, disabled) => `<button class="ak-btn" data-act="games:${action}" data-dir="${dir}"
      ${disabled ? "disabled" : ""}>${label}</button>`;
    return '<div class="gm-anpager" aria-label="Pages of ' + noun + '">' + button(-1, "Previous", !page) +
      '<span aria-live="polite">' + (start + 1) + "–" + Math.min(total, start + ANALYSIS_PAGE) + " of " + total + "</span>" +
      button(1, "Next", start + ANALYSIS_PAGE >= total) + "</div>";
  }
  function decisionsHTML(id, turn, limit) {
    const sub = "d:" + id + ":" + turn;
    const D = decisionsReq(id, turn, limit);
    if (D.pending) return waitHTML("Reading this turn's decisions…");
    if (D.error) {
      if (String(D.error).includes("no decisions")) return '<p class="gm-note">No decisions of yours this turn.</p>';
      return anFail(D, sub, "this turn's decisions");
    }
    const rows = ((D.summary && D.summary.rows) || []).filter((r) => r && typeof r === "object");
    const more = ((D.summary && D.summary.rows) || []).find((r) => typeof r === "string");
    if (!rows.length) return '<p class="gm-note">No decisions of yours this turn.</p>';
    const {page, choice, optionPage} = st.analysis;
    const start = page * ANALYSIS_PAGE;
    let h = analysisPager(rows.length, page, "anpage", "decisions") + '<div class="gm-decs">' + rows.slice(start, start + ANALYSIS_PAGE).map((r) => {
      const picks = new Set(Array.isArray(r.pick) ? r.pick : [r.pick]);
      const opts = (r.options || []).filter((o) => o && typeof o === "object");
      const label = [...picks].map((i) => opts[i] ? optionName(opts[i]) : "").filter(Boolean).join(", ") || "Decision";
      const open = choice === r.k;
      let details = "";
      if (open) {
        const offset = optionPage * ANALYSIS_PAGE;
        details = '<div class="gm-opts">' + stepLink(id, r.step, "step " + r.k) +
          analysisPager(opts.length, optionPage, "anoptpage", "options") +
          opts.slice(offset, offset + ANALYSIS_PAGE).map((o, i) => optionHTML(o, picks.has(offset + i))).join("") +
          (r.options || []).filter((o) => typeof o === "string").map((o) => '<p class="gm-note">' + esc(o) + "</p>").join("") + "</div>";
      }
      return '<button class="gm-dec gm-anchoice" data-act="games:anchoice" data-step="' + esc(r.k) + '" aria-expanded="' + open +
        '"><span class="gm-dn">D' + esc(r.k) + '</span><span>' + esc(label) + '<span class="gm-pk">' + esc(r.window) +
        (r.chain ? " · chain " + esc(r.chain) : "") + (r.forced ? " · forced" : "") +
        (r.judgeable === false ? " · record uncertain" : "") + "</span></span>" + (open ? CD : CH) + "</button>" + details;
    }).join("") + "</div>";
    if (more) h += '<p class="gm-note">' + esc(more) + " This turn has more decisions than the page can show: its maximum is " + MAX_ROWS + ".</p>";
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
    return '<nav class="gm-annav" aria-label="' + name + '">' + sections.map(([key, label]) =>
      '<button data-act="games:' + action + '" data-view="' + key + '" aria-pressed="' + (key === current) + '">' + label + "</button>").join("") + "</nav>";
  }
  function eventsHTML(id, t, seat) {
    const TL = turnEventsReq(id, t);
    if (TL.pending) return waitHTML("Reading this turn's events…");
    if (TL.error) return anFail(TL, "t:" + id + ":" + t.turn, "this turn's events");
    const row = (TL.summary?.turns || []).find((x) => x?.turn === t.turn);
    const lines = row?.lines || [];
    const events = lines.filter((l) => l && typeof l === "object");
    const page = st.analysis.page;
    const start = page * ANALYSIS_PAGE;
    const shown = events.slice(start, start + ANALYSIS_PAGE)
      .map((l) => ({actor: l.player === seat ? "you" : l.player != null ? "bot" : "system", text: l.text, card: l.cards?.[0] || null}));
    const more = lines.find((l) => typeof l === "string");
    return analysisPager(events.length, page, "anpage", "events") +
      '<div class="gm-anev">' + logHTML(shown, false, "Opponent") + "</div>" +
      (more ? '<p class="gm-note">' + esc(more) + " beyond the " + MAX_ROWS + "-event limit.</p>" : "");
  }
  function rawTurnsHTML(id) {
    const {turn, view} = st.analysis;
    const T = turnsReq(id);
    if (T.pending) return waitHTML("Reading the turns…");
    if (T.error) return anFail(T, "t:" + id, "the turns");
    const {seat, to_turn: last} = T.summary;
    const known = new Map(analysisTurns(id, T).map((t) => [t.turn, t]));
    const options = Array.from({length: last}, (_, i) => {
      const n = i + 1;
      const who = known.get(n)?.turn_player;
      return '<option value="' + n + '"' + (n === turn ? " selected" : "") + ">Turn " + n +
        (who == null ? "" : who === seat ? " · You" : " · Opponent") + "</option>";
    }).join("");
    const t = known.get(turn) || {turn};
    return '<div class="gm-anturns"><select id="ganturn" aria-label="Choose turn">' + options + '</select>' +
      '<button class="ak-btn gm-step" data-act="games:watch" data-id="' + esc(id) + '" data-turn="' + turn + '">Watch turn</button></div>' +
      analysisNav([["events", "Events"], ["decisions", "Decisions"]], view, "anview", "Turn details") +
      (view === "events" ? eventsHTML(id, t, seat) : decisionsHTML(id, turn, t.decision_count));
  }
  // ---- Turns: the LP chart, the review marks and the turn lane (mock C, docs/ui/mocks/turns c1-c6) ----------------
  // The chart and the lane read `timeline` (LP, summary line); marks come from a cached Review only; an opened turn
  // reads its end board (`board` at the turn's end). The raw Events/Decisions view stays behind "Raw (for Ask)".
  const markOf = (e) => MARK_META[e.mark] || {glyph: "○", cls: "good"};
  const marked = (e) => e && e.mark && e.mark !== "Good" && !e.auto_passed;
  function laneMarks(entries, turn) {
    return entries.filter((e) => e.turn === turn && marked(e));
  }
  function glyphs(list, max) {
    const shown = list.slice(0, max || 3).map((e) => '<span class="gm-tg ' + markOf(e).cls + '" aria-hidden="true">' + markOf(e).glyph + "</span>").join("");
    return shown + (list.length > (max || 3) ? '<span class="gm-tg more" aria-hidden="true">+' + (list.length - (max || 3)) + "</span>" : "");
  }
  function lpText(t, seat) {
    const you = (a) => a[seat], them = (a) => a[1 - seat];
    const parts = [];
    if (you(t.lp_start) !== you(t.lp_end)) parts.push("You " + you(t.lp_start) + " → " + you(t.lp_end));
    if (them(t.lp_start) !== them(t.lp_end)) parts.push("Them " + them(t.lp_start) + " → " + them(t.lp_end));
    if (parts.length) return parts.join(" · ");
    return you(t.lp_end) === them(t.lp_end) ? "Both " + you(t.lp_end) : "You " + you(t.lp_end) + " · Them " + them(t.lp_end);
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
    const desc = "Life points by turn: you " + pts[0][seat] + " to " + pts[n][seat] + ", the opponent " + pts[0][1 - seat] + " to " + pts[n][1 - seat] + "." +
      (big.length ? " Biggest losses: " + big.map((s) => s.lost + " by " + (s.k === seat ? "you" : "the opponent") + " on turn " + turns[s.i - 1].turn).join(", ") + "." : "");
    const every = Math.ceil(n / 8);
    const pos = (i) => (100 * x(i) / W).toFixed(2) + "%";
    const labels = '<div class="gm-taxis" aria-hidden="true"><span style="left:' + pos(0) + '">Start</span>' +
      turns.map((t, i) => ((i + 1) % every === 0 || i === n - 1) ? '<span style="left:' + pos(i + 1) + '">T' + t.turn + "</span>" : "").join("") + "</div>";
    let marks = "";
    if (entries) {
      const cells = turns.map((t, i) => {
        const m = laneMarks(entries, t.turn);
        return m.length ? '<span style="left:' + pos(i + 1) + '">' + glyphs(m, n > 12 ? 1 : 2) + "</span>" : "";
      }).join("");
      const used = new Set(entries.filter(marked).map((e) => markOf(e).cls));
      const key = Object.keys(MARK_META).filter((k) => used.has(MARK_META[k].cls)).map((k) =>
        '<span><span class="gm-tg ' + MARK_META[k].cls + '" aria-hidden="true">' + MARK_META[k].glyph + "</span>" + esc(k.toLowerCase()) + "</span>").join("");
      marks = '<div class="gm-tmk" aria-hidden="true">' + cells + "</div>" + (key ? '<div class="gm-tkey">' + key + "</div>" : '<p class="gm-note">No marked decisions: every pick was good.</p>') +
        (key ? '<p class="gm-note">Each mark: win chance lost, your pick against decklight\'s best, in pp.</p>' : "");
    }
    return '<svg class="gm-tchart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="' + esc(desc) + '">' + band + grid +
      '<path class="o" d="' + line(1 - seat) + '"/><path class="y" d="' + line(seat) + '"/>' + dots(1 - seat, "od") + dots(seat, "yd") + rings + hits + "</svg>" + labels + marks;
  }
  function gateHTML(id, R) {
    if (!R || R.pending) return "";
    if (R.cached === false) {
      return '<div class="gm-tgate"><p><b>Mark your decisions.</b> Review compares each of your decisions with the bot\'s pick and puts the marks on this timeline.</p>' +
        '<button class="ak-btn" data-act="games:treview" data-id="' + esc(id) + '">Review</button></div>';
    }
    if (R.progress || R.canceling) {
      const p = R.progress || {done: 0, total: 0};
      const pct = p.total ? Math.round(100 * p.done / p.total) : 0;
      return '<div class="gm-tgate" role="status" aria-live="polite"><p><b>' + (R.canceling ? "Stopping…" : "Reviewing " + p.done + " of " + p.total + " decisions…") +
        "</b> You can leave this screen; the review keeps going and is saved.<span class=\"gm-tprog\"><i style=\"width:" + pct + '%"></i></span></p>' +
        '<button class="ak-btn" data-act="games:reviewcancel" data-id="' + esc(id) + '">Cancel</button></div>';
    }
    if (R.error && R.cachedRead) {
      return '<div class="ab-fail" role="alert">Could not read this game\'s saved review: ' + esc(R.error) +
        ' <button class="ak-btn" data-act="games:treread" data-id="' + esc(id) + '">Try again</button></div>';
    }
    if (R.stopped || R.error) {
      return '<div class="ab-fail" role="alert">' + (R.stopped ? "Review stopped." : "Could not review this game: " + esc(R.error)) +
        ' <button class="ak-btn" data-act="games:treview" data-id="' + esc(id) + '">Try again</button></div>';
    }
    return "";
  }
  function endBoardHTML(id, t, seat) {
    const B = endBoardReq(id, t.turn);
    if (B.pending) return waitHTML("Reading the end board…");
    if (B.error) return anFail(B, "b:" + id + ":" + t.turn, "the end board");
    const s = B.summary || {};
    const side = t.turn_player === seat ? s.you : s.opponent;
    const cards = side ? (side.monsters || []).concat(side.spells || []).filter((c) => c && typeof c === "object") : [];
    const th = (c) => c.hidden || !c.code ? '<span class="gm-th"><span class="ab-mc ab-back" role="img" aria-label="Face-down card"></span></span>'
      : '<span class="gm-th" data-act="games:tcard" data-code="' + esc(c.code) + '">' + miniCard(c.code, c.name) + "</span>";
    return '<div class="gm-tend"><span class="gm-tml">End board</span>' + (cards.length ? cards.slice(0, 8).map(th).join("") + (cards.length > 8 ? '<span class="gm-note">+' + (cards.length - 8) + "</span>" : "") : '<span class="gm-note">empty</span>') +
      (cards.length ? '<span class="gm-note">' + cards.length + " on " + (t.turn_player === seat ? "your" : "their") + " side</span>" : "") + "</div>";
  }
  function tmarkRow(id, e, all) {
    const m = markOf(e);
    const d = typeof e.win_pts_lost === "number" ? (e.win_pts_lost <= 0 ? "−" + Math.abs(e.win_pts_lost) : "+" + e.win_pts_lost) : "";
    const mi = all.indexOf(e);
    // A review cached before decisions carried `choice` cannot seek Watch: the row stays, without the action.
    const go = e.choice != null;
    return '<button class="gm-tmrow" data-act="games:tmark" data-id="' + esc(id) + '" data-mi="' + mi + '"' + (go ? "" : " disabled") + ' aria-label="' +
      esc(e.mark + ", turn " + e.turn + ". You: " + ((e.your && e.your.label) || "") + ". Best: " + ((e.agent && e.agent.label) || "") + (d ? ". " + d + " pp win chance lost." : ".") + (go ? " Watch at this decision." : " Review again to watch it.")) + '">' +
      '<span class="rmk ' + m.cls + '" aria-hidden="true">' + m.glyph + '</span><span class="gm-tmx"><span>You <b>' + esc((e.your && e.your.label) || "") + "</b></span>" +
      "<span>Best <b>" + esc((e.agent && e.agent.label) || "") + "</b></span>" + (e.note ? '<span class="gm-tmn">' + esc(e.note) + "</span>" : "") + "</span>" +
      '<span class="gm-tmd">' + esc(d) + "<small>PP</small></span></button>";
  }
  function laneRowHTML(id, t, seat, page, entries, all) {
    const open = st.analysis.topen === t.turn;
    const marks = entries ? laneMarks(entries, t.turn) : [];
    const who = t.turn_player === seat ? "You" : "Opponent";
    const deck = page && page.id ? (t.turn_player === seat ? page.your_deck : page.opponent_deck) : "";
    let body = "";
    if (open) {
      body = '<div class="gm-topen">' + endBoardHTML(id, t, seat) +
        (marks.length ? '<div class="gm-tmlist">' + marks.map((e) => tmarkRow(id, e, all)).join("") + "</div>" : "") +
        '<div class="gm-tacts"><button class="ak-btn" data-act="games:watch" data-id="' + esc(id) + '" data-turn="' + t.turn + '">Watch turn ' + t.turn + "</button>" +
        (page && page.id ? '<button class="ak-btn" data-act="games:txport" data-turn="' + t.turn + '">Export turn</button>' : "") + "</div></div>";
    }
    return '<div class="gm-trow' + (st.analysis.tsel === t.turn ? " sel" : "") + '"><button class="gm-turn' + (open ? " open" : "") + '" data-act="games:topen" data-turn="' + t.turn +
      '" aria-expanded="' + open + '" aria-label="' + esc("Turn " + t.turn + ", " + who + ". " + lpText(t, seat) + ". " + (t.summary || "") + (marks.length ? " " + marks.length + " marked decision" + (marks.length > 1 ? "s" : "") + "." : "")) + '">' +
      '<span class="gm-tn">T' + t.turn + '</span><span><span>' + who + (deck ? ' <span class="gm-who">· ' + esc(deck) + "</span>" : "") + glyphs(marks) + "</span>" +
      '<span class="gm-tline">' + esc(t.summary || "") + '</span></span><span class="gm-lp">' + esc(lpText(t, seat)) + "</span></button>" + body + "</div>";
  }
  function turnsHTML(id) {
    const T = laneReq(id);
    if (T.pending) return waitHTML("Reading the turns…");
    if (T.error) return anFail(T, "l:" + id, "the turns");
    const seat = T.summary.seat;
    const turns = (T.summary.turns || []).filter((t) => t && typeof t === "object");
    if (!turns.length) return '<p class="gm-note">This game has no turns to show.</p>';
    const R = reviewCachedReq(id);
    const ready = R && !R.pending && !R.progress && !R.error && !R.stopped && R.cached !== false && Array.isArray(R.decisions);
    const all = ready ? R.decisions : null;
    const page = pageOf(id);
    const sel = st.analysis.tsel;
    const selT = sel != null ? turns.find((t) => t.turn === sel) : null;
    const tip = selT ? '<div class="gm-ttip" role="status"><div><span>T' + selT.turn + " · " + (selT.turn_player === seat ? "You" : "Opponent") + "</span><span>" +
      esc(lpText(selT, seat)) + "</span></div><p>" + esc(selT.summary || "") + "</p></div>" : "";
    const more = (T.summary.turns || []).find((x) => typeof x === "string");
    return '<h3 class="gm-lbl">Timeline</h3><div class="gm-tcard"><div class="gm-tch"><span class="gm-lbl">Life points by turn</span>' +
      '<span class="gm-tleg"><span><i></i>You</span><span><i class="o"></i>Opponent</span></span></div>' + chartHTML(turns, seat, all) + tip + "</div>" +
      gateHTML(id, R) + '<h3 class="gm-lbl">Turns</h3>' + turns.map((t) => laneRowHTML(id, t, seat, page, all, all || [])).join("") +
      (more ? '<p class="gm-note">' + esc(more) + "</p>" : "") +
      '<button class="gm-traw" data-act="games:traw" aria-expanded="' + st.analysis.raw + '"><b>Raw (for Ask)</b><span>Events and decisions as the Ask tools read them</span>' + (st.analysis.raw ? CD : CH) + "</button>" +
      (st.analysis.raw ? '<div class="gm-trawp">' + rawTurnsHTML(id) + "</div>" : "");
  }
  function t12HTML(s) {
    const m = s.metrics || {};
    const seat = s.seat != null ? s.seat : 0;
    const who = (x) => (x === seat ? "You" : "The opponent");
    const t1 = m.t1_length || {}, plays = m.t1_plays || {}, t2 = m.t2_interaction || {};
    let h = '<h3 class="gm-lbl">Turn 1 and 2</h3>';
    const pref = (t1.decisions && t1.decisions.refused) || (plays.plays && plays.plays.refused);
    if (pref) {
      h += metricHTML(pref);
    } else {
      const n = t1.decisions && t1.decisions.count != null ? t1.decisions.count : null;
      const pl = plays.plays && plays.plays.plays != null ? plays.plays.plays : null;
      h += '<div class="gm-facts"><div class="gm-fact"><b>Turn 1: ' + esc(who(t1.turn_player)) + "</b><span>" +
        esc([n != null ? n + " decisions" : "", pl != null ? pl + " plays" : "", plays.plays && plays.plays.bricked ? "bricked" : ""].filter(Boolean).join(" · ")) +
        "</span></div></div>";
    }
    if (t2.t2 && t2.t2.refused) h += metricHTML(t2.t2);
    else if (t2.t2) {
      h += '<div class="gm-facts"><div class="gm-fact"><b>Turn 2: ' + esc(who(t1.turn_player)) + "</b><span>" +
        esc((t2.t2.used != null ? t2.t2.used : 0) + " of " + (t2.t2.windows != null ? t2.t2.windows : 0) + " windows offered a response and were used") + "</span></div></div>";
    }
    return h;
  }
  function openingBoardHTML(id) {
    const open = st.analysis.board;
    let h = '<div class="gm-anboard"><button class="ak-btn" data-act="games:anboard" aria-expanded="' + open + '">' +
      (open ? "Hide opening board" : "Show opening board") + "</button>";
    if (!open) return h + "</div>";
    const fk = FKEY + "an:" + id + ":1";
    const fr = frames(fk, {record: id, turn: 1});
    const f = fr.frames?.at(-1);
    if (fr.pending) h += waitHTML("Loading the end of turn 1…");
    else if (fr.error || !f?.screen) {
      h += '<div class="ab-fail" role="alert">Could not load the end of turn 1. ' + esc(fr.error || "") +
        ' <button class="ak-btn" data-act="games:frames" data-key="' + esc(fk) + '">Try again</button></div>';
    } else h += stillHTML(fk + ":end", f.screen, "End of turn 1", "games", id, f.choice);
    return h + "</div>";
  }
  function lpHTML(s) {
    const lp = s.lp_lost_own_turn || {};
    const rows = ((lp.by_seat && lp.by_seat[s.seat]) || []).filter((r) => r && typeof r === "object");
    let h = '<h3 class="gm-lbl">Life points lost on your own turn</h3>';
    if (!rows.length) return h + '<p class="gm-note">None.</p>';
    h += rows.map((r) => {
      const losses = (r.losses || []).map((l) => {
        const source = l.source && l.source.name ? l.source.name : null;
        return '<li><span>−' + esc(l.amount) + ' (' + esc(l.before) + " → " + esc(l.after) + ")</span><span>" +
          esc(source || l.text || "the message names no source") + " " + stepLink(st.analysis.id, l.step, "this loss") + "</span></li>";
      }).join("");
      return '<div class="gm-lprow"><b>Turn ' + esc(r.turn) + ": " + esc(r.lost) + " LP</b>" +
        (losses ? '<ul class="gm-lpl">' + losses + "</ul>" : '<span class="gm-note">no losses</span>') + "</div>";
    }).join("");
    return h;
  }
  function reviewHTML(id) {
    const R = reviewReq(id);
    const progress = R && R.progress;
    let h = '<div class="gm-review">';
    if (R && R.stopped) {
      h += '<p class="emptytx" role="status">Review stopped.</p>' +
        '<button class="ak-btn" data-act="games:reviewretry" data-id="' + esc(id) + '">Try again</button>';
    } else if (R && R.error) {
      h += '<div class="ab-fail" role="alert">Could not review this game: ' + esc(R.error) +
        ' <button class="ak-btn" data-act="games:reviewretry" data-id="' + esc(id) + '">Try again</button></div>';
    } else if (!R || R.pending || progress || (R && R.canceling)) {
      const p = progress ? "Reviewing… " + progress.done + "/" + progress.total : "Reviewing this game's decisions…";
      h += '<div class="ab-wait" role="status" aria-live="polite">' + esc(R && R.canceling ? "Stopping…" : p) + "</div>" +
        '<button class="ak-btn" data-act="games:reviewcancel" data-id="' + esc(id) + '">Cancel</button>';
    } else {
      const data = R.data || R;
      h += reviewPanelHTML(data, {winChance: true, filter: st.analysis.reviewFilter || "all",
        rowAct: "games:watchat", filterAct: "games:reviewfilter", showResult: false,
        emptyText: "No review has been computed for this game.", autoFlags: data.auto_flags});
      if (data.model) h += '<p class="gm-note" title="' + esc(data.model) + '">Reviewed with ' + esc(shortModel(data.model)) + ".</p>";
    }
    return h + "</div>";
  }
  function analysisHTML() {
    const {id, section, allKeyTurns} = st.analysis;
    const p = pageOf(id);
    let h = '<div class="gm-analysis">' + headHTML("Analysis", p.id ? vs(p) : "Saved game", "backan",
      '<button class="ak-ibtn gm-xp" data-act="games:xpanalysis" data-id="' + esc(id) + '" aria-label="Export the analysis as text">' + SHARE + "</button>") +
      analysisNav(ANALYSIS_SECTIONS, section, "ansection", "Analysis sections");
    if (section === "turns") return h + turnsHTML(id) + "</div>";
    if (section === "review") return h + reviewHTML(id) + "</div>";
    const M = metricsReq(id);
    const s = M.summary;
    if (M.pending) h += waitHTML("Reading the game…");
    else if (M.error) h += anFail(M, "m:" + id, "the game's metrics");
    if (section === "stats") {
      if (s) h += t12HTML(s) + lpHTML(s) +
        '<h3 class="gm-lbl">Your play, by the numbers</h3><div class="gm-metrics">' + playNumbers(s).map((r) => metricHTML(r, id)).join("") + "</div>";
      return h + "</div>";
    }
    const T = turnsReq(id);
    if (s) h += '<h3 class="gm-lbl">How it ended</h3><p class="gm-end">' + esc(terminationText(s, startLp(s, T.summary))) + "</p>";
    const K = keyReq(id);
    h += '<h3 class="gm-lbl">Key turns</h3>';
    if (K.pending) h += waitHTML("Reading the key turns…");
    else if (K.error) h += anFail(K, "k:" + id, "the key turns");
    else {
      const hits = K.summary.hits || [];
      h += keyTurnsHTML({...K.summary, hits: allKeyTurns ? hits : hits.slice(0, 3)}, id);
      if (hits.length > 3) h += '<button class="ak-btn gm-step" data-act="games:ankeys" aria-expanded="' + allKeyTurns + '">' +
        (allKeyTurns ? "Show fewer key turns" : "See all key turns") + "</button>";
    }
    if (s?.t1_end_board?.last_step) h += openingBoardHTML(id);
    return h + "</div>";
  }
  // The page's words as plain text (the same strings on screen), for Export > Analysis as text.
  function analysisText(id) {
    id = id || (st.analysis && st.analysis.id);
    const M = st.am.get("m:" + id), K = st.am.get("k:" + id), T = st.am.get("t:" + id);
    const L = [];
    L.push("Analysis of game " + id, "");
    if (!M || !M.summary) return L.concat(["The analysis is still loading: open it again in a moment."]).join("\n");
    const s = M.summary;
    L.push("How it ended", terminationText(s, startLp(s, T && T.summary)), "");
    L.push("Key turns", "Chosen from the game record before looking at who won.");
    for (const hit of ((K && K.summary && K.summary.hits) || [])) {
      if (!hit || typeof hit !== "object") continue;
      L.push("- Turn " + hit.turn + ": " + (KEY_WORDS[hit.criterion] || hit.note || "Key turn"));
    }
    L.push("");
    const m = s.metrics || {};
    const seat = s.seat != null ? s.seat : 0;
    const who = (x) => (x === seat ? "You" : "The opponent");
    const t1 = m.t1_length || {}, plays = m.t1_plays || {}, t2 = m.t2_interaction || {};
    L.push("Turn 1 and 2");
    if (!((t1.decisions && t1.decisions.refused) || (plays.plays && plays.plays.refused))) {
      const n = t1.decisions && t1.decisions.count != null ? t1.decisions.count : null;
      const pl = plays.plays && plays.plays.plays != null ? plays.plays.plays : null;
      L.push("Turn 1: " + who(t1.turn_player) + (n != null ? ", " + n + " decisions" : "") + (pl != null ? ", " + pl + " plays" : ""));
    }
    if (t2.t2 && !t2.t2.refused) L.push("Turn 2: " + who(t1.turn_player) + ", " + (t2.t2.used || 0) + " of " + (t2.t2.windows || 0) + " windows offered a response and were used");
    L.push("");
    const lp = (s.lp_lost_own_turn && s.lp_lost_own_turn.by_seat && s.lp_lost_own_turn.by_seat[seat]) || [];
    L.push("Life points lost on your own turn");
    if (!lp.length) L.push("None.");
    for (const r of lp) {
      L.push("Turn " + r.turn + ": " + r.lost + " LP");
      for (const l of r.losses || []) L.push("  -" + l.amount + " (" + l.before + " → " + l.after + "): " + ((l.source && l.source.name) || l.text || "the message names no source"));
    }
    L.push("");
    L.push("Your play, by the numbers");
    for (const r of playNumbers(s)) L.push("- " + (r.refused ? r.label + (r.action ? " (" + r.action + ")" : "") : r.label + ": " + r.value + (r.detail ? " (" + r.detail + ")" : "")));
    L.push("");
    L.push("Review");
    const R = st.reviews.get(id);
    const rv = R && (R.decisions ? R : R.data && R.data.decisions ? R.data : null);
    if (!R) {
      L.push("No review has been computed for this game.");
    } else if (R.error) {
      L.push("Could not review this game: " + R.error);
    } else if (!rv) {
      L.push("The review has not finished.");
    } else {
      if (typeof rv.winchance_kept === "number") L.push("Win chance kept: " + rv.winchance_kept);
      const counts = rv.counts || {};
      L.push(Object.keys(counts).map((k) => k + " " + counts[k]).join(" · "));
      if (rv.auto_flags === false) L.push("Auto-passes were not recorded for this game, so some rows may show as missed.");
      for (const d of rv.decisions || []) {
        const lost = typeof d.win_pts_lost === "number" ? " (win chance lost " + (d.win_pts_lost > 0 ? "+" : "") + d.win_pts_lost + " pp)" : "";
        L.push("- Turn " + d.turn + ", " + d.mark + lost + ": you " + ((d.your && d.your.label) || "?") +
          "; decklight " + ((d.agent && d.agent.label) || "?") + (d.choice != null ? " [choice " + d.choice + "]" : ""));
      }
    }
    L.push("");
    L.push("Turn by turn");
    for (const t of analysisTurns(id, T || {})) {
      L.push("Turn " + t.turn + " (" + (t.turn_player === seat ? "you" : "the opponent") + ")");
      // A turn opened on the page carries every row; one never opened keeps the summary's rows.
      const TL = st.am.get("t:" + id + ":" + t.turn);
      const lines = TL && TL.summary ? (((TL.summary.turns || []).find((x) => x && x.turn === t.turn) || t).lines || []) : (t.lines || []);
      for (const l of lines) if (l && typeof l === "object") L.push("  " + (l.text || ""));
      const D = st.am.get("d:" + id + ":" + t.turn);
      const rows = (D && D.summary && D.summary.rows) || [];
      for (const r of rows) {
        if (!r || typeof r !== "object") continue;
        const picks = new Set(Array.isArray(r.pick) ? r.pick : [r.pick]);
        L.push("  Decision " + r.k + " (" + (r.window || "decision") + ")");
        (r.options || []).forEach((o, i) => {
          const hidden = o.hidden === true || (!o.code && !o.name);
          L.push("    " + (picks.has(i) ? "* " : "  ") + (hidden ? "a face-down card" : (o.name || "#" + o.code)) + " (" + seenWord(o.seen) + ")");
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
    if (!M || M.error) throw new Error((M && M.error) || "the game's metrics did not arrive");
    const K = await anWait("k:" + id, keyReq(id));
    if (!K || K.error) throw new Error((K && K.error) || "the key turns did not arrive");
    const T = await anWait("t:" + id, turnsReq(id));
    if (!T || T.error) throw new Error((T && T.error) || "the turns did not arrive");
    for (let guard = 0; guard < 100; guard++) {
      const turns = analysisTurns(id, T);
      const more = turnsMore(id, T);
      const n = more ? (+(/^\.\.\. (\d+) more/.exec(more) || [])[1] || 0) : 0;
      if (!n) break;
      const from = (turns.length ? turns[turns.length - 1].turn : 0) + 1;
      progress("Reading the rest of the turns…", 0, turns.length + n);
      const R = await anWait("r:" + id + ":" + from, turnsRangeReq(id, from, from + n - 1));
      if (!R || R.error) throw new Error((R && R.error) || "the rest of the turns did not arrive");
    }
    const turns = analysisTurns(id, T);
    const total = turns.length;
    for (let i = 0; i < total; i++) {
      const t = turns[i];
      progress("Reading turn " + t.turn + " of " + total + "…", i, total);
      const TL = await anWait("t:" + id + ":" + t.turn, turnEventsReq(id, t));
      if (!TL || TL.error) throw new Error((TL && TL.error) || "turn " + t.turn + " did not arrive");
      const D = await anWait("d:" + id + ":" + t.turn, decisionsReq(id, t.turn, t.decision_count));
      if (D && D.error && !String(D.error).includes("no decisions")) throw new Error(D.error);
    }
    progress("Building the text…", total, total);
    return analysisText(id);
  }
  // Export > Analysis as text: open the sheet with its progress, then read every turn before the text is built.
  function startAnalysisExport(id) {
    xp.open({ids: [id], analysis: true, text: null, what: "analysis"});
    // A read that failed on the page is tried again here (the sheet's Try again comes back through this function).
    for (const [k, v] of [...st.am]) if (v && v.error) st.am.delete(k);
    const T = st.am.get("t:" + id);
    const known = T && T.summary ? analysisTurns(id, T).length : 0;
    xp.reading(known ? "Reading turn 1 of " + known + "…" : "Reading the analysis…", 0, known);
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
    let h = headHTML("Decision " + n, "Turn " + d.turn + " · " + phaseName(d.phase) + " · " + vs(p), "backgame");
    if (d.text) h += '<p class="gm-q">' + esc(d.text) + "</p>";
    const fk = FKEY + "d:" + p.id + ":" + n;
    const fr = frames(fk, {record: p.id, decision: n});
    const fromCheck = marks(p).get(n);
    const bv = fromCheck ? fromCheck.view : data(st.bots, p.id + ":" + n, "bot", {record: p.id, decision: n});
    const acts = '<button class="ak-btn" data-act="games:askwhy">Ask why</button>';
    if (bv.pending) h += waitHTML("The bot is looking at this decision…");
    else if (bv.error) h += errHTML(bv.error, "reloadbot", "the bot's view");
    else h += botHTML({key: "gb:" + p.id + ":" + n, r: bv}, fr.pending ? null : fr, {}, null, {ns: "games", acts, key: fk});
    h += '<h3 class="gm-lbl">All your options here</h3><div class="gm-opts">';
    for (const o of d.options || []) {
      const you = o.index === d.picked_index;
      h += '<div class="gm-opt' + (you ? " you" : "") + '"><span class="gm-th' + (o.code ? "" : " none") + '">' + (o.code ? miniCard(o.code, o.label) : CH) + "</span><span>" + esc(o.label) +
        "</span>" + (you ? '<span class="ab-tag ab-you">YOUR PICK</span>' : "<span></span>") + "</div>";
    }
    h += "</div>";
    h += '<div class="gm-acts gm-nav">' + (n > 1 ? '<button class="ak-btn" data-act="games:decision" data-n="' + (n - 1) + '">‹ Decision ' + (n - 1) + "</button>" : "<span></span>") +
      (n < ds.length ? '<button class="ak-btn" data-act="games:decision" data-n="' + (n + 1) + '">Decision ' + (n + 1) + " ›</button>" : "") + "</div>";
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
      wv.open(id, at);
      ctx.render();
      return;
    }
    // An analysis step id's k: Watch asks the server (analysis step_choice) which frame opens there.
    if (a === "watstep") {
      const id = attr("data-id") || st.game;
      wv.open(id, {k: +attr("data-k")});
      ctx.render();
      return;
    }
    if (a === "still") { retryStill(attr("data-key")); ctx.render(); return; }
    if (a === "filter") { st.filter = attr("data-f") || "all"; st.limit = PAGE; seq += 1; st.all = null; }
    else if (a === "more") st.limit += PAGE;
    else if (a === "reload") st.list.delete(st.filter + ":" + st.limit + ":" + st.q);
    else if (a === "select" || a === "hold") {
      // A new Select session: replies to the last one's Select all are dropped (seq).
      seq += 1;
      st.selecting = true; st.confirm = false; st.sel.clear(); st.del = null; st.all = null;
      if (a === "hold") st.sel.add(attr("data-id"));
    } else if (a === "selcancel") { seq += 1; st.selecting = false; st.confirm = false; st.sel.clear(); st.all = null; }
    else if (a === "tick") {
      const id = attr("data-id");
      if (st.sel.has(id)) st.sel.delete(id); else st.sel.add(id);
    } else if (a === "selall") { st.all = {pending: true}; ask("ids", {filter: st.filter, q: st.q}); }
    else if (a === "selnone") st.sel.clear();
    else if (a === "delask") { st.confirm = true; st.del = null; focusSoon('[data-act="games:delno"].ak-btn'); }
    else if (a === "delno") { st.confirm = false; focusSoon('[data-act="games:delask"]'); }
    else if (a === "delyes") { st.del = {pending: true}; ask("delete", {ids: [...st.sel]}); }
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
      wv.open(id, {choice: e.choice, marks, mi});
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
    else if (a === "askstats") { ctx.ask("How am I doing in my games? Look at my stats by deck and by going first or second."); return; }
    else if (a === "askgame" || a === "askwhy") {
      const game = {kind: "game", id: st.game, label: vs(pageOf(st.game))};
      const question = a === "askgame" ? "What decided this game, and what could the pilot have done better?" :
        "At decision " + st.decision + ", why does the bot prefer its pick?";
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
        settleWaiters(k, {error: "the connection to the app's server dropped while reading the analysis"});
      }
      st.list.clear();   // new games may have been saved since
      for (const [k, v] of st.checks) if (v && v.progress) st.checks.delete(k);
      for (const [k, v] of st.reviews) if (v && (v.pending || v.progress || v.canceling)) st.reviews.delete(k);
      // Select all / Delete asked on the old socket: their replies are lost.
      if (st.all && st.all.pending) st.all = null;
      if (st.del && st.del.pending) {
        st.del = {error: "the connection dropped before the delete was confirmed; some games may already be gone"};
        st.confirm = false;
        st.sel.clear();
      }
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
          "</div>" + (wv.isOpen ? "" : xp.html()) + "</div>";
      }
      return '<div data-feature="games" class="gm">' + (page || listHTML()) + (wv.isOpen ? "" : xp.html()) + "</div>";
    },
    // Watch over any tab (the chat's stills open it too): opened by app.js for Ask, repainted on every render.
    watch(id, at) { wv.open(id, at); },
    get watching() { return wv.isOpen; },
    paintWatch() {
      if (!wv.isOpen || typeof document === "undefined") return;
      const host = document.querySelector("#watch .w-sheet");
      if (host) morph(host, '<div data-feature="games" class="gm">' + xp.html() + "</div>");
    },
    // Android back: the export sheet, Watch, a decision, then the game.
    back() {
      if (xp.close()) return true;
      if (wv.close()) return true;
      if (st.confirm) { st.confirm = false; return true; }
      if (st.selecting) { st.selecting = false; st.sel.clear(); return true; }
      if (st.analysis) { st.analysis = null; return true; }
      if (st.decision) { st.decision = null; return true; }
      if (st.game != null) { st.game = null; return true; }
      return false;
    },
  };
}
