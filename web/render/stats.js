// Stats + Cards panels for the duel-log sheet (Log | Stats | Cards tabs).
// Pure functions of the server's `stats` object (web/stats.py); no game logic.
import {thumbHTML, esc} from "./card.js";
import {fieldText, t} from "../lib/i18n.js";
import {MARK_META, MARK_ORDER, markInfo, markKey, markWord, markCount, markChip} from "../lib/marks.js";
export {MARK_ORDER, MARK_META, markInfo, markKey, markWord, markCount, markChip};

export const LOG_TABS = ["log", "stats", "cards", "review"];
const TAB_LABEL = {log: "render.stats.tab_log", stats: "render.stats.tab_stats", cards: "render.stats.tab_cards", review: "render.stats.tab_review"};

export function tabStripHTML(active, prefix) {
  const p = prefix || "d";
  return '<div class="dtabs" role="tablist" aria-label="' + esc(t("render.stats.tabs_aria")) + '">' + LOG_TABS.map((k) =>
    '<button role="tab" id="' + p + 'tab-' + k + '" aria-selected="' + (active === k) + '" aria-controls="' + p + 'panel-' + k + '"' +
    ' tabindex="' + (active === k ? "0" : "-1") + '" class="' + (active === k ? "on" : "") + '"' +
    ' data-logtab="' + k + '">' + esc(t(TAB_LABEL[k])) + "</button>").join("") + "</div>";
}

export function tabPanelOpen(prefix, which) {
  const p = prefix || "d";
  return '<div class="dbody" data-key="' + p + 'body" role="tabpanel" id="' + p + 'panel-' + which +
    '" aria-labelledby="' + p + 'tab-' + which + '" tabindex="0">';
}

function fmtDiff(d) {
  return (d > 0 ? "+" : d < 0 ? "−" : "") + Math.abs(d);
}

export function tilesHTML(st) {
  const lpYou = st.lp_you != null ? st.lp_you : 0;
  const lpBot = st.lp_bot != null ? st.lp_bot : 0;
  const dealtYou = st.dealt_you || 0, dealtBot = st.dealt_bot || 0;
  const adv = st.adv_diff || 0, nYou = st.adv_you || 0, nBot = st.adv_bot || 0;
  const wUsed = st.windows_used || 0, wTot = st.windows_total || 0;
  const negYou = st.neg_you || 0, negWere = st.neg_were_you || 0;
  return '<div class="dtiles">' +
    '<div class="dtile"><div class="dk">' + esc(t("render.stats.life_points")) + '</div>' +
    '<div class="dn lp"><span class="you">' + lpYou + '</span> <span class="vs">' + esc(t("render.stats.vs")) + '</span> <span class="bot">' + lpBot + "</span></div>" +
    '<div class="ds">' + esc(t("render.stats.dealt", {dealt: dealtYou, took: dealtBot})) + "</div></div>" +
    '<div class="dtile"><div class="dk">' + esc(t("render.stats.card_advantage")) + '</div>' +
    '<div class="dn">' + esc(fmtDiff(adv)) + "</div>" +
    '<div class="ds">' + esc(t("render.stats.cards_vs", {n: nYou, bot: nBot})) + "</div></div>" +
    '<div class="dtile"><div class="dk">' + esc(t("render.stats.windows")) + '</div>' +
    '<div class="dn">' + wUsed + ' <span class="of">' + esc(t("render.stats.of_used", {total: wTot})) + "</span></div>" +
    '<div class="ds">' + esc(t("render.stats.passed", {n: Math.max(0, wTot - wUsed)})) + "</div></div>" +
    '<div class="dtile"><div class="dk">' + esc(t("render.stats.negations")) + '</div>' +
    '<div class="dn">' + negYou + ' <span class="of">/ ' + negWere + "</span></div>" +
    '<div class="ds">' + esc(t("render.stats.negated", {negated: negYou, were: negWere})) + "</div></div>" +
    "</div>";
}

function chartPoints(vals, w, h, pad, lo, hi) {
  const n = vals.length;
  if (n === 1) return ["M " + (w / 2).toFixed(1) + "," + (h - pad).toFixed(1)];
  const span = hi - lo || 1;
  return vals.map((v, i) => {
    const x = (pad + (w - 2 * pad) * (i / (n - 1))).toFixed(1);
    const y = (pad + (h - 2 * pad) * (1 - (v - lo) / span)).toFixed(1);
    return (i ? "L" : "M") + " " + x + "," + y;
  });
}

export function chartHTML(st) {
  // Labels arrive as {text,msg,args} ("T3" = view.stats.chart_turn {n}, "now" = view.stats.chart_now); older
  // payloads and mocks send plain strings.
  const rawLabels = st.chart_labels || [t("render.stats.now")];
  const labels = rawLabels.map((l) => fieldText(l));
  const you = st.chart_you || [st.lp_you || 0];
  const bot = st.chart_bot || [st.lp_bot || 0];
  const W = 352, H = 120, PAD = 10;
  const all = [...you, ...bot];
  let lo = Math.min(...all, 0), hi = Math.max(...all, 8000);
  if (hi - lo < 1000) { hi += 500; lo = Math.max(0, lo - 500); }
  const py = chartPoints(you, W, H, PAD, lo, hi).join(" ");
  const pb = chartPoints(bot, W, H, PAD, lo, hi).join(" ");
  // The calibrated win-chance line (dashed kincha, own 0-100% scale): one point
  // per chart label, carrying the last sample at or before that turn forward.
  let winPath = "", winLegend = "", winCol = null, winSummary = "";
  const hist = st.winchance && Array.isArray(st.winchance.history) ? st.winchance.history : null;
  if (hist && hist.length) {
    const turnOf = (label) => {
      if (label && typeof label === "object") {
        return label.msg === "view.stats.chart_turn" && label.args ? Number(label.args.n) : Infinity;
      }
      const m = /^T(\d+)$/.exec(label || "");
      return m ? parseInt(m[1], 10) : Infinity;   // "now" takes the latest sample
    };
    const pts = [];
    const col = [];
    labels.forEach((label, i) => {
      let p = null;
      for (const [tt, v] of hist) if (tt <= turnOf(rawLabels[i])) p = v;
      col.push(p);
      if (p == null) return;
      const n = labels.length;
      const x = (PAD + (W - 2 * PAD) * (n === 1 ? 0.5 : i / (n - 1))).toFixed(1);
      const y = (PAD + (H - 2 * PAD) * (1 - p)).toFixed(1);
      pts.push((pts.length ? "L" : "M") + " " + x + "," + y);
    });
    if (pts.length > 1) winPath = '<path d="' + pts.join(" ") + '" class="ln win" fill="none"/>';
    else if (pts.length === 1) winPath = '<path d="' + pts[0] + '" class="ln win" fill="none"/>';
    winLegend = '<span><i class="sw win" aria-hidden="true"></i>' + esc(t("render.stats.win_chance")) + "</span>";
    winCol = col;
    winSummary = t("render.stats.win_summary", {values: col.map((p) => (p == null ? "—" : Math.round(p * 100) + "%")).join(", ")});
  }
  const dot = (vals, cls) => {
    const n = vals.length, span = hi - lo || 1;
    return vals.map((v, i) => {
      const x = (PAD + (W - 2 * PAD) * (n === 1 ? 0.5 : i / (n - 1))).toFixed(1);
      const y = (PAD + (H - 2 * PAD) * (1 - (v - lo) / span)).toFixed(1);
      return cls === "you"
        ? '<circle cx="' + x + '" cy="' + y + '" r="3.5" class="mk you"/>'
        : '<rect x="' + (+x - 3.5).toFixed(1) + '" y="' + (+y - 3.5).toFixed(1) + '" width="7" height="7" class="mk bot"/>';
    }).join("");
  };
  const summary = t("render.stats.chart_aria", {you: you.join(", "), bot: bot.join(", ")}) + (winSummary ? " " + winSummary : "");
  const ticks = labels.map((l) => "<span>" + esc(l) + "</span>").join("");
  const rows = labels.map((l, i) =>
    "<tr><th scope=\"row\">" + esc(l) + "</th><td>" + (you[i] != null ? you[i] : "—") +
    "</td><td>" + (bot[i] != null ? bot[i] : "—") + "</td>" +
    (winCol ? "<td>" + (winCol[i] != null ? Math.round(winCol[i] * 100) + "%" : "—") + "</td>" : "") +
    "</tr>").join("");
  return '<section class="dsec" aria-label="' + esc(t("render.stats.lp_chart_aria")) + '"><div class="dsechead">' + esc(t("render.stats.life_points")) + '</div>' +
    '<div class="dchart"><svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none" role="img" aria-label="' + esc(summary) + '">' +
    '<g class="grid" aria-hidden="true"><line x1="0" y1="' + (H / 2) + '" x2="' + W + '" y2="' + (H / 2) + '"/></g>' +
    '<path d="' + py + '" class="ln you" fill="none"/>' +
    '<path d="' + pb + '" class="ln bot" fill="none"/>' +
    winPath +
    dot(you, "you") + dot(bot, "bot") +
    "</svg>" +
    '<div class="dticks" aria-hidden="true">' + ticks + "</div></div>" +
    '<div class="dlegend"><span><i class="sw you" aria-hidden="true"></i>' + esc(t("render.stats.lp_you_legend")) + "</span>" +
    '<span><i class="sw bot" aria-hidden="true"></i>' + esc(t("render.stats.lp_bot_legend")) + "</span>" + winLegend + "</div>" +
    '<table class="sr-only"><caption>' + esc(t("render.stats.lp_table_caption")) + '</caption>' +
    "<thead><tr><th scope=\"col\">" + esc(t("render.stats.th_turn")) + "</th><th scope=\"col\">" + esc(t("render.stats.th_your_lp")) +
    "</th><th scope=\"col\">" + esc(t("render.stats.th_bot_lp")) + "</th>" +
    (winCol ? "<th scope=\"col\">" + esc(t("render.stats.win_chance")) + "</th>" : "") + "</tr></thead>" +
    "<tbody>" + rows + "</tbody></table></section>";
}

export function momentsHTML(st) {
  const ms = st.moments || [];
  if (!ms.length) return '<section class="dsec" aria-label="' + esc(t("render.stats.key_moments")) + '"><div class="dsechead">' +
    esc(t("render.stats.key_moments")) + '</div><p class="emptytx">' + esc(t("render.stats.nothing_yet")) + "</p></section>";
  const rows = ms.map((m) =>
    '<div class="dmom"><span class="t">T' + esc(String(m.turn != null ? m.turn : "?")) + "</span>" +
    '<div class="d"><span>' + esc(fieldText(m, "text")) + "</span>" +
    (m.sub || m.sub_msg ? '<small>' + esc(m.sub_msg ? t(m.sub_msg, m.sub_args || {}) : m.sub) + "</small>" : "") + "</div></div>").join("");
  return '<section class="dsec" aria-label="' + esc(t("render.stats.key_moments")) + '"><div class="dsechead">' +
    esc(t("render.stats.key_moments")) + "</div>" + rows + "</section>";
}

export function ledgerHTML(st) {
  const L = st.ledger || {}, Y = L.you || {}, B = L.bot || {};
  const adv = (v) => esc(fmtDiff(v || 0));
  const row = (label, fy, fb) =>
    "<tr><td>" + esc(label) + "</td><td class=\"y\">" + fy + "</td><td class=\"b\">" + fb + "</td></tr>";
  return '<section class="dsec" aria-label="' + esc(t("render.stats.ledger_aria")) + '"><div class="dsechead">' + esc(t("render.stats.ledger")) + '</div>' +
    '<table class="dledger"><thead><tr><th scope="col"><span class="sr-only">' + esc(t("render.stats.measure")) + "</span></th>" +
    '<th scope="col"><span class="dot you" aria-hidden="true"></span> ' + esc(t("render.board.you")) + "</th>" +
    '<th scope="col"><span class="sq bot" aria-hidden="true"></span> ' + esc(t("render.board.bot")) + "</th></tr></thead><tbody>" +
    row(t("render.stats.row_lp"), Y.lp != null ? Y.lp : "—", B.lp != null ? B.lp : "—") +
    row(t("render.stats.row_hand"), Y.hand != null ? Y.hand : "—", B.hand != null ? B.hand : "—") +
    row(t("render.stats.row_field"), Y.field != null ? Y.field : "—", B.field != null ? B.field : "—") +
    row(t("render.stats.card_advantage"), adv(Y.advantage), adv(B.advantage)) +
    row(t("render.stats.row_gy"), esc((Y.gy != null ? Y.gy : "—") + " · " + (Y.banished != null ? Y.banished : "—")),
        esc((B.gy != null ? B.gy : "—") + " · " + (B.banished != null ? B.banished : "—"))) +
    row(t("render.stats.row_summons"),
        esc(t("render.stats.summons", {n: Y.summons != null ? Y.summons : "—", ss: Y.summons_ss || 0})),
        esc(t("render.stats.summons", {n: B.summons != null ? B.summons : "—", ss: B.summons_ss || 0}))) +
    row(t("render.stats.row_effects"), Y.activations != null ? Y.activations : "—", B.activations != null ? B.activations : "—") +
    row(t("render.stats.row_negated"),
        esc((Y.negated != null ? Y.negated : "—") + " / " + (Y.were_negated != null ? Y.were_negated : "—")),
        esc((B.negated != null ? B.negated : "—") + " / " + (B.were_negated != null ? B.were_negated : "—"))) +
    row(t("render.stats.row_damage"), Y.damage != null ? Y.damage : "—", B.damage != null ? B.damage : "—") +
    "</tbody></table></section>";
}

export function statsPanelHTML(st, mock) {
  if (!st) return '<p class="emptytx">' + esc(t("render.stats.no_duel")) + "</p>";
  const turn = st.turn ? '<div class="dstathd"><span class="tag">' + esc(t("render.stats.turn", {n: st.turn})) + "</span></div>" : "";
  return turn + tilesHTML(st) + chartHTML(st) + momentsHTML(st) + ledgerHTML(st);
}

function cardCell(e, mock) {
  const code = e.code || 0, name = e.name || ("#" + code), n = e.count || 0;
  const card = {uid: "stat:" + code, code, name, faceup: true, pos: null,
    atk: 0, def: 0, level: 0, rank: 0, link: 0, counters: 0, overlays: []};
  const label = n > 0 ? t("render.stats.cell_aria_played", {name, n}) : t("render.stats.cell_aria", {name});
  return '<button class="dcell" data-statcode="' + code + '" aria-label="' + esc(label) + '">' +
    '<span class="cbox" aria-hidden="true">' + thumbHTML(card, mock) +
    (n > 0 ? '<span class="cnt">×' + n + "</span>" : "") + "</span>" +
    '<span class="cname">' + esc(name) + (n > 0 ? esc(" ×" + n) : "") + "</span></button>";
}

export function cardsPanelHTML(st, mock) {
  if (!st) return '<p class="emptytx">' + esc(t("render.stats.no_duel")) + "</p>";
  const opp = st.opp_seen || [], mine = st.you_used || [];
  const sec = (title, sub, list) =>
    '<section class="dsec" aria-label="' + esc(title) + '"><div class="dsechead">' + esc(title) + "</div>" +
    '<div class="dsub">' + esc(sub) + "</div>" +
    (list.length ? '<div class="dcards">' + list.map((e) => cardCell(e, mock)).join("") + "</div>"
      : '<p class="emptytx">' + esc(t("render.stats.none_yet")) + "</p>") + "</section>";
  return sec(t("render.stats.opp_cards"), t("render.stats.opp_cards_sub"), opp) +
    sec(t("render.stats.your_cards"), t("render.stats.your_cards_sub"), mine);
}

function reviewRowHTML(e, winChance, rowAct) {
  const m = markInfo(e.mark);
  const mark = markWord(e.mark);
  const lost = (typeof e.win_pts_lost === "number") ? (e.win_pts_lost <= 0 ? e.win_pts_lost : "+" + e.win_pts_lost) : "";
  const lostTxt = winChance ? t("render.stats.review_lost", {lost}) : "";
  const aria = winChance ? t("render.stats.review_aria", {mark, lost}) : mark;
  const you = fieldText(e.your, "label");
  const ag = fieldText(e.agent, "label");
  // In Analysis a row opens Watch at the board before the decision (the entry's `choice`). The live review
  // keeps its own review_frame anchor (`data-reviewk`).
  const act = rowAct
    ? (e.choice != null
      ? ' data-act="' + esc(rowAct) + '" data-choice="' + esc(String(e.choice)) + '"'
      : ' data-act="' + esc(rowAct) + '" data-turn="' + esc(String(e.turn)) + '"')
    : ' data-reviewk="' + esc(String(e.k)) + '"';
  return '<div role="listitem"><button class="rrow"' + act + ' aria-label="' + esc(aria) + '">' +
    '<span class="rmk ' + m.cls + '" aria-hidden="true">' + m.glyph + "</span>" +
    '<span class="rtx"><span class="rt">T' + esc(String(e.turn)) + " · " + esc(you) + "</span>" +
    '<span class="rsub">' + esc(t("render.stats.review_row", {label: ag})) + esc(lostTxt) + "</span></span>" +
    '<span class="rm">' + esc(mark) + "</span></button></div>";
}

// `opts`: {winChance, filter, mock, showResult, emptyText, autoFlags, rowAct, filterAct}.
// The last two turn the pure renderer into the Analysis variant: rows/filters carry Games actions
// instead of the live duel's data-reviewk/data-reviewfilter handlers.
export function reviewPanelHTML(review, opts) {
  opts = opts || {};
  const winChance = opts.winChance !== false;
  const filter = opts.filter || "all";
  const showResult = !!opts.showResult;
  const rowAct = opts.rowAct || null;
  const filterAct = opts.filterAct || null;
  if (!review) return '<p class="emptytx">' + esc(opts.emptyText || t("render.stats.review_empty")) + "</p>";
  const counts = review.counts || {};
  const kept = review.winchance_kept;
  const keptTag = (winChance && typeof kept === "number")
    ? '<span class="tag">' + esc(t("render.stats.kept", {n: kept})) + "</span>"
    : "";
  // After the game-over card is dismissed, Result brings it back (New game /
  // Rematch stay reachable from the review). Analysis never shows it.
  const resBtn = showResult ? '<button class="rresult" data-act="showresult">' + esc(t("render.stats.result")) + "</button>" : "";
  const head = (keptTag || resBtn) ? '<div class="dstathd">' + keptTag + resBtn + "</div>" : "";
  const chips = MARK_ORDER.map((k) =>
    '<span class="chip"><span aria-hidden="true">' + MARK_META[k].glyph + "</span> " +
    esc(markWord(k)) + " " + markCount(counts, k) + "</span>").join("");
  const f = filter || "all";
  const fbtn = (v, label) => filterAct
    ? '<button role="radio" aria-checked="' + (f === v) + '" class="' + (f === v ? "sel" : "") +
      '" data-act="' + esc(filterAct) + '" data-filter="' + v + '">' + esc(label) + "</button>"
    : '<button role="radio" aria-checked="' + (f === v) + '" class="' + (f === v ? "sel" : "") +
      '" data-reviewfilter="' + v + '">' + esc(label) + "</button>";
  const list = (review.decisions || []).filter((e) => {
    // Zone-placement rows (place/position/sort) clutter the list: hide them
    // unless they are Inaccuracy or worse. They are still counted in win chance kept.
    if ((e.kind === "place" || e.kind === "position" || e.kind === "sort") &&
        markKey(e.mark) === "good" && !e.missed_response) return false;
    if (f === "missed") return !!e.missed_response;
    if (f === "mistakes") return markKey(e.mark) === "mistake" || markKey(e.mark) === "blunder" || !!e.missed_response;
    return true;
  });
  const rows = list.length ? list.map((e) => reviewRowHTML(e, winChance, rowAct)).join("")
    : '<p class="emptytx">' + esc(t("render.stats.no_match")) + "</p>";
  // A game recorded before auto-pass flags existed cannot say which passes the chain setting made:
  // say so rather than blaming the user (B6/R9).
  const autoNote = opts.autoFlags === false
    ? '<p class="rnote" role="note">' + esc(t("render.stats.auto_note")) + "</p>"
    : "";
  void opts.mock;
  return head + '<div class="dchips">' + chips + "</div>" + autoNote +
    '<div class="seg" role="radiogroup" aria-label="' + esc(t("render.stats.filter_aria")) + '">' +
    fbtn("all", t("render.stats.filter_all")) + fbtn("mistakes", t("render.stats.filter_mistakes")) +
    fbtn("missed", t("render.stats.filter_missed")) + "</div>" +
    '<div class="rlist" role="list" aria-label="' + esc(t("render.stats.decisions_aria")) + '">' + rows + "</div>";
}
