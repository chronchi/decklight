// The one sheet implementation for Storage and Games (docs/plans/2026-12-11-storage.md §4): the reviewed
// delete/rebuild/restore/cap consequences, the expired-preview state and the cleanup report. Pure markup;
// features/storage/flow.js owns the preview/confirm state machine and both screens render this.
import {asText, fmtDate, fmtNum, t} from "../../lib/i18n.js";

const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[c]);

const INFO = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="8"/>' +
  '<path d="M12 11.2v5M12 8.2v.4"/></svg>';
const TICK = '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 12.5 4 4 8-9"/></svg>';
const action = (prefix, name) => (prefix || "storage") + ":" + name;

/** Logical bytes as the screen shows them: whole MB over 100 MB, one decimal below. */
export function mb(bytes) {
  const n = Math.max(0, Number(bytes) || 0) / 1e6;
  const tenths = Math.round(n * 10) % 10 !== 0;
  return t("storage.size.mb", {n: fmtNum(n, {minimumFractionDigits: tenths && n < 100 ? 1 : 0, maximumFractionDigits: 1})});
}

/** The big total: whole MB with the locale's grouping. */
export function mbTotal(bytes) {
  return t("storage.size.mb", {n: fmtNum(Math.round(Math.max(0, Number(bytes) || 0) / 1e6))});
}

export function dateText(when) {
  const ms = typeof when === "number" ? when : Date.parse(when);
  if (!isFinite(ms)) return "";
  const date = new Date(ms);
  const now = new Date();
  const same = (a, b) => a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
  if (same(date, now)) return t("storage.today");
  const yesterday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 1);
  if (same(date, yesterday)) return t("storage.yesterday");
  return fmtDate(date, {month: "short", day: "numeric"});
}

export function noticeHTML(title, body, actions, warn) {
  const acts = actions && actions.length
    ? '<div class="st-racts">' + actions.map(([act, label, cls]) =>
      '<button class="' + (cls || "ak-btn") + '" data-act="' + act + '">' + label + "</button>").join("") + "</div>"
    : "";
  return noticeHTMLRaw(title, body, acts, warn);
}

export function noticeHTMLRaw(title, body, acts, warn) {
  return '<div class="st-notice' + (warn ? " warn" : "") + '" role="note"><div class="st-rh">' + INFO +
    '<span class="st-rt">' + title + "</span></div>" +
    (body ? '<p class="st-rp">' + body + "</p>" : "") + (acts || "") + "</div>";
}

export function infoIcon() { return INFO; }
export function tickIcon() { return TICK; }

// Consequence lines describe what the deletion does; the sheet's title and buttons say the rest.
const NOT_A_LINE = new Set(["server.storage.permanent", "server.storage.empty_trash",
  "server.storage.cap_effect", "server.storage.rebuild_effect"]);

function consequenceLines(preview, extraSkip) {
  return (preview.consequences || []).filter((c) => c && !NOT_A_LINE.has(c.msg) && !(extraSkip || []).includes(c.msg))
    .map((c) => asText(c)).filter(Boolean);
}

function firstWith(preview, key) {
  return (preview.consequences || []).find((c) => c && c.msg === key) || null;
}

function protectedHTML(preview, kind) {
  if (!preview.protected_count) return "";
  const files = !["games", "lan", "trash"].includes(kind);
  return '<p class="st-prot">' + (files
    ? t("storage.confirm.protected_files", {n: preview.protected_count, size: mb(preview.protected_bytes)})
    : t("storage.confirm.protected", {n: preview.protected_count, size: mb(preview.protected_bytes)})) + "</p>";
}

function sheetHead(id, title, sub) {
  return '<div class="grab"></div><h2 id="' + id + '">' + title + "</h2>" +
    (sub ? '<p class="st-sub">' + sub + "</p>" : "");
}

function pendingHTML() {
  return '<div class="st-sub" role="status">' + t("storage.working") + "</div>";
}

function confirmTitle(st, p) {
  const n = p ? p.count : 0;
  if (st.kind === "restore") return t("storage.confirm.restore_title", {n});
  if (st.kind === "rebuild") {
    const effect = p && firstWith(p, "server.storage.rebuild_effect");
    return effect ? asText(effect) : t("storage.rebuild.title");
  }
  switch (st.itemKind) {
    case "trash": return t("storage.trash.title");
    case "games":
    case "lan": return t("storage.confirm.games", {n});
    case "logs": return t("storage.confirm.logs", {n});
    case "analysis": return t("storage.confirm.reviews", {n});
    case "art":
    case "models": return t("storage.confirm.files", {n});
    default: return t("storage.working");
  }
}

function confirmSub(st, p, usage) {
  const size = mb(p ? p.estimated_bytes : 0);
  if (st.kind === "restore") return t("storage.confirm.sub.games", {n: p ? p.count : 0, size});
  if (st.kind === "rebuild") {
    return t("storage.rebuild.body", {n: p ? p.count : 0, size});
  }
  if (st.itemKind === "trash") {
    const totals = (usage && usage.trash) || {};
    return t("storage.trash.body", {
      size: mb(totals.bytes || 0),
      eligible: t("storage.count.files", {n: p ? p.count : 0}),
      kept: totals.count != null ? Math.max(0, totals.count - (p ? p.count : 0)) : 0,
      kept_size: mb(Math.max(0, (totals.bytes || 0) - (p ? p.estimated_bytes : 0))),
    });
  }
  if (st.itemKind === "games" || st.itemKind === "lan") return t("storage.confirm.sub.games", {n: p ? p.count : 0, size});
  return t("storage.confirm.sub.files", {n: p ? p.count : 0, size});
}

function confirmActions(st, p, pending, prefix) {
  const cancel = '<button class="ak-btn" data-autofocus data-act="' + action(prefix, "close") + '">' + t("storage.confirm.cancel") + "</button>";
  const dis = pending || (p && p.count === 0) ? " disabled" : "";
  if (st.kind === "rebuild") {
    return '<div class="st-acts">' + cancel + '<button class="ak-btn pri"' + dis + ' data-act="' + action(prefix, "confirm") + '">' +
      t("storage.rebuild.button", {n: p ? p.count : 0}) + "</button></div>";
  }
  if (st.kind === "restore") {
    return '<div class="st-acts">' + cancel + '<button class="ak-btn pri"' + dis + ' data-act="' + action(prefix, "confirm") + '">' +
      t("storage.confirm.restore_button", {n: p ? p.count : 0, size: mb(p ? p.estimated_bytes : 0)}) + "</button></div>";
  }
  const label = st.itemKind === "trash" ? t("server.storage.empty_trash") : t("server.storage.permanent");
  return '<div class="st-acts">' + cancel + '<button class="ak-btn confirm-del"' + dis + ' data-act="' + action(prefix, "confirm") + '">' +
    label + "</button></div>";
}

function confirmBody(st, p, usage, prefix) {
  if (!p) return pendingHTML();
  const lines = consequenceLines(p, []);
  const over = firstWith(p, "server.storage.over_limit");
  const permanent = st.kind !== "rebuild" && st.kind !== "restore";
  const extra = st.itemKind === "trash" && st.rows && st.rows.length ? trashRowsHTML(st.rows) : "";
  return (lines.length ? '<ul class="st-cons">' + lines.map((line) =>
    "<li>" + line + "</li>").join("") + "</ul>" : "") + extra +
    protectedHTML(p, st.itemKind) +
    (over ? '<p class="st-note">' + asText(over) + "</p>" : "") +
    (permanent ? '<p class="st-note"><b>' + t("storage.confirm.warn") + "</b></p>" : "") +
    confirmActions(st, p, st.pending || st.confirming, prefix);
}

function trashRowsHTML(rows) {
  const row = (r) => '<div class="st-lrow' + (r.protected ? " miss" : "") + '">' +
    '<span class="st-tx"><span class="st-ti">' + r.title + "</span>" +
    (r.meta ? '<span class="st-mi2">' + r.meta + "</span>" : "") + "</span>" +
    '<span class="st-rt2">' + r.size + "</span></div>";
  const eligible = rows.filter((r) => !r.protected);
  const kept = rows.filter((r) => r.protected);
  return (eligible.length ? '<h2 class="st-h2s">' + t("storage.trash.eligible") + '</h2><div class="st-list">' +
    eligible.map(row).join("") + "</div>" : "") +
    (kept.length ? '<h2 class="st-h2s">' + t("storage.trash.kept") + '</h2><div class="st-list">' +
      kept.map(row).join("") + "</div>" : "");
}

function scrimHTML(prefix, passthrough) {
  return '<div class="st-scrim' + (passthrough ? " pass" : "") + '" data-act="' + action(prefix, "close") + '"></div>';
}

export function confirmSheetHTML(st, usage, prefix, passthrough) {
  const p = st.preview;
  return scrimHTML(prefix, passthrough) +
    '<div class="st-sheet" role="alertdialog" aria-modal="true" aria-labelledby="st-flow-t" data-close="' + action(prefix, "close") + '">' +
    sheetHead("st-flow-t", confirmTitle(st, p), confirmSub(st, p, usage)) +
    '<div class="sh-body">' + confirmBody(st, p, usage, prefix) + "</div></div>";
}

export function expiredSheetHTML(st, prefix, passthrough) {
  const title = st.error ? asText(st.error) : t("server.storage.expired");
  return scrimHTML(prefix, passthrough) +
    '<div class="st-sheet" role="alertdialog" aria-modal="true" aria-labelledby="st-exp-t" data-close="' + action(prefix, "close") + '">' +
    sheetHead("st-exp-t", title, t("storage.expired.body")) +
    '<div class="sh-body"><div class="st-acts sh-sticky"><button class="ak-btn" data-autofocus data-act="' + action(prefix, "close") + '">' + t("storage.expired.close") +
    '</button><button class="ak-btn pri" data-act="' + action(prefix, "retry") + '">' + t("storage.expired.again") + "</button></div></div></div>";
}

function errorSheetHTML(st, prefix, passthrough) {
  const detail = esc(st.error ? asText(st.error) : "");
  const locked = !!st.error && st.error.msg === "server.storage.asset_locked";
  const title = locked ? esc(t("server.storage.asset_locked")) : t("storage.error.action", {detail});
  return scrimHTML(prefix, passthrough) +
    '<div class="st-sheet" role="alertdialog" aria-modal="true" aria-labelledby="st-err-t" data-close="' + action(prefix, "close") + '">' +
    sheetHead("st-err-t", title, locked ? t("storage.busy.body") : "") +
    '<div class="sh-body"><div class="st-acts sh-sticky"><button class="ak-btn" data-autofocus data-act="' + action(prefix, "close") + '">' + t("storage.expired.close") +
    '</button><button class="ak-btn pri" data-act="' + action(prefix, "retry") + '">' + t("storage.action.retry") + "</button></div></div></div>";
}

// The cap choices, as the mock lists them: Off, three presets and a custom MiB field.
export const CAP_CHOICES = [
  ["off", "storage.cap.off"],
  [300, "storage.cap.300"],
  [500, "storage.cap.500"],
  [1024, "storage.cap.1gb"],
  ["custom", "storage.cap.custom"],
];

export function capValueLabel(value) {
  if (value === "off" || value == null) return t("storage.cap.off");
  if (value === "custom") return t("storage.cap.custom");
  return value === 1024 ? t("storage.cap.1gb") : value === 500 ? t("storage.cap.500") : value === 300 ? t("storage.cap.300") : t("storage.size.mb", {n: fmtNum(value)});
}

function capRow(value, label, selected, extra) {
  const on = selected === value;
  return '<button class="gx-row" role="radio" aria-checked="' + on + '" data-act="storage:capset" data-v="' + value + '">' +
    '<span class="gx-radio' + (on ? " on" : "") + '" aria-hidden="true"></span><span>' + label + "</span>" +
    (extra || "") + "</button>";
}

export function capSheetHTML(st, usage, prefix) {
  const choice = st.capChoice == null ? "off" : st.capChoice;
  const p = st.preview;
  const over = p && firstWith(p, "server.storage.over_limit");
  const notes = p ? (p.consequences || []).filter((c) => c && c.msg !== "server.storage.cap_effect" &&
    c.msg !== "server.storage.over_limit" && c.msg !== "server.storage.permanent").map((c) => asText(c)).filter(Boolean) : [];
  const custom = '<input id="stcapcustom" class="st-cap-val" type="number" inputmode="numeric" min="1" step="1" ' +
    'aria-label="' + t("storage.cap.custom") + '" placeholder="' + t("storage.cap.custom_ph") + '" value="' +
    (st.custom == null ? "" : st.custom) + '" style="text-align:center">';
  const preview = p ? '<div class="st-prev"><div class="st-prevh">' +
    (over ? asText(over) : choice === "off" ? t("storage.cap.none") : t("storage.cap.preview", {n: p.count, size: mb(p.estimated_bytes)})) +
    "</div>" + (over ? "<p>" + t("storage.cap.preview", {n: p.count, size: mb(p.estimated_bytes)}) + "</p>" : "") +
    (notes.length ? '<div class="st-mini">' + notes.map((n) => "<span>" + n + "</span>").join("") + "</div>" : "") +
    "</div>" : pendingHTML();
  return '<div class="st-scrim" data-act="' + action(prefix, "close") + '"></div>' +
    '<div class="st-sheet" role="dialog" aria-modal="true" aria-labelledby="st-cap-t" data-close="' + action(prefix, "close") + '">' +
    sheetHead("st-cap-t", t("storage.cap.title"), t("storage.cap.sub", {size: mb(usage ? usage.budget_bytes : 0)})) +
    '<div class="sh-body"><div class="st-cap" role="radiogroup" aria-labelledby="st-cap-t">' +
    CAP_CHOICES.map(([value, key]) => capRow(value, t(key), choice, value === "custom" ? custom : "")).join("") + "</div>" +
    '<p class="st-cap-note">' + t("server.storage.cap_effect") + "</p>" + preview +
    '<button class="ak-btn pri wide sh-sticky" data-act="' + action(prefix, "confirm") + '"' + (p && !st.pending ? "" : " disabled") + ">" +
    t("storage.cap.apply") + "</button></div></div>";
}

/** The "older than" cleanup: pick a cutoff date, then review the games it covers before anything is deleted. */
export function ageSheetHTML(st, prefix) {
  return '<div class="st-scrim" data-act="' + action(prefix, "ageclose") + '"></div>' +
    '<div class="st-sheet" role="dialog" aria-modal="true" aria-labelledby="st-age-t" data-close="' + action(prefix, "ageclose") + '">' +
    sheetHead("st-age-t", t("storage.age.title"), t("storage.age.body")) +
    '<div class="sh-body"><label class="st-age"><span class="st-agel">' + t("storage.age.date") + "</span>" +
    '<input id="stage" type="date" value="' + esc(st.ageDate || "") + '" aria-label="' + t("storage.age.date") + '"></label>' +
    '<p class="st-note">' + t("storage.age.note") + "</p>" +
    '<div class="st-acts sh-sticky"><button class="ak-btn" data-autofocus data-act="' + action(prefix, "ageclose") + '">' +
    t("storage.confirm.cancel") + '</button><button class="ak-btn pri" data-act="' + action(prefix, "review") + '"' +
    (st.ageDate ? "" : " disabled") + ">" + t("storage.review_delete") + "</button></div></div></div>";
}

/** The sheet for the flow's current state, or "" when it is closed. */
export function flowSheetHTML(st, usage, prefix, passthrough) {
  if (!st.open) return "";
  if (st.expired) return expiredSheetHTML(st, prefix, passthrough);
  if (st.error && !st.preview) return errorSheetHTML(st, prefix, passthrough);
  if (st.kind === "cap") return capSheetHTML(st, usage, prefix);
  return confirmSheetHTML(st, usage, prefix, passthrough);
}

/** The cleanup report as the notice card above Storage's list or Games' list. */
export function reportCardHTML(report, kind, actions) {
  if (!report) return "";
  const removed = report.removed_count != null ? report.removed_count : (report.removed || []).length;
  const restored = (report.restored || []).length;
  const rebuilt = (report.rebuilt || []).length;
  const reclaimed = report.reclaimed_bytes || 0;
  // A refusal that still returns a report (the asset owner is busy, or another copy holds the lock) carries a typed
  // error object; its title is the localized word ("Busy") and its body says what to do.
  const refused = report.error && typeof report.error === "object" ? report.error : null;
  let title;
  if (refused) title = asText(refused);
  else if (report.removed_count != null && report.removed == null) {
    title = t("storage.report.assets", {n: report.removed_count, kept: report.kept_changed_or_new || 0});
  } else if (kind === "rebuild") title = t("storage.report.rebuilt", {n: rebuilt || removed});
  else if (kind === "restore") title = t("storage.report.restored", {n: restored});
  else if (kind === "cap") title = t("storage.report.removed", {n: removed, size: mb(reclaimed)});
  else title = t("storage.report.removed_other", {n: removed, size: mb(reclaimed)});
  const lines = [];
  if (refused) {
    if (refused.msg === "server.storage.busy") lines.push(t("storage.busy.body"));
  } else if (report.removed_count != null) {
    if (report.error_count) lines.push(t("storage.error.action", {detail: esc(report.error || "")}));
  } else {
    lines.push(t(kind === "cap" ? "storage.report.reclaimed" : "storage.report.reclaimed_delete", {size: mb(reclaimed)}));
    if ((report.journal_removals || []).length) lines.push(t("storage.report.logs_removed", {n: report.journal_removals.length}));
    for (const skip of report.skipped || []) {
      const why = skip.reason ? asText(skip.reason) : (skip.error || "");
      lines.push(t("storage.report.skipped", {id: esc(skip.id), why: esc(why)}));
    }
    if (report.over_limit) lines.push(asText(report.over_limit));
    if (report.notice) lines.push(asText(report.notice));
    for (const move of report.moves || []) {
      if (move.record === "failed") lines.push(t("storage.report.move", {id: esc(move.id), outcome: t("storage.report.move_failed")}));
      if (move.review === "failed") lines.push(t("storage.report.move", {id: esc(move.id), outcome: t("storage.report.review_failed")}));
      if (move.review === "conflict") lines.push(t("storage.report.move", {id: esc(move.id), outcome: t("storage.report.review_conflict")}));
    }
    if (report.kept) lines.push(t("storage.report.kept", {n: report.kept}));
  }
  const acts = (actions || []).map(([act, label, cls]) =>
    '<button class="' + (cls || "ak-btn") + '" data-act="' + act + '">' + label + "</button>").join("");
  return noticeHTMLRaw(title, lines.join("<br>") || null, acts ? '<div class="st-racts">' + acts + "</div>" : "");
}
