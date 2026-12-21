// Hand, prompt sheet, pile sheet and info panel builders.
import {cardHTML, thumbHTML, esc, isHidden, isMonster} from "./card.js";
import {negTag} from "./log.js";
import {kwHTML} from "../glossary.js";
import {fieldText, textHTML, t} from "../lib/i18n.js";
import {labelParts, placeTwins} from "../lib/prompt.js";

export function handHTML(hand, actionable, mock, focus, hintByUid) {
  return (hand || []).map((c) => {
    if (!c) return '<div class="hcard"><div class="card back"></div></div>';
    const act = !!(c.uid && actionable[c.uid] != null);
    const hint = hintByUid && c.uid ? hintByUid[c.uid] : null;
    return '<div class="hcard' + (act ? " lift" : "") + '" data-key="hand:' + esc(c.uid) + '">' +
      cardHTML(c, {mock, actionable: act, focus: c.uid && c.uid === focus, kb: true, hint}) + "</div>";
  }).join("");
}

// uid -> option index for every option that points at a card on the board or in hand.
export function actionableMap(prompt) {
  const m = {};
  if (!prompt || !prompt.options) return m;
  if (prompt.kind !== "idle" && prompt.kind !== "battle") return m;
  for (const o of prompt.options) {
    if (o.card && o.card.uid && o.where && o.verb !== "select" && m[o.card.uid] == null) m[o.card.uid] = o.index;
  }
  return m;
}

const PRIMARY = ["activate", "normal", "special", "attack", "direct", "yes", "set", "set_spell", "position"];
const SECONDARY = ["pass", "to_battle", "to_main2", "end_turn", "no"];

// A sibling of the option's button (never nested in it: a control inside a control is
// unreachable for keyboards and screen readers), positioned over the row's corner.
export function infoBtn(optIndex, name) {
  const label = name ? t("render.opt.info_named", {name}) : t("render.opt.info");
  return '<button class="infobtn" data-detailcard="' + optIndex + '" aria-label="' + esc(label) + '">' +
    '<span aria-hidden="true">ⓘ</span></button>';
}

export function hintBadgeHTML(hint) {
  if (!hint) return "";
  return '<span class="hintbadge" aria-hidden="true">' + hint.rank + " · " + hint.pct + "%</span>";
}

export function hintAriaLabel(opt, hint) {
  if (!hint) return null;
  const label = fieldText(opt, "label") || opt.verb;
  if (hint.est != null) {
    return t("render.opt.hint_est", {rank: hint.rank, label, pct: hint.pct, est: Math.round(hint.est * 100)});
  }
  return t("render.opt.hint", {rank: hint.rank, label, pct: hint.pct});
}

function rowHTML(opt, mock, selected, pickNo, expanded, hint) {
  const cls = ["opt"];
  if (PRIMARY.includes(opt.verb)) cls.push("primary");
  if (SECONDARY.includes(opt.verb)) cls.push("secondary");
  if (selected) cls.push("sel");
  if (expanded) cls.push("open");
  if (hint) cls.push("hinted");
  // Option rows are themselves <button>s, so keywords here are spans (nested
  // buttons are invalid and break the row); tapping one opens the rule popover.
  const [lb, effect] = labelParts(opt);
  const eff = effect ? '<span class="ef">' + kwHTML(esc(effect), "span") + "</span>" : "";
  const th = opt.card ? thumbHTML(opt.card, mock, "", {hold: true}) : "";
  const info = opt.card && !isHidden(opt.card) ? infoBtn(opt.index, opt.card.name) : "";
  const aria = hintAriaLabel(opt, hint);
  return '<div class="optw' + (info ? " hasinfo" : "") + '"><button class="' + cls.join(" ") + '" data-opt="' + opt.index + '"' +
    (selected ? ' aria-pressed="true"' : "") +
    (aria ? ' aria-label="' + esc(aria) + '"' : "") + ">" + th +
    '<span class="tx"><span class="lb">' + esc(lb) + "</span>" + eff + "</span>" +
    hintBadgeHTML(hint) +
    (pickNo ? '<span class="pick"><span class="sr-only">' + esc(t("render.opt.picked")) + "</span>" + pickNo + "</span>" : "") +
    "</button>" + info + "</div>";
}

const normText = (t) => String(t || "").replace(/\s+/g, " ").trim().toLowerCase();

function headHTML(prompt, mock, sub, hintBtn, title) {
  // The card a prompt is about gets the same ⓘ as the option rows, and its
  // thumbnail is tappable to the same detail. Face-down cards get neither.
  const c = prompt.card;
  const about = c && !isHidden(c);
  const label = about ? t("render.prompt.about", {card: c.name || t("render.prompt.card")}) : "";
  const thumb = c ? thumbHTML(c, mock, "ask") : "";
  // data-detailcard="-1" resolves to the prompt's own card (detailCardForOpt),
  // not another board card that happens to share the uid in a mock or a copy.
  const ask = about
    ? '<button class="askbtn" data-detailcard="-1" aria-label="' + esc(label) + '">' + thumb + "</button>"
    : thumb;
  const info = about
    ? '<button class="infobtn askinfo" data-detailcard="-1" aria-label="' + esc(label) +
      '"><span aria-hidden="true">ⓘ</span></button>'
    : "";
  return '<div class="grab"></div><div class="stitle">' + ask + '<div class="tt"><span class="t">' +
    (title != null ? esc(title) : textHTML(prompt)) + "</span>" + (sub ? '<span class="sub">' + esc(sub) + "</span>" : "") + "</div>" +
    info + (hintBtn ? '<span class="sbtns">' + hintBtn + "</span>" : "") + "</div>";
}

// Bottom-sheet body per prompt kind. Returns "" for idle/battle (no sheet: cards glow instead).
// extra: {hintByIndex ({index: {rank, pct, est}}), showHint (practice prompt: render the Hint button)}.
export function sheetHTML(prompt, mock, sel, expanded, extra) {
  if (!prompt || prompt.kind === "idle" || prompt.kind === "battle") return "";
  sel = sel || [];
  const opts = prompt.options || [];
  const ex = extra || {};
  const hintByIndex = ex.hintByIndex || {};
  const hintBtn = (ex.showHint
    ? '<button class="hintbtn" data-act="hint" aria-label="' + esc(t("render.board.hint_aria")) + '"' + (ex.hintBusy ? " disabled" : "") + ">" +
      esc(ex.hintLoading ? t("render.prompt.asking") : t("render.board.hint")) + "</button>"
    : "") +
    (ex.showUndo
      ? '<button class="hintbtn" data-act="undo" aria-label="' + esc(t("render.board.undo_aria")) + '"' +
        (ex.undoEnabled ? "" : ' disabled aria-disabled="true"') + ">" + esc(t("render.board.undo")) + "</button>"
      : "");
  const foot = () => footHTML(prompt, sel, hintByIndex, {canCancel: ex.canCancel, cancelDisabled: ex.cancelDisabled});
  if (prompt.kind === "position") {
    const cards = opts.filter((o) => o.verb !== "pass").map((o) => {
      const label = fieldText(o, "label");
      // C4: the typed position (`option.position`), named in the wire shape; old mocks only have the word.
      const def = o.position ? (o.position === "def" || o.position === "fd_defense") : /def/i.test(label);
      const base = o.card || prompt.card;
      const hint = hintByIndex[o.index] || null;
      const aria = hintAriaLabel(o, hint);
      if (!base) return '<button class="bigbtn" data-opt="' + o.index + '"' +
        (aria ? ' aria-label="' + esc(aria) + '"' : "") + ">" + esc(label) + hintBadgeHTML(hint) + "</button>";
      const c = Object.assign({}, base, {pos: def ? "def" : "atk"});
      return '<div class="posw"><button class="poscard' + (hint ? " hinted" : "") + '" data-opt="' + o.index + '"' +
        (aria ? ' aria-label="' + esc(aria) + '"' : "") + '><span class="pv" aria-hidden="true">' +
        '<span class="pcard' + (def ? " rot" : "") + '">' + cardHTML(c, {mock}) + "</span></span>" +
        '<span class="plab">' + esc(t(def ? "render.prompt.defense" : "render.prompt.attack")) + "<b>" + (def ? base.def : base.atk) + "</b></span>" +
        hintBadgeHTML(hint) + "</button>" +
        infoBtn(o.index, base.name) + "</div>";
    }).join("");
    return headHTML(prompt, mock, "", hintBtn) + '<div class="sbody"><div class="posrow">' + cards + "</div></div>" + foot();
  }
  if (prompt.kind === "card") {
    const picks = opts.filter((o) => o.verb === "select" || o.verb === "unselect");
    const done = picks.filter((o) => o.verb === "unselect").map((o) => o.index);
    // C5: the count is `prompt.pick` data. The ` (pick …)` suffix is only inside old mocks' text.
    const pick = prompt.pick && prompt.pick.min != null ? prompt.pick : {min: prompt.min || 0, max: prompt.max || 0};
    let sub = pick.min === pick.max ? t("render.prompt.pick_n", {n: pick.min}) : t("render.prompt.pick_range", {min: pick.min, max: pick.max});
    // The base sentence is the nested prompt message (V11/V12), never the suffixed English.
    let title = prompt.msg && prompt.args && prompt.args.prompt
      ? fieldText(prompt.args.prompt)
      : (prompt.text || "").replace(/\s*\(pick [^)]*\)$/, "");
    if (title.includes("the card(s)")) {
      const n = pick.min === pick.max
        ? t("render.prompt.count_n", {n: pick.min})
        : t("render.prompt.count_range", {min: pick.min, max: pick.max});
      title = title.replace("the card(s)", n);
      sub = "";
    }
    const grid = picks.map((o) => {
      const at = done.indexOf(o.index);
      const info = o.card && !isHidden(o.card) ? infoBtn(o.index, o.card.name) : "";
      const hint = hintByIndex[o.index] || null;
      const aria = hintAriaLabel(o, hint);
      const sr = (at >= 0 ? '<span class="sr-only">' + esc(t("render.opt.picked_n", {n: at + 1})) + "</span>" : "") +
        (aria ? '<span class="sr-only">' + esc(t("render.opt.more", {said: aria})) + "</span>" : "");
      return '<div class="cellw"><button class="cell' + (hint ? " hinted" : "") + '" data-opt="' + o.index + '" aria-pressed="' + (at >= 0) + '">' +
        '<span class="cbox" aria-hidden="true">' + cardHTML(o.card, {mock, selected: at >= 0, pick: at >= 0 ? at + 1 : null}) + hintBadgeHTML(hint) + "</span>" +
        '<span class="cname">' + esc((o.card && o.card.name) || fieldText(o, "label")) + sr +
        "</span></button>" + info + "</div>";
    }).join("");
    return headHTML(prompt, mock, sub, hintBtn, title) + '<div class="sbody"><div class="selectgrid">' + grid + "</div></div>" +
      foot();
  }
  let body = "";
  if (prompt.kind === "announce") {
    body = '<div class="announce"><input type="search" placeholder="' + esc(t("render.prompt.name_card")) +
      '" aria-label="' + esc(t("render.prompt.name_card")) + '"></div>';
  }
  // "Add 1 … to your hand?" over a Yes row that repeats it: the row says just Yes. C6 compares the
  // structured effect with the prompt's own effect argument (or the old text when there is none).
  const asked = normText(prompt.args && typeof prompt.args.text === "string" ? prompt.args.text : prompt.text);
  const rows = opts.filter((o) => o.verb !== "finish" && o.verb !== "cancel" && !SECONDARY.includes(o.verb))
    .map((o) => o.effect && asked.includes(normText(o.effect)) ? Object.assign({}, o, {effect: null}) : o);
  body += placeTwins(rows).map((o) =>
    rowHTML(o, mock, sel.includes(o.index), sel.indexOf(o.index) + 1 || null, expanded === o.index, hintByIndex[o.index] || null)).join("");
  return headHTML(prompt, mock, "", hintBtn) + '<div class="sbody">' + body + "</div>" + foot();
}

function footHTML(prompt, sel, hintByIndex, extra) {
  const opts = prompt.options || [];
  const hb = hintByIndex || {};
  const ex = extra || {};
  const rest = opts.filter((o) => SECONDARY.includes(o.verb));
  const fin = opts.find((o) => o.verb === "finish");
  const cancel = opts.find((o) => o.verb === "cancel");
  // A chain window can be passed for the rest of this turn; the board shows a chip while it is on.
  const passTurn = prompt.kind === "chain";
  if (!rest.length && !fin && !cancel && !ex.canCancel && !passTurn) return "";
  const obtn = (o) => {
    const hint = hb[o.index] || null;
    const aria = hintAriaLabel(o, hint);
    return '<button class="bigbtn' + (hint ? " hinted" : "") + '" data-opt="' + o.index + '"' +
      (aria ? ' aria-label="' + esc(aria) + '"' : "") + ">" + esc(fieldText(o, "label")) + hintBadgeHTML(hint) + "</button>";
  };
  let h = '<div class="sfoot">';
  for (const o of rest) h += obtn(o);
  if (ex.canCancel) {
    h += '<button class="bigbtn" data-act="cancel" aria-label="' + esc(t("render.prompt.cancel_aria")) + '"' +
      (ex.cancelDisabled ? ' disabled aria-disabled="true"' : "") + ">" + esc(t("render.prompt.cancel")) + "</button>";
  } else if (cancel) h += obtn({index: cancel.index, label: cancel.label || t("render.prompt.cancel"), verb: "cancel"});
  if (passTurn) h += '<button class="bigbtn passturn" data-act="passturn"' +
    ' aria-label="' + esc(t("render.prompt.pass_turn_aria")) + '">' + esc(t("render.prompt.pass_turn")) + "</button>";
  if (fin) {
    const n = opts.filter((o) => o.verb === "unselect").length;   // the env offers finish only when it is legal
    h += '<button class="bigbtn primary" data-opt="' + fin.index + '">' + esc(t("render.prompt.confirm")) +
      '<span class="cnt">' + n + "/" + (prompt.max || prompt.min || 0) + "</span></button>";
  }
  return h + "</div>";
}

// GY / banished / Extra list; each cell opens the card detail.
export function pileSheetHTML(pile, cards, mock, names) {
  const cells = (cards || []).slice().reverse().map((c) =>
    '<button class="cell" data-detailuid="' + esc(c ? c.uid : "") + '"' +
    (c && !isHidden(c) ? ' aria-label="' + esc(t("render.card.details", {name: c.name || ""})) + '"' : "") + '><span class="cbox" aria-hidden="true">' +
    (c ? cardHTML(c, {mock}) : '<div class="card back"></div>') +
    (c && !isHidden(c) ? '<span class="infobtn">ⓘ</span>' : "") +
    "</span>" +
    '<span class="cname">' + esc((c && c.name) || t("render.card.face_down")) + "</span></button>").join("");
  const sub = pile === "chain:all"
    ? t("render.pile.links", {n: (cards || []).length})
    : t("render.pile.cards", {n: (cards || []).length});
  return '<div class="grab"></div><div class="stitle"><div class="tt"><span class="t">' + esc(pileTitle(pile, names)) +
    '</span><span class="sub">' + esc(sub) + "</span></div></div>" +
    '<div class="sbody">' + (cells ? '<div class="selectgrid">' + cells + "</div>" : '<p class="emptytx">' + esc(t("render.pile.empty")) + "</p>") +
    '</div><div class="sfoot"><button class="bigbtn" data-act="closepile">' + esc(t("render.pile.close")) + "</button></div>";
}

export function pileTitle(pile, names) {
  const [kind, who] = (pile || "").split(":");
  if (kind === "chain") return t("render.chain.label");
  const zone = PILE_KINDS[kind] ? t(PILE_KINDS[kind]) : (kind || "");
  if (who === "bot") {
    return names && names[1]
      ? t("render.pile.title_owner", {name: names[1], zone})
      : t("render.pile.title_decklight", {zone});
  }
  return names && names[0] ? t("render.pile.title_owner", {name: names[0], zone}) : t("render.pile.title_yours", {zone});
}

const PILE_KINDS = {gy: "render.board.gy", banished: "render.board.banished_kind", extra: "render.board.extra"};

export function statsLine(c) {
  if (!c || isHidden(c) || !isMonster(c)) return "";
  const parts = [];
  if (c.link) parts.push(t("render.card.link", {n: c.link}));
  else if (c.rank) parts.push(t("render.card.rank", {n: c.rank}));
  else if (c.level) parts.push(t("render.card.level", {n: c.level}));
  parts.push(t("render.card.atk_stat", {atk: c.atk}));
  if (!c.link) parts.push(t("render.card.def_stat", {def: c.def}));
  return parts.join(" · ");
}

// Info panel under your bar: the focused card, else the latest duel events.
// info: {card, text, typeStr} for a focused card; events: newest last.
export function infoHTML(info, events, mock, hint, names) {
  if (info && info.card) {
    const c = info.card;
    const st = statsLine(c);
    const meta = [info.typeStr, st].filter(Boolean).join(" · ");
    return '<div class="focuscard">' + thumbHTML(c, mock, "big") +
      '<div class="fx"><div class="fname">' + esc(c.name || t("render.card.face_down")) + "</div>" +
      (meta ? '<div class="fmeta">' + esc(meta) + "</div>" : "") +
      '<div class="ftext">' + (info.text ? esc(info.text) : '<span class="muted">' +
        (mock ? t("render.card.text_mock") : isHidden(c) ? "" : t("render.card.text_loading")) + "</span>") +
      "</div></div>" +
      '<button class="iconbtn sm" data-act="unfocus" aria-label="' + esc(t("render.card.close")) + '">' +
      '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M5 5l10 10M15 5 5 15"/></svg></button></div>';
  }
  const evs = (events || []).slice(-8);
  const rows = evs.map((e) => {
    const actor = e.actor === "you" || e.actor === "bot" ? e.actor : "system";
    const who = actor === "you" ? ((names && names[0]) || t("render.board.you")) : actor === "bot" ? ((names && names[1]) || t("render.board.bot")) : "";
    return '<div class="ev ' + actor + '"' + (e.card && e.card.uid ? ' data-focusuid="' + esc(e.card.uid) + '" role="button" tabindex="0"' : "") + ">" +
      '<span class="who">' + (who ? '<i class="mk ' + actor + '" aria-hidden="true"></i><span class="sr-only">' + esc(who) + "</span>" : "") + "</span>" +
      '<span class="et">' + esc(fieldText(e, "text")) + (e.neg ? negTag(e.neg) : "") + "</span></div>";
  }).join("");
  return '<div class="feed" data-act="log"><div class="evs" role="log" aria-label="' + esc(t("render.feed.latest")) + '">' + rows + "</div>" +
    (hint ? '<div class="hint">' + esc(hint) + "</div>" : "") + "</div>";
}
