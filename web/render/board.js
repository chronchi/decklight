// Board HTML builders: player bars, the 7-column zone rows, piles, the EMZ strip.
// Columns (point-symmetric). The two outer columns are narrower pile columns:
//   you monster: [Field] [M1..M5] [GY]      you S/T: [Extra] [S1..S5] [Deck]
//   bot S/T:     [Deck] [S5..S1] [Extra]    bot monster: [GY] [M5..M1] [Field]
import {cardHTML, thumbHTML, esc, isHidden} from "./card.js";
import {t} from "../lib/i18n.js";

// zp: {index, label} when a "choose a zone" prompt lets you tap this slot.
function slotHTML(card, ctx, extraCls, zp) {
  const cls = "slot" + (extraCls ? " " + extraCls : "") + (card ? "" : " empty");
  if (zp) {
    return '<button class="' + cls + ' zpick" data-opt="' + zp.index + '" aria-label="' + esc(zp.label) + '">' +
      (card ? cardHTML(card, Object.assign({}, ctx, {kb: false})) : '<span class="zmark" aria-hidden="true"></span>') +
      (zp.hint ? '<span class="hintbadge" aria-hidden="true">' + zp.hint.rank + " · " + zp.hint.pct + "%</span>" : "") + "</button>";
  }
  // The empty Field Zone shows its name (CSS draws data-tag); other empty zones are blank.
  if (!card) return '<div class="' + cls + '"' + (/\bfieldz\b/.test(cls) ? ' data-tag="' + esc(t("render.board.field_tag")) + '"' : "") + "></div>";
  return '<div class="' + cls + '">' + cardHTML(card, ctx) + "</div>";
}

function topOf(list) {
  for (let i = (list || []).length - 1; i >= 0; i--) if (list[i]) return list[i];
  return null;
}

// Narrow pile cell: face-down back or the top card, with a count pill.
function pileHTML(o) {
  const n = o.count || 0;
  const open = o.openable && n ? ' data-pile="' + o.pile + ":" + o.who + '"' : "";
  const el = open ? "button" : "div";
  let face = "";
  if (n) {
    face = o.top && !isHidden(o.top)
      ? cardHTML(o.top, {mock: o.mock}).replace('class="card', 'aria-hidden="true" class="card')
      : '<div class="card back"></div>';
  }
  return "<" + el + ' class="slot side pile' + (n ? "" : " empty") + '"' + open +
    ' aria-label="' + esc(t("render.board.pile", {label: t("render.board." + o.pile), n})) + '">' + face +
    (n ? '<span class="cnt">' + n + "</span>" : '<span class="ptag">' + esc(o.tag) + "</span>") +
    "</" + el + ">";
}

function gyHTML(side, who, mock) {
  const gy = side.gy || [];
  const bn = (side.banished || []).length;
  const ban = bn
    ? '<button class="banpill" data-pile="banished:' + who + '" aria-label="' + esc(t("render.board.banished", {n: bn})) +
      '"><span class="bp" aria-hidden="true">' +
      '<svg viewBox="0 0 12 12"><circle cx="6" cy="6" r="4.5"/><path d="M3 9 9 3"/></svg>' + bn + "</span></button>"
    : "";
  return '<div class="gycell">' +
    pileHTML({tag: t("render.board.gy_tag"), label: t("render.board.gy"), count: gy.length, top: topOf(gy), mock, pile: "gy", who, openable: true}) +
    ban + "</div>";
}

function deckHTML(side, who) {
  return pileHTML({tag: t("render.board.deck_tag"), label: t("render.board.deck"), count: side.deck || 0, pile: "deck", who});
}

function extraHTML(side, who) {
  const n = side.extra_count != null ? side.extra_count : (side.extra || []).length;
  return pileHTML({tag: t("render.board.extra_tag"), label: t("render.board.extra"), count: n, pile: "extra", who, openable: who === "you"});
}

// One side's two rows. `mirror` = bot (point-symmetric).
// opts.hint: {uid: {rank, pct}} from "Ask the bot" (idle/battle: cards glow instead of a sheet).
export function sideHTML(side, opts) {
  opts = opts || {};
  const act = opts.actionable || {};
  const hb = opts.hint || {};
  const who = opts.mirror ? "bot" : "you";
  const ctx = (c, zone) => ({
    mock: opts.mock,
    actionable: !!(c && c.uid && act[c.uid] != null),
    focus: !!(c && c.uid && c.uid === opts.focus),
    rot: zone === "m" && (c && (c.pos === "def" || c.pos === "set")),
    stat: zone === "m",
    kb: true,
    hint: (c && c.uid && hb[c.uid]) || null,
  });
  const zp = opts.zpick || {m: {}, s: {}};
  const m = side.mzone.map((c, i) => slotHTML(c, ctx(c, "m"), "", zp.m[i]));
  const s = side.szone.map((c, i) => slotHTML(c, ctx(c, "s"), "", zp.s[i]));
  const field = slotHTML(side.field, ctx(side.field, "f"), "side fieldz", zp.f);
  const gy = gyHTML(side, who, opts.mock);
  if (opts.mirror) {
    return '<div class="zrow" data-row="szone">' + deckHTML(side, who) + s.slice().reverse().join("") + extraHTML(side, who) + "</div>" +
      '<div class="zrow" data-row="mzone">' + gy + m.slice().reverse().join("") + field + "</div>";
  }
  return '<div class="zrow" data-row="mzone">' + field + m.join("") + gy + "</div>" +
    '<div class="zrow" data-row="szone">' + extraHTML(side, who) + s.join("") + deckHTML(side, who) + "</div>";
}

// Phase keys, in turn order; the words come from the catalog (`render.phase.<key>`).
const PHASES = ["draw", "standby", "main1", "battle", "main2", "end"];

// EMZ strip on the same 7-column grid: phase in columns 1-2, EMZ over M2 and M4
// (columns 3 and 5), turn number in columns 6-7. The EMZ is shared: your
// emz[0]/[1] are your left/right, the bot's indices are mirrored.
export function midHTML(view, opts) {
  opts = opts || {};
  const yours = view.turn_player === "you";
  const names = opts.names || null;
  const at = PHASES.findIndex((k) => k === view.phase);
  const track = PHASES.map((_, i) => '<i class="' + (i < at ? "done" : i === at ? "cur" : "") + '"></i>').join("");
  const name = at >= 0 ? t("render.phase." + PHASES[at]) : view.phase;
  const turnSr = names && names[yours ? 0 : 1]
    ? t("render.board.turn_of", {name: names[yours ? 0 : 1]})
    : t(yours ? "render.board.turn_you" : "render.board.turn_bot");
  const emzSlot = (mine, theirs, zp) => {
    const c = mine || theirs;
    const hb = opts.hint || {};
    const ctx = {
      mock: opts.mock, stat: true, kb: true,
      actionable: !!(c && c.uid && (opts.actionable || {})[c.uid] != null),
      focus: !!(c && c.uid && c.uid === opts.focus),
      rot: !!(c && (c.pos === "def" || c.pos === "set")),
      hint: (c && c.uid && hb[c.uid]) || null,
    };
    return slotHTML(c, ctx, "emz" + (theirs && !mine ? " bot" : ""), zp);
  };
  const you = view.you.emz || [null, null];
  const bot = view.bot.emz || [null, null];
  return (
    '<div class="phase ' + (yours ? "you" : "bot") + '">' +
    '<span class="sr-only">' + esc(turnSr) + "</span>" +
    '<span class="pname">' + esc(name) + "</span>" +
    '<span class="track" aria-hidden="true">' + track + "</span></div>" +
    emzSlot(you[0], bot[1], (opts.zpick || {}).left) + emzSlot(you[1], bot[0], (opts.zpick || {}).right) +
    '<div class="turnno"><span><i class="mk ' + (yours ? "you" : "bot") + '" aria-hidden="true"></i>' +
    esc(t("render.board.turn")) + "</span><b>" + view.turn + "</b></div>"
  );
}

// Win-chance bar under the turn/phase panel (the switch is off by default, so
// this renders nothing unless the server sends a value). Your share is the
// --you fill; the number carries the meaning, never the colour alone.
export function winchanceHTML(wc) {
  if (!wc || typeof wc.p !== "number") return "";
  const pct = Math.round(wc.p * 100);
  return '<div id="winchance" data-key="winchance" role="img" aria-label="' + esc(t("render.board.winchance", {pct})) + '">' +
    '<div class="wcbar" aria-hidden="true"><i style="width:' + pct + '%"></i></div>' +
    '<span class="wctext">' + pct + "%</span></div>";
}

// Phase buttons inside your bar (idle and battle prompts only).
// hintByIndex: {index: {rank, pct, est}} from "Ask the bot"; showHint adds the
// Hint button here (idle/battle have no sheet, and the bar is always visible).
// undo: {show, enabled} for the practice "Undo your last decision" button.
export function phaseBtnsHTML(prompt, locked, hintByIndex, showHint, undo) {
  if (!prompt || (prompt.kind !== "idle" && prompt.kind !== "battle")) return "";
  const hb = hintByIndex || {};
  const btns = (prompt.options || []).filter((o) => ["to_battle", "to_main2", "end_turn"].includes(o.verb));
  if (!btns.length && !showHint && !(undo && undo.show)) return "";
  const practice = showHint || (undo && undo.show) ? " practice" : "";
  return '<span class="phasebtns' + practice + '">' +
    (showHint ? '<button class="hintbtn sm" data-act="hint" aria-label="' + esc(t("render.board.hint_aria")) + '"' +
      (locked ? " disabled" : "") + ">" + esc(t("render.board.hint")) + "</button>" : "") +
    (undo && undo.show ? '<button class="hintbtn sm" data-act="undo" aria-label="' + esc(t("render.board.undo_aria")) + '"' +
      (undo.enabled ? "" : ' disabled aria-disabled="true"') + ">" + esc(t("render.board.undo")) + "</button>" : "") +
    btns.map((o) => {
    const hint = hb[o.index] || null;
    const label = t(PHASE_BTN_KEYS[o.verb] || "render.board.btn_phase");
    const aria = hint
      ? t("render.board.hint_aria_label", {rank: hint.rank, label, pct: hint.pct})
      : label;
    return '<button class="phbtn' + (o.verb === "end_turn" ? "" : " primary") + (hint ? " hinted" : "") +
      '" data-opt="' + o.index + '"' +
      (locked ? " disabled" : "") + ' aria-label="' + esc(aria) + '">' +
      esc(label) +
      (hint ? '<span class="hintbadge" aria-hidden="true">' + hint.rank + " · " + hint.pct + "%</span>" : "") +
      "</button>";
  }).join("") + "</span>";
}

const PHASE_BTN_KEYS = {to_battle: "render.board.btn_battle", to_main2: "render.board.btn_main2", end_turn: "render.board.btn_end_turn"};

// The pass-until-end-of-turn chip (item 7): visible while the flag is on, with its own Undo.
// The words carry the state (never colour alone) and the button is a 24 px target.
export function passChipHTML(active) {
  if (!active) return "";
  return '<div id="passchip" data-key="passchip" role="status"><span>' + esc(t("render.board.pass_chip")) + " </span>" +
    '<button class="chipbtn" data-act="passturnoff" aria-label="' + esc(t("render.board.pass_stop_aria")) + '">' +
    esc(t("render.board.undo")) + "</button></div>";
}

// The message both controls send; one place so the on/off pair cannot drift.
export function passTurnMsg(on) {
  return {t: "pass_turn", on: !!on};
}

export function barHTML(side, who, opts) {
  opts = opts || {};
  const frac = Math.max(0, Math.min(1, side.lp / 8000));
  const name = opts.name || (who === "you" ? t("render.board.you") : "decklight");
  let right = "";
  if (who === "bot") {
    if (opts.thinking) {
      // A person (room duel) is "choosing"; the bot is "thinking".
      const seconds = Math.max(0, Math.round(opts.thinking.seconds || 0));
      right += '<span class="think"><span class="pulse"></span>' +
        esc(t(opts.thinking.who ? "render.board.choosing" : "render.board.thinking", {s: seconds})) + "</span>";
    }
    const n = (side.hand || []).length;
    right += '<span class="handcount" aria-label="' + esc(t("render.board.hand_count", {name: opts.name || t("render.board.bot"), n})) +
      '"><i></i><i></i><b>' + n + "</b></span>";
    if (opts.pauseShow) {
      // Lucide "pause" / "play" (lucide.dev), ISC licence.
      right += '<button class="iconbtn pausebtn" data-act="pausetoggle" aria-pressed="' + (opts.paused ? "true" : "false") +
        '" aria-label="' + esc(t(opts.paused ? "render.board.resume" : "render.board.pause")) + '">' +
        (opts.paused
          ? '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg>'
          : '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="14" y="4" width="4" height="16" rx="1"/><rect x="6" y="4" width="4" height="16" rx="1"/></svg>') +
        "</button>";
    }
    // Watch's player (opts.noMenu) has no game menu: Watch's own bar holds a replay's controls (speed, Export, close),
    // and the duel's rows (Surrender, Back to lobby, the bot) mean nothing in a replay.
    if (!opts.noMenu) {
      right += '<button class="iconbtn" data-act="gamemenu" aria-label="' + esc(t("render.board.game_menu")) + '">' +
        '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 6h12M4 10h12M4 14h12"/></svg></button>';
    }
  } else {
    right += opts.phaseBtns || "";
    right += '<button class="iconbtn" data-act="log" aria-label="' + esc(t("render.board.open_log")) + '">' +
      '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M4 5h12M4 10h12M4 15h8"/></svg></button>';
  }
  return (
    '<div class="pbar ' + who + (opts.active ? " active" : "") + '" data-key="bar-' + who + '">' +
    '<div class="lpblock"><span class="pname' + (name === "decklight" ? " brand" : "") + '">' + esc(name) + "</span>" +
    '<span class="lp" data-lp="' + side.lp + '">' + side.lp + "</span>" +
    '<span class="lpbar" aria-hidden="true"><i style="width:' + Math.round(frac * 100) + '%"></i></span></div>' +
    '<div class="right">' + right + "</div></div>"
  );
}

// Small thumbnail used by the chain strip.
// Chain links: the controller is a shape (your number in a circle, the bot's in a square seal)
// as well as a colour; a negated link keeps a slash. Spoken as one line per link.
export function chainHTML(chain, mock, negated, opp = "decklight", solving = 0) {
  if (!chain || !chain.length) return "";
  return '<span class="clabel" aria-hidden="true">' + esc(t("render.chain.label")) + "</span>" + chain.map((link, i) => {
    const c = link.card;
    const newest = i === chain.length - 1 ? " new" : "";
    const neg = negated && negated.has(i + 1);
    const bot = link.controller === "bot";
    const said = t("render.chain.said", {
      n: i + 1, card: (c && c.name) || t("render.chain.a_card"), opp, owner: bot ? "bot" : "you", negated: neg ? "yes" : "",
    });
    const title = t("render.chain.title", {card: (c && c.name) || "", negated: neg ? "yes" : ""});
    return '<div class="link ' + (bot ? "bot" : "you") + newest + (neg ? " neg" : "") + (solving === i + 1 ? " solving" : "") + '" role="img" aria-label="' + esc(said) + '"' +
      (c && c.uid ? ' data-uid="' + esc(c.uid) + '"' : "") + ' title="' + esc(title) + '">' +
      thumbHTML(c, mock) + '<span class="cn">' + (i + 1) + "</span>" +
      (neg ? '<span class="negx"></span>' : "") + "</div>";
  }).join("");
}
