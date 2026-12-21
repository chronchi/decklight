// Rooms against people (A2b-3c; spec and approved mockup: docs/ui/mocks/room-ui.md / .html).
// P1 the Multiplayer tab, P2/P3 the waiting room (host / guest), rock-paper-scissors and turn order, room errors.
// Pure HTML builders: app.js owns the state and the data-act handlers.
import {esc} from "./card.js";
import {asText, fieldText, msgText, t} from "../lib/i18n.js";

// EDOPro's hand encoding (1 scissors, 2 rock, 3 paper): the order on screen is rock, paper, scissors.
// The labels stay the catalog keys for the room's own picker; `HANDS` keeps its English words for app.js.
export const HANDS = [[2, "Rock"], [3, "Paper"], [1, "Scissors"]];
const HAND_NAME = {1: "render.room.hand_scissors", 2: "render.room.hand_rock", 3: "render.room.hand_paper"};
const handName = (v) => (HAND_NAME[v] ? t(HAND_NAME[v]) : "");
// Hand icons: Phosphor "hand-fist", "hand-palm", "hand-peace", light weight (phosphoricons.com, MIT licence,
// @phosphor-icons/core 2.1.1), copied as published. Chosen by the user 2026-11-12 over hand-drawn stones and hands.
const ICON = (d) => '<svg class="rsvg" viewBox="0 0 256 256" aria-hidden="true" fill="currentColor"><path d="' + d + '"/></svg>';
export const HAND_ICON = {
  2: ICON("M200,82H182V64a30,30,0,0,0-54-18A30,30,0,0,0,74,64v0A30,30,0,0,0,26,88v40a102,102,0,0,0,204,0V112A30,30,0,0,0,200,82ZM152,46a18,18,0,0,1,18,18V82H136a14.71,14.71,0,0,0-2,.16V64A18,18,0,0,1,152,46ZM86,64a18,18,0,0,1,36,0v40a18,18,0,0,1-36,0ZM38,88a18,18,0,0,1,36,0v16a18,18,0,0,1-36,0Zm180,40a90,90,0,0,1-180,0h0a30,30,0,0,0,42-6,30,30,0,0,0,45.12,3.3A30.18,30.18,0,0,0,140,139.51,45.92,45.92,0,0,0,122,176a6,6,0,0,0,12,0,34,34,0,0,1,34-34,6,6,0,0,0,0-12H152a18,18,0,0,1-18-18V96a2,2,0,0,1,2-2h64a18,18,0,0,1,18,18Z"),
  3: ICON("M188,90a25.8,25.8,0,0,0-14,4.11V60a26,26,0,0,0-40.59-21.51A26,26,0,0,0,82,44V54.11A26,26,0,0,0,42,76v76a86,86,0,0,0,172,0V116A26,26,0,0,0,188,90Zm14,62a74,74,0,0,1-148,0V76a14,14,0,0,1,28,0v44a6,6,0,0,0,12,0V44a14,14,0,0,1,28,0v68a6,6,0,0,0,12,0V60a14,14,0,0,1,28,0v70.39A46.07,46.07,0,0,0,122,176a6,6,0,0,0,12,0,34,34,0,0,1,34-34,6,6,0,0,0,6-6V116a14,14,0,0,1,28,0Z"),
  1: ICON("M210.51,31a26,26,0,0,0-47.63,6.27L148,92.82,133.12,37.28A26,26,0,0,0,82.89,50.74L93.1,88.82,81.21,86.53a26,26,0,0,0-21.37,45.85,25.81,25.81,0,0,0-9.31,15.15,26.66,26.66,0,0,0-.53,5.32V160a78,78,0,0,0,78,78h.6c42.68-.32,77.4-35.71,77.4-78.9v-3.34a53.86,53.86,0,0,0-12-33.82l19.07-71.2A25.83,25.83,0,0,0,210.51,31ZM95.88,37a14,14,0,0,1,25.65,3.38L137,98a26,26,0,0,0-17.23,5.71c-.38-.7-.79-1.39-1.24-2.07a25.72,25.72,0,0,0-12.18-9.85L94.48,47.63A13.94,13.94,0,0,1,95.88,37Zm-33.59,72.2A14,14,0,0,1,78.87,98.3l20.74,4A14,14,0,1,1,94,129.71l-12-2.31-.72-.14-.4-.07-7.63-1.47a14,14,0,0,1-10.89-16.51Zm0,40.72A14,14,0,0,1,78.66,139l1,.2L88.8,141a14,14,0,1,1-5.63,27.42l-10-2a14,14,0,0,1-10.9-16.51ZM194,159.1c0,36.62-29.39,66.63-65.5,66.9a66.06,66.06,0,0,1-64.61-50.26,25.69,25.69,0,0,0,6.92,2.46h0l10,2a26.79,26.79,0,0,0,5.25.53,26,26,0,0,0,21.64-40.34l-.42-.6a26.26,26.26,0,0,0,5.81-3.52q.57,1.06,1.23,2.07a25.86,25.86,0,0,0,16.52,11.15l8.34,1.66A34.3,34.3,0,0,0,138,160a33.85,33.85,0,0,0,9.71,23.8,6,6,0,0,0,8.57-8.4,22,22,0,0,1-3.64-25.86,6,6,0,0,0-4.1-8.75l-15.34-3.07a14,14,0,1,1,5.63-27.42l21.4,4.27A42.12,42.12,0,0,1,194,155.76Zm7.51-111.47-17.36,64.79a53.6,53.6,0,0,0-21.57-9.61l-4.59-.92,16.48-61.5a14,14,0,0,1,27,7.24Z"),
};

const RESCAN = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M16 10a6 6 0 1 1-2-4.5M16 3v3h-3"/></svg>';
const ring = (on) => (on ? '<span class="ring" aria-hidden="true"></span>' : "");

// One room row for both lists (online rooms and the LAN scan): title, an optional notes line, an optional reason
// line, an optional fit line, the rules line, and the row's own control. `attrs` carries the data-act/data-* the
// caller needs. `secondAttrs`/`secondLabel` add a separately operable second control on the card (the Online list's
// "Why ›"): the two buttons stay siblings, so the card itself is not a button and no action is ever nested in another.
export function roomRowHTML(o) {
  const body = '<span class="nm">' + esc(o.title) + "</span>" +
    (o.note ? '<span class="why olnote">' + esc(o.note) + "</span>" : "") +
    (o.why ? '<span class="why">' + esc(o.why) + "</span>" : "") +
    '<span class="meta">' + esc(o.meta || "") + "</span>" +
    (o.fitHTML || o.fit ? '<span class="fit' + (o.fitClass ? " " + o.fitClass : "") + '">' +
      (o.fitHTML || esc(o.fit)) + "</span>" : "") +
    (o.goHTML || o.go ? '<span class="go' + (o.goClass ? " " + o.goClass : "") + '" aria-hidden="true">' +
      (o.goHTML || esc(o.go)) + "</span>" : "");
  if (o.secondAttrs) {
    return '<div role="listitem" class="rowpair"><div class="rowbody">' + body + "</div>" +
      '<button class="rowact"' + o.secondAttrs + ' aria-label="' + esc(o.secondAria || o.secondLabel || "") + '">' +
      esc(o.secondLabel || "") + "</button></div>";
  }
  return '<div role="listitem"><button' + (o.attrs || "") + (o.disabled ? " disabled" : "") +
    (o.aria ? ' aria-label="' + esc(o.aria) + '"' : "") + ">" + body + "</button></div>";
}

// P1. o: {deck (picker HTML), paste (paste box HTML), name, form: {address, password, showPw, err, busy},
//         rooms (null = never scanned), scanning, scanErr, note (a refused room request, or null),
//         head (false when the caller already rendered the h2/intro and the Online/Local tabs)}
export function peopleHTML(o) {
  const f = o.form;
  let h = (o.head === false ? "" : '<h2 class="sr-only">' + esc(t("render.room.multiplayer")) + "</h2>" +
    '<p class="tabintro">' + esc(t("render.room.intro")) + "</p>") + o.deck + o.paste;
  h += '<section class="field-group"><label class="flabel" for="rname">' + esc(t("render.room.your_name")) + "</label>" +
    '<input id="rname" class="rinput" maxlength="20" autocomplete="nickname" spellcheck="false" value="' +
    esc(o.name) + '"></section>';
  if (o.note) h += '<p class="ferr" role="alert">' + esc(o.note) + "</p>";
  h += '<section class="rhost" aria-labelledby="rh-h"><h3 id="rh-h">' + esc(t("render.room.host")) + "</h3>" +
    "<p>" + esc(t("render.room.host_note")) + "</p>" +
    '<button class="rbtn" data-act="roomhost"' + (f.busy ? " disabled" : "") +
    (f.busy === "host" ? ' aria-busy="true">' + esc(t("render.room.opening")) : ">" + esc(t("render.room.host_btn"))) + "</button></section>";
  const bad = !!f.err;
  h += '<section class="rsec" aria-labelledby="rj-h"><h3 id="rj-h">' + esc(t("render.room.join_by_address")) + "</h3>" +
    '<div class="rfield"><label for="raddr">' + esc(t("render.room.address")) + "</label>" +
    '<input id="raddr" class="rinput mono" inputmode="url" autocapitalize="off" autocomplete="off" spellcheck="false"' +
    ' placeholder="192.0.2.20:7911" value="' + esc(f.address) + '"' +
    (bad ? ' aria-invalid="true" aria-describedby="raddr-err"' : ' aria-describedby="raddr-hint"') + ">" +
    (bad ? '<p id="raddr-err" class="ferr" role="alert">' + esc(f.err) + "</p>"
      : '<p id="raddr-hint" class="rhint">' + esc(t("render.room.address_hint")) + "</p>") +
    "</div>" +
    // Show/Hide sits inside the field and Join ends the same row (no lone button on a row of its own).
    '<div class="rfield"><label for="rpw">' + esc(t("render.room.password")) + '</label><div class="pwrow"><div class="pwbox">' +
    '<input id="rpw" class="rinput" type="' + (f.showPw ? "text" : "password") + '" maxlength="20" autocomplete="off"' +
    ' spellcheck="false" placeholder="' + esc(t("render.room.password_placeholder")) + '" value="' + esc(f.password) + '">' +
    '<button class="pwshow" data-act="roompw" aria-pressed="' + !!f.showPw + '" aria-label="' + esc(t("render.room.show_password_aria")) + '">' +
    esc(t(f.showPw ? "render.room.hide" : "render.room.show")) + "</button></div>" +
    '<button class="rbtn" data-act="roomjoin"' + (f.busy ? " disabled" : "") +
    (f.busy === "join" ? ' aria-busy="true">' + esc(t("render.room.joining")) : ">" + esc(t("render.room.join_btn"))) + "</button></div></div></section>";
  let list;
  if (o.scanning && !(o.rooms && o.rooms.length)) list = '<p class="rnote">' + ring(true) + esc(t("render.room.looking")) + "</p>";
  else if (o.scanErr) list = '<p class="rnote">' + esc(o.scanErr) + "</p>";
  else if (o.rooms && o.rooms.length) {
    list = '<div class="nearby" role="list">' + o.rooms.map((r) => roomRowHTML({
      title: r.name,
      meta: [r.seats ? r.seats[0] + "/" + r.seats[1] : "", asText(r.rule), r.address].filter(Boolean).join(" · "),
      go: t("render.room.join_btn"),
      attrs: ' data-act="roomjoinaddr" data-addr="' + esc(r.address) + '"',
      aria: t("render.room.join_room_aria", {name: r.name, rule: asText(r.rule), address: r.address}),
      disabled: !!f.busy,
    })).join("") + "</div>";
  } else list = '<p class="rnote">' + esc(t("render.room.no_rooms")) + "</p>";
  h += '<section class="rsec" aria-labelledby="rn-h"><div class="rhd"><h3 id="rn-h">' + esc(t("render.room.nearby")) + "</h3>" +
    '<button class="iconbtn' + (o.scanning ? " spin" : "") + '" data-act="roomscan" aria-label="' + esc(t("render.room.scan_again_aria")) + '"' +
    (o.scanning ? ' aria-busy="true"' : "") + ">" + RESCAN + "</button></div>" +
    '<div aria-live="polite">' + list + "</div></section>";
  return h;
}

function seatsHTML(r, ui, created = false) {
  const guest = r.role === "guest";
  const rows = (r.seats || []).map((s, i) => {
    if (!s) {
      return '<li class="open"><span class="who">' + esc(t(created ? "online.create.waiting_opp" : "render.room.open_seat")) +
        '</span><span class="deck">' + esc(t(created ? "online.create.second_seat" : "render.room.waiting_player")) +
        '</span><span class="st wait">' + esc(t("render.room.empty")) + "</span></li>";
    }
    const tags = t("render.room.seat_tags", {you: s.you ? "yes" : "", host: s.host ? "yes" : ""});
    const deck = s.you ? (ui.deckLabel || s.deck_name || t("render.room.your_deck")) : t("render.room.deck_hidden");
    // The host's Start is its own ready (server room.rs RoomCmd::Start): its seat says so, not "Not ready".
    const st = s.ready ? '<span class="st ok">' + esc(t("render.room.ready")) + "</span>"
      : s.host ? '<span class="st wait">' + esc(t("render.room.starts")) + "</span>"
        : '<span class="st wait">' + esc(t(s.you ? "render.room.not_ready" : "render.room.choosing_deck")) + "</span>";
    return '<li data-key="seat' + i + '"><span class="who">' + (s.you ? '<span class="you-dot" aria-hidden="true"></span>' : "") +
      esc(s.name || t("render.room.duelist")) + (tags ? " <small>" + esc(tags) + "</small>" : "") + '</span><span class="deck">' + esc(deck) +
      "</span>" + st + "</li>";
  }).join("");
  const me = (r.seats || []).find((s) => s && s.you);
  const myReady = guest && me && me.ready;
  return '<ul class="seats" aria-label="' + esc(t("render.room.seats_aria")) + '">' + rows + "</ul>" + (guest && r.state === "waiting"
    ? '<button class="rbtn' + (myReady ? " quiet" : "") + ' wide" data-act="roomready" aria-pressed="' + !!myReady + '">' +
      esc(t(myReady ? "render.room.not_ready" : "render.room.ready_btn")) + "</button>"
    : "");
}

function fairHTML(r) {
  return '<div class="fair"><p>' + esc(t("render.room.fair_note")) + "</p>" + (r.note ? "<p>" + esc(asText(r.note)) + "</p>" : "") + "</div>";
}

// ---------------------------------------------------------------- the match (plan §7)

/** The three piles of a siding deck as fresh arrays: the sheet never edits a frame in place. */
export function sideDeck(d) {
  return {
    main: [...((d && d.main) || [])],
    extra: [...((d && d.extra) || [])],
    side: [...((d && d.side) || [])],
  };
}

function counts(list) {
  const out = new Map();
  for (const code of list) out.set(code, (out.get(code) || 0) + 1);
  return out;
}

function sameCounts(a, b) {
  if (a.size !== b.size) return false;
  for (const [code, n] of a) if (b.get(code) !== n) return false;
  return true;
}

/**
 * Multirole's side-deck rule (Sidedecking.cpp:85-112) as the sheet checks it before anything is sent: the main and
 * the extra counts are unchanged and the cards are the same multiset, so a card can only have moved between main and
 * side, or extra and side. `null` = the deck may be sent; otherwise `{msg, args}` is the reason to show.
 */
export function sideIllegal(deck, original) {
  if (!deck || !original) return {msg: "match.side.reason.missing", args: {}};
  if (deck.main.length !== original.main.length) {
    return {msg: "match.side.reason.main", args: {n: original.main.length, now: deck.main.length}};
  }
  if (deck.extra.length !== original.extra.length) {
    return {msg: "match.side.reason.extra", args: {n: original.extra.length, now: deck.extra.length}};
  }
  const was = counts([...original.main, ...original.extra, ...original.side]);
  const now = counts([...deck.main, ...deck.extra, ...deck.side]);
  if (!sameCounts(was, now)) return {msg: "match.side.reason.cards", args: {}};
  return null;
}

/** Swap card `i` of pile `from` with card `j` of pile `to`. Only main↔side and extra↔side are legal: a main↔extra
 *  swap changes a count the server keeps fixed. `null` = not a legal pair or out of range. */
export function sideSwap(deck, from, to, i, j) {
  const pair = (from === "side" && (to === "main" || to === "extra")) || (to === "side" && (from === "main" || from === "extra"));
  if (!pair) return null;
  const a = deck && deck[from];
  const b = deck && deck[to];
  if (!Array.isArray(a) || !Array.isArray(b)) return null;
  if (!(i >= 0 && i < a.length && j >= 0 && j < b.length)) return null;
  const out = sideDeck(deck);
  out[from][i] = b[j];
  out[to][j] = a[i];
  return out;
}

/** The cards a deck actually plays: the main and the extra (the side is the reserve). */
function played(d) {
  return [...((d && d.main) || []), ...((d && d.extra) || [])];
}

/**
 * The swap summary against the registered deck (plan E): what the draft now plays that the registered deck did not,
 * and what it lost, with multiplicities. Piles are compared as main+extra (a card moved to the side left the deck).
 * `{in: [[code, n]], out: [[code, n]]}`; both lists are empty for an unchanged deck.
 */
export function sideDiff(registered, deck) {
  const was = counts(played(registered));
  const now = counts(played(deck));
  const inn = [];
  const out = [];
  for (const [code, n] of now) {
    const d = n - (was.get(code) || 0);
    if (d > 0) inn.push([code, d]);
  }
  for (const [code, n] of was) {
    const d = n - (now.get(code) || 0);
    if (d > 0) out.push([code, d]);
  }
  const order = (a, b) => b[1] - a[1] || a[0] - b[0];
  return {in: inn.sort(order), out: out.sort(order)};
}

/** The visible card list as one row per code with its copies: `[{code, n, i}]`, `i` = the first copy's index. */
export function sideRows(list) {
  const rows = [];
  const at = new Map();
  (list || []).forEach((code, i) => {
    if (at.has(code)) rows[at.get(code)].n += 1;
    else { at.set(code, rows.length); rows.push({code, n: 1, i}); }
  });
  return rows;
}

/** The codes of `pile` the draft holds more copies of than the registered deck: they came from the side. */
export function sideFrom(registered, deck, pile) {
  const was = counts((registered && registered[pile]) || []);
  const now = counts((deck && deck[pile]) || []);
  const out = new Set();
  for (const [code, n] of now) if (n > (was.get(code) || 0)) out.add(code);
  return out;
}

/** Push a deck on the undo stack (bounded, newest last). */
export function sidePush(history, deck) {
  const h = (history || []).concat([sideDeck(deck)]);
  return h.length > 40 ? h.slice(h.length - 40) : h;
}

/** Pop the undo stack: `{deck, history}` for the deck to restore, or null when there is nothing to undo. */
export function sideUndo(history) {
  if (!history || !history.length) return null;
  return {deck: sideDeck(history[history.length - 1]), history: history.slice(0, -1)};
}

/** Whether every card of `target` is in the draft's piles (so an exact pile restore can be made from it). */
export function sideAvailable(target, deck) {
  if (!target || !deck) return false;
  const have = counts([...deck.main, ...deck.extra, ...deck.side]);
  for (const [code, n] of counts([...target.main, ...target.extra, ...target.side])) {
    if ((have.get(code) || 0) < n) return false;
  }
  return true;
}

/** The exact piles a game was played with, from the frame's `games` list, or null. */
export function sideGame(games, n) {
  const game = (games || []).find((g) => Number(g.game) === Number(n));
  return game ? sideDeck(game.deck) : null;
}

/** Seconds as a countdown clock (`2:00`, `0:07`). */
export function clock(secs) {
  const s = Math.max(0, Math.round(Number(secs) || 0));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

/** The match score line under the room's title: the length, the duel and the score (plan §7.1). */
export function matchLineHTML(r, opp) {
  const m = r && r.match;
  if (!m) return "";
  const bo = Number(m.best_of) || 1;
  if (bo <= 1) return '<p class="matchline"><span class="ml">' + esc(t("match.single")) + "</span></p>";
  return '<p class="matchline"><span class="ml">' + esc(t("match.best_of", {n: bo})) + "</span>" +
    '<span class="mscore" role="img" aria-label="' +
    esc(t("match.score_aria", {you: m.you, opp: m.opponent, name: opp || t("render.room.your_opponent")})) + '">' +
    "<b>" + esc(String(m.you)) + "</b><span aria-hidden=\"true\"> — </span><b>" + esc(String(m.opponent)) + "</b></span>" +
    '<span class="mduel">' + esc(t("match.duel", {n: m.duel || 1})) + "</span></p>";
}

/** One summary item list: `Evenly Matched ×2, Dark Ruler No More ×1`. */
function diffText(pairs, name) {
  return pairs.map(([code, n]) => name(code) + (n > 1 ? " ×" + n : "")).join(", ");
}

/** The chooser sentence for a siding step (plan item 5): derived from the previous result, never a looser guess. */
function chooserText(s, opp) {
  const n = Number(s.after) || 1;
  const prev = s.previous_result || null;
  const chooser = s.chooser || null;
  if (!chooser) return "";
  const who = opp || t("render.room.your_opponent");
  if (prev && prev.winner === "opponent") return t("match.side.choose.you_lost", {n});
  if (prev && prev.reason === "draw") {
    return chooser === "you" ? t("match.side.choose.draw_you", {n}) : t("match.side.choose.draw_opp", {n, name: who});
  }
  if (chooser === "you") return t("match.side.choose.you", {n});
  return t("match.side.choose.opp", {name: who});
}

/**
 * The siding sheet (plan §7.2 and item E; mock ux/5): the match score and time left, who chooses the turn order,
 * the swap summary against the registered deck, Undo / "As game N" / "As registered", the three piles as one row per
 * card with its copies, "from side" tags, and Done disabled until the deck keeps the server's invariant.
 * ui: {deck, original, registered, games, previous_result, chooser, match, pile, sel: {pile, i}|null, note, opp,
 *      history, pending, locked, accepted, name(code)}
 */
export function sidingHTML(s, ui) {
  const name = (code) => (ui.name ? ui.name(code) : "#" + code);
  const deck = ui.deck || sideDeck(s.deck);
  const original = ui.original || sideDeck(s.original);
  const registered = ui.registered ? sideDeck(ui.registered) : original;
  const games = ui.games || s.games || [];
  const opp = ui.opp || t("render.room.your_opponent");
  const bad = sideIllegal(deck, registered);
  const pile = ["main", "extra", "side"].includes(ui.pile) ? ui.pile : "main";
  const accepted = !!(s.accepted || ui.accepted);
  const locked = !!(s.locked || ui.locked);
  const pending = !!(ui.pending || s.pending || (locked && !accepted));
  const frozen = accepted || pending || locked;
  const history = ui.history || [];
  const after = Number(s.after) || 1;
  const gameN = after + 1;   // `after` is the previous game; this step prepares the next one
  const prevDeck = sideGame(games, after);
  const canPrev = !!prevDeck && sideAvailable(prevDeck, deck) && !frozen;

  const title = gameN > 1 ? t("match.side.title_game", {n: gameN}) : t("match.side.title");
  const m = ui.match || null;
  const score = m && Number(m.best_of) > 1
    ? '<span>' + esc(t("match.side.match", {you: m.you, opp: m.opponent, name: opp})) + "</span>" : "";
  const left = '<span id="sidetime">' + esc(t("match.side.time_left", {time: clock(s.seconds_left)})) + "</span>";
  const chooser = chooserText(Object.assign({}, s, {previous_result: ui.previous_result || s.previous_result,
    chooser: ui.chooser || s.chooser, after}), opp);

  // The summary: the draft against the registered deck. The signs are text, so the meaning never rests on colour.
  const diff = sideDiff(registered, deck);
  const nIn = diff.in.reduce((n, [, k]) => n + k, 0);
  const nOut = diff.out.reduce((n, [, k]) => n + k, 0);
  const balance = (nIn || nOut ? t("match.side.balance_swap", {in: nIn, out: nOut}) : t("match.side.same")) +
    " · " + t("match.side.balance_sizes", {main: deck.main.length, extra: deck.extra.length, side: deck.side.length});
  const summary = '<div class="sdsum" aria-label="' + esc(t("match.side.summary_aria")) + '">' +
    (diff.in.length ? '<span class="in">' + esc(diffText(diff.in, name)) + "</span>" : "") +
    (diff.out.length ? '<span class="outx">' + esc(diffText(diff.out, name)) + "</span>" : "") +
    '<span class="bal">' + esc(balance) + "</span></div>";

  const tools = '<div class="sdtools">' +
    '<button class="rbtn" data-act="sideundo"' + (history.length && !frozen ? "" : " disabled") + ">" +
    esc(t("match.side.undo")) + "</button>" +
    '<button class="rbtn" data-act="sideasgame"' + (canPrev ? "" : " disabled") + ">" +
    esc(t("match.side.as_game", {n: after})) + "</button>" +
    '<button class="rbtn" data-act="sidereset"' + (frozen ? " disabled" : "") + ">" +
    esc(t("match.side.as_registered")) + "</button></div>" +
    (canPrev || frozen ? "" : '<p class="rhint">' + esc(games.some((g) => Number(g.game) === after)
      ? t("match.side.as_game_unavailable", {n: after}) : t("match.side.as_game_missing", {n: after})) + "</p>");

  const tabs = '<div class="seg sdseg" role="tablist" aria-label="' + esc(t("match.side.piles_aria")) + '">' +
    [["main", "match.side.main"], ["extra", "match.side.extra"], ["side", "match.side.side"]].map(([p, key]) =>
      '<button role="tab" aria-selected="' + (p === pile) + '" class="' + (p === pile ? "sel" : "") +
      '" data-act="sidepile" data-pile="' + p + '">' + esc(t(key)) + ' <span class="dkn">' + deck[p].length + "</span></button>").join("") +
    "</div>";

  const from = pile === "side" ? new Set() : sideFrom(registered, deck, pile);
  const selected = ui.sel && ui.sel.pile === pile ? ui.sel.i : -1;
  const rows = sideRows(deck[pile]).map((row) => {
    const on = selected >= 0 && deck[pile][selected] === row.code;
    const tag = from.has(row.code) ? '<span class="tag">' + esc(t("match.side.from_side")) + "</span>" : "";
    return '<li><button class="dkcard' + (on ? " on" : "") + '" aria-pressed="' + on + '"' + (frozen ? " disabled" : "") +
      ' data-act="sidepick" data-pile="' + pile + '" data-i="' + row.i + '"><span class="dkcn">' + esc(name(row.code)) +
      (row.n > 1 ? " ×" + row.n : "") + "</span>" + tag + (on ? '<span class="dkcx" aria-hidden="true">●</span>' : "") +
      "</button></li>";
  }).join("");

  // The countdown is not a live region: it changes every second and AT would read it each time (the sheet's opening
  // and our deck going in are announced through `say`).
  // The header carries the countdown while the sheet is editable; the line under it speaks only when the deck is on
  // its way or in (the mock's own layout, ux/5).
  let status = "";
  if (pending) {
    status = '<p class="rnote" id="sidestate">' + esc(diff.in.length || diff.out.length
      ? t("match.side.pending", {name: opp}) : t("match.side.sent", {name: opp})) + "</p>";
  } else if (accepted) {
    status = '<p class="rnote" id="sidestate">' + esc(t("match.side.accepted", {name: opp})) + "</p>";
  }
  let bar = "";
  if (ui.sel && !frozen) {
    const key = ui.sel.pile === "side" ? "match.side.pick_to" : "match.side.pick_back";
    bar = '<p class="sidebar" role="status">' +
      esc(t(key, {card: name(deck[ui.sel.pile][ui.sel.i])})) +
      '<button class="linkbtn" data-act="sidecancel">' + esc(t("match.side.cancel")) + "</button></p>";
  }
  const reason = bad && !frozen ? '<p class="ferr" role="alert">' + esc(t(bad.msg, bad.args)) + "</p>" : "";
  const note = !frozen && ui.note ? '<p class="ferr" role="alert">' + esc(ui.note) + "</p>" : "";
  return '<section class="siding" aria-labelledby="sd-h"><h2 id="sd-h">' + esc(title) + "</h2>" +
    (score || '<span>' + left + '</span>' ? '<p class="sdtop">' + score + left + "</p>" : "") +
    (chooser ? '<p class="sdtop sdwho">' + esc(chooser) + "</p>" : "") +
    summary + tools + status + tabs +
    '<ul class="dkcards sdlist" aria-label="' + esc(t("match.side.list_aria")) + '">' + rows + "</ul>" + bar + note + reason +
    '<div class="sdfoot"><button class="rbtn primary" data-act="sidesend"' + (bad || frozen ? " disabled" : "") + ">" +
    esc(t("match.side.done")) + "</button>" +
    '<button class="rbtn quiet" data-act="roomleave">' + esc(t("match.side.leave")) + "</button></div></section>";
}

/** The match's final line in the game-over box: `Match 2–1` (plan §7.1). */
export function matchFinalHTML(m) {
  if (!m || Number(m.best_of) <= 1) return "";
  return '<p class="mfinal">' + esc(t("match.box.score", {you: m.you, opp: m.opponent})) + "</p>";
}

// The status line: words first, the ring only marks "waiting".
function statusText(r, opp) {
  if (r.state === "connecting") return [r.role === "host" ? t("render.room.opening_room") : t("render.room.connecting", {server: r.server || ""}), true];
  if (r.state === "starting") return [t("render.room.starting"), true];
  if (r.state === "dueling") return [r.ask ? t("render.room.duel_starting") : t("render.room.starting"), !r.ask];
  if (r.state === "siding") return [t("match.side.status"), false];
  if (r.state === "ended") return [t("render.room.over"), false];
  if (r.role === "host") {
    if (!opp) return [t("render.room.waiting_player_ellipsis"), true];
    return opp.ready ? [t("render.room.opp_ready", {name: opp.name}), false]
      : [t("render.room.opp_joined", {name: opp.name}), true];
  }
  const me = (r.seats || []).find((s) => s && s.you);
  return me && me.ready ? [t("render.room.ready_waiting_host"), true]
    : [t("render.room.joined", {server: r.server || ""}), false];
}

function askHTML(r, opp) {
  const oppName = (opp && opp.name) || t("render.room.your_opponent");
  if (r.ask === "rps") {
    let last = "";
    if (r.hand_result) {
      const [mine, theirs] = r.hand_result;
      last = mine === theirs
        ? '<p class="rnote">' + esc(t("render.room.threw_both", {hand: handName(mine)})) + "</p>"
        : '<p class="rnote">' + esc(t("render.room.threw_you", {mine: handName(mine), opp: oppName, theirs: handName(theirs)})) + "</p>";
    }
    return '<section class="rask" aria-labelledby="ra-h"><h3 id="ra-h">' + esc(t("render.room.rps")) + "</h3>" +
      "<p>" + esc(t("render.room.rps_note")) + "</p>" + last +
      '<div class="hands" role="group" aria-labelledby="ra-h">' +
      HANDS.map(([v]) => '<button class="rbtn quiet" data-act="roomrps" data-hand="' + v + '">' + HAND_ICON[v] + "<span>" +
        esc(handName(v)) + "</span></button>").join("") +
      "</div></section>";
  }
  if (r.ask === "first") {
    let won = "";
    if (r.hand_result) {
      const [mine, theirs] = r.hand_result;
      won = "<p>" + esc(t("render.room.threw_choose", {mine: handName(mine), opp: oppName, theirs: handName(theirs)})) + "</p>";
    }
    return '<section class="rask" aria-labelledby="rf-h"><h3 id="rf-h">' + esc(t("render.room.who_first")) + "</h3>" + won +
      '<div class="hands two"><button class="rbtn" data-act="roomfirst" data-tp="1">' + esc(t("render.room.go_first")) + "</button>" +
      '<button class="rbtn quiet" data-act="roomfirst" data-tp="0">' + esc(t("render.room.go_second")) + "</button></div></section>";
  }
  if (r.state === "dueling" && r.hand_result) {
    const [mine, theirs] = r.hand_result;
    return '<p class="rnote">' + esc(mine === theirs
      ? t("render.room.threw_you", {mine: handName(mine), opp: oppName, theirs: handName(theirs)})
      : t("render.room.threw_waiting", {mine: handName(mine), opp: oppName, theirs: handName(theirs)})) + "</p>";
  }
  return "";
}

// R9 (plan 2026-12-13-create-room rev 2): the owner's room is the app's own room on a public server. Its rules come
// from the acknowledged HostInfo, field by field: the text's pool word says "both" for any pool above TCG, so the
// summary reads the acknowledged `pool`/`mode`/`best_of`/`start_lp` instead. The lock is the password flag, and the
// notes are public text: escaped here, never drawn as markup.
function ownerRules(r) {
  const rules = r.rules;
  if (!rules) return "";
  if (Array.isArray(rules)) return rules.map((m) => msgText(m)).filter(Boolean).join(" · ");
  if (typeof rules !== "object" || !rules.mode) return fieldText(rules, "text");
  const bits = [];
  const bo = Number(rules.best_of) || 0;
  if (bo > 1) bits.push(t("online.ui.best_of", {n: bo}));
  else if (bo === 1) bits.push(t("online.deck.single"));
  if (Number(rules.lflist) === 0) bits.push(t("online.ui.no_banlist"));
  else if (rules.lflist_name) bits.push(String(rules.lflist_name));
  if (rules.pool) bits.push(t("online.rule.pool." + rules.pool));
  bits.push(t("online.rule." + rules.mode));
  if (Number(rules.start_lp) > 0) bits.push(t("online.rule.lp", {n: rules.start_lp}));
  return bits.filter(Boolean).join(" · ");
}

function ownerFactsHTML(r) {
  return '<div class="crfacts">' +
    '<span class="k">' + esc(t("online.create.room_rules")) + '</span><span class="v">' + esc(ownerRules(r)) + "</span>" +
    '<span class="k">' + esc(t("online.create.room_password")) + '</span><span class="v">' +
    esc(t(r.password ? "online.create.room_password_set" : "online.create.room_password_none")) + "</span>" +
    '<span class="k">' + esc(t("online.create.room_notes")) + '</span><span class="v">' +
    esc(r.notes ? String(r.notes) : t("online.create.room_no_notes")) + "</span></div>";
}

// P2 / P3 and the error card. r: the last room frame; ui: {closeArm, copied, note, deckLabel}
export function roomHTML(r, ui) {
  const host = r.role === "host";
  // R9: a room this app created on an EDOPro server. The wire says role "host" (the host controls), origin "created".
  const created = host && r.origin === "created";
  const opp = (r.seats || []).find((s) => s && !s.you) || null;
  const title = host ? t("render.room.your_room")
    : (r.state === "connecting" ? t("render.room.joining_room") : (opp && opp.host ? t("render.room.room_of", {name: opp.name}) : r.name || t("render.room.room")));
  const leaveLabel = host && !created ? t(ui.closeArm ? "render.room.tap_again_close" : "render.room.close") : t("render.room.leave");
  let h = '<div id="lobby" class="roomview"><div class="lscroll">';
  // The siding sheet owns the screen between duels (plan §7.2, ux five E): its header carries the score, the time and
  // who chooses, and its footer carries Leave, so the room shell's own header and status would only repeat them.
  const sidingStep = !!r.siding;
  if (!sidingStep) {
    h += '<header class="rtop"><h1>' + esc(title) + '</h1><button class="rbtn quiet' + (ui.closeArm ? " confirm" : "") +
      '" data-act="roomleave">' + esc(leaveLabel) + "</button></header>";
    if (ui.closeArm && opp) h += '<p class="rnote" role="status">' + esc(t("render.room.close_confirm", {name: opp.name})) + "</p>";
    if (created) {
      const note = r.note ? fieldText(r.note, "text")
        : t("online.create.room_note", {server: r.server_name || r.server || t("render.room.room")});
      h += '<p class="rnote">' + esc(note) + "</p>";
    }
  }
  if (r.error && r.state === "ended") {
    // A guest that got the room's rules had joined: the room closed on them, the join itself worked.
    const head = r.role === "host" || r.rules ? t("render.room.room_closed") : t("render.room.could_not_join", {server: r.server || t("render.room.room")});
    h += '<div class="err" role="alert"><span class="t">' + esc(head) + "</span><p>" + esc(fieldText(r.error, "text")) + "</p>" +
      '<button class="rbtn quiet" data-act="roomleave">' + esc(t("render.room.back")) + "</button></div>";
    return h + "</div></div>";
  }
  const [st, waiting] = statusText(r, opp);
  const ask = askHTML(r, opp);
  const match = matchLineHTML(r, opp && opp.name);
  if (sidingStep) {
    // Nothing above the sheet: it says whose room, the score, the time left and who chooses.
  } else if (host) {
    h += '<section class="room" aria-label="' + esc(t("render.room.room_aria")) + '"><div class="top">' +
      (created ? "" : '<span class="title">' + esc(r.name || t("render.room.your_room")) + "</span>") +
      '<span class="status" role="status" aria-live="polite">' + ring(waiting) + esc(st) + "</span></div>" + match;
    if (created) {
      // No LAN hint and no address to copy (R9): the room is listed on the server, not reachable on this network.
      h += ownerFactsHTML(r);
    } else {
      if ((r.addresses || []).length) {
        h += '<p class="rnote">' + esc(t("render.room.join_at")) + "</p>" + r.addresses.map((a, i) =>
          '<div class="addr"><code id="raddr' + i + '">' + esc(a) + '</code><button class="rbtn quiet small" data-act="roomcopy"' +
          ' data-addr="' + esc(a) + '" aria-label="' + esc(t("render.room.copy_aria", {addr: a})) + '">' +
          esc(t(ui.copied === a ? "render.room.copied" : "render.room.copy")) + "</button></div>").join("");
      } else if (r.state !== "connecting") {
        h += '<p class="rnote">' + esc(t("render.room.no_network")) + "</p>";
      }
      if (r.rules && (r.rules.text || r.rules.msg)) h += '<div class="facts"><span class="rnote">' + esc(t("render.room.rules")) +
        '</span><span class="rule">' + esc(fieldText(r.rules, "text")) + "</span></div>";
      h += fairHTML(r);
    }
    h += "</section>";
  } else {
    h += '<p class="status" role="status" aria-live="polite">' + ring(waiting) + esc(st) + "</p>" + match;
    if (r.rules && (r.rules.text || r.rules.msg)) h += '<div class="facts"><span class="rnote">' + esc(t("render.room.rules")) +
      '</span><span class="rule">' + esc(fieldText(r.rules, "text")) + "</span></div>";
  }
  if (ui.note) h += '<p class="ferr" role="alert">' + esc(ui.note) + "</p>";
  if (ask) h += ask;
  // The siding step owns the screen between duels (plan §7.2): the sheet, never a game-over box.
  else if (r.siding) {
    h += sidingHTML(r.siding, {
      deck: ui.side && ui.side.deck, original: ui.side && ui.side.original, pile: ui.side && ui.side.pile,
      sel: ui.side && ui.side.sel, accepted: r.siding.accepted, locked: r.siding.locked, name: ui.name,
      opp: opp && opp.name, note: ui.side && ui.side.note, match: r.match,
      registered: ui.side && ui.side.registered, games: ui.side && ui.side.games,
      previous_result: ui.side && ui.side.previous, chooser: ui.side && ui.side.chooser,
      history: ui.side && ui.side.history, pending: ui.side && ui.side.pending,
    });
  } else if (r.state !== "connecting" && r.state !== "dueling") h += seatsHTML(r, ui, created);
  if (!host && !sidingStep) h += fairHTML(r);
  h += "</div>";
  if (host) {
    if (created) {
      // R9/R3: the owner's Start is the server's own start authority; when the room is gone, create it again.
      if (r.recreate) {
        h += '<div id="startwrap"><button id="startbtn" data-act="roomrecreate">' +
          esc(t("online.create.create_again")) + "</button></div>";
      } else if (r.state === "waiting" || r.state === "starting") {
        const pending = r.state === "starting" || !!r.starting;
        const can = !pending && r.state === "waiting" && !!r.start_ready;
        h += '<div id="startwrap"><button id="startbtn" data-act="roomstart"' + (can ? "" : " disabled") +
          (pending ? ' aria-busy="true">' + esc(t("render.room.starting_btn")) : ">" + esc(t("render.room.start"))) + "</button>" +
          (pending ? "" : '<p class="rhint center">' + esc(t("online.create.start_hint")) + "</p>") + "</div>";
      } else if (r.state === "ended") {
        h += '<div id="startwrap"><button id="startbtn" data-act="roomback">' +
          esc(t("render.room.back_to_room")) + "</button></div>";
      }
    } else if (r.state === "waiting" || r.state === "starting") {
      const can = r.state === "waiting" && opp && opp.ready;
      h += '<div id="startwrap"><button id="startbtn" data-act="roomstart"' + (can ? "" : " disabled") +
        (r.state === "starting" ? ' aria-busy="true">' + esc(t("render.room.starting_btn")) : ">" + esc(t("render.room.start"))) + "</button>" +
        (can || r.state === "starting" ? "" : '<p class="rhint center">' + esc(t("render.room.start_hint")) + "</p>") + "</div>";
    } else if (r.state === "ended") {
      h += '<div id="startwrap"><button id="startbtn" data-act="roomback">' + esc(t("render.room.back_to_room")) + "</button></div>";
    }
  } else if (r.state === "ended") {
    h += '<div id="startwrap"><button id="startbtn" data-act="roomback">' + esc(t("render.room.back_to_room")) + "</button></div>";
  }
  return h + "</div>";
}

// The game-over box for a room duel (P6). m: the final state frame; ask: the room's current ask; match: the match
// score (plan §7.1: the box is reachable only at the match's end, never between duels).
export function roomOverHTML(m, ask, match) {
  const opp = (m.room && m.room.opponent) || t("render.room.opponent");
  const mm = match || m.match || null;
  const w = m.result.winner;
  const win = w === "you";
  const decided = !!(mm && Number(mm.best_of) > 1);
  const head = decided
    ? (win ? t("match.box.won") : w === "opponent" ? t("match.box.lost", {name: opp}) : t("match.box.drawn"))
    : win ? t("render.room.victory")
      : w === "opponent" ? t("render.room.defeat")
        : m.result.reason === "disconnect" ? t("render.room.duel_ended") : t("render.room.draw");
  const why = m.result.text ? m.result.text
    : m.result.reason === "surrender" ? (win ? t("render.room.opp_surrendered", {opp}) : t("render.room.you_surrendered"))
      : m.result.reason === "disconnect" ? (win ? t("render.room.opp_left", {opp}) : t("render.room.connection_lost")) : "";
  const rematch = ask === "rematch"
    ? '<p class="reason">' + esc(t("render.room.rematch_ask", {opp})) + "</p>" +
      '<div class="row"><button class="bigbtn primary" data-act="roomrematch" data-yes="1">' + esc(t("render.room.rematch")) + "</button>" +
      '<button class="bigbtn" data-act="roomrematch" data-yes="0">' + esc(t("render.room.no_thanks")) + "</button></div>"
    : "";
  return '<div id="gameover" data-key="gameover" role="alertdialog" aria-modal="true" tabindex="-1" aria-label="' + esc(head) + '">' +
    '<div class="box ' + (win ? "win" : "loss") + '">' +
    '<div class="kicker">' + esc(t("render.room.duel_over", {n: m.view.turn})) + "</div><h2>" + esc(head) + "</h2>" +
    matchFinalHTML(mm) +
    '<p class="reason">' + esc(why) + "</p>" +
    '<div class="score"><span class="you">' + esc(t("render.board.you")) + "<b>" + m.view.you.lp + "</b></span>" +
    '<span class="bot">' + esc(opp) + "<b>" + m.view.bot.lp + "</b></span></div>" + rematch +
    '<div class="row"><button class="bigbtn' + (rematch ? "" : " primary") + '" data-act="roomback">' + esc(t("render.room.back_to_room")) + "</button>" +
    '<button class="bigbtn" data-act="roomleave">' + esc(t("render.room.leave_room")) + "</button></div>" +
    '<p class="reason small">' + esc(t("render.room.saved")) + "</p></div></div>";
}

/**
 * The terminal disconnect sheet (plan D, mock ux/4): the local service↔EDOPro socket closed in a duel. EDOPro does not
 * let a player rejoin a running duel, so the seat cannot be resumed; the result appears only when a win frame arrived
 * before the close, and the clock only from the server's last time-limit values.
 * o: {disconnect, server, turn, duel, error, opp, clock}
 */
export function disconnectHTML(o) {
  const d = (o && o.disconnect) || {};
  const name = (o && o.opp) || t("render.room.your_opponent");
  const n = Number(o && o.duel) || 1;
  const result = d.result || null;
  const res = !result ? t("match.lost.no_result")
    : result.winner === "you" ? t("match.lost.won")
      : result.winner === "opponent" ? t("match.lost.lost", {name})
        : t("match.lost.draw");
  const c = (o && o.clock) || {};
  const bits = [];
  if (c.you != null) bits.push(t("match.lost.clock_you", {time: clock(c.you)}));
  if (c.opponent != null) bits.push(t("match.lost.clock_opp", {name, time: clock(c.opponent)}));
  const clockLine = bits.length
    ? '<p class="olp m" id="dc-clock">' + esc(t("match.lost.clock", {times: bits.join(" · ")})) + "</p>" : "";
  const err = o && o.error ? fieldText(o.error, "text") : "";
  const tech = t("match.lost.tech_body", {turn: Number(o && o.turn) || 0, kind: d.kind || "seat_cannot_resume"}) +
    (err ? " " + err : "");
  return '<div id="disconnect" class="dsheet" role="dialog" aria-modal="true" aria-labelledby="dc-h" tabindex="-1">' +
    '<div class="dcscrim"></div><div class="dcpanel"><div class="grab" aria-hidden="true"></div>' +
    '<h2 id="dc-h">' + esc(t("match.lost.title")) + "</h2>" +
    '<div class="sh-body">' +
    '<p class="olp">' + esc(t("match.lost.body", {server: (o && o.server) || t("render.room.room"), n})) + " " + esc(res) + "</p>" +
    clockLine +
    '<details class="tech"><summary>' + esc(t("match.lost.tech")) + "</summary><p>" + esc(tech) + "</p></details>" +
    '<div class="btnrow sh-sticky"><button class="rbtn primary" data-act="disconnectreview">' + esc(t("match.lost.review")) + "</button>" +
    '<button class="rbtn" data-act="roomleave">' + esc(t("match.lost.back")) + "</button></div>" +
    "</div></div></div>";
}
