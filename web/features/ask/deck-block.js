// The saved-deck art card in Ask (approved mock docs/ui/mocks/ask/ask-deck-states.png): the deck's name and workflow
// state, Main/Extra/Side counts, one section's art tiles with copy counts, the tool result's edit diff, Open in Decks
// and (for a Draft) Mark Ready. The tool's metadata (revision, hashes, validation, raw JSON) stays in the expandable
// tool call; this card never prints a hash and never repeats the list.
//
// Three result shapes reach it (rust/crates/decklight-server/src/ask/{deckedit,host}.rs, decklight-catalog/src/live.rs):
//   - deck_save / deck_state: {summary, ref, block: {kind:"saved_deck", id, rev, state, name, sections}}
//   - deck (saved detail, the legacy flat shape): {id, name, state, rev, counts, sections: {main:[{code,name,n}]}}
//   - tournament_decks show: {summary, ref, block: {kind:"tournament_deck", list_id, list_sha256, name, event,
//     placement, player, event_date, url, sections}} — the same card, with the source label where a saved deck
//     shows Draft/Ready and Save as Draft where it shows Mark Ready. The hash pins the save; it is never printed.
// A result without one of those shapes draws nothing; the tool trail still shows it.
import {esc} from "../../render/card.js";
import {deckState} from "../../render/decks.js";
import {deckTilesHTML} from "../../render/deck-tiles.js";
import {t} from "../../lib/i18n.js";

export const MAX_TILES = 12;   // two rows of six at 360 px, the mock's default; View all expands
const MAX_DIFF = 4;            // a swap reads in one line; a bigger edit is summarised
const COMPACT_DIFF = 6;
const SECTIONS = [["main", "Main"], ["extra", "Extra"], ["side", "Side"]];
const sectionWord = (key) => t("render.deck.section_" + key);
const stateWord = (state) => t(state === "ready" ? "decks.state.ready" : "decks.state.draft");
const countsText = (c) => t("decks.counts", {main: c.main, extra: c.extra, side: c.side});

const whole = (v) => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : null);

function item(raw) {
  let code = null, name = "", count = 1;
  if (Array.isArray(raw)) {
    code = Number.isInteger(raw[0]) ? raw[0] : null;
    count = Number.isInteger(raw[1]) ? raw[1] : 1;
  } else if (raw && typeof raw === "object") {
    code = Number.isInteger(raw.code) ? raw.code : null;
    name = typeof raw.name === "string" ? raw.name : "";
    count = Number.isInteger(raw.count) ? raw.count : Number.isInteger(raw.n) ? raw.n : 1;
  }
  return code ? {code, name, count: count > 0 ? count : 1} : null;
}

// The card's data from a tool result, or null when the result is not a deck (the block parser leaves it alone).
export function deckCard(result) {
  if (!result || typeof result !== "object") return null;
  const block = result.block && typeof result.block === "object" ? result.block : null;
  const tournament = !!block && block.kind === "tournament_deck";
  const saved = !!block && block.kind === "saved_deck" ? block : null;
  const detail = !block && (result.sections || result.main || result.extra || result.side) ? result : null;
  const src = tournament ? block : saved || detail;
  if (!src) return null;
  const id = tournament ? src.list_id : src.id;
  if (typeof id !== "string" || !id) return null;
  const summary = result.summary && typeof result.summary === "object" ? result.summary : {};
  const raw = src.sections || {main: src.main, extra: src.extra, side: src.side};
  const given = (key) => {
    const a = summary.counts && summary.counts[key];
    const b = summary.record && summary.record.counts && summary.record.counts[key];
    return Number.isInteger(a) ? a : Number.isInteger(b) ? b : null;
  };
  const sections = {};
  const names = new Map();
  const counts = {};
  for (const [key] of SECTIONS) {
    const list = raw && Array.isArray(raw[key]) ? raw[key] : [];
    const out = [];
    const at = new Map();
    let total = 0;
    for (const value of list) {
      const c = item(value);
      if (!c) continue;
      total += c.count;
      if (c.name) names.set(c.code, c.name);
      if (at.has(c.code)) out[at.get(c.code)].count += c.count;
      else { at.set(c.code, out.length); out.push(c); }
    }
    sections[key] = out;
    const shown = given(key);
    counts[key] = shown != null ? shown : total;
    for (const c of out) if (c.name) names.set(c.code, c.name);
  }
  const text = (v) => (typeof v === "string" && v.trim() ? v.trim() : null);
  return {
    kind: tournament ? "tournament" : "saved",
    id,
    sha: tournament ? text(src.list_sha256) : null,
    event: tournament ? text(src.event) : null,
    placement: tournament ? text(src.placement) : null,
    player: tournament ? text(src.player) : null,
    eventDate: tournament ? text(src.event_date) : null,
    url: tournament ? text(src.url) : null,
    name: text(src.name) || text(summary.name) || t(tournament ? "askui.deck.tournament" : "askui.deck.saved"),
    rev: whole(src.rev != null ? src.rev : summary.rev),
    state: deckState({state: src.state != null ? src.state : summary.state}),
    counts,
    sections,
    names,
  };
}

// The source label under the deck name: "Top 4 · Zenica WCQ Regional". A missing part is left out, never invented; a
// list with no provenance still says what it is.
export function sourceLabel(card) {
  return [card.placement, card.event].filter(Boolean).join(" · ") || t("askui.deck.tournament_list");
}

// The net diff in words: "+ Book of Moon ×1", "− Toon Mask ×1", "Ash Blossom ×3 → ×2". A removed card that no
// result names falls back to "Card <code>" (the block carries names for the cards still in the list).
export function diffHTML(diff, names) {
  const cards = (diff && Array.isArray(diff.cards) ? diff.cards : []).filter((c) => c && Number.isInteger(c.code));
  const total = diff && Number.isInteger(diff.total) ? diff.total : cards.length;
  if (!total) return "";
  if (total > COMPACT_DIFF) return '<p class="ab-ddiff"><span class="chg">' + esc(t("askui.deck.cards_changed", {n: total})) + "</span></p>";
  const rows = cards.slice(0, MAX_DIFF).map((c) => {
    const name = (typeof c.name === "string" && c.name) || (names && names.get(c.code)) || t("askui.deck.card_n", {code: c.code});
    const from = Number.isInteger(c.from) ? c.from : 0, to = Number.isInteger(c.to) ? c.to : 0;
    if (!from) return '<span class="add">' + esc(t("askui.deck.diff_add", {name, n: to})) + "</span>";
    if (!to) return '<span class="del">' + esc(t("askui.deck.diff_del", {name, n: from})) + "</span>";
    return '<span class="chg">' + esc(t("askui.deck.diff_change", {name, from, to})) + "</span>";
  });
  if (cards.length > MAX_DIFF) rows.push('<span class="chg">' + esc(t("askui.deck.diff_more", {n: cards.length - MAX_DIFF})) + "</span>");
  return '<p class="ab-ddiff">' + rows.join("") + "</p>";
}

// ui = {sec, all: {main:true}, pending, err, stale: {rev, state}, state, rev, savedId, noRetry}. `edit` is the
// carried summary.edit.diff of this turn (a later deck_state result has none); `names` maps codes to card names from
// the answer's other tool results.
export function deckBlockHTML(result, ui, edit, names) {
  const card = deckCard(result);
  if (!card) return "";
  const u = ui || {};
  const live = card.kind === "tournament";
  const state = u.state === "draft" || u.state === "ready" ? u.state : card.state;
  const rev = whole(u.rev != null ? u.rev : card.rev);
  const first = SECTIONS.map(([k]) => k).find((k) => card.counts[k] > 0) || "main";
  const sec = SECTIONS.some(([k]) => k === u.sec) ? u.sec : first;
  const title = sectionWord(SECTIONS.find(([k]) => k === sec)[0]);
  const items = card.sections[sec];
  const expanded = !!(u.all && u.all[sec]);
  const shown = expanded ? items : items.slice(0, MAX_TILES);
  const countText = countsText(card.counts);
  const source = live ? sourceLabel(card) : "";
  const label = live ? t("askui.deck.aria_tournament", {name: card.name, source, counts: countText})
    : t("askui.deck.aria_saved", {name: card.name, state: state === "ready" ? "ready" : "draft", counts: countText});
  const key = esc((live ? "td:" : "deck:") + card.id);

  // A tournament list puts its source on its own line under the name: the name is never shortened for a long event.
  let h = '<div class="ab-rb ab-deck" role="group" aria-label="' + esc(label) + '">' +
    '<div class="ab-dh"><span class="ab-dname">' + esc(card.name) + "</span>" +
    (live ? "" : '<span class="dbstate" data-state="' + state + '">' + stateWord(state) + "</span>") +
    "</div>" +
    (live ? '<p class="ab-dcounts"><span class="dbstate">' + esc(source) + "</span></p>" : "") +
    '<p class="ab-dcounts">' + esc(countText) + "</p>" +
    '<div class="dbseg dblibseg ab-dseg" role="tablist" aria-label="' + t("askui.deck.sections") + '">' +
    SECTIONS.map(([k]) => '<button role="tab" aria-selected="' + (sec === k) + '"' + (sec === k ? ' class="sel"' : "") +
      ' data-act="ask:decksec" data-key="' + key + '" data-sec="' + k + '">' + esc(sectionWord(k)) +
      ' <span class="dbn2">' + card.counts[k] + "</span></button>").join("") + "</div>";

  if (!items.length) h += '<p class="ab-dempty">' + esc(t("askui.deck.empty", {section: title})) + "</p>";
  else h += deckTilesHTML(shown, {act: "ask:card", haspopup: true, cls: "ab-dgrid"});

  if (items.length > MAX_TILES) {
    const total = card.counts[sec] || items.length;
    h += '<button class="ab-dmore" data-act="ask:deckmore" data-key="' + key + '" data-sec="' + sec +
      '" aria-expanded="' + expanded + '">' + (expanded ? esc(t("askui.deck.show_fewer"))
        : esc(t("askui.deck.view_all", {n: total, section: title}))) + "</button>";
  }

  const net = edit || (result.summary && result.summary.edit && result.summary.edit.diff) || null;
  h += diffHTML(net, (() => {
    const known = new Map(names || []);
    for (const [code, name] of card.names) known.set(code, name);   // the card's own names win
    return known;
  })());

  if (u.stale) {
    h += '<p class="ab-dnote" role="status">' + esc(t("askui.deck.stale", {rev: u.stale.rev != null ? u.stale.rev : "?"})) + "</p>";
  }
  if (u.err) h += '<p class="ab-fail" role="alert">' + esc(u.err) + "</p>";

  if (live) {
    // The list is not a saved deck yet: one action creates a Draft from the same provider list, pinned by its hash
    // (the live-import message: id + list_sha256, never a client-sent card list). After the save the card offers the
    // deck that now exists. A list that changed upstream cannot be re-sent with the stale hash, so it offers nothing.
    if (u.savedId) {
      h += '<p class="ab-dnote" role="status">' + t("askui.deck.saved_draft") + "</p>" +
        '<div class="ab-dacts"><button class="ak-btn pri" data-act="ask:opendeck" data-id="' + esc(u.savedId) + '">' + t("askui.deck.open") + "</button></div>";
    } else if (card.sha && !u.noRetry) {
      h += '<div class="ab-dacts"><button class="ak-btn pri" data-act="ask:decksave" data-key="' + key + '" data-id="' + esc(card.id) +
        '" data-sha="' + esc(card.sha) + '" data-name="' + esc(card.name) + '"' + (u.pending ? " disabled" : "") + ">" +
        (u.pending ? t("askui.deck.saving") : t("askui.deck.save_draft")) + "</button></div>";
    }
    return h + "</div>";
  }

  const ready = state === "draft" && rev != null && !u.stale;
  h += '<div class="ab-dacts"><button class="ak-btn pri" data-act="ask:opendeck" data-id="' + esc(card.id) + '">' + t("askui.deck.open") + "</button>" +
    (ready ? '<button class="ak-btn" data-act="ask:ready" data-key="' + key + '" data-id="' + esc(card.id) + '" data-rev="' + rev +
      '"' + (u.pending ? " disabled" : "") + ">" + (u.pending ? t("askui.deck.marking_ready") : t("askui.deck.mark_ready")) + "</button>" : "") + "</div></div>";
  return h;
}
