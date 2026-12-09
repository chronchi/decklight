// Mock backend for the deck builder (mock mode screenshots, no server): answers the deck_* / card_get /
// cards_search messages of docs/design/api/cards-and-decks.md from web/mock/deckbuilder.json (scripts/app/build_mock_cards.py).
// Search here is a plain substring match; the real ranking lives in the Rust server.
import {parseYdk, toYdk, toYdke} from "../../lib/ydk.js";
import {FORMATS, validate, counts} from "../../lib/deck.js";
import {deckState, groupCodes} from "../../render/decks.js";

export function mockBackend(reply) {
  let data = null;
  const queue = [];
  fetch("mock/deckbuilder.json").then((r) => r.json()).then((d) => {
    data = d;
    for (const m of queue.splice(0)) answer(m);
  });
  const later = (m) => setTimeout(() => reply(m), 40);
  const byCode = () => new Map(data.cards.map((c) => [c.code, c]));
  // Live tournament lists in mock mode: the sample decks stand in for provider rows, with stable
  // fake provenance and a content hash so the "changed upstream" path can be demonstrated.
  const liveRows = () => data.decks.map((d, i) => {
    const n = i + 1;
    return {
      id: "ygoprodeck:" + n, deck: d, name: d.name,
      event: "Test Event " + n, event_date: "2026-11-" + String(10 + n).padStart(2, "0"),
      placement: n === 1 ? "Winner" : "Top 8", format: "tcg",
      url: "https://ygoprodeck.com/deck/test-" + n,
      list_sha256: liveHash(d),
    };
  });
  const liveHash = (d) => {
    let h = 2166136261;
    const text = d.id + "|" + d.main.join(",") + "|" + d.extra.join(",") + "|" + d.side.join(",");
    for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); }
    let out = "";
    for (let i = 0; i < 8; i++) { h = Math.imul(h ^ (h >>> 13), 1274126177); out += ((h >>> 0).toString(16).padStart(8, "0")); }
    return out;
  };
  const liveById = (id) => liveRows().find((row) => row.id === id);
  function legal(d) {
    const cards = byCode();
    const v = validate(d, FORMATS.standard, {nameOf: (c) => (cards.get(c) || {}).name || String(c)});
    return {ok: v.ok, problems: v.problems.map((p) => p.text)};
  }
  // The store contract the server job implements (state, monotone rev, grouped sections); the mock keeps rev on the
  // in-memory record so a stale write can be demonstrated.
  const stateOf = (d) => deckState(d);
  const revOf = (d) => (Number.isInteger(d.rev) ? d.rev : 0);
  const sectionsOf = (d) => ({main: groupCodes(d.main), extra: groupCodes(d.extra), side: groupCodes(d.side)});
  function stale(d, m) {
    later({t: "error", req: m.req, code: "stale_deck", id: d.id, state: stateOf(d), rev: revOf(d),
      error: "This deck changed elsewhere. Reload to see the latest, or save your version as a copy."});
  }
  function answer(m) {
    const cards = byCode();
    const deck = (id) => data.decks.find((d) => d.id === id);
    if (m.t === "deck_list") {
      const names = {};
      for (const c of data.cards) names[c.code] = c.name;
      const decks = [...data.decks].sort((a, b) => (a.updated < b.updated ? 1 : -1)).map((d) => ({
        id: d.id, name: d.name, updated: d.updated, cover: d.cover || d.main[0] || 0, counts: counts(d), legal: legal(d),
        state: stateOf(d), rev: revOf(d), sections: sectionsOf(d)}));
      later({t: "user_decks", req: m.req, decks, names});
    } else if (m.t === "deck_get") {
      const d = deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      later({t: "user_deck", req: m.req, deck: Object.assign({cover: d.main[0] || 0, state: stateOf(d), rev: revOf(d),
        sources: d.sources || []}, d), legal: validate(d, FORMATS.standard, {}), unknown: []});
    } else if (m.t === "deck_save") {
      let d = m.id && deck(m.id);
      if (m.id && !d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      if (d && !Number.isInteger(m.expect_rev)) {
        later({t: "error", req: m.req, error: "deck_save.expect_rev is required for an existing deck"});
        return;
      }
      if (d && m.expect_rev !== revOf(d)) { stale(d, m); return; }
      if (!d) {
        d = {id: (m.name || "deck").toLowerCase().replace(/\W+/g, "-") + "-" + Date.now().toString(16).slice(-6),
          rev: 0, state: "draft"};
        data.decks.push(d);
      }
      const next = {main: m.main, extra: m.extra, side: m.side};
      // As the store does: editing a Ready list that no longer passes the check drops it to Draft.
      const state = stateOf(d) === "ready" && !legal(next).ok ? "draft" : stateOf(d);
      Object.assign(d, {name: m.name, main: next.main, extra: next.extra, side: next.side, cover: m.cover || d.cover || 0,
        state, rev: revOf(d) + 1, updated: new Date().toISOString().slice(0, 19)});
      later({t: "deck_saved", req: m.req, id: d.id, state: stateOf(d), rev: revOf(d), updated: d.updated, legal: legal(d)});
    } else if (m.t === "deck_state") {
      const d = m.id && deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      if (!Number.isInteger(m.expect_rev)) { later({t: "error", req: m.req, error: "deck_state.expect_rev is required"}); return; }
      if (m.expect_rev !== revOf(d)) { stale(d, m); return; }
      const lg = legal(d);
      if (m.state === "ready" && !lg.ok) {
        later({t: "error", req: m.req, code: "deck_not_ready", problems: lg.problems,
          error: "Mark Ready refused: " + lg.problems[0]});
        return;
      }
      if (stateOf(d) !== m.state) { d.state = m.state; d.rev = revOf(d) + 1; }
      later({t: "deck_saved", req: m.req, id: d.id, state: stateOf(d), rev: revOf(d), updated: d.updated, legal: lg});
    } else if (m.t === "deck_delete") {
      const d = m.id && deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      if (m.expect_rev !== revOf(d)) { stale(d, m); return; }
      data.decks = data.decks.filter((x) => x.id !== m.id);
      later({t: "deck_deleted", req: m.req, id: m.id});
    } else if (m.t === "deck_import") {
      const p = parseYdk(m.ydk || "");
      const d = {id: "imported-" + Date.now().toString(16).slice(-6), name: m.name || "Imported deck",
        main: p.main, extra: p.extra, side: p.side, state: "draft", rev: 1,
        updated: new Date().toISOString().slice(0, 19)};
      data.decks.push(d);
      const unknown = [...p.main, ...p.extra, ...p.side].filter((c) => !cards.has(c));
      later({t: "deck_saved", req: m.req, id: d.id, state: "draft", rev: 1, updated: d.updated, legal: legal(d),
        unknown: [...new Set(unknown)], unknown_lines: p.unknown_lines});
    } else if (m.t === "deck_import_live_search") {
      const q = (m.q || "").trim().toLowerCase();
      if (!q) { later({t: "error", req: m.req, error: "Type a deck name or archetype first."}); return; }
      const all = liveRows().filter((row) => row.name.toLowerCase().includes(q));
      const results = all.slice(0, 5).map(({deck, ...row}) => row);
      later({t: "deck_import_live_results", req: m.req, source: "live", provider: "YGOPRODeck",
        fetched_at: "2026-11-28T12:00:00Z", matched: all.length, returned: results.length, complete: true,
        note: all.length ? "" : "no list in the scanned window matched this name", results});
    } else if (m.t === "deck_import_live_show") {
      const row = liveById(m.id);
      if (!row) { later({t: "error", req: m.req, error: "no tournament list " + m.id}); return; }
      const names = {};
      for (const c of data.cards) names[c.code] = c.name;
      const section = (cards) => ({state: cards.length ? "present" : "empty", count: cards.length,
        cards: groupCodes(cards)});
      later({t: "deck_import_live_list", req: m.req, list: {
        id: row.id, name: row.name, url: row.url, provider: "YGOPRODeck", event: row.event,
        event_date: row.event_date, placement: row.placement, player: null, format: row.format,
        fetched_at: "2026-11-28T12:00:00Z", list_sha256: row.list_sha256,
        counts: {main: row.deck.main.length, extra: row.deck.extra.length, side: row.deck.side.length},
        sections: {main: section(row.deck.main), extra: section(row.deck.extra), side: section(row.deck.side)},
        names,
      }});
    } else if (m.t === "deck_import_live") {
      const row = liveById(m.id);
      if (!row) { later({t: "error", req: m.req, error: "no tournament list " + m.id}); return; }
      if (m.list_sha256 !== row.list_sha256) {
        later({t: "error", req: m.req, code: "live_list_changed",
          error: "the live list changed upstream: search again and pick the current list"});
        return;
      }
      const existing = m.op && data.decks.find((d) => d.import_op === m.op);
      if (existing) {
        later({t: "deck_saved", req: m.req, id: existing.id, state: stateOf(existing), rev: revOf(existing),
          updated: existing.updated, legal: legal(existing), sources: existing.sources || []});
        return;
      }
      const d = {id: "live-" + Date.now().toString(16).slice(-6), name: m.name || row.name,
        main: [...row.deck.main], extra: [...row.deck.extra], side: [...row.deck.side], state: "draft", rev: 1,
        updated: new Date().toISOString().slice(0, 19), import_op: m.op || null,
        sources: [{kind: "live", provider: "ygoprodeck", id: row.id, url: row.url,
          list_sha256: row.list_sha256, event: row.event, event_date: row.event_date,
          placement: row.placement, format: row.format, fetched_at: "2026-11-28T12:00:00Z"}]};
      data.decks.push(d);
      later({t: "deck_saved", req: m.req, id: d.id, state: "draft", rev: 1, updated: d.updated,
        legal: legal(d), sources: d.sources});
    } else if (m.t === "deck_export") {
      const d = deck(m.id);
      later({t: "deck_ydk", req: m.req, id: m.id, name: d.name, ydk: toYdk(d), ydke: toYdke(d)});
    } else if (m.t === "card_get") {
      const c = cards.get(m.code);
      if (!c) { later({t: "error", req: m.req, error: "unknown card " + m.code}); return; }
      later(Object.assign({t: "card", req: m.req, archetypes: [], alias: 0}, c));
    } else if (m.t === "cards_search") {
      // Describe: any word of 4+ letters, answered after 4 s so the busy state and Stop can be seen.
      const words = m.mode === "describe" ? (m.q || "").toLowerCase().split(/\W+/).filter((w) => w.length > 3) : null;
      const q = (m.q || "").toLowerCase();
      const f = m.filters || {};
      // The mock rows carry `type` (cdb bits) but no attribute/race/level/atk/def fields: those filters are skipped
      // unless a future mock JSON adds the field, so the mock never hides every card for a filter it cannot apply.
      const has = (key) => data.cards.some((c) => c[key] !== undefined);
      const list = (v) => (Array.isArray(v) ? v : [v]);
      const anyOf = (v, wanted) => !wanted || list(wanted).some((w) => w === v);
      const T = {MONSTER: 0x1, SPELL: 0x2, TRAP: 0x4, NORMAL: 0x10, EFFECT: 0x20, FUSION: 0x40, RITUAL: 0x80,
        SYNCHRO: 0x2000, TOKEN: 0x4000, QUICKPLAY: 0x10000, CONTINUOUS: 0x20000, EQUIP: 0x40000, FIELD: 0x80000,
        COUNTER: 0x100000, XYZ: 0x800000, PENDULUM: 0x1000000, LINK: 0x4000000};
      const FRAME_BITS = {normal: T.NORMAL, effect: T.EFFECT, ritual: T.RITUAL, fusion: T.FUSION, synchro: T.SYNCHRO,
        xyz: T.XYZ, pendulum: T.PENDULUM, link: T.LINK, token: T.TOKEN};
      const ST_BITS = {quickplay: T.QUICKPLAY, continuous: T.CONTINUOUS, equip: T.EQUIP, field: T.FIELD,
        ritual: T.RITUAL, counter: T.COUNTER};
      const ST_OTHER = Object.values(ST_BITS).reduce((a, b) => a | b, 0);
      const stMatches = (c) => {
        if (!(c.type & (T.SPELL | T.TRAP))) return false;
        return list(f.st_type).some((k) => (k === "normal" ? !(c.type & ST_OTHER) : (c.type & (ST_BITS[k] || 0)) !== 0));
      };
      const inRange = (v, r) => !Array.isArray(r) || (v >= r[0] && v <= r[1]);
      const passes = (c) => anyOf(c.kind, f.kind) && (!f.extra_only || c.extra) &&
        (!f.frame || (c.type & list(f.frame).reduce((a, k) => a | (FRAME_BITS[k] || 0), 0)) !== 0) &&
        (!f.st_type || stMatches(c)) &&
        (!f.attribute || !has("attribute") || anyOf(c.attribute, f.attribute)) &&
        (!f.race || !has("race") || anyOf(c.race, f.race)) &&
        (!f.level || !has("level") || inRange(c.level, f.level)) &&
        (!f.atk || !has("atk") || (c.kind === "monster" && c.atk >= 0 && inRange(c.atk, f.atk))) &&
        (!f.def || !has("def") || (c.kind === "monster" && !(c.type & T.LINK) && c.def >= 0 && inRange(c.def, f.def)));
      const rows = data.cards.filter((c) => passes(c) &&
        (words ? words.some((w) => c.text.toLowerCase().includes(w))
          : !q || c.name.toLowerCase().includes(q) || c.text.toLowerCase().includes(q)))
        .map((c) => {
          const byName = !q || c.name.toLowerCase().includes(q);
          const sent = byName ? "" : (c.text.split(/(?<=\.)\s+/).find((s) => s.toLowerCase().includes(q)) || "").slice(0, 160);
          return {code: c.code, name: c.name, kind: c.kind, line: c.line, extra: c.extra,
            match: {by: byName ? "name" : "text", snippet: sent}};
        })
        .sort((a, b) => (a.match.by === b.match.by ? a.name.localeCompare(b.name) : a.match.by === "name" ? -1 : 1));
      const out = {t: "cards", req: m.req, q: m.q, total: rows.length, rows: rows.slice(0, m.limit || 40)};
      if (words) setTimeout(() => reply(out), 4000); else later(out);
    }
  }
  return (m) => (data ? answer(m) : queue.push(m));
}
