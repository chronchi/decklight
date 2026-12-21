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
  // The contract's list check, computed here exactly as decklight-rooms does: printed code first, the alias family
  // counted together, the whitelist falling back to nearby art only, and an entry absent from a whitelist ≠ limit 0.
  const listOf = (id) => (data.banlists || []).find((l) => l.id === id) || null;
  const metaOf = () => new Map(data.cards.map((c) => [c.code, {alias: c.alias || 0, name: c.name}]));
  function checkOne(deck, id, meta) {
    const family = (code) => (meta.get(code) || {}).alias || code;
    const codes = [...(deck.main || []), ...(deck.extra || []), ...(deck.side || [])];
    const counts = new Map();
    for (const code of codes) counts.set(family(code), (counts.get(family(code)) || 0) + 1);
    const list = listOf(id);
    const none = id === "none";
    // A shipped file that is missing has no entries and no counts (contract: name/hash null, counts zero).
    if (!list && !none) return {id, list: null, none: false, entries: new Map(), problems: [], meta,
      over: 0, absent: 0, forbidden: 0};
    const entries = new Map();
    for (const code of new Set(codes)) {
      let entry;
      if (none) entry = {code, limit: 3};
      else if (!list) entry = {code, absent: true};
      else {
        const raw = list.limits && list.limits[String(code)];
        const fam = family(code);
        const alias = list.whitelist && Math.abs(fam - code) < 10 && list.limits ? list.limits[String(fam)] : undefined;
        if (raw != null) entry = {code, limit: raw};
        else if (alias != null) entry = {code, limit: alias};
        else if (list.whitelist) entry = {code, absent: true};
        else entry = {code, limit: 3};
      }
      entries.set(code, entry);
    }
    const problems = [];
    const seen = new Set();
    for (const code of codes) {
      if (seen.has(code)) continue;
      seen.add(code);
      const e = entries.get(code);
      const copies = counts.get(family(code));
      const limit = e.absent ? null : (copies > 3 ? 3 : e.limit);
      if (limit == null || copies > limit) problems.push({code, family: family(code), copies, limit});
    }
    const distinct = (pred) => new Set(problems.filter(pred)
      .map((p) => (meta.get(p.code) || {}).name || p.family)).size;
    return {id, list, none, entries, problems, meta,
      over: none ? 0 : distinct(() => true),
      absent: none ? 0 : distinct((p) => p.limit == null),
      forbidden: none ? 0 : distinct((p) => p.limit === 0)};
  }
  function summaryOf(one, withCards) {
    const status = one.none ? "none" : one.list ? "checked" : "asset_missing";
    const out = {
      id: one.id, status,
      name: one.none ? null : one.list ? one.list.name : null,
      hash: one.none ? null : one.list ? one.list.hash : null,
      whitelist: !!(one.list && one.list.whitelist),
      over: one.over, absent: one.absent, forbidden: one.forbidden,
    };
    if (withCards) {
      out.cards = [...one.entries.values()];
      out.problems = one.none ? [] : one.problems;
      if (status === "asset_missing") {
        out.error = "The " + one.id + " list is missing from this app. Reinstall or update the app to check this deck against it.";
      }
    }
    return out;
  }
  function banlistCheck(deck, id, meta) {
    const out = summaryOf(checkOne(deck, id, meta), true);
    const ids = [...(data.banlists || []).map((l) => l.id), "none"];
    out.lists = ids.map((x) => summaryOf(checkOne(deck, x, meta), false));
    return out;
  }
  const banlistFor = (deck, id) => banlistCheck(deck, id, metaOf());
  const pilesOf = (deck) => ({main: [...(deck.main || [])], extra: [...(deck.extra || [])], side: [...(deck.side || [])]});
  // deck_keep: at most `keep` printed copies of exactly `code`, earliest first across Main, Extra, Side.
  function keepCopies(d, code, keep) {
    let left = keep;
    for (const sec of ["main", "extra", "side"]) {
      d[sec] = d[sec].filter((c) => {
        if (c !== code) return true;
        if (left > 0) { left -= 1; return true; }
        return false;
      });
    }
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
        state: stateOf(d), rev: revOf(d), banlist_id: d.banlist_id || "tcg", sections: sectionsOf(d)}));
      later({t: "user_decks", req: m.req, decks, names});
    } else if (m.t === "deck_get") {
      const d = deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      const banlistId = d.banlist_id || "tcg";
      const preview = m.preview_list || banlistId;
      later({t: "user_deck", req: m.req, deck: Object.assign({cover: d.main[0] || 0, state: stateOf(d), rev: revOf(d),
        banlist_id: banlistId, sources: d.sources || []}, d), legal: validate(d, FORMATS.standard, {}),
        banlist: banlistFor(d, preview), unknown: []});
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
          rev: 0, state: "draft", banlist_id: m.banlist_id || "tcg"};
        data.decks.push(d);
      }
      const next = {main: m.main, extra: m.extra, side: m.side};
      // As the store does: editing a Ready list that no longer passes the check drops it to Draft.
      const state = stateOf(d) === "ready" && !legal(next).ok ? "draft" : stateOf(d);
      const banlistId = m.banlist_id || d.banlist_id || "tcg";
      Object.assign(d, {name: m.name, main: next.main, extra: next.extra, side: next.side, cover: m.cover || d.cover || 0,
        state, banlist_id: banlistId, rev: revOf(d) + 1, updated: new Date().toISOString().slice(0, 19)});
      later({t: "deck_saved", req: m.req, id: d.id, state: stateOf(d), rev: revOf(d), updated: d.updated,
        legal: legal(d), banlist_id: banlistId, main: d.main, extra: d.extra, side: d.side,
        banlist: banlistFor(d, banlistId)});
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
      const banlistId = d.banlist_id || "tcg";
      later({t: "deck_saved", req: m.req, id: d.id, state: stateOf(d), rev: revOf(d), updated: d.updated, legal: lg,
        banlist_id: banlistId, main: d.main, extra: d.extra, side: d.side, banlist: banlistFor(d, banlistId)});
    } else if (m.t === "deck_banlist") {
      later({t: "deck_banlist", req: m.req, banlist: banlistFor({main: m.main || [], extra: m.extra || [], side: m.side || []},
        m.list || "tcg")});
    } else if (m.t === "deck_keep") {
      const d = m.id && deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      if (!Number.isInteger(m.expect_rev) || !Number.isInteger(m.keep) || !Number.isInteger(m.code)) {
        later({t: "error", req: m.req, error: "deck_keep needs code, keep and expect_rev"}); return;
      }
      if (m.expect_rev !== revOf(d)) { stale(d, m); return; }
      keepCopies(d, m.code, Math.max(0, m.keep));
      d.rev = revOf(d) + 1;
      d.updated = new Date().toISOString().slice(0, 19);
      const banlistId = d.banlist_id || "tcg";
      later({t: "deck_saved", req: m.req, id: d.id, state: stateOf(d), rev: revOf(d), updated: d.updated,
        legal: legal(d), banlist_id: banlistId, main: d.main, extra: d.extra, side: d.side,
        banlist: banlistFor(d, banlistId)});
    } else if (m.t === "deck_delete") {
      const d = m.id && deck(m.id);
      if (!d) { later({t: "error", req: m.req, error: "unknown deck " + m.id}); return; }
      if (m.expect_rev !== revOf(d)) { stale(d, m); return; }
      data.decks = data.decks.filter((x) => x.id !== m.id);
      later({t: "deck_deleted", req: m.req, id: m.id});
    } else if (m.t === "deck_import") {
      const p = parseYdk(m.ydk || "");
      const d = {id: "imported-" + Date.now().toString(16).slice(-6), name: m.name || "Imported deck",
        main: p.main, extra: p.extra, side: p.side, state: "draft", rev: 1, banlist_id: "tcg",
        updated: new Date().toISOString().slice(0, 19)};
      data.decks.push(d);
      const unknown = [...p.main, ...p.extra, ...p.side].filter((c) => !cards.has(c));
      later({t: "deck_saved", req: m.req, id: d.id, state: "draft", rev: 1, updated: d.updated, legal: legal(d),
        banlist_id: "tcg", main: d.main, extra: d.extra, side: d.side, banlist: banlistFor(d, "tcg"),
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
          updated: existing.updated, legal: legal(existing), banlist_id: existing.banlist_id || "tcg",
          main: existing.main, extra: existing.extra, side: existing.side,
          banlist: banlistFor(existing, existing.banlist_id || "tcg"), sources: existing.sources || []});
        return;
      }
      const d = {id: "live-" + Date.now().toString(16).slice(-6), name: m.name || row.name,
        main: [...row.deck.main], extra: [...row.deck.extra], side: [...row.deck.side], state: "draft", rev: 1,
        updated: new Date().toISOString().slice(0, 19), import_op: m.op || null, banlist_id: "tcg",
        sources: [{kind: "live", provider: "ygoprodeck", id: row.id, url: row.url,
          list_sha256: row.list_sha256, event: row.event, event_date: row.event_date,
          placement: row.placement, format: row.format, fetched_at: "2026-11-28T12:00:00Z"}]};
      data.decks.push(d);
      later({t: "deck_saved", req: m.req, id: d.id, state: "draft", rev: 1, updated: d.updated,
        legal: legal(d), banlist_id: "tcg", main: d.main, extra: d.extra, side: d.side,
        banlist: banlistFor(d, "tcg"), sources: d.sources});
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
