import {esc} from "../../render/card.js";
import {decisionOptionName, phaseName} from "./blocks.js";

const entries = (items) => (items || []).filter((item) => item && typeof item === "object");
const word = (value) => String(value || "").replaceAll("_", " ");
const cap = (value) => word(value).replace(/^./, (ch) => ch.toUpperCase());
const count = (n, noun, plural = noun + "s") => n + " " + (n === 1 ? noun : plural);
const lp = (n) => n == null ? "" : Number(n).toLocaleString() + " LP";
const player = (seat, pov) => seat === pov ? "Player" : "Opponent";
const note = (text) => `<p class="ak-tool-note">${esc(text)}</p>`;
const heading = (text, aside = "") => `<div class="ak-tool-heading"><strong>${esc(text)}</strong>${aside ? `<span>${esc(aside)}</span>` : ""}</div>`;
const section = (title, body, aside) => `<section>${heading(title, aside)}${body}</section>`;
const facts = (rows) => '<dl class="ak-tool-facts">' + rows.filter(([, value]) => value != null && value !== "")
  .map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("") + "</dl>";
const lineList = (lines) => lines.length ? '<ul class="ak-tool-list">' + lines.map((line) => `<li>${esc(line)}</li>`).join("") + "</ul>" : "";

function watch(record, step, label = "Watch at this step") {
  if (!Number.isInteger(step?.k) || !record) return "";
  return `<button class="ak-tool-link" data-act="games:watstep" data-id="${esc(record)}" data-k="${step.k}" data-turn="${esc(step.turn)}">${esc(label)}</button>`;
}

function timeline(s) {
  const turns = entries(s.turns);
  const shown = turns.slice(0, 6);
  const body = shown.map((t) => {
    const lines = entries(t.lines).filter((l) => !["phase", "decision"].includes(l.kind) && l.text)
      .slice(0, 3).map((l) => l.text.replace(/^seat ([01])\b/, (_, seat) => player(Number(seat), s.seat)).replace(/^./, (c) => c.toUpperCase()));
    const lpChange = [s.seat, 1 - s.seat].flatMap((seat) => {
      const before = t.lp_start?.[seat], after = t.lp_end?.[seat];
      return before != null && after != null && before !== after ? [[player(seat, s.seat), lp(before) + " → " + lp(after)]] : [];
    });
    const meta = [t.turn_player == null ? "" : player(t.turn_player, s.seat),
      t.line_count == null ? "" : count(t.line_count, "log entry", "log entries")].filter(Boolean).join(" · ");
    return section("Turn " + t.turn, lineList(lines) + facts(lpChange), meta);
  }).join("");
  const partial = shown.length < turns.length || (s.turns || []).some((row) => typeof row === "string");
  return body + (partial ? note("Showing the first " + count(shown.length, "turn") + ".") : "");
}

const END_REASON = {lp0: "Life points", win_msg: "Win recorded", surrender: "Surrender",
  disconnect: "Disconnect", no_response: "Capture stopped", deck_out: "Deck out", turn_limit: "Turn limit"};

function metrics(s) {
  const m = s.metrics || {};
  const termination = m.termination;
  const end = termination?.end;
  const winner = end && ["lp0", "win_msg", "surrender", "deck_out"].includes(end.kind) ? end.winner : null;
  let outcome = end ? END_REASON[end.kind] || word(end.kind) : "No recorded ending";
  if (termination?.quit && termination.quitter != null) outcome = player(termination.quitter, s.seat) + " left";
  if (winner === 0 || winner === 1) outcome = player(winner, s.seat) + " won · " + outcome;
  const t1 = m.t1_length;
  return section(outcome, facts([
    ["Player's final LP", lp(end?.lp?.[s.seat])],
    ["Opponent's final LP", lp(end?.lp?.[1 - s.seat])],
  ]), end?.turn != null ? "Turn " + end.turn : "") + section("Opening turn", facts([
    ["Turn player", t1?.turn_player == null ? null : player(t1.turn_player, s.seat)],
    ["Decisions", t1?.decisions?.count],
    ["Plays", m.t1_plays?.plays?.plays],
    ["Player's main phases ended with plays left", m.ended_with_plays?.by_seat?.[s.seat]?.count],
  ]));
}

function decisions(s) {
  const rows = entries(s.rows);
  const shown = rows.slice(0, 6);
  const body = shown.map((r) => {
    const picked = Array.isArray(r.pick) ? r.pick : [r.pick];
    const label = picked.map((i) => Number.isInteger(i) && r.options?.[i]?.kind ? decisionOptionName(r.options[i]) : "").filter(Boolean);
    const available = entries(r.options).length;
    return section(label.join(", ") || "Decision", facts([
      ["Options", available ? available + ((r.options || []).some((o) => typeof o === "string") ? "+" : "") : null],
      ["Step", r.k],
    ]) + watch(s.record, r.step), ["Turn " + r.turn, r.forced ? "Forced" : ""].filter(Boolean).join(" · "));
  }).join("");
  const partial = shown.length < rows.length || (s.rows || []).some((row) => typeof row === "string");
  return body + (partial ? note("Showing the first " + count(shown.length, "decision") + ".") : "");
}

function keyTurns(s) {
  const hits = entries(s.hits);
  return (hits.map((h) => section("Turn " + h.turn, note(h.note || "Key turn") + watch(s.record, entries(h.steps)[0]))).join("") ||
    note("No key turns in this game.")) + (s.hits || []).filter((h) => typeof h === "string").map(note).join("");
}

function cardNames(cards) {
  const all = (cards || []).filter(Boolean);
  return all.slice(0, 5).map((c) => typeof c === "string" ? c : c.name || (c.position === "set" ? "Set card" : "Facedown card"))
    .concat(all.length > 5 ? "…" : []).join(", ");
}

function board(s, ref) {
  return section("Turn " + s.turn, watch(s.record, ref?.step), phaseName(s.phase)) +
    [[s.you, s.seat], [s.opponent, 1 - s.seat]].map(([side, seat]) => section(player(seat, s.seat), facts([
      ["Monsters", cardNames(side?.monsters) || "None"],
      ["Spells and traps", cardNames(side?.spells) || "None"],
      ["Hand", Array.isArray(side?.hand) ? cardNames(side.hand) || "Empty" : side?.hand?.count == null ? "" : count(side.hand.count, "card")],
      ["Graveyard", cardNames(side?.grave)],
      ["Banished", cardNames(side?.banished)],
    ]), lp(s.lp?.[seat]))).join("") +
    (entries(s.chain).length ? section("Chain", facts(entries(s.chain).map((link) => ["Link " + link.link, cardNames([link.card])]))) : "");
}

function belief(s, ref) {
  const hand = s.opponent_hand || {};
  const known = entries(hand.slots).filter((slot) => slot.knowledge !== "unknown" && slot.name);
  const seen = entries(s.seen_so_far);
  return section("Opponent's hand", facts([
    ["Known cards", cardNames(known) || "None"],
    ["Unknown slots", hand.unknown_slots],
  ]), hand.count == null ? "" : count(hand.count, "card")) +
    section("Cards seen so far", lineList(seen.slice(0, 6).map((c) => c.name + (c.count > 1 ? " ×" + c.count : ""))) +
      (seen.length ? "" : note("No cards identified yet.")) +
      (seen.length > 6 || (s.seen_so_far || []).some((c) => typeof c === "string") ? note("More cards in tool data.") : "")) +
    watch(s.record, ref?.step);
}

// Tournament lists, deck drafts and the six game-analysis reads. The summary field names are the server's
// (rust/crates/decklight-catalog/src/live.rs search/show, ask.rs deck_draft, config/ask/tools.v3.json): the client reads no
// field it cannot see in a returned result and never derives a total from a page of rows.
const PROVIDER_NAME = {ygoprodeck: "YGOPRODeck"};
const FORMAT_NAME = {tcg: "TCG", ocg: "OCG"};
const BASE_NAME = {empty: "Empty list", saved: "Saved deck", catalog: "Catalogue list", live: "Tournament list"};
const ANALYSIS_TOOLS = new Set(["timeline", "game_metrics", "decisions", "key_turns", "board", "belief"]);
const providerName = (provider) => PROVIDER_NAME[String(provider || "").toLowerCase()] || String(provider || "Tournament lists");
const formatName = (format) => FORMAT_NAME[String(format || "").toLowerCase()] || "";
const shortHash = (hash) => typeof hash === "string" && hash.length > 16 ? hash.slice(0, 16) + "…" : hash;
const countText = (n) => n == null ? "absent" : count(n, "card");

function cardHead(title, subtitle) {
  return '<div class="ak-tool-cardhead"><strong>' + esc(title) + "</strong>" +
    (subtitle ? "<span>" + esc(subtitle) + "</span>" : "") + "</div>";
}

function rowsToggle(label, ui) {
  if (!ui.rowsKey) return "";
  return '<button class="ak-tool-link" data-act="ask:out-rows" data-id="' + esc(ui.rowsKey) + '" aria-expanded="' +
    !!ui.rowsOpen + '"' + (ui.rowsId ? ' aria-controls="' + esc(ui.rowsId) + '"' : "") + ">" + esc(label) + "</button>";
}

function rawButton(ui) {
  return '<button class="ak-tool-link" data-act="ask:out-data" data-id="' + esc(ui.dataKey) + '" aria-expanded="' +
    !!ui.dataOpen + '"' + (ui.rawId ? ' aria-controls="' + esc(ui.rawId) + '"' : "") + ">" +
    (ui.dataOpen ? "Hide tool data" : "Show tool data") + "</button>";
}

function rawData(result, ui) {
  if (!ui.dataOpen) return "";
  return '<pre class="ak-tool-data"' + (ui.rawId ? ' id="' + esc(ui.rawId) + '"' : "") +
    ' tabindex="0" aria-label="Tool data">' + esc(JSON.stringify(result, null, 2)) + "</pre>";
}

function tourRow(record, detail) {
  const title = [record.name, record.event].filter(Boolean).join(" · ") || record.id || "Untitled list";
  const placement = record.placement ? '<span class="ak-tour-place">' + esc(record.placement) + "</span>" : "";
  const extra = detail ? [record.event_date, formatName(record.format), record.player].filter(Boolean).join(" · ") : "";
  return '<li><span class="ak-tour-name">' + esc(title) + "</span>" + placement +
    (extra ? '<span class="ak-tour-detail">' + esc(extra) + "</span>" : "") + "</li>";
}

function byFormat(s) {
  const rows = Object.entries(s.by_format || {}).filter(([, n]) => Number.isInteger(n));
  return rows.map(([format, n]) => (format === "unknown" ? "format unknown" : formatName(format) || word(format)) + " " + n).join(", ");
}

function searchCoverage(s) {
  const rows = [];
  if (Number.isInteger(s.rows_seen)) rows.push(["Rows scanned", s.rows_seen]);
  if (Number.isInteger(s.pages_scanned)) rows.push(["Pages", s.pages_scanned]);
  if (s.oldest_event_date) rows.push(["Oldest event", s.oldest_event_date]);
  if (s.newest_event_date) rows.push(["Newest event", s.newest_event_date]);
  const formats = byFormat(s);
  if (formats) rows.push(["Seen by format", formats]);
  const excluded = Object.entries(s.excluded || {}).filter(([, n]) => Number.isInteger(n) && n > 0);
  if (excluded.length) rows.push(["Excluded", excluded.map(([key, n]) => word(key) + " " + n).join(", ")]);
  return facts(rows);
}

function tournamentSearch(s, ref, ui) {
  const records = entries(s.records);
  const subtitle = [];
  if (s.source === "live") subtitle.push("Live");
  const categories = (Array.isArray(s.categories) ? s.categories : []).map(formatName).filter(Boolean);
  if (categories.length) subtitle.push(categories.join(" and "));
  if (Number.isInteger(s.returned) && Number.isInteger(s.matched)) {
    subtitle.push(s.returned + " of " + s.matched + " matches");
  }
  const shown = ui.rowsOpen ? records : records.slice(0, 2);
  let body = shown.length ? '<ul class="ak-tour-rows">' + shown.map((r) => tourRow(r, !!ui.rowsOpen)).join("") + "</ul>" :
    note("No list in the scanned window matched these filters. Try a different deck name or event.");
  if (records.length > 2) body += rowsToggle(ui.rowsOpen ? "Show fewer results" : "View " + records.length + " results", ui);
  if (s.truncated && Number.isInteger(s.returned) && Number.isInteger(s.matched)) {
    body += note("Showing " + s.returned + " of " + s.matched + "; ask a narrower question.");
  } else if (s.note) {
    body += note(s.note);
  } else if (s.complete === false) {
    body += note("The scan stopped at its bound: this is a bounded window, not the provider's whole result set.");
  }
  body += searchCoverage(s);
  return cardHead(providerName(s.provider), subtitle.join(" · ")) + body;
}

function sectionCards(section) {
  const cards = entries(section && section.cards);
  const state = String((section && section.state) || "").toLowerCase();
  if (!cards.length) return state === "absent" ? note("Not recorded in this list.") : note("Empty.");
  const shown = cards.slice(0, 8);
  const lines = shown.map((c) => {
    const name = c.name || (Number.isInteger(c.code) ? "#" + c.code : "Unknown card");
    return name + (Number.isInteger(c.n) && c.n > 1 ? " ×" + c.n : "");
  });
  return lineList(lines) + (cards.length > shown.length ? note("Showing the first " + shown.length + " of " + count(cards.length, "card") + ".") : "");
}

function tournamentShow(s, ref, ui) {
  const record = s.record || {};
  const counts = record.counts || {};
  const factsRows = [
    ["Event", record.event],
    ["Event date", record.event_date],
    ["Format", record.format ? formatName(record.format) : "Format not recorded"],
    ["Placement", record.placement],
    ["Player", record.player],
    ["Main", countText(counts.main)],
    ["Extra", countText(counts.extra)],
    ["Side", countText(counts.side)],
    ["List hash", shortHash(record.list_sha256)],
    ["Fetched", record.fetched_at],
  ];
  let body = facts(factsRows);
  for (const name of ["main", "extra", "side"]) {
    const sectionData = (s.sections || {})[name];
    if (!sectionData) continue;
    body += section(cap(name), sectionCards(sectionData), countText(sectionData.count));
  }
  const unresolved = (Array.isArray(s.unresolved) ? s.unresolved : []).filter((code) => Number.isInteger(code));
  if (unresolved.length) body += note(count(s.unresolved_total == null ? unresolved.length : s.unresolved_total, "passcode") +
    " not in the app's card data: " + unresolved.map((code) => "#" + code).join(", "));
  return cardHead(record.name || record.id || "Tournament list", [providerName(s.provider), s.source === "live" ? "Live" : ""].filter(Boolean).join(" · ")) +
    body;
}

function draftDiff(s, ui) {
  const diff = entries(s.diff && s.diff.cards);
  if (!diff.length) return note("No net change: the draft is the base list.");
  const shown = ui.rowsOpen ? diff : diff.slice(0, 8);
  const body = '<ul class="ak-tour-rows ak-diff">' + shown.map((c) => {
    const name = c.name || (Number.isInteger(c.code) ? "#" + c.code : "Unknown card");
    const change = (Number.isInteger(c.from) ? c.from : "?") + " → " + (Number.isInteger(c.to) ? c.to : "?");
    return '<li><span class="ak-tour-name">' + esc(name) + '</span><span class="ak-tour-place">' + esc(change) +
      '</span><span class="ak-tour-detail">' + esc(word(c.section)) + "</span></li>";
  }).join("") + "</ul>";
  return body + (diff.length > 8 ? rowsToggle(ui.rowsOpen ? "Show fewer changes" : "View all " + diff.length + " changes", ui) : "");
}

function draftOutput(s, ref, ui) {
  const base = s.base || {};
  const kind = String(base.kind || "").toLowerCase();
  const baseName = kind === "empty" ? BASE_NAME.empty : base.name || base.id || BASE_NAME[kind] || "Base list";
  const counts = s.counts || {};
  const factsRows = [
    ["Base", baseName],
    ["Main", countText(counts.main)],
    ["Extra", countText(counts.extra)],
    ["Side", countText(counts.side)],
    ["Base hash", shortHash(s.base_list_sha256)],
    ["Draft hash", shortHash(s.list_sha256)],
  ];
  let body = facts(factsRows) + draftDiff(s, ui);
  const validation = s.validation || {};
  if (validation.label) body += note(validation.label);
  for (const problem of entries(validation.problems)) {
    if (problem.text) body += note(problem.text);
  }
  const unresolved = (Array.isArray(s.unresolved) ? s.unresolved : []).filter((code) => Number.isInteger(code));
  if (unresolved.length) body += note(count(s.unresolved_total == null ? unresolved.length : s.unresolved_total, "passcode") +
    " not in the app's card data: " + unresolved.map((code) => "#" + code).join(", "));
  const references = entries(s.references);
  if (references.length) {
    body += section("References", lineList(references.map((r) => [r.id, shortHash(r.list_sha256)].filter(Boolean).join(" · "))));
  }
  body += note("Preview only — nothing saved.");
  return cardHead("Deck draft", baseName) + body;
}

function tournament(s, ref, ui) {
  return s.record ? tournamentShow(s, ref, ui) : tournamentSearch(s, ref, ui);
}

const RENDER = {timeline, game_metrics: metrics, decisions, key_turns: keyTurns, board, belief,
  tournament_decks: tournament, deck_draft: draftOutput};

// ui = {dataKey, dataOpen, rowsKey, rowsOpen, rawId, rowsId, label}. A result that carries an error gets a readable
// line and the raw data, never a guessed summary. Only the six game-analysis tools offer the game-analysis button
// (tournament show's `record` is an object, not a game id).
export function analysisOutput(name, result, ui) {
  ui = ui || {};
  const label = ui.label || name || "Tool";
  if (result && typeof result === "object" && result.error) {
    return '<div class="out ak-tool-out" role="group" aria-label="' + esc("Tool result: " + label) + '">' +
      note("Could not get this result: " + String(result.error)) + '<footer>' + rawButton(ui) + "</footer>" + rawData(result, ui) + "</div>";
  }
  if (!Object.hasOwn(RENDER, name) || !result?.summary) return "";
  const s = result.summary;
  return '<div class="out ak-tool-out" role="group" aria-label="' + esc("Tool result: " + label) + '">' +
    RENDER[name](s, result.ref, ui) +
    '<footer>' +
    (ANALYSIS_TOOLS.has(name) && s.record ? `<button class="ak-tool-link" data-act="games:analysis" data-id="${esc(s.record)}">Open game analysis</button>` : "") +
    rawButton(ui) + "</footer>" + rawData(result, ui) + "</div>";
}
