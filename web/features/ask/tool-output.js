import {esc} from "../../render/card.js";
import {decisionOptionName, phaseName, analysisLink} from "./blocks.js";
import {msgText, t} from "../../lib/i18n.js";

const entries = (items) => (items || []).filter((item) => item && typeof item === "object");
const word = (value) => String(value || "").replaceAll("_", " ");
const lp = (n) => n == null ? "" : t("askui.out.lp", {lp: Number(n).toLocaleString()});
const player = (seat, pov) => t(seat === pov ? "askui.out.player" : "askui.out.opponent");
const note = (text) => `<p class="ak-tool-note">${esc(text)}</p>`;
const heading = (text, aside = "") => `<div class="ak-tool-heading"><strong>${esc(text)}</strong>${aside ? `<span>${esc(aside)}</span>` : ""}</div>`;
const section = (title, body, aside) => `<section>${heading(title, aside)}${body}</section>`;
const facts = (rows) => '<dl class="ak-tool-facts">' + rows.filter(([, value]) => value != null && value !== "")
  .map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("") + "</dl>";
const lineList = (lines) => lines.length ? '<ul class="ak-tool-list">' + lines.map((line) => `<li>${esc(line)}</li>`).join("") + "</ul>" : "";

function watch(record, step, label) {
  if (!Number.isInteger(step?.k) || !record) return "";
  return `<button class="ak-tool-link" data-act="games:watstep" data-id="${esc(record)}" data-k="${step.k}" data-turn="${esc(step.turn)}">${esc(label || t("askui.out.watch_step"))}</button>`;
}

function timeline(s) {
  const turns = entries(s.turns);
  const shown = turns.slice(0, 6);
  const body = shown.map((turn) => {
    // C18: the line's own `{msg,args}` (and its `player` role) replace the English "seat N" rewrite.
    const lines = entries(turn.lines).filter((l) => !["phase", "decision"].includes(l.kind) && (l.text || l.msg))
      .slice(0, 3).map((l) => {
        let text = String(l.msg ? msgText(l) : l.text || "");
        text = text.replace(/^seat ([01])\b/, (_, seat) => player(Number(seat), s.seat));
        return text.replace(/^./, (c) => c.toUpperCase());
      });
    const lpChange = [s.seat, 1 - s.seat].flatMap((seat) => {
      const before = turn.lp_start?.[seat], after = turn.lp_end?.[seat];
      return before != null && after != null && before !== after ? [[player(seat, s.seat), lp(before) + " → " + lp(after)]] : [];
    });
    const meta = [turn.turn_player == null ? "" : player(turn.turn_player, s.seat),
      turn.line_count == null ? "" : t("askui.out.log_entries", {n: turn.line_count})].filter(Boolean).join(" · ");
    return section(t("askui.out.turn", {n: turn.turn}), lineList(lines) + facts(lpChange), meta);
  }).join("");
  const partial = shown.length < turns.length || (s.turns || []).some((row) => typeof row === "string");
  return body + (partial ? note(t("askui.out.first_turns", {n: shown.length})) : "");
}

const END_REASON = {lp0: "askui.out.end.lp0", win_msg: "askui.out.end.win_msg", surrender: "askui.out.end.surrender",
  disconnect: "askui.out.end.disconnect", no_response: "askui.out.end.no_response", deck_out: "askui.out.end.deck_out",
  turn_limit: "askui.out.end.turn_limit"};

function metrics(s) {
  const m = s.metrics || {};
  const termination = m.termination;
  const end = termination?.end;
  const winner = end && ["lp0", "win_msg", "surrender", "deck_out"].includes(end.kind) ? end.winner : null;
  let outcome = end ? (END_REASON[end.kind] ? t(END_REASON[end.kind]) : word(end.kind)) : t("askui.out.end.none");
  if (termination?.quit && termination.quitter != null) outcome = t("askui.out.left", {who: player(termination.quitter, s.seat)});
  if (winner === 0 || winner === 1) outcome = t("askui.out.won_outcome", {who: player(winner, s.seat), outcome});
  const t1 = m.t1_length;
  return section(outcome, facts([
    [t("askui.out.player_final_lp"), lp(end?.lp?.[s.seat])],
    [t("askui.out.opponent_final_lp"), lp(end?.lp?.[1 - s.seat])],
  ]), end?.turn != null ? t("askui.out.turn", {n: end.turn}) : "") + section(t("askui.out.opening_turn"), facts([
    [t("askui.out.turn_player"), t1?.turn_player == null ? null : player(t1.turn_player, s.seat)],
    [t("askui.out.decisions_label"), t1?.decisions?.count],
    [t("askui.out.plays_label"), m.t1_plays?.plays?.plays],
    [t("askui.out.player_ended_plays"), m.ended_with_plays?.by_seat?.[s.seat]?.count],
  ]));
}

function decisions(s) {
  const rows = entries(s.rows);
  const shown = rows.slice(0, 6);
  const body = shown.map((r) => {
    const picked = Array.isArray(r.pick) ? r.pick : [r.pick];
    const label = picked.map((i) => Number.isInteger(i) && r.options?.[i]?.kind ? decisionOptionName(r.options[i]) : "").filter(Boolean);
    const available = entries(r.options).length;
    return section(label.join(", ") || t("askui.out.decision"), facts([
      [t("askui.out.options"), available ? available + ((r.options || []).some((o) => typeof o === "string") ? "+" : "") : null],
      [t("askui.out.step"), r.k],
    ]) + watch(s.record, r.step), [t("askui.out.turn", {n: r.turn}), r.forced ? t("askui.out.forced") : ""].filter(Boolean).join(" · "));
  }).join("");
  const partial = shown.length < rows.length || (s.rows || []).some((row) => typeof row === "string");
  return body + (partial ? note(t("askui.out.first_decisions", {n: shown.length})) : "");
}

function keyTurns(s) {
  const hits = entries(s.hits);
  return (hits.map((h) => section(t("askui.out.turn", {n: h.turn}), note(h.note || t("askui.out.key_turn")) + watch(s.record, entries(h.steps)[0]))).join("") ||
    note(t("askui.out.no_key_turns"))) + (s.hits || []).filter((h) => typeof h === "string").map(note).join("");
}

function cardNames(cards) {
  const all = (cards || []).filter(Boolean);
  return all.slice(0, 5).map((c) => typeof c === "string" ? c : c.name || t(c.position === "set" ? "askui.out.set_card" : "askui.out.facedown_card"))
    .concat(all.length > 5 ? "…" : []).join(", ");
}

function board(s, ref) {
  return section(t("askui.out.turn", {n: s.turn}), watch(s.record, ref?.step), phaseName(s.phase)) +
    [[s.you, s.seat], [s.opponent, 1 - s.seat]].map(([side, seat]) => section(player(seat, s.seat), facts([
      [t("askui.out.monsters"), cardNames(side?.monsters) || t("askui.out.none")],
      [t("askui.out.spells_traps"), cardNames(side?.spells) || t("askui.out.none")],
      [t("askui.out.hand"), Array.isArray(side?.hand) ? cardNames(side.hand) || t("askui.out.empty") : side?.hand?.count == null ? "" : t("askui.out.cards", {n: side.hand.count})],
      [t("askui.out.graveyard"), cardNames(side?.grave)],
      [t("askui.out.banished"), cardNames(side?.banished)],
    ]), lp(s.lp?.[seat]))).join("") +
    (entries(s.chain).length ? section(t("askui.out.chain"), facts(entries(s.chain).map((link) => [t("askui.out.link", {n: link.link}), cardNames([link.card])]))) : "");
}

function belief(s, ref) {
  const hand = s.opponent_hand || {};
  const known = entries(hand.slots).filter((slot) => slot.knowledge !== "unknown" && slot.name);
  const seen = entries(s.seen_so_far);
  return section(t("askui.out.opponent_hand"), facts([
    [t("askui.out.known_cards"), cardNames(known) || t("askui.out.none")],
    [t("askui.out.unknown_slots"), hand.unknown_slots],
  ]), hand.count == null ? "" : t("askui.out.cards", {n: hand.count})) +
    section(t("askui.out.seen_so_far"), lineList(seen.slice(0, 6).map((c) => c.name + (c.count > 1 ? " ×" + c.count : ""))) +
      (seen.length ? "" : note(t("askui.out.none_identified"))) +
      (seen.length > 6 || (s.seen_so_far || []).some((c) => typeof c === "string") ? note(t("askui.out.more_in_data")) : "")) +
    watch(s.record, ref?.step);
}

// Tournament lists, deck drafts and the six game-analysis reads. The summary field names are the server's
// (rust/crates/decklight-catalog/src/live.rs search/show, ask.rs deck_draft, config/ask/tools.v3.json): the client reads no
// field it cannot see in a returned result and never derives a total from a page of rows.
const PROVIDER_NAME = {ygoprodeck: "YGOPRODeck"};
const FORMAT_NAME = {tcg: "TCG", ocg: "OCG"};
const BASE_NAME = {empty: "askui.out.base.empty", saved: "askui.out.base.saved", catalog: "askui.out.base.catalog", live: "askui.out.base.live"};
const ANALYSIS_TOOLS = new Set(["timeline", "game_metrics", "decisions", "key_turns", "board", "belief"]);
const providerName = (provider) => PROVIDER_NAME[String(provider || "").toLowerCase()] || String(provider || t("askui.out.tournament_lists"));
const formatName = (format) => FORMAT_NAME[String(format || "").toLowerCase()] || "";
const shortHash = (hash) => typeof hash === "string" && hash.length > 16 ? hash.slice(0, 16) + "…" : hash;
const countText = (n) => n == null ? t("askui.out.absent") : t("askui.out.cards", {n});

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
    (ui.dataOpen ? t("askui.out.hide_data") : t("askui.out.show_data")) + "</button>";
}

function rawData(result, ui) {
  if (!ui.dataOpen) return "";
  return '<pre class="ak-tool-data"' + (ui.rawId ? ' id="' + esc(ui.rawId) + '"' : "") +
    ' tabindex="0" aria-label="' + t("askui.out.tool_data") + '">' + esc(JSON.stringify(result, null, 2)) + "</pre>";
}

function tourRow(record, detail) {
  const title = [record.name, record.event].filter(Boolean).join(" · ") || record.id || t("askui.out.untitled_list");
  const placement = record.placement ? '<span class="ak-tour-place">' + esc(record.placement) + "</span>" : "";
  const extra = detail ? [record.event_date, formatName(record.format), record.player].filter(Boolean).join(" · ") : "";
  return '<li><span class="ak-tour-name">' + esc(title) + "</span>" + placement +
    (extra ? '<span class="ak-tour-detail">' + esc(extra) + "</span>" : "") + "</li>";
}

function byFormat(s) {
  const rows = Object.entries(s.by_format || {}).filter(([, n]) => Number.isInteger(n));
  return rows.map(([format, n]) => t("askui.out.format_count", {
    format: format === "unknown" ? t("askui.out.format_unknown") : formatName(format) || word(format), n,
  })).join(", ");
}

function searchCoverage(s) {
  const rows = [];
  if (Number.isInteger(s.rows_seen)) rows.push([t("askui.out.rows_scanned"), s.rows_seen]);
  if (Number.isInteger(s.pages_scanned)) rows.push([t("askui.out.pages"), s.pages_scanned]);
  if (s.oldest_event_date) rows.push([t("askui.out.oldest_event"), s.oldest_event_date]);
  if (s.newest_event_date) rows.push([t("askui.out.newest_event"), s.newest_event_date]);
  const formats = byFormat(s);
  if (formats) rows.push([t("askui.out.seen_by_format"), formats]);
  const excluded = Object.entries(s.excluded || {}).filter(([, n]) => Number.isInteger(n) && n > 0);
  if (excluded.length) rows.push([t("askui.out.excluded"), excluded.map(([key, n]) => t("askui.out.format_count", {format: word(key), n})).join(", ")]);
  return facts(rows);
}

function tournamentSearch(s, ref, ui) {
  const records = entries(s.records);
  const subtitle = [];
  if (s.source === "live") subtitle.push(t("askui.out.live"));
  const categories = (Array.isArray(s.categories) ? s.categories : []).map(formatName).filter(Boolean);
  if (categories.length) subtitle.push(categories.reduce((acc, c) => (acc ? t("askui.out.and_two", {a: acc, b: c}) : c), ""));
  if (Number.isInteger(s.returned) && Number.isInteger(s.matched)) {
    subtitle.push(t("askui.out.matches", {returned: s.returned, matched: s.matched}));
  }
  const shown = ui.rowsOpen ? records : records.slice(0, 2);
  let body = shown.length ? '<ul class="ak-tour-rows">' + shown.map((r) => tourRow(r, !!ui.rowsOpen)).join("") + "</ul>" :
    note(t("askui.out.no_list_match"));
  if (records.length > 2) body += rowsToggle(ui.rowsOpen ? t("askui.out.show_fewer_results") : t("askui.out.view_results", {n: records.length}), ui);
  if (s.truncated && Number.isInteger(s.returned) && Number.isInteger(s.matched)) {
    body += note(t("askui.out.showing_of", {returned: s.returned, matched: s.matched}));
  } else if (s.note) {
    body += note(s.note);
  } else if (s.complete === false) {
    body += note(t("askui.out.bounded"));
  }
  body += searchCoverage(s);
  return cardHead(providerName(s.provider), subtitle.join(" · ")) + body;
}

function sectionCards(sec) {
  const cards = entries(sec && sec.cards);
  const state = String((sec && sec.state) || "").toLowerCase();
  if (!cards.length) return state === "absent" ? note(t("askui.out.not_in_list")) : note(t("askui.out.empty_dot"));
  const shown = cards.slice(0, 8);
  const lines = shown.map((c) => {
    const name = c.name || (Number.isInteger(c.code) ? "#" + c.code : t("askui.out.unknown_card"));
    return name + (Number.isInteger(c.n) && c.n > 1 ? " ×" + c.n : "");
  });
  return lineList(lines) + (cards.length > shown.length ? note(t("askui.out.first_cards", {shown: shown.length, n: cards.length})) : "");
}

function tournamentShow(s, ref, ui) {
  const record = s.record || {};
  const counts = record.counts || {};
  const factsRows = [
    [t("askui.out.event"), record.event],
    [t("askui.out.event_date"), record.event_date],
    [t("askui.out.format"), record.format ? formatName(record.format) : t("askui.out.format_not_recorded")],
    [t("askui.out.placement"), record.placement],
    [t("askui.out.player_label"), record.player],
    [t("askui.out.main"), countText(counts.main)],
    [t("askui.out.extra"), countText(counts.extra)],
    [t("askui.out.side"), countText(counts.side)],
    [t("askui.out.list_hash"), shortHash(record.list_sha256)],
    [t("askui.out.fetched"), record.fetched_at],
  ];
  let body = facts(factsRows);
  for (const name of ["main", "extra", "side"]) {
    const sectionData = (s.sections || {})[name];
    if (!sectionData) continue;
    body += section(t("render.deck.section_" + name), sectionCards(sectionData), countText(sectionData.count));
  }
  const unresolved = (Array.isArray(s.unresolved) ? s.unresolved : []).filter((code) => Number.isInteger(code));
  if (unresolved.length) body += note(t("askui.out.unresolved", {
    n: s.unresolved_total == null ? unresolved.length : s.unresolved_total,
    codes: unresolved.map((code) => "#" + code).join(", "),
  }));
  return cardHead(record.name || record.id || t("askui.out.tournament_list"), [providerName(s.provider), s.source === "live" ? t("askui.out.live") : ""].filter(Boolean).join(" · ")) +
    body;
}

function draftDiff(s, ui) {
  const diff = entries(s.diff && s.diff.cards);
  if (!diff.length) return note(t("askui.out.no_net_change"));
  const shown = ui.rowsOpen ? diff : diff.slice(0, 8);
  const body = '<ul class="ak-tour-rows ak-diff">' + shown.map((c) => {
    const name = c.name || (Number.isInteger(c.code) ? "#" + c.code : t("askui.out.unknown_card"));
    const change = (Number.isInteger(c.from) ? c.from : "?") + " → " + (Number.isInteger(c.to) ? c.to : "?");
    return '<li><span class="ak-tour-name">' + esc(name) + '</span><span class="ak-tour-place">' + esc(change) +
      '</span><span class="ak-tour-detail">' + esc(word(c.section)) + "</span></li>";
  }).join("") + "</ul>";
  return body + (diff.length > 8 ? rowsToggle(ui.rowsOpen ? t("askui.out.show_fewer_changes") : t("askui.out.view_changes", {n: diff.length}), ui) : "");
}

function draftOutput(s, ref, ui) {
  const base = s.base || {};
  const kind = String(base.kind || "").toLowerCase();
  const baseName = kind === "empty" ? t(BASE_NAME.empty) : base.name || base.id || (BASE_NAME[kind] ? t(BASE_NAME[kind]) : "") || t("askui.out.base_list");
  const counts = s.counts || {};
  const factsRows = [
    [t("askui.out.base"), baseName],
    [t("askui.out.main"), countText(counts.main)],
    [t("askui.out.extra"), countText(counts.extra)],
    [t("askui.out.side"), countText(counts.side)],
    [t("askui.out.base_hash"), shortHash(s.base_list_sha256)],
    [t("askui.out.draft_hash"), shortHash(s.list_sha256)],
  ];
  let body = facts(factsRows) + draftDiff(s, ui);
  const validation = s.validation || {};
  if (validation.label) body += note(validation.label);
  for (const problem of entries(validation.problems)) {
    if (problem.text) body += note(problem.text);
  }
  const unresolved = (Array.isArray(s.unresolved) ? s.unresolved : []).filter((code) => Number.isInteger(code));
  if (unresolved.length) body += note(t("askui.out.unresolved", {
    n: s.unresolved_total == null ? unresolved.length : s.unresolved_total,
    codes: unresolved.map((code) => "#" + code).join(", "),
  }));
  const references = entries(s.references);
  if (references.length) {
    body += section(t("askui.out.references"), lineList(references.map((r) => [r.id, shortHash(r.list_sha256)].filter(Boolean).join(" · "))));
  }
  body += note(t("askui.out.preview_only"));
  return cardHead(t("askui.out.deck_draft"), baseName) + body;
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
  const label = ui.label || name || t("askui.out.tool");
  if (result && typeof result === "object" && result.error) {
    return '<div class="out ak-tool-out" role="group" aria-label="' + esc(t("askui.out.result_of", {label})) + '">' +
      note(t("askui.out.could_not_get", {detail: String(result.error)})) + '<footer>' + rawButton(ui) + "</footer>" + rawData(result, ui) + "</div>";
  }
  if (!Object.hasOwn(RENDER, name) || !result?.summary) return "";
  const s = result.summary;
  const link = ANALYSIS_TOOLS.has(name) ? analysisLink(result, s.record) : null;
  return '<div class="out ak-tool-out" role="group" aria-label="' + esc(t("askui.out.result_of", {label})) + '">' +
    RENDER[name](s, result.ref, ui) +
    '<footer>' +
    (link ? `<button class="ak-tool-link" data-act="games:analysis" data-id="${esc(link)}">${t("askui.out.open_analysis")}</button>` : "") +
    rawButton(ui) + "</footer>" + rawData(result, ui) + "</div>";
}
