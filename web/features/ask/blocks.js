// Game blocks under an answer (mocks: docs/ui/mocks/ask/mocks.html ask-replay / ask-botview / ask-sequence, user
// 2026-11-15 "Go ahead with everything"): drawn by the app from the replay and bot_view tool results, never by the
// model. A game card (result, life points by turn), a turn's plays step by step, and the bot's view of a decision.
// The boards come from `ask_frames` (the server replays the saved game) as play-screen frames, shown as stills of the
// play screen itself (user 2026-11-15: "the replays/everything should be like what we have when we play").
import {esc, imgUrl, cardArtOn} from "../../render/card.js";
import {still, stillDone, liveBoard, liveError} from "../../lib/stills.js";
import {deckBlockHTML} from "./deck-block.js";
import {markKey} from "../../render/stats.js";
import {msgText, t, asText} from "../../lib/i18n.js";

const PHASES = ["draw", "standby", "main1", "battle", "main2", "end"];
export const phaseName = (p) => (PHASES.includes(p) ? t("render.phase." + p) : p ? String(p) : "");
const ACTION_NAME = {to_end: "askui.action.to_end", to_battle: "askui.action.to_battle", pass: "askui.action.pass",
  activate: "askui.action.activate", summon: "askui.action.summon", spsummon: "askui.action.spsummon",
  mset: "askui.action.mset", set: "askui.action.set", reposition: "askui.action.reposition"};
export function decisionOptionName(o) {
  const action = ACTION_NAME[o.kind] ? t(ACTION_NAME[o.kind]) : String(o.kind || t("askui.action.option")).replaceAll("_", " ");
  return o.name ? t("askui.opt.named", {action, name: o.name}) : action;
}
const MAX_BLOCKS = 3;
function parse(s) {
  if (s && typeof s === "object") return s;
  try { return JSON.parse(s); } catch (e) { return null; }
}

// A saved-game link a historical result can still open. New results carry the resolved record in `ref.record`; a
// result without one may predate the pin and hold only the model-facing alias ("last", or an old "game-1" label).
// Those show "This analysis is not linked to a saved game" and no link (plan rev 7 §3.3).
const ALIAS = /^game-\d+$/;
export function analysisLink(result, fallback) {
  const pinned = result && result.ref && result.ref.record;
  if (typeof pinned === "string" && pinned && pinned !== "last") return pinned;
  const id = typeof fallback === "string" ? fallback : "";
  return id && id !== "last" && !ALIAS.test(id) ? id : null;
}

// The review's grades (server.rs mark_for_win_pts_lost), so the chat and the review call the same pick the same
// thing. C19: a decision that carries the server's `mark` enum uses it; only a markless option falls back to the
// thresholds (the model-facing check still sends the English word, which `markKey` maps back to the enum).
export function grade(win_pts_lost, mark) {
  if (mark) {
    const key = markKey(mark);
    return key === "good" ? "" : t("askui.grade." + key);
  }
  if (win_pts_lost >= -3) return "";
  if (win_pts_lost >= -7) return t("askui.grade.inaccuracy");
  if (win_pts_lost >= -15) return t("askui.grade.mistake");
  return t("askui.grade.blunder");
}

// What the answer's tool calls can show, in call order: one block per game, turn and decision, and one per saved
// deck (a later save/state of the same deck replaces the earlier card, keeping its edit diff).
export function blockSpecs(calls) {
  const out = [];
  const add = (b) => {
    const i = out.findIndex((x) => x.key === b.key);
    if (i >= 0) { if (!b.edit) b.edit = out[i].edit || null; out[i] = b; return; }
    if (out.length < MAX_BLOCKS) out.push(b);
  };
  const turnsAsked = new Map();
  for (const c of calls) {
    if (c.ok === false || !c.done) continue;
    const r = parse(c.result);
    if (!r || typeof r !== "object" || !r.id) continue;
    if (c.name === "replay" && Array.isArray(r.events) && r.turn != null) {
      if (!turnsAsked.has(r.id)) turnsAsked.set(r.id, new Set());
      turnsAsked.get(r.id).add(r.turn);
    }
  }
  for (const c of calls) {
    if (c.ok === false || !c.done) continue;
    const r = parse(c.result);
    if (!r || typeof r !== "object") continue;
    const kind = r.block && r.block.kind;
    const id = (r.block && r.block.record) || (r.summary && r.summary.record);
    if (c.name === "key_turns" && kind === "analysis_key_turns" && r.summary) { add({kind: "keyturns", key: "k:" + id, id, r: r.summary}); continue; }
    if (c.name === "game_metrics" && kind === "analysis_metrics" && r.summary) {
      add({kind: "metrics", key: "m:" + id, id, link: analysisLink(r, id), r: r.summary});
      continue;
    }
    if (c.name === "board" && kind === "analysis_board" && r.summary && r.summary.turn != null) {
      const step = r.summary.step || {};
      const k = step.k != null ? step.k : r.block.step && r.block.step.k;
      add({kind: "aboard", key: "s:" + id + ":" + (k != null ? k : "t" + r.summary.turn), id, k, turn: r.summary.turn});
      continue;
    }
    if (kind === "saved_deck" && typeof r.block.id === "string" && r.block.id) {
      add({kind: "deck", key: "deck:" + r.block.id, id: r.block.id, r, edit: editOf(r)});
      continue;
    }
    // One live tournament list, drawn by the same card (deck-block.js) with its source label and Save as Draft.
    if (c.name === "tournament_decks" && kind === "tournament_deck" && typeof r.block.list_id === "string" && r.block.list_id) {
      add({kind: "deck", key: "td:" + r.block.list_id, id: r.block.list_id, r, edit: null});
      continue;
    }
    // The saved deck's read result (the `deck` tool's flat detail): the same card, without an edit diff.
    if (c.name === "deck" && typeof r.id === "string" && r.sections) {
      add({kind: "deck", key: "deck:" + r.id, id: r.id, r, edit: null});
      continue;
    }
    if (!r.id) continue;
    if (c.name === "replay" && Array.isArray(r.log)) add({kind: "game", key: "g:" + r.id, r, hot: turnsAsked.get(r.id) || new Set()});
    else if (c.name === "replay" && Array.isArray(r.events) && r.turn != null) add({kind: "seq", key: "t:" + r.id + ":" + r.turn, id: r.id, turn: r.turn});
    else if (c.name === "replay" && r.decision != null && r.you) add({kind: "board", key: "d:" + r.id + ":" + r.decision, id: r.id, decision: r.decision});
    else if (c.name === "bot_view" && Array.isArray(r.bot_top)) add({kind: "bot", key: "b:" + r.id + ":" + r.decision, id: r.id, r});
  }
  return out;
}

// The net diff of a save, when the tool reported one (deckedit.rs summary.edit.diff).
function editOf(r) {
  const d = r.summary && r.summary.edit && r.summary.edit.diff;
  if (!d || !Array.isArray(d.cards)) return null;
  const total = Number.isInteger(d.total) ? d.total : d.cards.length;
  return total ? d : null;
}

// The ask_frames request a block needs ({record, turn} or {record, decision}), keyed like the cache.
export function framesNeeded(b) {
  if (b.kind === "seq") return {key: b.key, record: b.id, turn: b.turn};
  if (b.kind === "aboard") return {key: b.key, record: b.id, turn: b.turn};
  if (b.kind === "board" || b.kind === "bot") {
    const d = b.kind === "bot" ? b.r.decision : b.decision;
    return {key: "d:" + b.id + ":" + d, record: b.id, decision: d};
  }
  return null;
}

// ---- the small board ------------------------------------------------------------------------------------------
function mc(c, o) {
  if (!c) return "";
  o = o || {};
  const def = c.p === "def" || (c.p === "set" && o.mon);
  if (!c.c) return '<span class="ab-mc ab-back' + (def ? " ab-def" : "") + '" role="img" aria-label="' + esc(def ? t("askui.card.face_down") : t("askui.card.set")) + '"></span>';
  const art = cardArtOn() ? ' style="background-image:url(' + esc(imgUrl(c.c, "small")) + ')"' : "";
  const st = c.a != null && !o.hand ? '<span class="ab-st">' + c.a + "</span>" : "";
  const name = c.n || t("askui.card.name");
  const aria = o.gone
    ? (c.a != null ? t("askui.card.aria_atk_gone", {name, atk: c.a}) : t("askui.card.aria_gone", {name}))
    : (c.a != null ? t("askui.card.aria_atk", {name, atk: c.a}) : t("askui.card.aria", {name}));
  return '<span class="ab-mc' + (art ? "" : " ab-noart") + (def ? " ab-def" : "") + (o.hl ? " ab-hl" : "") + (o.gone ? " ab-gone" : "") +
    '" role="img" aria-label="' + esc(aria) + '"' + art + ">" + st + "</span>";
}
// A card's small art (option thumbnails on the Games screen's decision page).
export const miniCard = (code, name) => mc({c: code, n: name});

// A card row from a read (the analysis page's continuous cards, Watch's panels): its art, its name and, when the
// read has one, its text. A known card is a button (ask:card opens the app's card sheet); a hidden one shows the
// face-down word and never a code or a name it was not given.
export function cardRowHTML(c, note) {
  if (!c) return "";
  const hidden = c.hidden === true || c.seen === "hidden" || !c.code;
  const th = hidden ? '<div class="ab-th ab-nocard" aria-hidden="true"></div>' : '<div class="ab-th">' + miniCard(c.code, c.name) + "</div>";
  const label = hidden ? t("askui.card.hidden") : esc(c.name || "#" + c.code);
  const seen = hidden ? t("askui.card.not_known") : c.seen === "own" ? t("askui.card.your_hand") : c.seen === "revealed" ? t("askui.card.shown") : t("askui.card.face_up");
  const body = '<div class="ab-ol">' + label + (note ? '<span class="ab-ad">' + esc(note) + "</span>" : "") +
    '<span class="ab-tags"><span class="ab-tag">' + esc(seen) + "</span></span></div>";
  return hidden ? '<div class="ab-opt gm-crow">' + th + body + "</div>"
    : '<button class="ab-opt gm-crow" data-act="ask:card" data-code="' + esc(c.code) + '">' + th + body + "</button>";
}

// The five key-turn criteria in plain words (metrics.rs §3, chosen before the outcome is read). Getters, so a
// locale switch changes the words on the next render (the Games screen reads KEY_WORDS too).
export const KEY_WORDS = {};
for (const n of [1, 2, 3, 4, 5]) {
  Object.defineProperty(KEY_WORDS, n, {get: () => t("askui.criterion." + n), enumerable: true});
}

// The key turns of a `key_turns` summary as rows (the page and the chat's block read the same list): a turn, the
// criterion in words, and the step Watch opens at.
export function keyTurnsHTML(sum, id) {
  const hits = ((sum && sum.hits) || []).filter((h) => h && typeof h === "object");
  const more = ((sum && sum.hits) || []).find((h) => typeof h === "string");
  let h = '<p class="gm-note">' + t("askui.keyturns.chosen") + "</p>";
  if (!hits.length) return h + '<p class="gm-note">' + t("askui.keyturns.none") + "</p>";
  h += '<ul class="gm-kts" role="list">' + hits.map((hit) => {
    const steps = (hit.steps || []).filter((s) => s && s.k != null);
    const k = steps.length ? steps[0].k : null;
    const words = KEY_WORDS[hit.criterion]
      || (hit.msg ? msgText(hit) : hit.criterion ? t("ask.analysis.criterion." + hit.criterion, hit.args || {}) : "")
      || hit.note || t("askui.keyturns.fallback");
    const attrs = k != null ? ' data-act="games:watstep" data-id="' + esc(id) + '" data-k="' + esc(k) + '" data-turn="' + esc(hit.turn) + '"' : " disabled";
    const aria = t(k != null ? "askui.keyturns.aria_open" : "askui.keyturns.aria", {turn: hit.turn, words});
    return '<li><button class="gm-turn gm-kt"' + attrs + ' aria-label="' + esc(aria) + '"><span class="gm-tn">T' + esc(hit.turn) + "</span><span><span>" +
      esc(words) + "</span>" + (steps.length > 1 ? '<span class="gm-who"> · ' + t("askui.keyturns.steps", {n: steps.length}) + "</span>" : "") +
      '</span><span class="gm-lp">' + t("askui.keyturns.watch") + "</span></button></li>";
  }).join("") + "</ul>";
  if (more) h += '<p class="gm-note">' + esc(more) + "</p>";
  return h;
}

// One game's ending in one line (`game_metrics.termination`). `start` is the loser's LP at the start (8000 unless
// the timeline says otherwise). A quit is named as one, never as a win.
export function terminationText(sum, start) {
  const m = (sum && sum.metrics) || {};
  const term = m.termination;
  const seat = sum && sum.seat != null ? sum.seat : 0;
  const who = (s) => (s === seat ? "you" : "other");
  if (!term || !term.end) return t("askui.term.none");
  const end = term.end;
  if (term.quit && term.quitter != null) {
    const q = term.quitter;
    const lp = end.lp && end.lp[q] != null ? end.lp[q] : null;
    return t(lp != null ? "askui.term.quit_lp" : "askui.term.quit", {side: who(q), turn: end.turn, lp: lp ?? ""});
  }
  const winner = end.winner;
  if (winner == null) return t("askui.term.ended", {turn: end.turn, kind: end.kind ? String(end.kind).replace(/_/g, " ") : t("askui.term.no_result")});
  const loser = 1 - winner;
  const lp = end.lp || [];
  const from = Array.isArray(start) ? start[loser] : start != null ? start : 8000;
  if (loser === seat) return t("askui.term.lost_lp", {turn: end.turn, from, to: lp[loser]});
  return t("askui.term.won_lp", {turn: end.turn, from, to: lp[loser]});
}

// The user's own play as "x of y" rows (`game_metrics`): a refused metric keeps the library's message and action.
export function playNumbers(sum) {
  const m = (sum && sum.metrics) || {};
  const seat = sum && sum.seat != null ? sum.seat : 0;
  const pick = (v) => (Array.isArray(v) ? v[seat] : v);
  const rows = [];
  const add = (label, value, detail, step) => rows.push({label, value, detail, step});
  const refuse = (x) => {
    if (!(x && x.refused)) return false;
    rows.push({label: x.refused, action: x.action, refused: true});
    return true;
  };
  const interaction = pick(m.interaction && m.interaction.by_seat);
  if (!refuse(interaction)) {
    let offered = 0, used = 0, step = null;
    for (const turn of interaction || []) for (const w of (turn && turn.windows) || []) {
      offered += w.offered || 0; used += w.used || 0;
      if (!step && w.used_steps && w.used_steps.length) step = w.used_steps[0];
    }
    add(t("askui.play.responses"), t("askui.play.of", {used, offered: offered}), t("askui.play.responses_note"), step);
  }
  const held = pick(m.held_unused && m.held_unused.by_seat);
  if (!refuse(held)) {
    const h = (held && held.held || []).length, u = (held && held.used || []).length, n = (held && held.unused || []).length;
    add(t("askui.play.held"), t("askui.play.of", {used: u, offered: h}), n ? t("askui.play.never_used", {n}) : t("askui.play.all_used"), held && held.steps && held.steps[0]);
  }
  const ended = pick(m.ended_with_plays && m.ended_with_plays.by_seat);
  if (!refuse(ended)) add(t("askui.play.ended"), String((ended && ended.count) || 0), t("askui.play.ended_note"), ended && ended.steps && ended.steps[0]);
  const attack = pick(m.attack_when_able && m.attack_when_able.by_seat);
  if (!refuse(attack)) add(t("askui.play.attacks"), t("askui.play.of", {used: (attack && attack.attacks || 0), offered: (attack && attack.opportunities || 0)}), t("askui.play.attacks_note"), attack && ((attack.attack_steps && attack.attack_steps[0]) || (attack.steps && attack.steps[0])));
  const cards = pick(m.cards_used && m.cards_used.by_seat);
  if (!refuse(cards)) add(t("askui.play.cards"), String((cards && cards.used || []).length), t("askui.play.cards_note"), cards && cards.used && cards.used[0] && cards.used[0].steps && cards.used[0].steps[0]);
  return rows;
}

// A still of the play screen (../../lib/stills.js): the board as a duel shows it. Tapping it opens Watch at that
// play (`<ns>:watchat` with the game and its choice count).
export function stillHTML(key, f, label, ns, id, choice) {
  const e = still(key, f);
  if (e.error) {
    return '<div class="ab-fail" role="alert">' + esc(t("askui.still.failed", {detail: asText(e.error)})) + ' <button class="ak-btn" data-act="' + ns + ':still" data-key="' + esc(key) + '">' + t("askui.retry") + "</button></div>";
  }
  if (!e.url) return '<div class="ab-still ab-sw" role="img" aria-label="' + esc(label) + '"><span>' + t("askui.still.drawing") + "</span></div>";
  return '<button class="ab-still" data-act="' + ns + ':watchat" data-id="' + esc(id) + '" data-choice="' + esc(choice) + '" aria-label="' + esc(t("askui.still.opens", {label})) +
    '"><img src="' + esc(e.url) + '" alt=""></button>';
}

// ---- blocks ---------------------------------------------------------------------------------------------------
const ICO = (d) => '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
const PLAY = ICO('<path d="M8 5.5v13l10-6.5z"/>'), PAUSE = ICO('<path d="M9 6v12M15 6v12"/>');
const PREV = ICO('<path d="m14.5 6-6 6 6 6"/>'), NEXT = ICO('<path d="m9.5 6 6 6-6 6"/>');

function loadingHTML(fr, key, what, ns) {
  if (fr && fr.error) {
    return '<div class="ab-fail" role="alert">' + esc(t("askui.block.failed_" + what, {detail: asText(fr.error)})) +
      ' <button class="ak-btn" data-act="' + (ns || "ask") + ':frames" data-key="' + esc(key) + '">' + t("askui.retry") + "</button></div>";
  }
  return '<div class="ab-wait" role="status">' + t("askui.block.replaying") + "</div>";
}

function spark(r, hot, hotLabel) {
  const log = r.log || [];
  const pts = log.map((row) => ({turn: row.turn, y: (row.lp_at_start || [])[0], o: (row.lp_at_start || [])[1]}));
  const fin = r.final_lp || {};
  pts.push({turn: null, y: fin.you, o: fin.opponent});
  const top = Math.max(8000, ...pts.map((p) => Math.max(p.y || 0, p.o || 0)));
  const W = 340, n = pts.length;
  const x = (i) => 6 + i * (W / Math.max(1, n - 1)), yv = (v) => 6 + (1 - Math.max(0, v || 0) / top) * 40;
  const path = (k) => "M" + pts.map((p, i) => x(i).toFixed(1) + " " + yv(p[k]).toFixed(1)).join(" L");
  const every = n > 14 ? Math.ceil(n / 12) : 1;
  const labels = pts.map((p, i) => (p.turn != null && (i % every === 0) ? '<text x="' + (x(i) - 2).toFixed(1) + '" y="54">' + p.turn + "</text>" : "")).join("");
  const dots = pts.map((p, i) => (p.turn != null && hot.has(p.turn) ? '<circle class="ab-hot" cx="' + x(i).toFixed(1) + '" cy="' + yv(p.y).toFixed(1) + '" r="3.5"/>' : "")).join("");
  const label = t(hot.size ? "askui.spark.label_marked" : "askui.spark.label", {
    you: fin.you != null ? fin.you : "?",
    opponent: fin.opponent != null ? fin.opponent : "?",
    turns: [...hot].join(", "),
  });
  return '<svg class="ab-spark" viewBox="0 0 352 56" role="img" aria-label="' + esc(label) + '"><line class="ab-g" x1="6" x2="346" y1="46" y2="46"/>' + labels +
    '<path class="ab-o" d="' + path("o") + '"/><path class="ab-y" d="' + path("y") + '"/>' + dots + "</svg>" +
    '<div class="ab-legend"><span><i class="ab-ly"></i>' + t("askui.spark.you") + '</span><span><i class="ab-lo"></i>' + t("askui.spark.opponent") + "</span>" +
    (hot.size ? '<span class="ab-lr"><i class="ab-lh"></i>' + (hotLabel || t("askui.spark.marked", {n: hot.size})) + "</span>" : "") + "</div>";
}

export function gameHTML(b, hotLabel) {
  const r = b.r;
  const res = r.result === "you won" ? ['<span class="ab-res ab-w">' + t("askui.game.won") + "</span>"] : r.result === "you lost" ? ['<span class="ab-res ab-l">' + t("askui.game.lost") + "</span>"] : [""];
  const went = r.you_went === "first" ? t("askui.game.went_first") : r.you_went === "second" ? t("askui.game.went_second") : "";
  const sub = [r.turns != null ? t("askui.game.turns", {n: r.turns}) : "", went, r.ended_by ? t("askui.game.ended_by", {how: r.ended_by}) : ""].filter(Boolean).join(" · ");
  return '<div class="ab-rb" role="group" aria-label="' + esc(t("askui.game.aria", {your: r.your_deck || "", opponent: r.opponent_deck || "", result: r.result || ""})) + '">' +
    '<div class="ab-rh"><span class="ab-k">' + t("askui.game.heading") + "</span>" + res[0] + '<span class="ab-r">' + esc(sub) + "</span></div>" +
    '<div class="ab-title">' + esc(t("askui.game.vs", {your: r.your_deck || t("askui.game.your_deck"), opponent: r.opponent_deck || t("askui.game.opponent")})) + "</div>" + spark(r, b.hot, hotLabel) + "</div>";
}

// One step of every playing turn (the chat's and the Games screen's timers): `uis` maps a sequence's key to its
// {i, playing}, `frames(key)` gives its frames. The next play comes only once the board on screen is drawn, so a slow
// phone never runs ahead of its pictures (2026-11-16: "Drawing the board…" at play 11 of 17). True while any plays.
// A turn's controls (prev | play/pause | next) on block `key` of `uis` with `n` plays; returns whether it now plays.
// The block becomes the live board (lib/stills.js liveBoard) and every other block of `uis` goes back to its still.
export function seqAct(uis, key, n, d) {
  const u = uis.get(key);
  for (const [k, x] of uis) if (k !== key) x.board = false;
  u.board = true;
  if (d === "prev") { u.i = Math.max(0, u.i - 1); u.playing = false; }
  else if (d === "next") { u.i = Math.min(n - 1, u.i + 1); u.playing = false; }
  else if (u.playing) u.playing = false;
  else { if (u.i + 1 >= n) u.i = 0; u.playing = n > 1; }
  return u.playing;
}

export function stepSeqs(uis, frames) {
  let any = false;
  for (const [k, u] of uis) {
    if (!u.playing) continue;
    const fr = frames(k);
    // Its plays still on their way (a slow phone): it waits for them. Stopping here, a turn opened before its plays
    // arrived never played.
    if (!fr || fr.pending) { any = true; continue; }
    const n = fr.frames ? fr.frames.length : 0;
    if (u.i + 1 < n && (u.board || stillDone(k + ":" + u.i))) u.i += 1;
    if (u.i + 1 >= n) u.playing = false; else any = true;
  }
  return any;
}

export function seqHTML(b, fr, ui, ns) {
  ns = ns || "ask";
  // b.xp: the Games screen's export action for this turn (an icon in the header; the chat has none).
  const xp = b.xp ? '<button class="ak-ibtn gm-xpi" data-act="' + esc(b.xp) + '" aria-label="' + t("askui.seq.export") + '">' + b.xpIcon + "</button>" : "";
  const head = '<div class="ab-rh"><span class="ab-k">' + esc(t("askui.turn.n", {n: b.turn})) + "</span>" + esc(fr && fr.player === "opponent" ? t("askui.seq.opp_plays") : t("askui.seq.your_plays")) + xp +
    (fr && fr.decisions ? '<span class="ab-r">' + esc(t("askui.seq.decisions", {n: fr.decisions})) + "</span>" : "") + "</div>";
  if (!fr || !Array.isArray(fr.frames)) return '<div class="ab-rb" role="group" aria-label="' + esc(t("askui.turn.n", {n: b.turn})) + '">' + head + loadingHTML(fr, b.key, "turn", ns) + "</div>";
  const fs = fr.frames;
  if (!fs.length) return '<div class="ab-rb">' + head + '<div class="ab-wait">' + t("askui.seq.no_plays") + "</div></div>";
  const i = Math.min(fs.length - 1, Math.max(0, ui.i || 0));
  const f = fs[i];
  const who = f.who === "you" ? '<span class="ab-who ab-y">' + t("askui.seq.your_tag") + "</span>" : f.who === "opp" ? '<span class="ab-who ab-o">' + t("askui.seq.opp_tag") + "</span>" : "";
  const dots = fs.map((_, k) => '<i class="' + (k === i ? "ab-on" : k < i ? "ab-done" : "") + '"></i>').join("");
  const k = esc(b.key);
  const label = t("askui.seq.label", {turn: b.turn, at: i + 1, n: fs.length, text: f.text || ""});
  // The turn being played or stepped through is the live board; a board that could not start says so (Try again).
  const lerr = ui.board && liveError(b.key);
  const board = lerr ? '<div class="ab-fail" role="alert">' + esc(t("askui.seq.board_failed", {detail: lerr})) + ' <button class="ak-btn" data-act="' + ns + ':still" data-key="live:' + k + '">' + t("askui.retry") + "</button></div>"
    : (ui.board && liveBoard(b.key, fs.map((x) => x.screen), i, {label, ns, id: fr.id || b.id, choice: f.choice})) || stillHTML(b.key + ":" + i, f.screen, label, ns, fr.id || b.id, f.choice);
  return '<div class="ab-rb" role="group" aria-label="' + esc(t("askui.seq.group", {turn: b.turn, at: i + 1, n: fs.length})) + '">' + head + board +
    '<div class="ab-cap"' + (ui.playing ? "" : ' aria-live="polite"') + ">" + who + "<span>" + esc(f.text) + "</span></div>" +
    '<div class="ab-scrub"><button class="ab-sb" data-act="' + ns + ':seq" data-key="' + k + '" data-do="prev" aria-label="' + t("askui.seq.prev") + '"' + (i === 0 ? " disabled" : "") + ">" + PREV + "</button>" +
    '<button class="ab-pp" data-act="' + ns + ':seq" data-key="' + k + '" data-do="play" aria-label="' + (ui.playing ? t("askui.seq.pause") : t("askui.seq.play")) + '">' + (ui.playing ? PAUSE : PLAY) + "</button>" +
    '<button class="ab-sb" data-act="' + ns + ':seq" data-key="' + k + '" data-do="next" aria-label="' + t("askui.seq.next") + '"' + (i === fs.length - 1 ? " disabled" : "") + ">" + NEXT + "</button>" +
    '<span class="ab-dots" aria-hidden="true">' + dots + '</span><span class="ab-n">' + (i + 1) + " / " + fs.length + "</span></div>" +
    (fr.more ? '<div class="ab-note">' + esc(t(ns === "ask" ? "askui.seq.more_ask" : "askui.seq.more_plain", {n: fr.more})) + "</div>" : "") + "</div>";
}

function boardBlockHTML(b, fr) {
  const head = '<div class="ab-rh"><span class="ab-k">' + esc(t("askui.block.decision", {n: b.decision})) + "</span>" +
    (fr && fr.turn != null ? esc(t("askui.block.turn_phase", {turn: fr.turn, phase: phaseName(fr.phase)})) : "") + "</div>";
  if (!fr || !fr.screen) return '<div class="ab-rb">' + head + loadingHTML(fr, b.key, "decision") + "</div>";
  return '<div class="ab-rb" role="group" aria-label="' + esc(t("askui.board.at_decision", {n: b.decision})) + '">' + head +
    stillHTML(b.key, fr.screen, t("askui.board.at_decision", {n: b.decision}), "ask", fr.id || b.id, fr.choice) +
    (fr.you_picked ? '<div class="ab-cap"><span class="ab-who ab-y">' + t("askui.seq.your_tag") + "</span><span>" + esc(fr.you_picked) + "</span></div>" : "") + "</div>";
}

function optHTML(o, tags, cls, best) {
  const th = o.code ? '<div class="ab-th">' + mc({c: o.code, n: o.option}) + "</div>" : '<div class="ab-th ab-nocard">' + NEXT + "</div>";
  return '<div class="ab-opt' + (cls ? " " + cls : "") + '">' + th + '<div class="ab-ol">' + esc(o.option) +
    (tags.length ? '<div class="ab-tags">' + tags.map(([tag, c]) => '<span class="ab-tag ' + c + '">' + tag + "</span>").join("") + "</div>" : "") +
    '</div><div class="ab-nums"><div class="ab-w">' + esc(o.win_chance) + '%</div><div class="ab-p">' + esc(t("askui.bot.prob", {pct: o.bot_prob})) + "</div></div>" +
    '<div class="ab-bars" aria-hidden="true"><i style="width:' + Math.max(0, Math.min(100, +o.bot_prob || 0)) + '%"></i></div></div>';
}

// `o.ns` names the actions (ask | games); `o.acts` replaces the Watch the turn row; `o.key` is the board's frames key.
export function botHTML(b, fr, ui, seqFr, o) {
  o = o || {};
  const ns = o.ns || "ask";
  const r = b.r;
  const top = r.bot_top || [];
  const yours = r.you_picked || null;
  const rows = top.slice();
  // Options are told apart by index (two copies of a card share a label); label only for results without one.
  const same = (o) => !!yours && (o.index != null && yours.index != null ? o.index === yours.index : o.option === yours.option);
  const yi = rows.findIndex(same);
  if (yours && yi < 0) rows.push(yours);
  const best = Math.max(...rows.map((o) => +o.win_chance || 0));
  const head = '<div class="ab-rh"><span class="ab-k">' + esc(t("askui.block.decision", {n: r.decision})) + "</span>" + esc(t("askui.block.turn_phase", {turn: r.turn, phase: phaseName(r.phase)})) +
    '<span class="ab-r">' + t("askui.bot.view") + "</span></div>";
  let h = '<div class="ab-rb" role="group" aria-label="' + esc(t("askui.bot.aria", {n: r.decision})) + '">' + head;
  const bk = o.key || "d:" + r.id + ":" + r.decision;
  h += fr && fr.screen ? stillHTML(bk, fr.screen, t("askui.board.at_decision", {n: r.decision}), ns, r.id, fr.choice) : loadingHTML(fr, bk, "board", ns);
  const now = Math.max(0, Math.min(100, +r.win_chance_now || 0));
  h += '<div class="ab-gauge">' + t("askui.bot.win_chance") + ' <div class="ab-bar" aria-hidden="true"><i style="width:' + now + '%"></i></div><b>' + esc(r.win_chance_now) + "%</b></div>";
  h += '<div class="ab-opts">' + rows.map((o, j) => {
    const tags = [];
    const mine = same(o);
    if (j === 0) tags.push([t("askui.bot.pick"), "ab-bot"]);
    if (mine) {
      tags.push([t("askui.bot.yours"), "ab-you"]);
      const d = Math.round((+o.win_chance || 0) - best);
      const g = grade(d);
      if (g) tags.push([t("askui.bot.pp_grade", {pp: Math.abs(d), grade: g}), "ab-bad"]);
    }
    return optHTML(o, tags, mine ? "ab-mine" : j === 0 ? "ab-best" : "", best);
  }).join("") + "</div>";
  h += '<p class="ab-help">' + t("askui.bot.note") + "</p>";
  const sk = o.seqKey || "t:" + r.id + ":" + r.turn;
  if (o.acts != null) return h + (o.acts ? '<div class="ab-acts">' + o.acts + "</div>" : "") + "</div>";
  h += '<div class="ab-acts"><button class="ak-btn" data-act="' + ns + ':watch" data-key="' + esc(b.key) + '" aria-expanded="' + !!ui.watch + '">' +
    esc(ui.watch ? t("askui.bot.hide_turn") : t("askui.bot.watch_turn")) + "</button></div></div>";
  if (ui.watch) h += seqHTML({kind: "seq", key: sk, id: r.id, turn: r.turn}, seqFr, ui.seqUi || {}, ns);
  return h;
}

function aboardHTML(b, fr) {
  const head = '<div class="ab-rh"><span class="ab-k">' + t("askui.aboard.heading") + "</span>" + esc(t("askui.turn.n", {n: b.turn})) + (b.k != null ? '<span class="ab-r">' + esc(t("askui.aboard.at_step", {n: b.k})) + "</span>" : "") + "</div>";
  if (!fr || !Array.isArray(fr.frames)) return '<div class="ab-rb">' + head + loadingHTML(fr, b.key, "step", "ask") + "</div>";
  const fs = fr.frames;
  if (!fs.length) return '<div class="ab-rb">' + head + '<div class="ab-wait">' + t("askui.seq.no_plays") + "</div></div>";
  // The closest play at or before the step: frames carry how many choices the game had made by then.
  let i = fs.length - 1;
  if (b.k != null) {
    i = 0;
    for (let j = 0; j < fs.length; j++) if (fs[j].choice <= b.k) i = j;
  }
  const f = fs[i];
  const label = b.k != null ? t("askui.aboard.label_step", {turn: b.turn, step: b.k}) : t("askui.aboard.label", {turn: b.turn});
  return '<div class="ab-rb" role="group" aria-label="' + esc(label) + '">' + head +
    stillHTML(b.key + ":" + i, f.screen, label, "ask", b.id, f.choice) +
    (f.text ? '<div class="ab-cap">' + esc(f.text) + "</div>" : "") + "</div>";
}

function keyTurnsBlock(b) {
  return '<div class="ab-rb" role="group" aria-label="' + t("askui.keyturns.heading") + '">' + '<div class="ab-rh"><span class="ab-k">' + t("askui.keyturns.heading") + '</span><span class="ab-r">' + t("askui.keyturns.tag") + "</span></div>" +
    keyTurnsHTML(b.r, b.id) + "</div>";
}

function metricsBlock(b) {
  const rows = playNumbers(b.r).filter((r) => !r.refused).slice(0, 3);
  const refused = playNumbers(b.r).find((r) => r.refused);
  // Only a pinned game id (or a legacy concrete one) opens the analysis; an alias-only historical block stays
  // readable but has no active link.
  const link = b.link
    ? '<div class="ab-acts"><button class="ak-btn" data-act="games:analysis" data-id="' + esc(b.link) + '">' + t("askui.metrics.open") + "</button></div>"
    : '<p class="ab-help ab-linkmiss" role="note">' + t("server.storage.analysis_unlinked") +
      ' <b class="ab-un">' + t("askui.metrics.unlinked") + "</b></p>";
  return '<div class="ab-rb" role="group" aria-label="' + t("askui.metrics.heading") + '">' + '<div class="ab-rh"><span class="ab-k">' + t("askui.metrics.tag") + "</span></div>" +
    '<p class="ab-title">' + esc(terminationText(b.r)) + "</p>" +
    (refused ? '<div class="ab-fail" role="alert">' + esc(refused.label) + (refused.action ? " " + esc(refused.action) : "") + "</div>" :
      '<div class="ab-metrics">' + rows.map((r) => '<span><b>' + esc(r.value) + "</b>" + esc(r.label) + "</span>").join("") + "</div>") +
    link + "</div>";
}

// One block; `frames(key)` is the ask_frames cache, `ui(key)` the block's play state. `opts` carries the saved-deck
// card's own state (opts.deck) and the card names other tool results in this answer know (opts.names).
export function blockHTML(b, frames, ui, opts) {
  if (b.kind === "game") return gameHTML(b);
  if (b.kind === "seq") return seqHTML(b, frames(b.key), ui(b.key));
  if (b.kind === "board") return boardBlockHTML(b, frames(b.key));
  if (b.kind === "aboard") return aboardHTML(b, frames(b.key));
  if (b.kind === "keyturns") return keyTurnsBlock(b);
  if (b.kind === "metrics") return metricsBlock(b);
  if (b.kind === "deck") return deckBlockHTML(b.r, (opts && opts.deck) || null, b.edit, opts && opts.names);
  if (b.kind === "bot") {
    const u = ui(b.key);
    const sk = "t:" + b.r.id + ":" + b.r.turn;
    return botHTML(b, frames("d:" + b.r.id + ":" + b.r.decision), {watch: u.watch, seqUi: ui(sk)}, frames(sk));
  }
  return "";
}
