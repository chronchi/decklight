// Watch: a saved game replayed in the play screen itself (user 2026-11-15: "the replays/everything should be like what
// we have when we play, not a different style"; mock shots scripts/app/watch_mock_shots.py, approved the same day with
// "one play" steps and the opponent's hand shown). The board is ../../lib/player.js (the app in replay mode, fed the
// server's `games:watch` frames, with the duel's own cue animations); this file adds the controls around it: back to
// the start of the turn, one play back, play/pause, one play on, the next turn, the speed, Export and Close, in one bar
// over the board's bottom that hides while the game plays (a tap, a pause or keyboard focus brings it back).
// Its DOM lives outside the app's re-rendered markup (the player's iframe must survive every render).
import {esc} from "../../render/card.js";
import {framesOf, Player} from "../../lib/player.js";
import {cardRowHTML, miniCard} from "../ask/blocks.js";
import {markInfo, markWord} from "../../render/stats.js";
import {asText, fieldText, t} from "../../lib/i18n.js";

const KEY = "games:watch:";
const HOLD = {"1": 1100, "2": 550};   // a pause on each play while playing (ms)
const SHOWN_MS = 3000;                 // the bar brought back while playing hides again after this
const ICO = (d, cls) => '<svg class="' + (cls || "w-ico") + '" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
const I = {
  first: ICO('<path d="M7 6v12M17 6l-7 6 7 6"/>'),
  prev: ICO('<path d="m14.5 6-6 6 6 6"/>'),
  play: ICO('<path d="M8 5.5v13l10-6.5z"/>', "w-ico w-fill"),
  pause: ICO('<path d="M9 6v12M15 6v12"/>'),
  next: ICO('<path d="m9.5 6 6 6-6 6"/>'),
  last: ICO('<path d="M17 6v12M7 6l7 6-7 6"/>'),
  share: ICO('<path d="M12 4v11M8 8l4-4 4 4"/><path d="M6 12v6.5A1.5 1.5 0 0 0 7.5 20h9a1.5 1.5 0 0 0 1.5-1.5V12"/>'),
  close: ICO('<path d="M7 7l10 10M17 7 7 17"/>'),
  star: ICO('<path d="M12 3.6l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.6-5 2.6.9-5.6-4-3.9 5.6-.8z"/>'),
  starred: ICO('<path d="M12 3.6l2.5 5.1 5.6.8-4 3.9.9 5.6-5-2.6-5 2.6.9-5.6-4-3.9 5.6-.8z"/>', "w-ico w-fill"),
};
const reduced = () => { try { return matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { return false; } };
const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

// The two read-only panels an analysis step adds to Watch, from the same tools the analysis page reads: what applies
// now (`board.continuous`) and what the seat knows of the opponent's hand (`belief`). Card rows are the app's
// (blocks.js cardRowHTML); a hidden card never shows a code or a name.
export function panelsHTML(board, belief) {
  let h = "";
  if (board) {
    h += '<section class="w-panel"><h2>' + esc(t("games.watch.applies")) + "</h2>";
    if (board.pending) h += '<p class="w-note" role="status">' + esc(t("games.watch.reading_applies")) + "</p>";
    else if (board.error) h += '<p class="w-note" role="alert">' + esc(t("games.watch.board_failed", {detail: asText(board.error)})) + "</p>";
    else {
      const cards = ((board.summary && board.summary.continuous) || []).filter((c) => c && c.card);
      h += cards.length ? '<div class="w-list">' + cards.map((c) => cardRowHTML(c.card, c.text || "")).join("") + "</div>"
        : '<p class="w-note">' + esc(t("games.watch.none_applies")) + "</p>";
    }
    h += "</section>";
  }
  if (belief) {
    h += '<section class="w-panel"><h2>' + esc(t("games.watch.know_hand")) + "</h2>";
    if (belief.pending) h += '<p class="w-note" role="status">' + esc(t("games.watch.reading_know")) + "</p>";
    else if (belief.error) h += '<p class="w-note" role="alert">' + esc(t("games.watch.hand_failed", {detail: asText(belief.error)})) + "</p>";
    else {
      const hand = (belief.summary && belief.summary.opponent_hand) || {};
      const slots = (hand.slots || []).filter((s) => s && s.knowledge === "known");
      const unknown = hand.unknown_slots != null ? hand.unknown_slots : Math.max(0, (hand.count || 0) - slots.length);
      h += '<p class="w-note">' + esc(t("games.watch.hand_counts", {n: hand.count != null ? hand.count : 0, known: slots.length, unknown})) + "</p>";
      let rows = slots.map((s) => cardRowHTML({code: s.code, name: s.name, seen: "revealed"}, t("games.watch.in_hand"))).join("");
      rows += (hand.floating || []).filter((c) => c && c.code).map((c) => cardRowHTML({code: c.code, name: c.name, seen: "revealed"}, t("games.watch.in_hand_unknown_slot"))).join("");
      rows += (hand.maybe || []).filter((c) => c && c.code).map((c) => cardRowHTML({code: c.code, name: c.name, seen: "revealed"}, t("games.watch.maybe_in_hand"))).join("");
      h += rows ? '<div class="w-list">' + rows + "</div>" : "";
      if (unknown) h += '<p class="w-note">' + esc(t("games.watch.unseen", {n: unknown})) + "</p>";
    }
    h += "</section>";
  }
  return h;
}

// The decision panel when Watch opens from a Turns mark (`at.marks`, `at.mi`): the mark, the win-chance change, your
// pick against the bot's, the review's note, and Previous/Next mark through the game's marked decisions.
export function decisionPanelHTML(marks, mi) {
  const e = marks && marks[mi];
  if (!e) return "";
  const m = markInfo(e.mark);
  const mark = markWord(e.mark);
  const d = typeof e.win_pts_lost === "number" ? (e.win_pts_lost <= 0 ? "−" + Math.abs(e.win_pts_lost) : "+" + e.win_pts_lost) : "";
  const pick = (x, tag, you) => {
    const c = (x && x.card) || {};
    const th = c.code ? '<span class="gm-th">' + miniCard(c.code, c.name) + "</span>" : '<span class="gm-th none" aria-hidden="true"></span>';
    return '<div class="w-pick">' + th + "<span>" + esc(fieldText(x, "label")) + '</span><span class="ab-tag' + (you ? " ab-you" : "") + '">' + tag + "</span></div>";
  };
  return '<section class="w-panel w-dec" aria-label="' + esc(t("games.watch.decision_aria", {n: mi + 1, total: marks.length, mark})) + '">' +
    '<div class="w-dh"><span class="rmk ' + m.cls + '" aria-hidden="true">' + m.glyph + '</span><b>' + esc(mark) + "</b><span>T" + esc(e.turn) + " · " + (mi + 1) + "/" + marks.length + "</span>" +
    '<span class="w-dd" aria-label="' + esc(t("games.watch.lost_aria", {d})) + '">' + esc(d) + " <small>" + esc(t("games.watch.lost_pp")) + "</small></span>" +
    '<button class="w-btn w-dx" data-w="mclose" aria-label="' + esc(t("games.watch.hide_panel")) + '"><svg class="w-ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7 7 17"/></svg></button></div>' +
    pick(e.your, t("games.decision.your_pick"), true) + pick(e.agent, t("games.decision.best"), false) + (e.note_msg || e.note ? '<p class="w-note">' + esc(e.note_msg ? fieldText({msg: e.note_msg, args: e.note_args}, "text") : e.note) + "</p>" : "") +
    '<div class="w-dnav"><button class="ak-btn" data-w="mprev"' + (mi > 0 ? "" : " disabled") + ">" + esc(t("games.watch.prev_mark")) + "</button>" +
    '<button class="ak-btn" data-w="mnext"' + (mi < marks.length - 1 ? "" : " disabled") + ">" + esc(t("games.watch.next_mark")) + "</button></div></section>";
}

// A missing image must not be silent (AGENTS): when card art is on but the background sync is waiting for Wi-Fi and
// not everything is saved, the replay says so and points at the action. The note is transient (ART_NOTE_MS) so it
// does not sit over the board for the whole replay.
export const ART_NOTE_MS = 12000;
export function artNotice(art, on) {
  if (!on || !art || art.state !== "waiting_wifi") return "";
  const have = art.have || 0, total = art.total || 0;
  if (!total || have >= total) return "";
  return t("games.watch.art_missing");
}

export function watchView(ctx) {
  // ctx = {send(msg), mock, act(kind, el) (the Games feature's actions), exportFrom({id, title, lastTurn, turn, play, playsByTurn})}
  let n = 0;
  let w = null;   // {id, at, req, data: {pending}|{error}|result, i, playing, shown, hideT, speed, busy, want, root, player, opener}

  function ask() {
    n += 1;
    w.req = n;
    w.data = {pending: true};
    if (!ctx.mock) ctx.send({t: "ask_data", key: KEY + n, what: "watch", args: {record: w.id}});
  }

  // An analysis step id's `k`: the server says which Watch frame it is (`analysis step_choice`; both seats' steps map
  // to a frame). The same tools give the two panels at that step.
  function askStep() {
    n += 1;
    w.stepReq = n;
    w.data = {pending: true};
    if (!ctx.mock) ctx.send({t: "ask_data", key: KEY + n, what: "analysis", args: {record: w.id, tool: "step_choice", k: +w.at.k}});
  }
  function askPanels(k) {
    w.panelReq = {board: ++n, belief: ++n};
    w.panels = {board: {pending: true}, belief: {pending: true}};
    if (ctx.mock) return;
    ctx.send({t: "ask_data", key: KEY + w.panelReq.board, what: "analysis", args: {record: w.id, tool: "board", step: k}});
    ctx.send({t: "ask_data", key: KEY + w.panelReq.belief, what: "analysis", args: {record: w.id, tool: "belief", step: k}});
  }

  // at: {choice} (a still's play, a decision; with `marks` and `mi` from a Turns mark), {turn} or {k} (an analysis step id).
  // opts: {starred, onKeep(next)} — the same star the Games row shows; the screen owns the game_keep call.
  function open(id, at, opts) {
    if (w) close();
    if (typeof document === "undefined") return;
    const o = opts || {};
    const root = document.createElement("div");
    root.id = "watch";
    root.setAttribute("role", "dialog");
    root.setAttribute("aria-modal", "true");
    root.setAttribute("aria-label", t("games.watch.replay_aria"));
    root.setAttribute("data-close", "games:wclose");
    root.tabIndex = -1;
    root.innerHTML = '<div class="w-stage"></div><div class="w-tap" aria-hidden="true"></div><div class="w-msg"></div><p class="w-art" role="status"></p><div class="w-panels"></div><div class="w-bar"></div><div class="w-line" aria-hidden="true"><i></i></div><p class="w-sr" aria-live="polite"></p><div class="w-sheet"></div>';
    document.body.appendChild(root);
    root.addEventListener("click", onClick);
    // Tabbing into the hidden bar shows it, and it stays while a control has keyboard focus.
    root.addEventListener("focusin", (ev) => { if (w && w.playing && !w.shown && keyFocus()) reveal(); });
    w = {id, at: at || {}, i: 0, playing: false, shown: false, hideT: 0, noteT: 0, speed: "1", busy: false, want: null, root, player: null,
         opener: document.activeElement, data: null, stepReq: null, panelReq: null, panels: null,
         starred: !!o.starred, onKeep: o.onKeep || null};
    if (w.at.k != null) askStep(); else ask();
    paint();
    root.focus();
  }

  function close() {
    if (!w) return false;
    const o = w.opener;
    w.playing = false;
    clearTimeout(w.hideT);
    clearTimeout(w.noteT);
    if (w.player) w.player.destroy();
    w.root.remove();
    w = null;
    if (o && o.isConnected) o.focus({preventScroll: true});
    return true;
  }

  function onReply(mkey, m) {
    if (!w) return;
    const k = +mkey;
    if (w.stepReq != null && k === w.stepReq) {
      w.stepReq = null;
      if (m.error) { w.data = {error: m.error}; paint(); return; }
      const step = m.result || {};
      const stepK = +w.at.k;
      w.at = step.choice != null ? {choice: step.choice} : {turn: step.turn || 1};
      askPanels(stepK);
      ask();
      paint();
      return;
    }
    if (w.panelReq && (k === w.panelReq.board || k === w.panelReq.belief)) {
      const which = k === w.panelReq.board ? "board" : "belief";
      w.panels = w.panels || {};
      w.panels[which] = m.error ? {error: m.error} : m.result;
      paint();
      return;
    }
    if (k !== w.req) return;
    if (m.error) { w.data = {error: m.error}; paint(); return; }
    w.data = m.result;
    start().catch((e) => { if (w) { w.data = {error: String((e && e.message) || e)}; paint(); } });
  }

  async function start() {
    const r = w.data;
    const fs = framesOf(r);
    if (!fs.length) throw new Error(t("games.watch.err_no_plays"));
    w.root.setAttribute("aria-label", t("games.watch.replay_title_aria", {title: asText(r.title)}));
    let i = 0;
    if (w.at.choice != null) {
      const k = fs.findIndex((f) => f.choice >= +w.at.choice);
      i = k < 0 ? fs.length - 1 : k;
    } else if (w.at.turn != null) {
      const k = fs.findIndex((f) => f.turn === +w.at.turn && f.stop);
      i = k < 0 ? 0 : k;
    }
    w.i = i;
    const note = artNotice(ctx.artState && ctx.artState(), ctx.artOn && ctx.artOn());
    const noteEl = w.root.querySelector(".w-art");
    if (note && noteEl) {
      noteEl.textContent = note;
      const owner = w;
      w.noteT = setTimeout(() => { if (w === owner) { const el = w.root.querySelector(".w-art"); if (el) el.textContent = ""; } }, ART_NOTE_MS);
    }
    w.player = new Player(w.root.querySelector(".w-stage"), {title: t("render.player.board")});
    paint();
    const me = w;
    await me.player.load(fs, {speed: me.speed});
    await me.player.show(i, {cues: false});
    if (w !== me) return;
    w.ready = true;
    paint();
  }

  // ---- moving through the game ----
  const frames = () => (w && w.data && w.data.frames) || [];
  function nextStop(i) { const fs = frames(); for (let k = i + 1; k < fs.length; k++) if (fs[k].stop) return k; return null; }
  function prevStop(i) { const fs = frames(); for (let k = i - 1; k >= 0; k--) if (fs[k].stop) return k; return null; }
  function turnStart(turn) { return frames().findIndex((f) => f.turn === turn && f.stop); }

  // Show frame `target`: the plays in between with their cue animations (`animate`), or the board at once.
  async function go(target, animate) {
    if (!w || !w.ready || target == null) return;
    if (w.busy) { w.want = {target, animate: false}; return; }
    const me = w;
    me.busy = true;
    try {
      if (animate && target > me.i && !reduced()) {
        for (let j = me.i + 1; j <= target; j++) {
          if (me.want || w !== me) break;
          await me.player.show(j, {});
          me.i = j;
          paint();
        }
      } else {
        await me.player.show(target, {cues: false});
        me.i = target;
      }
    } finally {
      me.busy = false;
    }
    if (w !== me) return;
    paint(true);
    if (me.want) { const x = me.want; me.want = null; await go(x.target, x.animate); }
  }

  // The bar while playing: hidden, or brought back for SHOWN_MS (kept while a control has keyboard focus).
  const keyFocus = () => !!w.root.querySelector(".w-bar :focus-visible");
  function reveal() {
    if (!w) return;
    clearTimeout(w.hideT);
    w.shown = true;
    const me = w;
    if (me.playing) me.hideT = setTimeout(function hide() {
      if (w !== me || !me.playing) return;
      if (keyFocus()) { me.hideT = setTimeout(hide, SHOWN_MS); return; }
      me.shown = false;
      paint();
    }, SHOWN_MS);
    paint();
  }

  async function play() {
    const me = w;
    me.playing = true;
    if (keyFocus()) reveal(); else me.shown = false;
    paint();
    if (nextStop(me.i) == null) await go(0, false);
    while (w === me && me.playing) {
      if (typeof document !== "undefined" && document.hidden) { me.playing = false; break; }
      const k = nextStop(me.i);
      if (k == null) { me.playing = false; break; }
      await go(k, true);
      if (w !== me || !me.playing) break;
      await sleep(HOLD[me.speed]);
    }
    if (w === me) paint(true);
  }

  async function setSpeed() {
    w.speed = w.speed === "1" ? "2" : "1";
    paint();
    if (!w.ready) return;
    // Only the speed changes: reloading the frames here reset a play in progress, and Watch waited on it for good.
    await w.player.speed(w.speed);
  }

  function onClick(ev) {
    // The export sheet inside Watch's layer: its games:* actions go to the Games feature (app.js only routes clicks
    // inside the app's own markup). A card row's ask:card click opens the app's card sheet (ctx.openCard, as the Ask feature's).
    const sa = ev.target.closest && ev.target.closest(".w-sheet [data-act], .w-panels [data-act]");
    if (sa) {
      const act = sa.getAttribute("data-act");
      if (act.startsWith("games:")) ctx.act(act, sa);
      else if (act === "ask:card") ctx.openCard(+sa.getAttribute("data-code"));
      return;
    }
    if (ev.target.closest && ev.target.closest(".w-tap")) { reveal(); return; }
    // A control used while playing keeps the bar up for another SHOWN_MS.
    if (w && w.playing && ev.target.closest && ev.target.closest(".w-bar")) reveal();
    const b = ev.target.closest && ev.target.closest("[data-w]");
    if (!b || !w || b.disabled) return;
    const a = b.getAttribute("data-w");
    const fs = frames();
    if (a === "close") { close(); return; }
    if (a === "mclose") { w.at.marks = null; paint(); return; }
    if (a === "mprev" || a === "mnext") {
      const mi = w.at.mi + (a === "mnext" ? 1 : -1);
      const e = w.at.marks && w.at.marks[mi];
      if (!e) return;
      w.playing = false;
      w.at.mi = mi;
      w.at.choice = e.choice;
      const k = fs.findIndex((f) => f.choice >= +e.choice);
      go(k < 0 ? fs.length - 1 : k, false);
      paint();
      return;
    }
    if (a === "retry") { if (w.player) { w.player.destroy(); w.player = null; } w.ready = false; if (w.at.k != null && w.stepReq == null) { w.at = {k: w.at.k}; } if (w.at.k != null) askStep(); else ask(); paint(); return; }
    if (a === "export") { w.playing = false; paint(); ctx.exportFrom(exportInfo()); return; }
    if (a === "keep") {
      w.starred = !w.starred;
      if (w.onKeep) w.onKeep(w.starred);
      paint();
      return;
    }
    if (a === "speed") { setSpeed(); return; }
    if (a === "play") { if (w.playing) { w.playing = false; paint(); } else play(); return; }
    w.playing = false;
    const f = fs[w.i];
    if (a === "next") go(nextStop(w.i), true);
    else if (a === "prev") go(prevStop(w.i), false);
    else if (a === "first") {
      const s = turnStart(f.turn);
      go(s >= 0 && s < w.i ? s : turnStart(f.turn - 1), false);
    } else if (a === "last") {
      const s = turnStart(f.turn + 1);
      go(s >= 0 ? s : fs.length - 1, false);
    }
  }

  function exportInfo() {
    const r = w.data, fs = frames(), f = fs[w.i];
    const playsByTurn = {};
    for (const x of fs) if (x.stop) playsByTurn[x.turn] = (playsByTurn[x.turn] || 0) + 1;
    const inTurn = fs.filter((x) => x.turn === f.turn && x.stop);
    const k = inTurn.filter((x) => x.choice <= f.choice).length;
    return {id: w.id, title: asText(r.title), lastTurn: r.last_turn, turn: f.turn, playsByTurn, seat: !!r.seat,
            play: {k: Math.max(0, k - 1), n: inTurn.length, choice: f.choice, text: fieldText(f.caption, "text") || t("games.watch.turn_starts", {n: f.turn})}};
  }

  // ---- drawing the controls ----
  function paint(announce) {
    if (!w) return;
    const R = w.root;
    const msg = R.querySelector(".w-msg"), bar = R.querySelector(".w-bar");
    // The bar and the decision panel are drawn anew: the control that had focus gets it back (keyboard use lost it on
    // every play and every Next mark).
    const pn = R.querySelector(".w-panels");
    const fa = typeof document !== "undefined" && document.activeElement;
    const fk = fa && (bar.contains(fa) || (pn && pn.contains(fa))) ? fa.getAttribute("data-w") : null;
    const refocus = () => { const b = fk && R.querySelector('[data-w="' + fk + '"]'); if (b && !b.disabled) b.focus({preventScroll: true}); else if (fk) R.focus({preventScroll: true}); };
    if (pn) pn.innerHTML = (w.ready && w.at.marks ? decisionPanelHTML(w.at.marks, w.at.mi) : "") + (w.panels ? panelsHTML(w.panels.board, w.panels.belief) : "");
    const d = w.data;
    R.classList.toggle("hidebar", !!(w.ready && w.playing && !w.shown));
    const closeB = '<button class="w-btn w-x" data-w="close" aria-label="' + esc(t("games.watch.close_aria")) + '">' + I.close + "</button>";
    const exportB = '<button class="w-btn w-xp" data-w="export" aria-label="' + esc(t("games.watch.export_aria")) + '"' + (w.ready ? "" : " disabled") + ">" + I.share + "</button>";
    if (d && d.error) {
      msg.innerHTML = '<div class="w-card" role="alert"><b>' + esc(t("games.watch.open_failed")) + "</b><p>" + esc(asText(d.error)) + '.</p><div class="w-acts">' +
        '<button class="ak-btn" data-w="retry">' + esc(t("games.watch.retry")) + '</button><button class="ak-btn" data-w="close">' + esc(t("games.watch.close")) + "</button></div></div>";
      bar.innerHTML = "";
      return;
    }
    if (!w.ready) {
      msg.innerHTML = '<div class="w-card" role="status">' + esc(t(w.stepReq != null ? "games.watch.reading_step" : "games.watch.replaying")) + "</div>";
      bar.innerHTML = '<div class="w-row">' + closeB + exportB + "</div>";
      refocus();
      return;
    }
    msg.innerHTML = "";
    const fs = frames(), f = fs[w.i], last = d.last_turn;
    const inTurn = fs.filter((x) => x.turn === f.turn && x.stop);
    const k = Math.max(1, inTurn.filter((x) => x.choice <= f.choice).length);
    const pct = (100 * w.i) / Math.max(1, fs.length - 1);
    const atEnd = nextStop(w.i) == null, atStart = prevStop(w.i) == null;
    const btn = (a, ico, label, off, cls) => '<button class="w-btn' + (cls ? " " + cls : "") + '" data-w="' + a + '" aria-label="' + label + '"' + (off ? " disabled" : "") + ">" + ico + "</button>";
    const keepB = '<button class="w-btn w-keep' + (w.starred ? " on" : "") + '" data-w="keep" aria-pressed="' + !!w.starred +
      '" aria-label="' + esc(t(w.starred ? "games.unstar" : "games.star")) + '">' + (w.starred ? I.starred : I.star) + "</button>";
    bar.innerHTML = '<div class="w-meta"><div class="w-prog" aria-hidden="true"><i style="width:' + pct.toFixed(1) + '%"></i></div>' +
      '<span class="w-pos">' + esc(t("games.watch.position", {turn: f.turn, last, k, n: inTurn.length})) + '</span></div><div class="w-row">' + closeB + keepB +
      btn("first", I.first, t("games.watch.first"), atStart) + btn("prev", I.prev, t("games.watch.prev"), atStart) +
      btn("play", w.playing ? I.pause : I.play, t(w.playing ? "games.watch.pause" : atEnd ? "games.watch.play_start" : "games.watch.play"), false, "w-play") +
      btn("next", I.next, t("games.watch.next"), atEnd) + btn("last", I.last, t("games.watch.next_turn"), atEnd) +
      '<button class="w-btn w-sp" data-w="speed" aria-label="' + esc(t("games.watch.speed_aria", {mode: w.speed === "2" ? "double" : "normal"})) + '">' + w.speed + "×</button>" + exportB + "</div>";
    R.querySelector(".w-line > i").style.width = pct.toFixed(1) + "%";
    refocus();
    if (announce && !w.playing) {
      const c = f.caption;
      R.querySelector(".w-sr").textContent = t("games.watch.spoken", {
        turn: f.turn, k, n: inTurn.length, has: c ? "yes" : "",
        said: c ? (c.actor ? t("games.watch.spoken_actor", {actor: c.actor, said: fieldText(c, "text")}) : fieldText(c, "text")) : "",
      });
    }
  }

  if (typeof document !== "undefined") document.addEventListener("visibilitychange", () => { if (document.hidden && w) { w.playing = false; paint(); } });

  return {
    open, close, onReply,
    get isOpen() { return !!w; },
    // The socket came back: a replay (or the step read) asked on the old one is asked again.
    enter() { if (!w) return; if (w.stepReq != null) askStep(); else if (w.data && w.data.pending) ask(); },
  };
}
