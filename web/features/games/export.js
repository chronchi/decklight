// Games > Export (mocks docs/ui/mocks/ask/mocks.html export-*; user 2026-11-15: "it can export anything, either whole
// game or parts of it ... yrp, MP4 or gif or anything easily shareable"). One sheet for every entry point: the game's
// header (the whole game), a turn's play sequence, Watch (that turn, or the play on screen) and Select mode (several
// games). The server makes the EDOPro replay and the text (rust/crates/decklight-server/src/ask/export.rs); the video, GIF and
// image are the play screen itself (user 2026-11-15: "the replays/everything should be like what we have when we
// play"): ../../lib/player.js replays the server's `games:watch` frames off screen with the duel's cue animations, and
// each picture is a snapshot of it, encoded with WebCodecs (H.264, ../../lib/mp4.js) or ../../lib/gif.js.
// The files leave through Android's share sheet (ShareBridge.kt) or, in a browser, as a download.
import {esc} from "../../render/card.js";
import {Player} from "../../lib/player.js";
import {muxMp4} from "../../lib/mp4.js";
import {GifWriter} from "../../lib/gif.js";
import {asText, t} from "../../lib/i18n.js";

const KEY = "games:export:";
// [key, label key, pause on each play (ms), cue animation length (x the duel's)]
const SPEEDS = [["slow", "games.export.speed_slow", 1800, 1.5], ["normal", "games.export.speed_normal", 1100, 1],
  ["fast", "games.export.speed_fast", 500, 0.6]];
// An animation gets one picture per frame: MP4 at 60 fps (30 where the encoder cannot do 60, CODECS), GIF at 10.
const GIF_FPS = 10;
const MP4_BITRATE = 1200000;   // 2026-12-14: 2.5 Mbit/s 9.8 MB, 1.2 5.5 MB (text and art as sharp), 0.8 blotches the zone lines
const KEY_EVERY_S = 10;         // a key frame at least this often (seeking)
const END_HOLD_MS = 2000;       // the last play stays on screen a little longer
const GIF_MAX_PLAYS = 80;       // past this a GIF is tens of MB: pick fewer turns
const W = 360, H = 640;         // the player's size in CSS pixels (9:16); video 2x, image 3x, GIF 1x
// High first (smaller files), then Main, then Constrained Baseline; level 4.0 (720 × 1280 at 60 fps needs 3.2 or more),
// then 30 fps at level 3.1.
const CODECS = [["avc1.640028", 60], ["avc1.4d0028", 60], ["avc1.420028", 60], ["avc1.64001f", 30], ["avc1.42001f", 30]];
const ICO = (d) => '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
export const SHARE = ICO('<path d="M12 4v11M8 8l4-4 4 4"/><path d="M6 12v6.5A1.5 1.5 0 0 0 7.5 20h9a1.5 1.5 0 0 0 1.5-1.5V12"/>');

// "Making the video/GIF/image/file" per format.
const MAKING_KEYS = {mp4: "games.export.making_video", gif: "games.export.making_gif",
  png: "games.export.making_image", yrp: "games.export.making_file", txt: "games.export.making_file"};

// `tag` is the format's own short name (data, never translated); the rest are catalog keys.
const FORMATS = {
  mp4: {tag: "MP4", name: "games.export.fmt_mp4", verb: "games.export.verb_mp4", ready: "games.export.ready_mp4"},
  gif: {tag: "GIF", name: "games.export.fmt_gif", verb: "games.export.verb_gif", ready: "games.export.ready_gif"},
  png: {tag: "PNG", name: "games.export.fmt_png", verb: "games.export.verb_png", ready: "games.export.ready_png"},
  yrp: {tag: "YRP", name: "games.export.fmt_yrp", verb: "games.export.verb_yrp", ready: "games.export.ready_yrp"},
  txt: {tag: "TXT", name: "games.export.fmt_txt", verb: "games.export.verb_txt", ready: "games.export.ready_txt"},
};

function secs(ms) {
  const s = Math.round(ms / 1000);
  return s < 60 ? t("games.export.secs", {s}) : (s % 60 ? t("games.export.secs_min", {m: Math.floor(s / 60), s: s % 60}) : t("games.export.min", {m: Math.floor(s / 60)}));
}
function sizeWord(n) {
  return n < 1024 ? t("games.export.size_b", {n}) : n < 1048576 ? t("games.export.size_kb", {kb: Math.round(n / 1024)}) : t("games.export.size_mb", {mb: (n / 1048576).toFixed(1)});
}

const visible = () => (typeof document === "undefined" || !document.hidden ? Promise.resolve()
  : new Promise((res) => document.addEventListener("visibilitychange", function on() { if (!document.hidden) { document.removeEventListener("visibilitychange", on); res(); } })));

async function pickCodec() {
  if (typeof VideoEncoder === "undefined") return null;
  for (const [codec, framerate] of CODECS) {
    const cfg = {codec, width: W * 2, height: H * 2, bitrate: MP4_BITRATE, framerate, avc: {format: "avc"}};
    try { if ((await VideoEncoder.isConfigSupported(cfg)).supported) return cfg; } catch (e) { /* next */ }
  }
  return null;
}

// ---- the sheet --------------------------------------------------------------------------------------------------
export function exportSheet(ctx) {
  // ctx = {send(msg), render(), mock}
  let n = 0;
  let x = null;   // the open sheet: {ids, game, turns, turn, play, what, as, from, to, reveal, speed, job}

  const send = (m) => { if (!ctx.mock) ctx.send(m); };
  function ask(args, what) {
    n += 1;
    x.req = n;
    send({t: "ask_data", key: KEY + n, what: what || "export", args});
  }

  // opts: {ids, game (its page, one game) or info (Watch: {lastTurn, playsByTurn}) or analysis (+ its text), turn
  // (an open turn), play ({k, n, choice, text} on screen), what}
  function open(opts) {
    const one = opts.ids.length === 1 && !!(opts.game || opts.info || opts.analysis);
    x = {
      ids: opts.ids, game: one ? opts.game || null : null, info: one ? opts.info || null : null, turn: opts.turn || null, play: opts.play || null,
      // An online room duel (a seat record) has no full record behind it, so no EDOPro replay file (plan §8.2/G7).
      seat: one && !!((opts.game && opts.game.seat) || (opts.info && opts.info.seat)),
      analysis: !!opts.analysis, text: opts.text != null ? opts.text : null, read: null, readError: null,
      what: one ? opts.what || "game" : "games", as: one ? (opts.analysis ? "txt" : opts.what === "moment" ? "png" : "mp4") : "yrp",
      from: opts.turn || 1, to: opts.turn || 1, reveal: true, speed: "normal", job: null,
    };
    const last = lastTurn();
    if (x.what === "game") { x.from = 1; x.to = last; }
    if (!formatOk(x.as)) x.as = Object.keys(FORMATS).find(formatOk) || "txt";
  }
  const lastTurn = () => (x.info ? x.info.lastTurn : x.game && x.game.log && x.game.log.length ? x.game.log[x.game.log.length - 1].turn : 1);
  function range() {
    if (x.what === "game") return [1, lastTurn()];
    if (x.what === "turn" || x.what === "moment") return [x.turn, x.turn];
    return [Math.min(x.from, x.to), Math.max(x.from, x.to)];
  }
  // Plays in the range, from the game page's turn log (an estimate: a frame can hold several logged events).
  function playsIn() {
    const [a, b] = range();
    let k = 0;
    if (x.info) {
      for (const [t, c] of Object.entries(x.info.playsByTurn || {})) if (+t >= a && +t <= b) k += c;
      return k;
    }
    for (const t of (x.game && x.game.log) || []) {
      if (t.turn < a || t.turn > b) continue;
      const ev = t.events || [];
      const m = typeof ev[ev.length - 1] === "string" && /^\.\.\. (\d+) more/.exec(ev[ev.length - 1]);
      k += 1 + (m ? ev.length - 1 + +m[1] : ev.length);
    }
    return k;
  }
  const speed = () => SPEEDS.find((s) => s[0] === x.speed);
  const stepMs = () => speed()[2];
  function formatOk(f) {
    if (x.what === "analysis") return f === "txt";
    if (x.seat && f === "yrp") return false;
    if (x.what === "games") return f === "yrp" || f === "txt";
    if (x.what === "moment") return f !== "mp4" && f !== "gif";
    if (f === "gif") return playsIn() <= GIF_MAX_PLAYS;
    return true;
  }
  function formatDesc(f) {
    if (x.what === "analysis") return t("games.export.desc_analysis");
    const [a, b] = range();
    const plays = playsIn();
    if (f === "mp4") return t("games.export.desc_mp4", {least: secs(plays * stepMs() + END_HOLD_MS), plays});
    if (f === "gif") {
      return formatOk("gif") ? t("games.export.desc_gif", {least: secs(plays * stepMs())}) : t("games.export.desc_gif_long", {plays});
    }
    if (f === "png") {
      return x.what === "moment" ? t("games.export.desc_png_moment")
        : b > a ? t("games.export.desc_png_turns") : t("games.export.desc_png_turn");
    }
    if (f === "yrp") {
      if (x.what === "games") return t("games.export.desc_yrp_games");
      if (x.what === "moment") return t("games.export.desc_yrp_moment");
      return b >= lastTurn() ? t("games.export.desc_yrp_all") : t("games.export.desc_yrp_range", {b});
    }
    return x.what === "games" ? t("games.export.desc_txt_games", {n: x.ids.length}) : t("games.export.desc_txt");
  }

  // ---- render ----
  const row = (f) => {
    const on = x.as === f, ok = formatOk(f), F = FORMATS[f];
    return '<button class="gx-row' + (on ? " sel" : "") + '" role="radio" aria-checked="' + on + '" data-act="games:xpas" data-f="' + f + '"' + (ok ? "" : ' aria-disabled="true" disabled') + ">" +
      '<span class="gx-ai" aria-hidden="true">' + F.tag + '</span><span class="gx-tx"><span class="gx-an">' + esc(t(F.name)) + '</span><span class="gx-ad">' + esc(formatDesc(f)) + "</span></span>" +
      '<span class="gx-radio' + (on ? " on" : "") + '" aria-hidden="true"></span></button>';
  };
  const seg = (label, act, cur, opts) => '<div class="gx-seg" role="radiogroup" aria-label="' + esc(label) + '">' + opts.map(([k, l]) =>
    '<button role="radio" aria-checked="' + (cur === k) + '"' + (cur === k ? ' class="sel"' : "") + ' data-act="games:' + act + '" data-v="' + k + '">' + l + "</button>").join("") + "</div>";
  const step = (which, v) => '<span class="gx-step"><button data-act="games:xpstep" data-w="' + which + '" data-d="-1" aria-label="' +
    esc(t(which === "from" ? "games.export.step_from_earlier" : "games.export.step_to_earlier")) + '"' + (v <= 1 ? " disabled" : "") + ">‹</button><b>" + v +
    '</b><button data-act="games:xpstep" data-w="' + which + '" data-d="1" aria-label="' +
    esc(t(which === "from" ? "games.export.step_from_later" : "games.export.step_to_later")) + '"' + (v >= lastTurn() ? " disabled" : "") + ">›</button></span>";

  function sheet(inner, label) {
    return '<div class="gm-scrim" data-act="games:xpclose"></div><div class="gm-sheet gx" role="dialog" aria-modal="true" aria-label="' + esc(label) + '" data-close="games:xpclose"><div class="grab"></div><div class="sh-body">' + inner + "</div></div>";
  }

  function jobHTML() {
    const j = x.job, F = FORMATS[x.as];
    if (j.error) {
      const alt = x.as === "mp4"
        ? '<button class="ak-btn" data-act="games:xpas" data-f="gif">' + esc(t("games.export.alt_gif")) + '</button><button class="ak-btn" data-act="games:xpas" data-f="yrp">' + esc(t("games.export.alt_replay")) + "</button>"
        : "";
      return sheet("<h2>" + esc(t("games.export.title")) + '</h2><div class="ab-fail" role="alert"><b>' + esc(j.error.title) + "</b><br>" + esc(j.error.text) + "</div>" +
        '<div class="gm-acts">' + alt + '<button class="ak-btn" data-act="games:xpback">' + esc(t("games.export.back")) + "</button></div>", t("games.export.title"));
    }
    if (j.files) {
      const total = j.files.reduce((s, f) => s + f.size, 0);
      const names = j.files.length === 1 ? esc(j.files[0].name) : esc(t("games.export.file_count", {n: j.files.length}));
      const copy = j.text != null ? '<button class="ak-btn" data-act="games:xpcopy">' + esc(t(j.copied ? "games.export.copied" : "games.export.copy_text")) + "</button>" : "";
      return sheet("<h2>" + esc(t(F.ready)) + '</h2><div class="gx-ready"><div class="gx-rn">' + names + '</div><div class="gm-note">' + esc([j.detail, sizeWord(total)].filter(Boolean).join(" · ")) + "</div></div>" +
        (j.shareError ? '<div class="ab-fail" role="alert">' + esc(j.shareError) + "</div>" : "") +
        '<div class="gx-foot"><span class="gm-note">' + esc(t(typeof window !== "undefined" && window.DecklightShare ? "games.export.share_android" : "games.export.share_downloads")) + "</span>" + copy +
        '<button class="ak-btn pri" data-act="games:xpshare">' + esc(t(j.files.length > 1 ? "games.export.share_files" : "games.export.share_file")) + "</button></div>" +
        '<button class="ak-link gx-again" data-act="games:xpback">' + esc(t("games.export.again")) + "</button>", t(F.ready));
    }
    const p = j.total ? Math.round((100 * j.done) / j.total) : 0;
    return sheet("<h2>" + esc(t(MAKING_KEYS[x.as] || "games.export.making_file")) + "</h2>" +
      '<div class="gx-prog" role="progressbar" aria-valuenow="' + (j.done || 0) + '" aria-valuemin="0" aria-valuemax="' + (j.total || 0) + '" aria-label="' + esc(t("games.export.plays_drawn")) + '"><i style="width:' + p + '%"></i></div>' +
      '<p class="gm-note" role="status">' + esc(j.step || "") + "</p>" +
      (x.as === "mp4" || x.as === "gif" || x.as === "png" ? '<p class="gm-note">' + esc(t("games.export.recording_note")) + "</p>" : "") +
      '<div class="gx-foot"><span></span><button class="ak-btn" data-act="games:xpcancel">' + esc(t("games.export.cancel")) + "</button></div>", t("games.export.making"));
  }

  function html() {
    if (!x) return "";
    if (x.job) return jobHTML();
    const one = x.what !== "games";
    let h = "<h2>" + esc(one ? t("games.export.title") : t("games.export.title_n", {n: x.ids.length})) + "</h2>";
    if (one) {
      const chips = x.what === "analysis" ? [["analysis", t("games.export.what_analysis")]]
        : [["game", t("games.export.what_game", {n: lastTurn()})]];
      if (x.what !== "analysis" && x.turn) chips.push(["turn", t("games.export.what_turn", {n: x.turn})]);
      if (x.what !== "analysis") chips.push(["range", t("games.export.what_range")]);
      if (x.what !== "analysis" && x.play) chips.push(["moment", t("games.export.what_moment")]);
      h += '<div class="gx-sec">' + esc(t("games.export.what")) + '</div><div class="gx-chips" role="radiogroup" aria-label="' + esc(t("games.export.what_aria")) + '">' + chips.map(([k, l]) =>
        '<button role="radio" aria-checked="' + (x.what === k) + '"' + (x.what === k ? ' class="sel"' : "") + ' data-act="games:xpwhat" data-v="' + k + '">' + l + "</button>").join("") + "</div>";
      if (x.what === "range") h += '<div class="gx-rng">' + esc(t("games.export.range", {from: step("from", x.from), to: step("to", x.to)})) + "</div>";
      if (x.what === "moment") h += '<p class="gm-note">' +
        esc(t("games.export.moment_note", {turn: x.turn, k: x.play.k + 1, n: x.play.n, text: x.play.text})) + "</p>";
    }
    // A seat record has no full record behind it, so the .yrpX option is left out (with a note) rather than shown off.
    h += '<div class="gx-sec">' + esc(t("games.export.as")) + '</div><div role="radiogroup" aria-label="' + esc(t("games.export.format_aria")) + '">' +
      Object.keys(FORMATS).filter((f) => !(x.seat && f === "yrp") && (one || formatOk(f))).map(row).join("") + "</div>";
    if (x.seat) h += '<p class="gm-note">' + esc(t("games.export.seat_replay")) + "</p>";
    if (one && x.as !== "yrp" && x.as !== "txt") {
      h += '<div class="gx-opt"><span>' + esc(t("games.export.opp_hand")) + '<span class="gx-ad">' +
        esc(t(x.reveal ? "games.export.opp_hand_shown" : "games.export.opp_hand_hidden")) + "</span></span>" +
        seg(t("games.export.opp_hand_aria"), "xpreveal", x.reveal ? "1" : "0",
          [["0", t("games.export.hidden")], ["1", t("games.export.shown")]]) + "</div>";
    }
    if (one && (x.as === "mp4" || x.as === "gif")) h += '<div class="gx-opt"><span>' + esc(t("games.export.speed")) + "</span>" +
      seg(t("games.export.speed"), "xpspeed", x.speed, SPEEDS.map(([k, l]) => [k, t(l)])) + "</div>";
    if (x.as === "yrp") h += '<p class="gm-note">' + esc(t("games.export.yrp_note")) + "</p>";
    if (x.read) {
      const total = Math.max(1, x.read.total || 0);
      const p = x.read.total ? Math.round((100 * x.read.done) / x.read.total) : 0;
      h += '<div class="gx-prog" role="progressbar" aria-valuenow="' + (x.read.done || 0) + '" aria-valuemin="0" aria-valuemax="' + total + '" aria-label="' + esc(t("games.export.turns_read")) + '"><i style="width:' + p + '%"></i></div>' +
        '<p class="gm-note" role="status" aria-live="polite">' + esc(x.read.step || "") + "</p>";
    }
    if (x.readError) {
      h += '<div class="ab-fail" role="alert">' + esc(t("games.export.read_failed", {detail: x.readError})) +
        ' <button class="ak-btn" data-act="games:xpanalysis">' + esc(t("games.export.try_again")) + "</button></div>";
    }
    const note = x.as === "mp4" ? t("games.export.note_mp4") : x.as === "gif" ? t("games.export.note_gif") : "";
    const canMake = formatOk(x.as) && !x.read && !x.readError;
    h += '<div class="gx-foot"><span class="gm-note">' + esc(note) + '</span><button class="ak-btn pri" data-act="games:xpmake"' + (canMake ? "" : " disabled") + ">" +
      esc(t(FORMATS[x.as].verb)) + "</button></div>";
    return sheet(h, t("games.export.title"));
  }

  // ---- making ----
  function fail(title, text) {
    if (x && x.job) { x.job = {error: {title, text}}; ctx.render(); }
  }
  function make() {
    const [a, b] = range();
    const job = {done: 0, total: 0, step: t("games.export.step_replaying")};
    x.job = job;
    if (x.what === "analysis") {
      // The page's words, not a second reading: the screen and the file carry the same strings. The text exists only
      // after every turn was read; a failed or unfinished read never becomes a file.
      if (x.read || x.readError || x.text == null) { x.job = null; return; }
      const bytes = new TextEncoder().encode(x.text);
      const clean = ("analysis " + x.ids[0]).replace(/[^\p{L}\p{N} .,_()-]/gu, "").replace(/\s+/g, " ").trim() || "analysis";
      x.job = {files: [{name: clean + ".txt", mime: "text/plain", bytes, size: bytes.length}], detail: t("games.export.detail_plain")};
      ctx.render();
      return;
    }
    if (x.as === "mp4" || x.as === "gif" || x.as === "png") {
      // The play screen's frames (replay.rs `watch`), one game.
      const w = {record: x.ids[0], reveal: x.reveal};
      if (x.what !== "game") { w.from_turn = a; w.to_turn = b; }
      ask(w, "watch");
      return;
    }
    const args = {ids: x.ids, as: x.as};
    if (x.what !== "game" && x.what !== "games") { args.from_turn = a; args.to_turn = b; }
    if (x.what === "moment" && x.as === "yrp") { delete args.from_turn; delete args.to_turn; args.upto_choice = Math.max(1, x.play.choice); }
    if (x.what === "moment" && x.as === "txt") { args.from_turn = args.to_turn = x.turn; }
    ask(args);
  }
  // Export > Analysis as text reads every turn before it builds the text: the sheet shows where it is (a live
  // region), and a read that fails stops it with the message and a Try again (games:xpanalysis asks again).
  function reading(step, done, total) {
    if (!x || !x.analysis) return;
    x.read = {step, done, total};
    x.readError = null;
    ctx.render();
  }
  function setText(text) {
    if (!x || !x.analysis) return;
    x.read = null;
    x.readError = null;
    x.text = text;
    ctx.render();
  }
  function readFailed(message) {
    if (!x || !x.analysis) return;
    x.read = null;
    x.readError = message;
    x.text = null;
    ctx.render();
  }

  function onReply(mkey, m) {
    if (!x || !x.job || +mkey !== x.req) return;
    if (m.error) { fail(t("games.export.stopped"), asText(m.error) + "."); return; }
    const r = m.result;
    if (r.files) {
      const files = r.files.map((f) => {
        const bin = atob(f.data);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return {name: f.name, mime: f.mime, bytes, size: bytes.length};
      });
      x.job = {files, text: r.text != null ? r.text : null,
        detail: x.as === "yrp" ? (files.length > 1 ? t("games.export.detail_replays", {n: files.length}) : t("games.export.detail_replay")) : ""};
      ctx.render();
      return;
    }
    draw(r).catch((e) => fail(t("games.export.stopped"), t("games.export.stopped_retry", {detail: String(e && e.message || e)})));
  }

  async function draw(r) {
    const job = x.job;
    const fs = r.frames || [];
    if (!fs.length) throw new Error(t("games.export.err_no_plays"));
    const stops = fs.filter((f) => f.stop).length;
    if (x.as === "gif" && stops > GIF_MAX_PLAYS) throw new Error(t("games.export.err_gif_long", {n: stops}));
    const [a, b] = range();
    const base = asText(r.title) + " " + r.day + (x.what === "game" ? "" : x.what === "moment" ? " - turn " + x.turn + " play " + (x.play.k + 1) : a === b ? " - turn " + a : " - turns " + a + "-" + b);
    const clean = base.replace(/[^\p{L}\p{N} .,_()-]/gu, "").replace(/\s+/g, " ").trim() || "game";
    const [, , hold, slow] = speed();
    const tick = (k, total) => { job.done = k; job.total = total; job.step = t("games.export.step_recording", {k, total}); ctx.render(); };
    const player = new Player(document.body, {width: W, height: H, hidden: true, title: t("games.export.title")});
    const live = () => x && x.job === job;
    try {
      await player.load(fs, {speed: "1"});
      if (x.as === "png") {
        // One play, or the board at the end of each turn.
        let pick;
        if (x.what === "moment") {
          const k = fs.findIndex((f) => f.choice >= x.play.choice);
          pick = [k < 0 ? fs.length - 1 : k];
        } else {
          pick = [];
          fs.forEach((f, i) => { if (i === fs.length - 1 || fs[i + 1].turn !== f.turn) pick.push(i); });
        }
        const files = [];
        tick(0, pick.length);
        for (let k = 0; k < pick.length; k++) {
          await visible();
          if (!live()) return;
          await player.show(pick[k], {cues: false});
          const c = await player.snap(3);
          const blob = await new Promise((res) => c.toBlob(res, "image/png"));
          const bytes = new Uint8Array(await blob.arrayBuffer());
          files.push({name: clean + (pick.length > 1 ? " - turn " + fs[pick[k]].turn : "") + ".png", mime: "image/png", bytes, size: bytes.length});
          tick(k + 1, pick.length);
        }
        x.job = {files, detail: files.length > 1 ? t("games.export.detail_images", {n: files.length}) : "1080 × 1920"};
        ctx.render();
        return;
      }
      // Video and GIF: the board at the start, then each frame's cue scenes sampled once per frame and the board after
      // each play held for the speed's pause (the zone and target picks inside a play are not held).
      const scale = x.as === "mp4" ? 2 : 1;
      const out = x.as === "mp4" ? await videoOut(clean) : gifOut(clean);
      if (!out) return;
      const frameMs = 1000 / out.fps;
      let ms = 0;
      const emit = async (dur) => { const c = await player.shot(scale); await out.add(c, dur); ms += dur; };
      tick(0, stops);
      let done = 0;
      await player.show(0, {cues: false});
      await emit(hold);
      for (let i = 1; i < fs.length; i++) {
        await visible();
        if (!live()) { out.cancel(); return; }
        const plan = await player.plan(i);
        for (let k = 0; k < plan.length; k++) {
          // One picture per video frame: a picture held for several frames inside a moving scene reads as stutter.
          const ticks = Math.max(1, Math.round((plan[k] * slow) / frameMs));
          for (let t = 0; t < ticks; t++) {
            await player.show(i, {cue: k, t: t / ticks});
            await emit(frameMs);
          }
        }
        if (fs[i].stop || i === fs.length - 1) {
          await player.show(i, {cues: false});
          await emit(i === fs.length - 1 ? hold + END_HOLD_MS : hold);
          if (fs[i].stop) tick(++done, stops);
        }
      }
      const res = await out.done();
      if (!live()) return;
      x.job = {files: [res.file], detail: secs(ms) + " · " + res.size};
      ctx.render();
    } finally {
      player.destroy();
    }
  }

  // GIF: identical boards in a row become one frame with a longer delay.
  function gifOut(clean) {
    const gif = new GifWriter(W, H);
    let last = null, lastMs = 0;
    const flush = () => { if (last) gif.add(last, lastMs); last = null; lastMs = 0; };
    return {
      fps: GIF_FPS,
      async add(c, dur) {
        const px = c.getContext("2d").getImageData(0, 0, W, H).data;
        if (last && last.length === px.length && same(last, px)) { lastMs += dur; return; }
        flush();
        last = px; lastMs = dur;
      },
      cancel() {},
      async done() {
        flush();
        const bytes = gif.done();
        return {file: {name: clean + ".gif", mime: "image/gif", bytes, size: bytes.length}, size: W + " × " + H};
      },
    };
  }
  function same(p, q) {
    for (let i = 0; i < p.length; i += 4) if (p[i] !== q[i] || p[i + 1] !== q[i + 1] || p[i + 2] !== q[i + 2]) return false;
    return true;
  }

  // MP4: frames on a grid of the encoder's frame rate; a held board is one frame that lasts as long as the hold (encoding the same picture
  // again only cost time).
  async function videoOut(clean) {
    const cfg = await pickCodec();
    if (!cfg) {
      fail(t("games.export.mp4_title"), t("games.export.mp4_text", {w: W * 2, h: H * 2}));
      return null;
    }
    const fps = cfg.framerate;
    const samples = [];
    let avcC = null, encErr = null, frame = 0, nextKey = 0;
    const enc = new VideoEncoder({
      output: (chunk, md) => {
        if (md && md.decoderConfig && md.decoderConfig.description && !avcC) avcC = new Uint8Array(md.decoderConfig.description.slice ? md.decoderConfig.description.slice(0) : md.decoderConfig.description);
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        samples.push({data, key: chunk.type === "key", ts: chunk.timestamp});
      },
      error: (e) => { encErr = e; },
    });
    enc.configure(cfg);
    return {
      fps,
      async add(c, dur) {
        if (encErr) throw encErr;
        const n = Math.max(1, Math.round((dur * fps) / 1000));
        const vf = new VideoFrame(c, {timestamp: Math.round((frame * 1e6) / fps), duration: Math.round((n * 1e6) / fps)});
        const key = frame >= nextKey;
        if (key) nextKey = frame + KEY_EVERY_S * fps;
        enc.encode(vf, {keyFrame: key});
        vf.close();
        frame += n;
        while (enc.encodeQueueSize > 4) await new Promise((res) => setTimeout(res, 5));
      },
      cancel() { try { enc.close(); } catch (e) { /* closed */ } },
      async done() {
        await enc.flush();
        enc.close();
        if (encErr) throw encErr;
        if (!avcC) throw new Error(t("games.export.err_no_avcc"));
        samples.sort((p, q) => p.ts - q.ts);
        // Each frame lasts until the next one starts (in grid frames, 1000 timescale units each).
        const at = samples.map((s) => Math.round((s.ts * fps) / 1e6));
        const bytes = muxMp4({width: W * 2, height: H * 2, avcC, timescale: 1000 * fps,
          samples: samples.map((s, i) => ({data: s.data, key: s.key, dur: 1000 * ((i + 1 < at.length ? at[i + 1] : frame) - at[i])}))});
        return {file: {name: clean + ".mp4", mime: "video/mp4", bytes, size: bytes.length}, size: W * 2 + " × " + H * 2};
      },
    };
  }

  // ---- leaving the app ----
  function share() {
    const j = x.job;
    j.shareError = null;
    const B = typeof window !== "undefined" ? window.DecklightShare : null;
    if (B && typeof B.send === "function") {
      const err = (e) => { if (e) throw new Error(e); };
      try {
        err(B.reset());
        for (const f of j.files) {
          err(B.begin(f.name));
          for (let i = 0; i < f.bytes.length; i += 1 << 18) {
            let s = "";
            const part = f.bytes.subarray(i, i + (1 << 18));
            for (let k = 0; k < part.length; k += 8192) s += String.fromCharCode.apply(null, part.subarray(k, k + 8192));
            err(B.append(f.name, btoa(s)));
          }
        }
        const mimes = [...new Set(j.files.map((f) => f.mime))];
        err(B.send(JSON.stringify(j.files.map((f) => f.name)), mimes.length === 1 ? mimes[0] : "*/*"));
      } catch (e) {
        j.shareError = t("games.export.err_share", {detail: e.message || e});
      }
      return;
    }
    if (B && typeof B.shareYdk === "function") {
      j.shareError = t("games.export.err_old_app");
      return;
    }
    // A browser: one download per file, spaced out (Chrome drops a burst of downloads from one click).
    j.files.forEach((f, i) => setTimeout(() => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([f.bytes], {type: f.mime}));
      a.download = f.name;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
    }, i * 600));
  }

  function act(a, el) {
    const v = el && el.getAttribute("data-v");
    if (a === "xpclose") { if (x && x.job && !x.job.files && !x.job.error) x.job = null; x = null; return; }
    if (!x) return;
    if (a === "xpwhat") {
      x.what = v;
      if (v === "range" && x.from === x.to) { x.from = Math.max(1, (x.turn || 1)); x.to = Math.min(lastTurn(), x.from + 2); }
      if (!formatOk(x.as)) x.as = Object.keys(FORMATS).find(formatOk);
    } else if (a === "xpas") { x.as = el.getAttribute("data-f"); x.job = null; if (!formatOk(x.as)) x.as = Object.keys(FORMATS).find(formatOk); }
    else if (a === "xpstep") {
      const w = el.getAttribute("data-w"), d = +el.getAttribute("data-d");
      x[w] = Math.max(1, Math.min(lastTurn(), x[w] + d));
      if (x.from > x.to) { if (w === "from") x.to = x.from; else x.from = x.to; }
      if (!formatOk(x.as)) x.as = Object.keys(FORMATS).find(formatOk);
    } else if (a === "xpreveal") x.reveal = v === "1";
    else if (a === "xpspeed") x.speed = v;
    else if (a === "xpmake") { if (formatOk(x.as)) make(); }
    else if (a === "xpcancel" || a === "xpback") x.job = null;
    else if (a === "xpshare") share();
    else if (a === "xpcopy") {
      const text = x.job && x.job.text;
      if (text != null && navigator.clipboard) navigator.clipboard.writeText(text).then(() => { if (x && x.job) { x.job.copied = true; ctx.render(); } }, () => { x.job.shareError = t("games.export.err_copy"); ctx.render(); });
    }
  }

  return {
    open, html, act, onReply, reading, setText, readFailed,
    get isOpen() { return !!x; },
    close() { if (!x) return false; act("xpclose"); return true; },
    // The socket came back: a reply asked on the old one is lost.
    enter() { if (x && x.job && !x.job.files && !x.job.error && !x.job.total) fail(t("games.export.stopped"), t("games.export.err_connection")); },
  };
}
