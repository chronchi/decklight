// Prompt and option structure → what the board and the sheet draw. Pure functions: the
// client reads the typed fields (`option.args`, `option.position`, prompt.pick) instead of
// parsing English (docs/plans/i18n-phase0-schema.md §4 C1-C6). Old mocks without those
// fields keep the Phase 0 fallback on their English labels.
import {fieldText, t} from "./i18n.js";

// "Choose a zone": the options as board slots you tap. The server sends the typed zone in
// `option.args {side, zone, seq, col, slot}` (§2.2 V44); the old English labels are read only
// for Phase 0 mocks that predate it. Columns count from your left; the bot's rows are mirrored.
export function zonePicks(p, hintByIndex) {
  if (!p || p.kind !== "place") return null;
  const zp = {you: {m: {}, s: {}}, bot: {m: {}, s: {}}, emz: {}};
  let n = 0;
  for (const o of p.options || []) {
    if (o.verb === "cancel" || o.verb === "pass") continue;
    const z = {index: o.index, label: fieldText(o, "label"), hint: (hintByIndex || {})[o.index] || null};
    const a = o.args;
    if (a && a.zone) {
      // C1: structure, never the English label.
      const side = a.side === "you" ? "you" : "bot";
      if (a.zone === "mzone" || a.zone === "szone") {
        if (a.seq == null) return null;
        zp[side][a.zone === "mzone" ? "m" : "s"][a.seq] = z;
      } else if (a.zone === "field") {
        zp[side].f = z;
      } else if (a.zone === "pendulum") {
        if (a.slot !== "left" && a.slot !== "right") return null;
        zp[side].s[side === "you" ? (a.slot === "left" ? 0 : 4) : (a.slot === "left" ? 4 : 0)] = z;
      } else if (a.zone === "emz") {
        if (a.slot !== "left" && a.slot !== "right") return null;
        zp.emz[a.slot] = z;
      } else {
        return null;
      }
      n++;
      continue;
    }
    const L = o.label || "";
    let r;
    if ((r = /^(Your|Opponent's) (Monster|Spell & Trap) Zone ([1-5])$/.exec(L))) {
      const mine = r[1] === "Your", col = +r[3];
      zp[mine ? "you" : "bot"][r[2] === "Monster" ? "m" : "s"][mine ? col - 1 : 5 - col] = z;
    } else if ((r = /^(Your|Opponent's) Field Zone$/.exec(L))) {
      zp[r[1] === "Your" ? "you" : "bot"].f = z;
    } else if ((r = /^(Your|Opponent's) Pendulum Zone \((left|right)\)$/.exec(L))) {
      const mine = r[1] === "Your", left = r[2] === "left";
      zp[mine ? "you" : "bot"].s[mine ? (left ? 0 : 4) : (left ? 4 : 0)] = z;
    } else if ((r = /^Extra Monster Zone \((left|right)\)$/.exec(L))) {
      zp.emz[r[1]] = z;
    } else {
      return null;
    }
    n++;
  }
  return n ? zp : null;
}

// A row says its effect once. The wire marks an activation with an effect (`view.label.activate_effect`)
// whose label repeats it in quotes: show the plain V32 label plus the effect line (C2). An option whose
// label *is* the effect drops the repeated line. No English is parsed.
export function labelParts(opt) {
  const suffix = opt.twinPlace ? (label) => t("render.opt.twin", {label, place: opt.twinPlace}) : (label) => label;
  if (!opt.effect) return [suffix(fieldText(opt, "label")), null];
  if (opt.msg === "view.label.activate_effect") {
    return [suffix(t("view.label.activate", opt.args || {})), opt.effect];
  }
  if (opt.msg === "view.label.option_effect") return [suffix(fieldText(opt, "label")), null];
  return [suffix(fieldText(opt, "label")), opt.effect];
}

// Rows that would read the same (copies of a card in different places) say where each card is.
// The identity that groups them is `verb|card`; `where.side+zone+seq` is what tells the copies
// apart for display (C3). Never the label text: the words live in `render.opt.twin`.
const ZONE_PLACES = {hand: "hand", deck: "deck", gy: "gy", banished: "banished", extra: "extra",
  mzone: "field", emz: "field", szone: "field", field: "field"};

export function twinKey(o) {
  const code = o.card && o.card.code;
  if (code) return [o.verb || "", code].join("|");
  const a = o.args;
  if (a && a.zone) return [o.verb || "", a.card || 0].join("|");
  return "label:" + (o.label || o.verb || "");
}

export function placeTwins(rows) {
  const n = {};
  for (const o of rows) {
    const k = twinKey(o);
    n[k] = (n[k] || 0) + 1;
  }
  return rows.map((o) => {
    const w = o.where;
    if (n[twinKey(o)] < 2 || !w || !ZONE_PLACES[w.zone]) return o;
    const place = (w.side === "bot" ? "bot_" : "you_") + ZONE_PLACES[w.zone];
    return Object.assign({}, o, {twinPlace: place});
  });
}
