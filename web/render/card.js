// Card HTML builders. Pure functions of Card objects; no game logic.
// Without images (mock mode, 404, offline) a card renders as a quiet
// placeholder frame: name band at the top, an empty art window below.
import {t} from "../lib/i18n.js";

const TOKEN = new URLSearchParams(location.search).get("t") || "";

export function imgUrl(code, size) {
  return "/img/" + code + ".jpg?size=" + (size || "small") + (TOKEN ? "&t=" + encodeURIComponent(TOKEN) : "");
}

// Card art is on by default (the Settings switch turns it off). The face-down
// card back (code 0, the server's SVG) is not card art and is unaffected
// (hidden cards never call here).
let artOn = false;
export function setCardArt(on) { artOn = !!on; }
export function cardArtOn() { return artOn; }
// The <img> for a card face, or "" when art is off (or no code). `attrs` is
// the call site's own attribute string, kept exactly as it renders today.
export function artImg(code, size, attrs) {
  if (!artOn || !code) return "";
  return '<img ' + (attrs ? attrs + ' ' : '') + 'src="' + imgUrl(code, size || "small") + '" onerror="this.remove()">';
}

export function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function isHidden(card) {
  return !card || card.faceup === false || (!card.code && !card.name);
}

export function isMonster(card) {
  return !!card && (card.level > 0 || card.rank > 0 || card.link > 0 || card.atk > 0 || card.def > 0);
}

// ---------------------------------------------------------------- card text (plan docs/plans/i18n.md §6, step 2)
// A card-text cache entry is `{name, text, type_str}` (the old English payload) or the localized shape
// `{name, desc, pend_desc, text, lang: {name, desc, pend_desc}}`, where `lang` names the language of each field.
// `desc` is the monster part of a Pendulum card; its Pendulum text rides in `pend_desc`, under its own heading.
export function cardBody(ct) {
  if (!ct) return "";
  return typeof ct.desc === "string" && ct.desc !== "" ? ct.desc : (ct.text || "");
}

/** True when `field` came back in English while a non-English card-text language is active (the "EN" marker case). */
export function isFallback(ct, field, active) {
  return !!active && !!ct && ct.lang && typeof ct.lang === "object" && ct.lang[field] === "en";
}

/** The small, muted "EN" marker on a field that fell back to English; its title is in the app language. */
export function enMarkHTML() {
  return ' <abbr class="muted enmark" style="font-size:11px" lang="en" title="' + esc(t("app.card.en_title")) + '">EN</abbr>';
}

/**
 * The text body of a card sheet: the effect text (`link` turns keywords into rule buttons; pass `kwHTML`), then for a
 * Pendulum card its Pendulum text under a heading. A field that fell back to English is wrapped in `lang="en"` and
 * carries the "EN" marker. English with no card-text language active renders exactly as before.
 */
export function cardTextHTML(ct, active, fallback, link) {
  const render = (text) => link ? link(esc(text)) : esc(text);
  const field = (value, name) => active && isFallback(ct, name, active)
    ? '<span lang="en">' + render(value) + "</span>" + enMarkHTML()
    : render(value);
  let out = field(cardBody(ct) || fallback || "", "desc");
  const pend = (ct && ct.pend_desc) || "";
  if (pend) out += '<div class="typeline">' + t("app.card.pendulum") + "</div>" +
    '<div class="dpend">' + field(pend, "pend_desc") + "</div>";
  return out;
}

// Placeholder face: name band + art window. Used for every imageless card.
// Long words get soft hyphens (every 4 letters, never fewer than 3 after the last one), so a name such as
// "Adamancipator" breaks with a hyphen in a narrow card instead of mid-word without one; invisible otherwise.
export function softHyphens(s) {
  return s.replace(/[A-Za-z]{9,}/g, (w) => {
    let out = "", k = 0;
    for (; k + 4 <= w.length - 3; k += 4) out += w.slice(k, k + 4) + "\u00ad";
    return out + w.slice(k);
  });
}

export function phHTML(card) {
  return '<div class="ph"><span class="nm">' + softHyphens(esc((card && card.name) || "#" + (card && card.code))) +
    '</span><span class="art"></span></div>';
}

// Face of a face-up card: image over the placeholder (the image hides itself on error).
function faceHTML(card, mock, size) {
  if (mock || !card.code) return phHTML(card);
  return phHTML(card) + artImg(card.code, size || "small", 'class="face" loading="lazy" alt=""');
}

// The battle-relevant stat, shown under the card (never rotated with it).
export function statHTML(card) {
  if (!card || card.faceup === false) return "";
  return statInner(card);
}
function statInner(card) {
  if (card.pos !== "atk" && card.pos !== "def") return "";
  if (typeof card.atk !== "number") return "";
  if (card.link > 0) return '<div class="stat atk" aria-hidden="true">' + card.atk + '<i>L' + card.link + "</i></div>";
  return card.pos === "def"
    ? '<div class="stat def" aria-hidden="true">' + card.def + "</div>"
    : '<div class="stat atk" aria-hidden="true">' + card.atk + "</div>";
}

function badges(card) {
  if (!card) return "";
  const out = [];
  if (card.overlays && card.overlays.length) out.push('<span class="bdg xyz">' + card.overlays.length + "</span>");
  if (card.counters) out.push('<span class="bdg ctr">' + card.counters + "</span>");
  if (!out.length) return "";
  return '<div class="badges" aria-hidden="true">' + out.join("") + "</div>";
}

// Spoken name and state of a card: "Ash Blossom, Defense Position, DEF 1800, can act".
// Each part is a whole clause from the catalog, joined as a list (never a word glued to a word).
export function cardLabel(card, opts) {
  opts = opts || {};
  if (!card) return "";
  const hidden = isHidden(card);
  const parts = [hidden
    ? (card.name ? t("render.card.set_named", {card: card.name}) : t("render.card.face_down"))
    : card.name || "#" + card.code];
  if (!hidden && card.pos === "atk") parts.push(t("render.card.pos_attack"));
  if (!hidden && card.pos === "def") parts.push(t("render.card.pos_defense"));
  if (opts.stat && !hidden && typeof card.atk === "number" && (card.pos === "atk" || card.pos === "def")) {
    parts.push(card.link > 0 ? t("render.card.link_stats", {atk: card.atk, link: card.link})
      : card.pos === "def" ? t("render.card.def_stat", {def: card.def}) : t("render.card.atk_stat", {atk: card.atk}));
  }
  if (card.overlays && card.overlays.length) parts.push(t("render.card.materials", {n: card.overlays.length}));
  if (card.counters) parts.push(t("render.card.counters", {n: card.counters}));
  if (opts.selected) parts.push(t("render.card.selected"));
  if (opts.actionable) parts.push(t("render.card.can_act"));
  if (opts.hint) parts.push(t("render.card.hint", {rank: opts.hint.rank, pct: opts.hint.pct}));
  return parts.join(", ");
}

// A card filling its container (slot, hand cell, grid cell).
// opts: {mock, actionable, selected, pick, rot (defense: rotate 90deg), stat, focus, bot,
//        kb (board/hand: the card itself is the control, reachable by Tab, named for screen readers),
//        hint ({rank, pct}: "Ask the bot" badge + spoken hint rank/confidence)}
export function cardHTML(card, opts) {
  opts = opts || {};
  if (!card) return "";
  const hidden = isHidden(card);
  const cls = ["card"];
  if (hidden) cls.push("back");
  if (opts.rot) cls.push("rot");
  if (opts.actionable) cls.push("actionable");
  if (opts.selected) cls.push("selected");
  if (opts.focus) cls.push("focus");
  if (opts.hint) cls.push("hinted");
  const uid = card.uid ? ' data-uid="' + esc(card.uid) + '"' : "";
  const key = card.uid ? ' data-key="' + esc(card.uid + ":" + (card.code || 0)) + '"' : "";
  // Long press = the card's details. On the card's own root (where data-uid lives) and only for a
  // visible card: a hidden card has nothing to show.
  const hold = !hidden && card.uid ? ' data-hold="detail"' : "";
  const inner = hidden ? "" : faceHTML(card, opts.mock);
  const pick = opts.pick ? '<div class="pick" aria-hidden="true">' + opts.pick + "</div>" : "";
  const hb = opts.hint
    ? '<span class="hintbadge" aria-hidden="true">' + opts.hint.rank + " · " + opts.hint.pct + "%</span>"
    : "";
  // Controls only where tapping does something: actionable, or face-up (opens the details).
  const a11y = opts.kb && (opts.actionable || !hidden)
    ? ' role="button" tabindex="0" aria-label="' + esc(cardLabel(card, opts)) + '"' + (opts.actionable ? ' aria-haspopup="menu"' : "")
    : opts.kb ? ' role="img" aria-label="' + esc(cardLabel(card, opts)) + '"' : "";
  return '<div class="' + cls.join(" ") + '"' + uid + key + hold + a11y + ">" + inner + hb + "</div>" +
    (opts.stat ? statHTML(card) : "") + badges(card) + pick;
}

// Small fixed-size thumbnail (prompt rows, log, chain, info panel).
// opts.hold: the option row's card has no uid of its own; carry its code so the shared hold can open details.
export function thumbHTML(card, mock, cls, opts) {
  cls = "thumb" + (cls ? " " + cls : "");
  // Always beside its name in words: hidden from screen readers.
  if (!card) return '<div class="' + cls + ' none" aria-hidden="true"></div>';
  if (isHidden(card)) return '<div class="' + cls + ' back" aria-hidden="true"></div>';
  const hold = opts && opts.hold && card.code
    ? ' data-hold="detail" data-code="' + esc(String(card.code)) + '" data-name="' + esc(card.name || "") + '"'
    : "";
  return '<div class="' + cls + '"' + hold + ' aria-hidden="true">' + faceHTML(card, mock) + "</div>";
}
