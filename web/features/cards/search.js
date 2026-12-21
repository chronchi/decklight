// Card search component (docs/design/deck-builder.md "Search and cards as shared services"): the search bar with its mode
// menu, the filter chips and the result list. Pure builders over a state object; the host feature owns the state,
// sends the request this module builds, and passes in what a result row's main button does (the deck builder adds a
// copy; a future Cards tab opens the card). Server contract: docs/design/api/cards-and-decks.md (`cards_search`).
import {esc, artImg} from "../../render/card.js";
import {t} from "../../lib/i18n.js";

export const SEARCH_MODES = [
  ["names_text", "decks.search.mode.names", "decks.search.mode.names_note"],
  ["describe", "decks.search.mode.describe", "decks.search.mode.describe_note"],
];
export const KIND_CHIPS = [["monster", "decks.kind.monster"], ["spell", "decks.kind.spell"], ["trap", "decks.kind.trap"], ["extra", "decks.kind.extra"]];

export function searchState() {
  return {q: "", mode: "names_text", chips: [], rows: null, total: 0, loading: false, menu: false, err: null,
    sent: null, describeReady: false, f: {}};
}

// The full filter sheet (user 2026-11-13: "a filter symbol ... opens a full filter window ... there is way more
// information on the cards"). [state key, heading key, [[value, label key]], cards_search filter key].
const RACES = ["Warrior", "Spellcaster", "Fairy", "Fiend", "Zombie", "Machine", "Aqua", "Pyro", "Rock", "Winged Beast",
  "Plant", "Insect", "Thunder", "Dragon", "Beast", "Beast-Warrior", "Dinosaur", "Fish", "Sea Serpent", "Reptile", "Psychic",
  "Divine-Beast", "Wyrm", "Cyberse", "Illusion"];
const raceKey = (race) => "decks.race." + race.toLowerCase().replace(/[^a-z]+/g, "_");
export const FILTER_GROUPS = [
  ["frame", "decks.filter.group.frame", ["normal", "effect", "ritual", "fusion", "synchro", "xyz", "pendulum", "link"]
    .map((k) => [k, "decks.frame." + k])],
  ["attribute", "decks.filter.group.attribute", ["LIGHT", "DARK", "EARTH", "WATER", "FIRE", "WIND", "DIVINE"]
    .map((a) => [a, "decks.attr." + a.toLowerCase()])],
  ["race", "decks.filter.group.race", RACES.map((r) => [r === "Divine-Beast" ? "Divine" : r, raceKey(r)])],  // the server names it "Divine"
  ["stype", "decks.filter.group.stype", ["normal", "quickplay", "continuous", "equip", "field", "ritual", "counter"]
    .map((k) => [k, "decks.stype." + k]), "st_type"],
];
// [state key, label key, cards_search key, placeholder max]
export const FILTER_RANGES = [["lvl", "decks.filter.range.lvl", "level", 13], ["atk", "decks.filter.range.atk", "atk", 5000],
  ["def", "decks.filter.range.def", "def", 5000]];
export function filterCount(st) {
  const f = st.f || {};
  let n = 0;
  for (const [key] of FILTER_GROUPS) n += (f[key] || []).length;
  for (const [key] of FILTER_RANGES) if (f[key] && (f[key][0] != null || f[key][1] != null)) n += 1;
  return n;
}
export function filterSheetHTML(st, p) {
  const f = st.f || {};
  let h = "";
  for (const [key, label, items] of FILTER_GROUPS) {
    h += '<section class="fsec" aria-labelledby="fh-' + key + '"><h3 class="flabel" id="fh-' + key + '">' + esc(t(label)) + "</h3>" +
      '<div class="fchips">' + items.map(([v, itemLabel]) => {
        const on = (f[key] || []).includes(v);
        return '<button class="dkchip' + (on ? " on" : "") + '" aria-pressed="' + on + '" data-act="' + p + 'f" data-fk="' + key +
          '" data-fv="' + esc(v) + '">' + esc(t(itemLabel)) + "</button>";
      }).join("") + "</div></section>";
    if (key === "race") {
      for (const [rk, rl, , max] of FILTER_RANGES) {
        const r = f[rk] || [];
        const box = (i, ph) => '<input type="number" inputmode="numeric" min="0" max="' + max + '" placeholder="' + ph +
          '" aria-label="' + esc(t(i ? "decks.filter.at_most" : "decks.filter.at_least", {label: t(rl)})) + '" data-dbinput="f:' + rk + ":" + i + '" value="' +
          (r[i] == null ? "" : r[i]) + '">';
        h += '<section class="fsec frange" aria-labelledby="fh-' + rk + '"><h3 class="flabel" id="fh-' + rk + '">' + esc(t(rl)) +
          '</h3><div class="frow">' + box(0, "0") + '<span aria-hidden="true">' + t("decks.filter.to") + "</span>" + box(1, String(max)) + "</div></section>";
      }
    }
  }
  return h;
}

// The cards_search request for the current state (null when there is nothing to ask).
export function searchRequest(st, limit = 60) {
  const q = st.q.trim();
  const kinds = st.chips.filter((c) => c !== "extra");
  const nf = filterCount(st);
  if (!q && !st.chips.length && !nf) return null;
  const filters = {};
  const f = st.f || {};
  for (const [key, , , api] of FILTER_GROUPS) if ((f[key] || []).length) filters[api || key] = f[key];
  for (const [key, , api] of FILTER_RANGES) {
    const r = f[key];
    if (r && (r[0] != null || r[1] != null)) filters[api] = [r[0] == null ? 0 : r[0], r[1] == null ? 99999 : r[1]];
  }
  if (kinds.length) filters.kind = kinds;
  if (st.chips.includes("extra")) filters.extra_only = true;
  return {t: "cards_search", q, mode: st.mode, filters, offset: 0, limit};
}

const ICON_FILTER = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M3 5h14M6 10h8M8.5 15h3"/></svg>';
function filterBtnHTML(st, p) {
  const n = filterCount(st);
  return '<button class="dkchip csch-fbtn' + (n ? " on" : "") + '" data-act="' + p + 'filters" aria-haspopup="dialog" aria-label="' +
    esc(n ? t("decks.search.filters_on", {n}) : t("decks.search.more_filters")) + '">' + ICON_FILTER + "<span>" + t("decks.search.filters") + "</span>" + (n ? "<b>" + n + "</b>" : "") +
    "</button>";
}
const ICON_SEARCH = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="8.5" cy="8.5" r="5.5"/><path d="m13 13 4.5 4.5"/></svg>';
const ICON_X = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 6l8 8M14 6l-8 8"/></svg>';
const ICON_CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>';

// Local filter over cards the client already has (the deck builder's Deck view): every word of the query must appear
// in the name, type line or text, and the card must fit the kind chips. Null when nothing filters.
export function localMatcher(st) {
  const words = st.q.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const kinds = st.chips.filter((c) => c !== "extra");
  if (!words.length && !st.chips.length) return null;
  return (c) => {
    if (!c) return false;
    if (kinds.length && !kinds.includes(c.kind)) return false;
    if (st.chips.includes("extra") && !c.extra) return false;
    const hay = (c.name + " " + (c.line || "") + " " + (c.text || "")).toLowerCase();
    return words.every((w) => hay.includes(w));
  };
}

// The bottom search bar: mode button · input · (Search in describe mode), with the chip row above it.
// o.local: the bar filters a list the host already shows (no mode menu; placeholder from o.placeholder).
export function searchBarHTML(st, p, o = {}) {
  const mode = SEARCH_MODES.find((m) => m[0] === st.mode) || SEARCH_MODES[0];
  const modeLabel = t(mode[1]);
  const describe = !o.local && st.mode === "describe";
  const chips = '<div class="csch-chiprow"><div class="csch-chips" role="group" aria-label="' + t("decks.search.kind") + '">' + KIND_CHIPS.map(([k, label]) => {
    const on = st.chips.includes(k);
    return '<button class="dkchip' + (on ? " on" : "") + '" aria-pressed="' + on + '" data-act="' + p + 'chip" data-chip="' +
      k + '">' + esc(t(label)) + "</button>";
  }).join("") + "</div>" + (o.local ? "" : filterBtnHTML(st, p)) + "</div>";
  const menu = st.menu && !o.local
    ? '<div class="csch-menu" role="menu" aria-label="' + t("decks.search.mode_head") + '">' + SEARCH_MODES.map(([k, label, note]) =>
      '<button role="menuitemradio" aria-checked="' + (k === st.mode) + '" class="csch-mi' + (k === st.mode ? " sel" : "") +
      '" data-act="' + p + 'mode" data-smode="' + k + '"><span class="mt">' + t(label) + '</span><span class="md">' + t(note) +
      "</span></button>").join("") + "</div>"
    : "";
  return '<div class="csch-bar">' + chips + menu +
    '<div class="csch-row">' + (o.local ? "" : '<button class="csch-mode" data-act="' + p +
    'modemenu" aria-haspopup="menu" aria-expanded="' + st.menu + '" aria-label="' + esc(t("decks.search.mode_aria", {mode: modeLabel})) + '"><span>' +
    esc(modeLabel) + "</span>" + ICON_CHEV + "</button>") +
    '<label class="csch-in">' + ICON_SEARCH + '<input type="search" data-dbinput="q" enterkeyhint="search" autocomplete="off" ' +
        'spellcheck="false" aria-label="' + esc(o.local ? o.placeholder.replace("…", "") : describe ? t("decks.search.describe") : t("decks.search.names_text")) +
        '" placeholder="' + esc(o.local ? o.placeholder : describe ? t("decks.search.describe_ph") : t("decks.search.names_ph")) +
        '" value="' + esc(st.q) + '">' + (st.q ? '<button class="csch-clear" data-act="' + p +
    'clear" aria-label="' + t("decks.search.clear") + '">' + ICON_X + "</button>" : "") + "</label>" +
    (describe ? (st.loading ? '<button class="csch-go stop" data-act="' + p + 'stop" aria-label="' + t("decks.search.stop_searching") + '">' +
      '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="5" y="5" width="10" height="10" rx="1.5"/></svg>' + t("decks.search.stop") + '</button>'
      : '<button class="primary csch-go" data-act="' + p + 'go">' + t("decks.search.go") + "</button>") : "") + "</div></div>";
}

function rowHTML(r, o) {
  const n = o.countOf ? o.countOf(r.code) : 0;
  const why = r.match && r.match.by === "text" && r.match.snippet
    ? '<span class="csch-why">' + esc(r.match.snippet) + "</span>" : "";
  return '<li class="csch-r"><button class="csch-open" data-act="' + o.p + 'card" data-code="' + r.code + '">' +
    '<span class="csch-th k-' + esc(r.kind) + '">' + artImg(r.code, "small", 'alt="" loading="lazy"') + "</span>" +
    '<span class="csch-tx"><span class="nm">' + esc(r.name) + '</span><span class="ln">' + esc(r.line) +
    (r.extra && !o.add ? " · " + t("decks.kind.extra") : "") + "</span>" + why + "</span></button>" +
    (n && !o.add ? '<span class="csch-n" aria-label="' + esc(t("decks.search.in_deck", {n})) + '">×' + n + "</span>" : "") +
    (o.add ? '<span class="csch-adds">' + addBtn(r, o, r.extra ? "extra" : "main") + addBtn(r, o, "side") + "</span>" : "") +
    "</li>";
}

// "+ Main" / "+ Side" (Extra Deck cards: "+ Extra" / "+ Side"), each showing the copies already in that part.
const PLUS = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 4v12M4 10h12"/></svg>';
function addBtn(r, o, sec) {
  const nm = t("render.deck.section_" + sec);
  const k = o.countIn ? o.countIn(r.code, sec) : 0;
  const full = o.countOf && o.countOf(r.code) >= 3;
  return '<button class="csch-add2' + (k ? " has" : "") + '" data-act="' + o.p + 'add" data-sec="' + sec + '" data-code="' +
    r.code + '" aria-label="' + esc(t(k ? "decks.search.add_now" : "decks.search.add", {name: r.name, section: nm, n: k})) + '"' +
    (full ? " disabled" : "") + ">" + PLUS + "<span>" + esc(nm) + "</span>" + (k ? '<b>' + k + "</b>" : "") + "</button>";
}

// Examples pattern (user 2026-11-13: "give an example ... a core UI design in general to really guide the user"):
// an empty state says what to do, then offers 2-3 real inputs; tapping one fills the field and runs it.
const EXAMPLES = {
  describe: ["decks.example.describe.1", "decks.example.describe.2", "decks.example.describe.3"],
  names_text: ["decks.example.names.1", "decks.example.names.2", "decks.example.names.3"],
};
export function examplesHTML(lead, examples, p) {
  return '<div class="exhint"><p class="emptytx">' + esc(lead) + '</p><p class="exlead" id="ex-' + p + '">' + t("decks.search.try") + '</p>' +
    '<ul class="exlist" aria-labelledby="ex-' + p + '">' + examples.map((key) => '<li><button class="exbtn" data-act="' + p +
    'ex" data-q="' + esc(t(key)) + '">“' + esc(t(key)) + "”</button></li>").join("") + "</ul></div>";
}

// The result list with its status line. o = {p: action prefix, add: bool, countOf(code) -> copies in the deck}.
export function resultsHTML(st, o) {
  if (st.err) return '<p class="emptytx" role="alert">' + esc(st.err) + "</p>";
  if (st.mode === "describe" && !st.describeReady) {
    return '<div class="csch-note"><p><b>' + t("decks.search.mode.describe") + "</b> " + t("decks.search.describe_tail") + "</p><p>" + t("decks.search.describe_note_2") + "</p>" +
      '<button class="bigbtn" data-act="' + o.p + 'getdescribe">' + t("decks.search.download_settings") + "</button></div>";
  }
  // Busy: a centred spinner (shown after 300 ms, so fast name searches never flash it). Stop sits in the bar.
  if (st.loading) {
    return '<div class="csch-busy" role="status" aria-live="polite"><span class="csch-spin" aria-hidden="true"></span>' +
      "<span>" + t("decks.search.searching") + "</span></div>";
  }
  if (st.rows === null) {
    return st.mode === "describe"
      ? examplesHTML(t("decks.search.lead_describe"), EXAMPLES.describe, o.p)
      : examplesHTML(t("decks.search.lead_names"), EXAMPLES.names_text, o.p);
  }
  const status = st.total === 0 ? t("decks.search.no_match") :
    t(st.total > st.rows.length ? "decks.search.count_shown" : "decks.search.count",
      {n: st.total, shown: st.rows.length});
  return '<p class="csch-status" role="status">' + status + "</p>" +
    (st.rows.length ? '<ul class="csch-list">' + st.rows.map((r) => rowHTML(r, o)).join("") + "</ul>" : "");
}
