// Deck builder banlist helpers (plan A: the EDOPro list a deck is checked against). Pure: the server's list result
// in, words and small plans out. The list result is the contract's `banlist` object: status, name/hash, whitelist,
// over/absent/forbidden counts, `cards` per printed code (limit, or absent on a whitelist) and `problems` per
// violating printed code. Ready (structural legality) is a different check and never comes from here.
import {t} from "../../lib/i18n.js";

// The picker offers these five shipped lists plus "none", in the order the approved mock draws them (banlist/03).
// Speed Duel, Rush and Rush Prerelease are used to name rooms but are not offered in the deck builder (plan Rev 2 #8).
export const PICKER_ORDER = ["tcg", "ocg", "traditional", "world", "goat", "none"];

const NAME_KEYS = {
  tcg: "decks.banlist.name.tcg",
  ocg: "decks.banlist.name.ocg",
  traditional: "decks.banlist.name.traditional",
  world: "decks.banlist.name.world",
  goat: "decks.banlist.name.goat",
};
const BADGE_KEYS = {
  0: "decks.banlist.forbidden",
  1: "decks.banlist.limited",
  2: "decks.banlist.semi",
};

/** The list's display name. The shipped header is date first ("2026.10 TCG"); the mock reads "TCG 2026.10". */
export function listLabel(name, id) {
  if (id === "none") return t("decks.banlist.none");
  if (!name) return NAME_KEYS[id] ? t(NAME_KEYS[id]) : String(id || "");
  const m = /^(\d{4}(?:\.\d{1,2}){1,2})\s+(.+)$/.exec(String(name));
  return m ? m[2] + " " + m[1] : String(name);
}

/** The one-line status under a Banlist sheet row: "6 cards over the limit", "38 not in this format, 1 forbidden". */
export function summaryText(s) {
  if (s.status === "asset_missing") return t("decks.banlist.missing");
  if (s.id === "none" || s.status === "none" || !s.over) return t("decks.banlist.legal");
  if (s.whitelist) {
    const parts = [];
    if (s.absent) parts.push(t("decks.banlist.absent", {n: s.absent}));
    if (s.forbidden) parts.push(t("decks.banlist.forbidden_count", {n: s.forbidden}));
    const rest = s.over - (s.absent || 0) - (s.forbidden || 0);
    if (rest > 0) parts.push(t("decks.banlist.over_row", {n: rest}));
    return parts.join(", ");
  }
  return t("decks.banlist.over_row", {n: s.over});
}

/** The deck page strip: "6 over the limit"; a whitelist says what its counts mean instead. */
export function stripText(s) {
  if (s.whitelist) return summaryText(s);
  return t("decks.banlist.over_strip", {n: s.over});
}

/** The Decks list line: "Not legal in TCG 2026.10 · 6 cards" / "Legal in TCG 2026.10" / "No banlist". */
export function listLine(s) {
  if (s.id === "none" || s.status === "none") return t("decks.banlist.none");
  const list = listLabel(s.name, s.id);
  if (s.status === "asset_missing") return t("decks.banlist.missing_line", {list});
  return s.over ? t("decks.banlist.list_bad", {list, n: s.over}) : t("decks.banlist.list_ok", {list});
}

/** The tile badge for a printed code, or null. limit 0/1/2 is badged, including a card at its limit. */
export function badgeOf(banlist, code) {
  if (!banlist || !Array.isArray(banlist.cards)) return null;
  const card = banlist.cards.find((c) => c.code === code);
  if (!card || card.limit == null || card.limit > 2) return null;
  const over = (banlist.problems || []).some((p) => p.code === code);
  return {word: t(BADGE_KEYS[card.limit]), over, limit: card.limit};
}

/** The Problems sheet row text for one violation. */
export function problemText(p, s) {
  const list = listLabel(s.name, s.id);
  if (p.limit == null) return t("decks.banlist.problem.absent", {list, n: p.copies});
  if (p.limit === 0) return t("decks.banlist.problem.forbidden", {list, n: p.copies});
  if (p.limit === 1) return t("decks.banlist.problem.limited", {list, n: p.copies});
  if (p.limit === 2) return t("decks.banlist.problem.semi", {list, n: p.copies});
  return t("decks.banlist.problem.over", {list, n: p.copies, limit: p.limit});
}

/** The Problems sheet title: "Over the limit in X"; a whitelist says "Not allowed in X". */
export function problemsTitle(s) {
  const list = listLabel(s.name, s.id);
  return s.whitelist ? t("decks.banlist.problems_title_whitelist", {list})
    : t("decks.banlist.problems_title", {list, n: s.over});
}

/** The Problems sheet note: what is wrong and what the user can do about it. */
export function problemsNote(s) {
  const list = listLabel(s.name, s.id);
  return s.whitelist ? t("decks.banlist.problems_note_whitelist", {list, n: s.over})
    : t("decks.banlist.problems_note", {list, n: s.over});
}

/** The button text: Remove for a forbidden/absent card, Keep N for a limited or semi-limited one. */
export function fixText(p) {
  return p.limit == null || p.limit === 0 ? t("decks.banlist.remove") : t("decks.banlist.keep", {n: p.limit});
}

/**
 * The deck_keep calls that bring one alias family to its limit, keeping the earliest copies.
 * `deck` is {main, extra, side}; `aliasOf(code)` returns the family root (an unloaded card is its own root).
 * The server keeps the earliest N copies of exactly one printed code, so a family spread over several arts needs
 * one call per printed code. Every step acts on the piles the previous acknowledgement returned.
 */
export function keepPlan(deck, problem, aliasOf = (c) => c) {
  const root = (c) => aliasOf(c) || c;
  const family = problem.family != null ? problem.family : root(problem.code);
  const order = [];
  const counts = new Map();
  for (const sec of ["main", "extra", "side"]) {
    for (const code of deck?.[sec] || []) {
      if (root(code) !== family) continue;
      if (!counts.has(code)) order.push(code);
      counts.set(code, (counts.get(code) || 0) + 1);
    }
  }
  let left = Math.max(0, problem.limit == null ? 0 : problem.limit);
  const plan = [];
  for (const code of order) {
    const n = counts.get(code);
    const keep = Math.min(n, left);
    left -= keep;
    if (keep < n) plan.push({code, keep, count: n});
  }
  return plan;
}
