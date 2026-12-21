// Review marks: the wire carries the enum (`good|inaccuracy|mistake|blunder|missed`); old
// caches/mocks and the model-facing check carry the English word. One place maps old → enum
// and one place renders the word (docs/plans/i18n-phase0-schema.md §4 C7-C9, C19).
import {t} from "./i18n.js";

export const MARK_ORDER = ["good", "inaccuracy", "mistake", "blunder", "missed"];
export const MARK_META = {
  good: {glyph: "○", cls: "good"},
  inaccuracy: {glyph: "△", cls: "inacc"},
  mistake: {glyph: "◇", cls: "mist"},
  blunder: {glyph: "✕", cls: "blund"},
  missed: {glyph: "⊘", cls: "missed"},
};
const MARK_ALIAS = {
  Good: "good", Inaccuracy: "inaccuracy", Mistake: "mistake", Blunder: "blunder", "Missed response": "missed",
};

export function markKey(mark) {
  if (MARK_META[mark]) return mark;
  return MARK_ALIAS[mark] || "good";
}

export function markInfo(mark) {
  return MARK_META[markKey(mark)];
}

/** The mark's word (C7): `view.mark.<enum>`; an old English mark renders the same English. */
export function markWord(mark) {
  return t("view.mark." + markKey(mark));
}

/** A count from `review.counts`, whose keys are the enum (old caches: the English word). */
export function markCount(counts, key) {
  const c = counts || {};
  const old = Object.keys(MARK_ALIAS).find((word) => MARK_ALIAS[word] === key);
  return c[key] != null ? c[key] : c[old] != null ? c[old] : 0;
}

export function markChip(mark) {
  const m = markInfo(mark);
  return '<span class="mk ' + m.cls + '" aria-hidden="true">' + m.glyph + "</span>";
}
