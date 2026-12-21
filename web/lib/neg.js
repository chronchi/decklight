// The negation mark on a log line (docs/plans/i18n-phase0-schema.md §4 C16): Phase 0 sends
// `{kind: by|effect|activation, card: {code,name}|null}`; an old mock still has `"by <name>"`.
import {t} from "./i18n.js";

export function negTag(neg) {
  let said = t("render.neg.plain");
  if (typeof neg === "string") {
    if (neg.startsWith("by ")) said = t("render.neg.by_legacy", {detail: neg.slice(3)});
  } else if (neg && neg.kind === "by" && neg.card) {
    said = t("render.neg.by", {card: neg.card});
  }
  return ' <span class="negtag"><i aria-hidden="true"></i>' + esc(said) + "</span>";
}

function esc(text) {
  return String(text == null ? "" : text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
