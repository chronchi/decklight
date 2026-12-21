// Log drawer rows: actor colour, card thumbnail, plain-words text. Newest last.
import {thumbHTML, esc} from "./card.js";
import {fieldText, t} from "../lib/i18n.js";
import {negTag} from "../lib/neg.js";
export {negTag};

// The actor is a shape (your dot, the bot's square seal) and a spoken name, not colour alone.
export function logHTML(events, mock, opp = "decklight") {
  if (!events || !events.length) return '<p class="emptytx">' + esc(t("render.log.empty")) + "</p>";
  return events.map((e) => {
    const actor = e.actor === "you" || e.actor === "bot" ? e.actor : "system";
    const said = actor === "you" ? t("render.log.you") : actor === "bot" ? t("render.log.opp", {opp}) : "";
    return '<div class="ev ' + actor + '"' + (e.card && e.card.uid ? ' data-detailuid="' + esc(e.card.uid) + '" role="button" tabindex="0"' : "") + ">" +
      '<span class="am" aria-hidden="true"></span>' +
      (e.card ? thumbHTML(e.card, mock) : '<span class="nothumb"></span>') + (said ? '<span class="sr-only">' + esc(said) + "</span>" : "") +
      '<span class="et">' + esc(fieldText(e, "text")) + (e.neg ? negTag(e.neg) : "") + "</span></div>";
  }).join("");
}
