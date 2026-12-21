// The one deck-card tile renderer (docs/ui/mocks/ask/ask-deck-states.png): card art, the card's name and its copy
// count. The Decks editor and the chat's saved-deck card both draw their grids with it, so a tile looks and reads the
// same in both places (review B m9: one tile renderer, not a second deck renderer).
import {esc, artImg} from "./card.js";
import {t} from "../lib/i18n.js";

// tile = {code, name, count, kind, act, data, pressed, haspopup}
//   code     the card code (the art and data-code)
//   name     the card name, always shown as text (review B m10: no art still names the tile)
//   count    copies in this section; ×n is drawn only when above one
//   kind     monster | spell | trap | unknown, for the quiet kind stripe
//   act      the data-act the button carries (db:s-card in the editor, ask:card in the chat)
//   data     extra data-* attributes; defaults to {code}
//   pressed  selected tile (the editor)
//   haspopup the button opens a dialog (the card details)
export function deckTileHTML(tile) {
  const n = Number(tile.count) || 1;
  const name = tile.name || t("render.card.name_fallback", {code: tile.code});
  const data = tile.data || {code: tile.code};
  const attrs = Object.entries(data).filter(([, v]) => v != null && v !== "")
    .map(([k, v]) => " data-" + k + '="' + esc(v) + '"').join("");
  return '<li class="dbtile' + (tile.pressed ? " sel" : "") + '"><button class="dbcard k-' + esc(tile.kind || "unknown") +
    '" data-act="' + esc(tile.act || "ask:card") + '"' + attrs + ' data-name="' + esc(name) + '"' +
    (tile.haspopup ? ' aria-haspopup="dialog"' : "") +
    ' aria-label="' + esc(t("render.card.copies", {name, n})) + '">' +
    artImg(tile.code, "small", 'alt="" loading="lazy"') +
    '<span class="dbname" aria-hidden="true">' + esc(name) + "</span>" +
    (n > 1 ? '<span class="dbn" aria-hidden="true">×' + n + "</span>" : "") + "</button></li>";
}

// A grid of tiles. `items` carry {code, name, count, kind}; `opts` are the shared tile fields
// ({act, data, haspopup, cls}).
export function deckTilesHTML(items, opts) {
  const o = opts || {};
  const list = (items || []).filter((x) => x && x.code).map((x) => deckTileHTML(Object.assign({}, o, x)));
  return list.length ? '<ul class="dbgrid' + (o.cls ? " " + o.cls : "") + '">' + list.join("") + "</ul>" : "";
}
