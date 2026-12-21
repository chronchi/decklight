// The composer's + (mocks ask-attach, ask-attach-game, ask-attached; approved 2026-11-14): a deck, a game, a card or a
// photo of a card goes with the question. The server reads them for the model (rust/crates/decklight-server/src/ask/attach.rs).
import {esc} from "../../render/card.js";
import {t} from "../../lib/i18n.js";
import {I, DMARK, errHTML} from "./view.js";

const ICO = (d) => '<svg class="ak-ico" viewBox="0 0 24 24" aria-hidden="true">' + d + "</svg>";
export const IA = {
  deck: ICO('<rect x="5" y="4" width="11" height="15" rx="1.5"/><path d="M9 4.5V3.8A1 1 0 0 1 10 3h8a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-2"/>'),
  game: ICO('<path d="M4 17.5 9 12l3.5 3L20 7"/><path d="M15.5 7H20v4.5"/>'),
  card: ICO('<circle cx="11" cy="11" r="6"/><path d="m20 20-4.5-4.5"/>'),
  photo: ICO('<path d="M4 8.5A1.5 1.5 0 0 1 5.5 7H8l1.5-2h5L16 7h2.5A1.5 1.5 0 0 1 20 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-13A1.5 1.5 0 0 1 4 17.5z"/><circle cx="12" cy="13" r="3.2"/>'),
  pick: ICO('<rect x="4" y="5" width="16" height="14" rx="1.5"/><path d="m4 16 5-5 4 4 2.5-2.5L20 17"/><circle cx="15.5" cy="9.5" r="1.5"/>'),
  x: ICO('<path d="M7 7l10 10M17 7 7 17"/>'),
  chev: ICO('<path d="m9.5 6 6 6-6 6"/>'),
};
export const MAX = 5;

// A chip: in the composer with an x (`i` = its index), in a sent question without.
export function chipHTML(a, i, thumb) {
  const img = thumb ? '<i style="background-image:url(' + esc(thumb) + ')"></i>' : "";
  const name = a.kind === "photo" ? "" : esc(a.label || "");
  const x = i == null ? "" : '<button class="x" data-act="ask:unattach" data-i="' + i + '" aria-label="' +
    esc(a.kind === "photo" ? t("askui.chip.remove_photo") : t("askui.chip.remove", {name: a.label || a.kind})) + '">' + IA.x + "</button>";
  return '<span class="ak-chip">' + img + '<b class="k">' + t("askui.kind." + a.kind) + "</b>" + name + x + "</span>";
}

const row = (act, ico, n, d, off) => '<button class="ak-arow" data-act="' + act + '"' + (off ? " disabled" : "") + '><span class="ai">' + ico +
  '</span><span><span class="an">' + n + '</span><span class="ad">' + d + "</span></span>" + IA.chev + "</button>";
const head = (label, title) => '<div class="ak-scrim" data-act="ask:closesheet"></div><div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' +
  esc(label) + '" data-close="ask:closesheet"><div class="grab"></div><h2>' + esc(title) + '</h2><div class="sh-body">';
const back = '<button class="ak-link ak-aback" data-act="ask:attach">' + I.back + t("askui.attach.back") + "</button>";
const wait = (text) => '<div class="ak-think">' + DMARK + '<span class="w">' + text + "</span></div>";
const search = (id, ph, q) => '<label class="ak-search ak-asearch"><span class="sr-only">' + esc(ph) + '</span><input id="' + id + '" type="search" placeholder="' +
  esc(ph) + '" value="' + esc(q || "") + '" autocomplete="off" spellcheck="false"></label>';

// sheet = {attach: "menu" | "deck" | "game" | "card" | "photo", rows, err, q}; `full` when the question has MAX already.
export function attachSheetHTML(sheet, full, hasPhoto) {
  const s = sheet;
  if (s.attach === "menu") {
    return head(t("askui.attach.title"), t("askui.attach.sheet_title")) +
      '<p class="ak-help">' + t("askui.attach.help") + (full ? " " + t("askui.attach.full", {max: MAX}) : "") + "</p>" +
      row("ask:attach-deck", IA.deck, t("askui.attach.deck_title"), t("askui.attach.deck_note"), full) +
      row("ask:attach-game", IA.game, t("askui.attach.game_title"), t("askui.attach.game_note"), full) +
      row("ask:attach-card", IA.card, t("askui.attach.card_title"), t("askui.attach.card_note"), full) +
      row("ask:attach-photo", IA.photo, t("askui.attach.photo_title"), hasPhoto ? t("askui.attach.photo_one") : t("askui.attach.photo_note"), full || hasPhoto) +
      '<p class="ak-help">' + t("askui.attach.photo_need_image") + "</p></div></div>";
  }
  let h = "";
  if (s.attach === "photo") {
    return head(t("askui.attach.photo_head"), t("askui.attach.photo_title")) + back +
      row("ask:photo-take", IA.photo, t("askui.attach.take_photo"), t("askui.attach.take_note")) +
      row("ask:photo-pick", IA.pick, t("askui.attach.pick_photo"), t("askui.attach.pick_note")) +
      (s.err ? errHTML({message: s.err, action: "none"}) : s.busy ? wait(t("askui.attach.reading")) : "") + "</div></div>";
  }
  if (s.attach === "deck") {
    h = head(t("askui.attach.deck_head"), t("askui.attach.deck_head")) + back + '<div class="ak-models">';
    if (s.err) h += errHTML({message: s.err, action: "none"});
    else if (!s.rows) h += wait(t("askui.attach.loading_decks"));
    else if (!s.rows.length) h += '<p class="ak-help">' + t("askui.attach.no_decks") + "</p>";
    for (const d of s.rows || []) {
      const c = d.counts || {};
      h += '<button class="ak-mrow" data-act="ask:attach-pick" data-kind="deck" data-id="' + esc(d.id) + '" data-label="' + esc(d.name || t("askui.attach.deck_name")) +
        '"><span><span class="mn">' + esc(d.name || t("askui.attach.deck_name")) + '</span><span class="ml">' +
        esc(t("askui.attach.deck_counts", {main: c.main || 0, extra: c.extra || 0, side: c.side || 0})) +
        (d.legal && d.legal !== "legal" ? " · " + esc(d.legal) : "") + "</span></span></button>";
    }
    return h + "</div></div></div>";
  }
  if (s.attach === "game") {
    h = head(t("askui.attach.game_head"), t("askui.attach.game_head")) + back + search("akattq", t("askui.attach.search_game"), s.q) + '<div class="ak-models">';
    if (s.err) h += errHTML({message: s.err, action: "none"});
    else if (!s.rows) h += wait(t("askui.attach.loading_games"));
    else if (!s.rows.length) h += '<p class="ak-help">' + (s.q ? esc(t("askui.attach.no_game", {q: s.q})) : t("askui.attach.no_games")) + "</p>";
    for (const g of s.rows || []) {
      const res = g.sample ? t("askui.attach.sample") : g.result === "you won" ? t("askui.attach.won") : g.result === "you lost" ? t("askui.attach.lost") : "—";
      const vs = t("askui.attach.vs", {your: g.your_deck || t("askui.attach.your_deck"), opponent: g.opponent_deck || t("askui.attach.opponent")});
      const meta = [g.sample ? t("askui.attach.bot_vs_bot") : g.opponent === "remote" ? t("askui.attach.multiplayer") : t("askui.attach.bot"),
        g.turns ? t("askui.attach.turns", {n: g.turns}) : "",
        g.you_went === "first" ? t("askui.attach.went_first") : g.you_went === "second" ? t("askui.attach.went_second") : ""].filter(Boolean).join(" · ");
      h += '<button class="ak-mrow" data-act="ask:attach-pick" data-kind="game" data-id="' + esc(g.id) + '" data-label="' + esc(vs) +
        '"><span class="ak-res">' + res + '</span><span><span class="mn">' + esc(vs) + '</span><span class="ml">' + esc(meta) + "</span></span></button>";
    }
    return h + "</div></div></div>";
  }
  h = head(t("askui.attach.card_head"), t("askui.attach.card_head")) + back + search("akattq", t("askui.attach.search_card"), s.q) + '<div class="ak-models">';
  if (s.err) h += errHTML({message: s.err, action: "none"});
  else if (s.q && !s.rows) h += wait(t("askui.attach.searching_cards"));
  else if (s.q && !s.rows.length) h += '<p class="ak-help">' + esc(t("askui.attach.no_card", {q: s.q})) + "</p>";
  for (const r of s.rows || []) {
    h += '<button class="ak-mrow" data-act="ask:attach-pick" data-kind="card" data-code="' + r.code + '" data-label="' + esc(r.name) +
      '"><span><span class="mn">' + esc(r.name) + '</span><span class="ml">' + esc(r.line || "") + "</span></span></button>";
  }
  return h + "</div></div></div>";
}

// A picked photo as the server takes it: a JPEG at most 1024 px on its long side, and a small thumbnail for the chip.
export async function readPhoto(file) {
  if (!file) throw new Error(t("askui.photo.err_no_file"));
  if (file.type && !file.type.startsWith("image/")) throw new Error(t("askui.photo.err_not_image"));
  let img;
  try { img = await createImageBitmap(file, {imageOrientation: "from-image"}); }
  catch (e) { throw new Error(t("askui.photo.err_open", {detail: e.message || e})); }
  const draw = (max, q) => {
    const k = Math.min(1, max / Math.max(img.width, img.height));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(img.width * k));
    c.height = Math.max(1, Math.round(img.height * k));
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/jpeg", q);
  };
  const out = {kind: "photo", data: draw(1024, 0.85), thumb: draw(96, 0.7)};
  if (img.close) img.close();
  if (!out.data.startsWith("data:image/jpeg")) throw new Error(t("askui.photo.err_convert"));
  return out;
}
