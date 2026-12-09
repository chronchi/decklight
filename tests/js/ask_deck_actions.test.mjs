// The saved-deck card's action flow (ask/index.js act + onMessage): Mark Ready carries the revision the card showed,
// a stale reply only offers the editor, and Open in Decks delegates the navigation. The card's HTML and states are
// covered in ask_blocks.test.mjs; this file drives the feature the way a tap does.
import test from 'node:test';
import assert from 'node:assert/strict';
globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import
globalThis.requestAnimationFrame = (cb) => { cb(); return 1; };
globalThis.matchMedia = () => ({matches: false});
globalThis.document = {addEventListener() {}, getElementById() { return null; }, querySelector() { return null; },
  documentElement: {classList: {toggle() {}}}};
globalThis.window = {DecklightShare: null, addEventListener() {}, removeEventListener() {}};
const {askFeature} = await import('../../web/features/ask/index.js');

const el = (attrs) => ({getAttribute: (k) => (attrs[k] == null ? null : attrs[k])});
function feature() {
  const sent = [], opened = [], cards = [];
  const f = askFeature({send: (m) => sent.push(m), render: () => {}, say: () => {}, mock: false,
    openCard: (code, name) => cards.push([code, name]), watch: () => {}, openDeck: (id) => opened.push(id)});
  return {f, sent, opened, cards};
}
const ready = (rev) => el({'data-key': 'deck:toon-a1b2c3', 'data-id': 'toon-a1b2c3', 'data-rev': String(rev)});

test('Mark Ready sends deck_state with this card\'s revision; the success is left for Decks to refresh from', () => {
  const {f, sent} = feature();
  f.act('ask:ready', ready(4));
  assert.deepEqual(sent, [{t: 'deck_state', id: 'toon-a1b2c3', state: 'ready', expect_rev: 4, req: 'ask:deckstate:1'}]);
  // Not consumed: app.js lets the deck builder see the deck_saved frame (its list/conflict handling).
  assert.equal(f.onMessage({t: 'deck_saved', req: 'ask:deckstate:1', id: 'toon-a1b2c3', state: 'ready', rev: 9}), false);
});

test('a stale refusal is shown, offers Open in Decks, and is never retried by itself', () => {
  const {f, sent, opened} = feature();
  f.act('ask:ready', ready(4));
  assert.equal(f.onMessage({t: 'error', req: 'ask:deckstate:1', code: 'stale_deck', id: 'toon-a1b2c3',
    state: 'ready', rev: 9, error: 'this deck changed (now revision 9)'}), true);
  assert.equal(sent.length, 1, 'the refusal does not send anything');
  f.act('ask:ready', ready(4));   // the stale card no longer offers the button; a tap must still be inert
  assert.equal(sent.length, 1, 'a stale card never re-sends Mark Ready');
  f.act('ask:opendeck', el({'data-id': 'toon-a1b2c3'}));
  assert.deepEqual(opened, ['toon-a1b2c3'], 'Open in Decks is pure navigation by id');
});

test('a refused structural check clears the pending state and allows a later try', () => {
  const {f, sent} = feature();
  f.act('ask:ready', ready(4));
  assert.equal(f.onMessage({t: 'error', req: 'ask:deckstate:1', code: 'deck_not_ready', id: 'toon-a1b2c3',
    problems: [{text: 'Main 39/40-60'}, {text: 'Side 16/0-15'}], error: 'the deck cannot be marked ready'}), true);
  f.act('ask:ready', ready(4));
  assert.equal(sent.length, 2, 'a list the user fixed can be tried again');
  assert.equal(sent[1].req, 'ask:deckstate:2');
});

test('a tile opens the existing card detail with the card\'s own name, not "name×3"', () => {
  const {f, cards} = feature();
  f.act('ask:card', el({'data-code': '55144522', 'data-name': 'Book of Moon'}));
  assert.deepEqual(cards, [[55144522, 'Book of Moon']]);
});
