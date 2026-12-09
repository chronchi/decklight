// The tournament-list card: one found list draws the same art card as a saved deck, with its source label where the
// Draft/Ready badge sits and Save as Draft where Mark Ready sits. The save is the app's live-import message (the
// provider fetch pinned by list_sha256), never a card list from the client. Rendering is covered on the block; the
// action flow is driven the way a tap does.
import test from 'node:test';
import assert from 'node:assert/strict';
globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import
globalThis.requestAnimationFrame = (cb) => { cb(); return 1; };
globalThis.matchMedia = () => ({matches: false});
globalThis.document = {addEventListener() {}, getElementById() { return null; }, querySelector() { return null; },
  documentElement: {classList: {toggle() {}}}};
globalThis.window = {DecklightShare: null, addEventListener() {}, removeEventListener() {}};
const {blockSpecs, blockHTML} = await import('../../web/features/ask/blocks.js');
const {deckBlockHTML} = await import('../../web/features/ask/deck-block.js');
const {askFeature} = await import('../../web/features/ask/index.js');

const LIST_ID = 'ygoprodeck:743659';
const SHA = '9f'.repeat(32);
const NAME = 'Despia Branded';
// A real Zenica WCQ list (Top 4, 2026-11-08): 40 Main, 15 Extra, no Side.
const MAIN = [
  [62962630, 'Aluber the Jester of Despia', 3], [73819701, 'Fallen of the White Dragon', 2],
  [68468459, 'Fallen of Albaz', 1], [95515789, 'Blazing Cartesia, the Virtuous', 2],
  [45883110, 'Guiding Quem, the Virtuous', 1], [55273560, 'Incredible Ecclesia, the Virtuous', 2],
  [60303688, 'Dogmatika Ecclesia, the Virtuous', 1], [82489470, 'The Golden Swordsoul', 1],
  [19304410, 'Tri-Brigade Springans Kitt', 1], [45484331, 'Springans Kitt', 1],
  [94395649, 'Cocatorium the Heavy Metal Avian', 1], [19096726, 'Tri-Brigade Mercourier', 1],
  [42141493, 'Mulcharmy Fuwalos', 3], [14558128, 'Ash Blossom & Joyous Spring', 3],
  [59438930, 'Ghost Ogre & Snow Rabbit', 3], [94145021, 'Droll & Lock Bird', 1],
  [44362883, 'Branded Fusion', 1], [29948294, 'Branded in High Spirits', 1],
  [36637374, 'Branded Opening', 1], [1984618, 'Nadir Servant', 3],
  [30271097, 'The Fallen & The Virtuous', 3], [48130397, 'Super Polymerization', 3],
  [75500286, 'Gold Sarcophagus', 1],
];
const EXTRA = [
  [44146295, 'Mirrorjade the Iceblade Dragon', 1], [38811586, 'Albion the Sanctifire Dragon', 1],
  [24915933, 'Granguignol the Dusk Dragon', 1], [41373230, 'Titaniklad the Ash Dragon', 1],
  [51409648, 'Rindbrumm the Striking Dragon', 1], [1906812, 'Sprind the Irondash Dragon', 1],
  [76666602, 'The Dragon that Devours the Dogma', 2], [80843006, 'Mixousia the Confounder', 1],
  [33166263, 'Hyperinvoked Aeon', 1], [69946549, 'Predaplant Dragostapelia', 1],
  [11765832, 'Garura, Wings of Resonant Life', 1], [53971455, 'Despian Luluwalilith', 1],
  [74405783, 'The Three Champions of Swordsoul', 1], [78397661, 'Ecclesia and the Dark Dragon', 1],
];
const rows = (pairs) => pairs.map(([code, name, n]) => ({code, name, n}));

function tournament(over) {
  const block = {
    kind: 'tournament_deck', list_id: LIST_ID, list_sha256: SHA, name: NAME,
    event: 'Zenica WCQ Regional', placement: 'Top 4', placement_rank: 4, player: 'Džavid Berberović',
    event_date: '2026-11-08', url: 'https://ygoprodeck.com/deck/despia-branded-743659', provider: 'YGOPRODeck',
    sections: {main: rows(MAIN), extra: rows(EXTRA), side: []},
  };
  return Object.assign({
    summary: {source: 'live', provider: 'YGOPRODeck',
      record: {id: LIST_ID, name: NAME, url: block.url, event: block.event, event_date: block.event_date,
        placement: block.placement, placement_rank: 4, player: block.player, counts: {main: 40, extra: 15, side: 0},
        list_sha256: SHA},
      note: 'live YGOPRODeck page; event, date, format and player are shown only when the provider recorded them'},
    ref: {records: [LIST_ID], list_sha256: SHA, url: block.url},
    block,
  }, over || {});
}
const call = (result) => ({name: 'tournament_decks', result: JSON.stringify(result), done: true, ok: true});
const card = (ui) => blockHTML(blockSpecs([call(tournament())])[0], () => null, () => ({}), {deck: ui || {}, names: new Map()});
const visible = (h) => h.replace(/<[^>]*>/g, ' ');

test('one found list draws one card keyed by its list id, with its source label and no saved-deck badge', () => {
  const bs = blockSpecs([call(tournament())]);
  assert.equal(bs.length, 1);
  assert.equal(bs[0].kind, 'deck');
  assert.equal(bs[0].key, 'td:' + LIST_ID);
  const h = card();
  assert.match(h, />Despia Branded</);
  assert.match(h, /class="dbstate">Top 4 · Zenica WCQ Regional<\/span><\/p>/, 'the source sits on its own line');
  assert.ok(!h.includes('data-state='), 'no Draft/Ready badge on a list that is not saved');
  assert.match(h, /Main 40 · Extra 15 · Side 0/);
  assert.match(h, /data-act="ask:card" data-code="62962630" data-name="Aluber the Jester of Despia"/);
  assert.match(h, /×3/);
  assert.equal((h.match(/class="dbtile/g) || []).length, 12, 'the same two rows of tiles, not the list');
  assert.match(h, /View all 40 Main Deck cards/);
  assert.ok(!visible(h).includes(SHA), 'the hash pins the save but is never printed');
  assert.ok(!h.includes('list_sha256'), 'tool metadata stays in the tool call');
  assert.match(h, /role="group" aria-label="Tournament deck Despia Branded, Top 4 · Zenica WCQ Regional, Main 40 · Extra 15 · Side 0"/);
  assert.ok(!h.includes('Mark Ready'), 'a list offer is not a saved deck');
});

test('the source label has its own line, so a long event never shortens the deck name', () => {
  const long = tournament();
  long.block.event = 'Zenica WCQ Regional – November 8th 2026';
  long.summary.record.event = long.block.event;
  const h = blockHTML(blockSpecs([call(long)])[0], () => null, () => ({}), {deck: {}, names: new Map()});
  assert.ok(h.includes('<span class="ab-dname">Despia Branded</span></div>' +
    '<p class="ab-dcounts"><span class="dbstate">Top 4 · Zenica WCQ Regional – November 8th 2026</span></p>'),
    'the name keeps the whole title row; the label wraps under it');
});

test('Save as Draft sends the live-import message with the list id and the result hash, not the cards', () => {
  const h = card();
  assert.match(h, /data-act="ask:decksave" data-key="td:ygoprodeck:743659" data-id="ygoprodeck:743659" data-sha="[0-9a-f]{64}" data-name="Despia Branded"/);
  assert.match(h, />Save as Draft</);
});

test('a list without a hash cannot be pinned, so the card offers no save and no hash text', () => {
  const noSha = tournament();
  delete noSha.block.list_sha256;
  const b = blockSpecs([call(noSha)])[0];
  const h = blockHTML(b, () => null, () => ({}), {deck: {}, names: new Map()});
  assert.ok(!h.includes('ask:decksave'), 'the button is out, never a save against an unpinned list');
  assert.match(h, /class="dbstate">Top 4 · Zenica WCQ Regional<\/span><\/p>/);
});

test('only the show result is a card: a search result (no block) and a failed call draw none', () => {
  const search = {summary: {records: [{id: LIST_ID, name: NAME}]}, ref: {records: [LIST_ID]}, block: null};
  assert.equal(blockSpecs([call(search)]).length, 0);
  assert.equal(blockSpecs([{name: 'tournament_decks', result: JSON.stringify({error: 'offline'}), done: true, ok: false}]).length, 0);
});

test('a saved list offers the new Draft instead of saving twice', () => {
  const h = card({savedId: 'despia-branded-a1b2c3'});
  assert.ok(!h.includes('ask:decksave'), 'a saved card cannot be saved again');
  assert.match(h, /Saved as a Draft\./);
  assert.match(h, /data-act="ask:opendeck" data-id="despia-branded-a1b2c3"/);
});

function feature() {
  const sent = [];
  const f = askFeature({send: (m) => sent.push(m), render: () => {}, say: () => {}, mock: false,
    openCard: () => {}, watch: () => {}, openDeck: () => {}});
  return {f, sent};
}
const saveEl = {getAttribute: (k) => ({
  'data-key': 'td:' + LIST_ID, 'data-id': LIST_ID, 'data-sha': SHA, 'data-name': NAME}[k] ?? null)};

test('the tap sends deck_import_live once; the reply marks the card saved and lets Decks see the frame', () => {
  const {f, sent} = feature();
  f.act('ask:decksave', saveEl);
  assert.deepEqual(sent, [{t: 'deck_import_live', id: LIST_ID, list_sha256: SHA, name: NAME, req: 'ask:decksave:1'}]);
  assert.equal(f.onMessage({t: 'deck_saved', req: 'ask:decksave:1', id: 'despia-branded-a1b2c3', state: 'draft', rev: 1}), false,
    'the deck builder sees the new deck');
});

test('a list that changed upstream says so and stops offering the stale save', () => {
  const {f, sent} = feature();
  f.act('ask:decksave', saveEl);
  assert.equal(f.onMessage({t: 'error', req: 'ask:decksave:1', code: 'live_list_changed',
    error: 'the live list changed upstream: search again and pick the current list'}), true);
  f.act('ask:decksave', saveEl);
  assert.equal(sent.length, 1, 'the stale hash is never re-sent');
  const h = card({noRetry: true, err: 'the live list changed upstream: search again and pick the current list'});
  assert.ok(!h.includes('ask:decksave'), 'the button stays out');
  assert.match(h, /role="alert">the live list changed upstream/);
});
