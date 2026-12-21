// UX5 W2: the deck builder's banlist. The list pill and count on the deck page, tile badges including at-limit
// cards, the Banlist sheet with a count per list, the Problems sheet, and the Decks list line. Driven through the
// feature's own API and message handler; no DOM and no server.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};
globalThis.window = {};
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  createElement() { return {click() {}, remove() {}, style: {}}; },
  body: {appendChild() {}},
};

const {deckBuilder} = await import('../../web/features/deckbuilder/index.js');
const {listLabel, summaryText, badgeOf, keepPlan} = await import('../../web/features/deckbuilder/banlist.js');

const names = {100: 'Semi card', 200: 'Forbidden card', 300: 'Limited card'};

const sum = (id, name, o = {}) => ({
  id, status: name ? 'checked' : 'none', name, hash: name ? 10 : null, whitelist: !!o.whitelist,
  over: o.over || 0, absent: o.absent || 0, forbidden: o.forbidden || 0,
});
const LISTS = [
  sum('tcg', '2026.10 TCG', {over: 2, forbidden: 1}),
  sum('ocg', '2026.10 OCG', {over: 3}),
  sum('goat', '2005.4 GOAT', {over: 5, absent: 4, forbidden: 1, whitelist: true}),
  sum('traditional', '2026.10 Traditional', {over: 1}),
  sum('world', '2026.10 Worlds', {over: 4}),
  sum('speed', '2025.07 Speed Duel'),
  sum('rush', '2026.10.01 Rush Duel'),
  sum('rush-prerelease', '2026.10.01 Rush Prereleases'),
  sum('none', null),
];
const TCG = Object.assign({}, LISTS[0], {
  cards: [{code: 100, limit: 2}, {code: 200, limit: 0}, {code: 300, limit: 1}],
  problems: [{code: 200, family: 200, copies: 2, limit: 0}, {code: 300, family: 300, copies: 2, limit: 1}],
  lists: LISTS,
});
const DECK = {id: 'd1', name: 'Test deck', main: [100, 100, 200, 200], extra: [300, 300], side: [],
  state: 'ready', rev: 7, banlist_id: 'tcg'};

const last = (sent, t) => [...sent].reverse().find((m) => m.t === t);
const all = (sent, t) => sent.filter((m) => m.t === t);

function feature() {
  const sent = [];
  const said = [];
  const db = deckBuilder({send: (m) => sent.push(m), render() {}, say: (x) => said.push(x), mock: false});
  db.sent = sent;   // the test's handle on what the feature sent
  return {db, sent, said};
}
function open(db, deck = DECK, banlist = TCG, legal = {ok: true, problems: []}) {
  db.act('db:open', {dataset: {id: deck.id}});
  const req = last(db.sent, 'deck_get');
  db.onMessage({t: 'user_deck', req, deck, legal, banlist, unknown: []});
  for (const code of new Set([...deck.main, ...deck.extra, ...deck.side]))
    db.onMessage({t: 'card', code, name: names[code] || 'Card ' + code, kind: 'monster', alias: 0});
}

// ---- pure helpers ----

test('the shipped header keeps its date but the UI reads it after the list name', () => {
  assert.equal(listLabel('2026.10 TCG', 'tcg'), 'TCG 2026.10');
  assert.equal(listLabel('2005.4 GOAT', 'goat'), 'GOAT 2005.4');
  assert.equal(listLabel('2026.10.01 Rush Duel', 'rush'), 'Rush Duel 2026.10.01');
  assert.equal(listLabel('An unofficial list', 'other'), 'An unofficial list');
  assert.equal(listLabel(null, 'none'), 'No banlist');
});

test('a sheet row says what the list means for this deck', () => {
  assert.equal(summaryText(LISTS[0]), '2 cards over the limit');
  assert.equal(summaryText(LISTS[2]), '4 not in this format, 1 forbidden');
  assert.equal(summaryText(LISTS[8]), 'Legal');
});

test('a badge exists for Forbidden/Limited/Semi-limited only, and "over" follows a problem', () => {
  assert.deepEqual(badgeOf(TCG, 100), {word: 'Semi-limited', over: false, limit: 2});
  assert.deepEqual(badgeOf(TCG, 200), {word: 'Forbidden', over: true, limit: 0});
  assert.equal(badgeOf(TCG, 999), null);
  assert.equal(badgeOf(TCG, 300).over, true);
  const atLimit = {cards: [{code: 300, limit: 1}], problems: []};
  assert.deepEqual(badgeOf(atLimit, 300), {word: 'Limited', over: false, limit: 1});
});

test('keepPlan trims an alias family across printed codes, keeping the earliest copies', () => {
  const deck = {main: [400, 401, 400], extra: [], side: []};
  const alias = (c) => (c === 401 ? 400 : c);
  assert.deepEqual(keepPlan(deck, {code: 400, family: 400, copies: 3, limit: 1}, alias),
    [{code: 400, keep: 1, count: 2}, {code: 401, keep: 0, count: 1}]);
  assert.deepEqual(keepPlan(deck, {code: 400, family: 400, copies: 3, limit: null}, alias),
    [{code: 400, keep: 0, count: 2}, {code: 401, keep: 0, count: 1}]);
  assert.deepEqual(keepPlan(deck, {code: 400, family: 400, copies: 3, limit: 2}, alias),
    [{code: 401, keep: 0, count: 1}]);
});

// ---- deck page ----

test('the deck page names the list, counts what is over it and offers See all', () => {
  const {db, sent} = feature();
  open(db, DECK, TCG);
  const h = db.fullView();
  assert.match(h, /class="blpill"[^>]*>TCG 2026\.10/);
  assert.match(h, /2 over the limit/);
  assert.match(h, /data-act="db:problems">See all</);
  assert.match(h, /data-act="db:banlist"/);
  assert.equal(last(sent, 'deck_get').t, 'deck_get');
});

test('tiles badge every limit, mark the over cards, and an at-limit card carries no "!"', () => {
  const {db} = feature();
  open(db, DECK, TCG);
  const h = db.fullView();
  assert.match(h, /class="blb">Semi-limited</);
  assert.match(h, /class="blb over">! Limited</);
  assert.match(h, /class="blb over">Forbidden</);
  assert.equal((h.match(/class="dbtile over"/g) || []).length, 2);
  assert.doesNotMatch(h, /blb over">! Semi-limited/);
});

test('structural legality is still said when it fails, and Ready is not the list check', () => {
  const {db} = feature();
  open(db, DECK, TCG);
  const h = db.fullView();
  assert.match(h, /Main 4\/40 · 36 more/, 'the structural check is still shown when it fails');
  assert.match(h, /data-state="ready"/);
  assert.match(h, /2 over the limit/);
});

test('a missing list asset is an error with what the user can do, not a count', () => {
  const {db} = feature();
  const missing = Object.assign({}, TCG, {status: 'asset_missing', name: null, hash: null, over: 0,
    absent: 0, forbidden: 0, cards: [], problems: [],
    error: {text: 'The TCG list is missing from this app. Reinstall or update the app.',
      msg: 'server.deck.list_missing', args: {list: 'tcg'}}});
  open(db, DECK, missing);
  const h = db.fullView();
  assert.match(h, /The TCG list is missing from this app\. Reinstall or update the app\./);
  assert.doesNotMatch(h, /See all/);
});

// ---- Banlist sheet ----

test('the Banlist sheet offers the five lists and none, each with its count, in mock order', () => {
  const {db, sent} = feature();
  open(db, DECK, TCG);
  db.act('db:banlist', {dataset: {}});
  assert.equal(last(sent, 'deck_banlist').list, 'tcg', 'opening the sheet checks the current piles');
  const h = db.sheetHTML();
  assert.match(h, /role="radiogroup" aria-label="Banlist"/);
  assert.equal((h.match(/class="blopt"/g) || []).length, 6);
  const order = ['TCG 2026.10', 'OCG 2026.10', 'Traditional 2026.10', 'Worlds 2026.10', 'GOAT 2005.4', 'No banlist'];
  let at = -1;
  for (const name of order) {
    const i = h.indexOf('>' + name + '<');
    assert.ok(i > at, name + ' comes after the previous row');
    at = i;
  }
  assert.match(h, /value="tcg"[^>]*checked/, 'the stored list is the checked row');
  assert.match(h, /2 cards over the limit/);
  assert.match(h, /3 cards over the limit/);
  assert.match(h, /4 not in this format, 1 forbidden/);
  assert.match(h, /Speed Duel and Rush Duel use other rules and are not offered here/);
  assert.doesNotMatch(h, /value="speed"/);
});

test('a missing list is a disabled row that says so', () => {
  const {db} = feature();
  const missing = Object.assign({}, TCG, {status: 'asset_missing', name: null, hash: null, over: 0,
    absent: 0, forbidden: 0, cards: [], problems: [],
    error: {text: 'The TCG list is missing from this app. Reinstall or update the app.',
      msg: 'server.deck.list_missing', args: {list: 'tcg'}}});
  open(db, DECK, missing);
  db.act('db:banlist', {dataset: {}});
  const h = db.sheetHTML();
  assert.match(h, /value="tcg"[^>]*disabled/);
  assert.match(h, /aria-disabled="true"/);
  assert.match(h, /missing from this app/);
});

// ---- Problems sheet ----

test('the Problems sheet lists every card over the list with Remove and Keep N', () => {
  const {db} = feature();
  open(db, DECK, TCG);
  db.act('db:problems', {dataset: {}});
  const h = db.sheetHTML();
  assert.match(h, /Over the limit in TCG 2026\.10/);
  assert.match(h, /2 cards are over the limit of TCG 2026\.10\. The deck stays as it is; rooms on this list refuse it until these are fixed\./);
  assert.match(h, /Forbidden card/);
  assert.match(h, /Forbidden in TCG 2026\.10 · you have 2, the limit is 0/);
  assert.match(h, /Limited card/);
  assert.match(h, /Limited in TCG 2026\.10 · you have 2, the limit is 1/);
  assert.match(h, /data-act="db:keep" data-code="200"/);
  assert.match(h, /data-act="db:keep" data-code="300"/);
  assert.match(h, />Remove</);
  assert.match(h, />Keep 1</);
});

test('a whitelist problem sheet says "Not allowed" and Remove for an absent card', () => {
  const {db} = feature();
  const goat = Object.assign({}, sum('goat', '2005.4 GOAT', {over: 2, absent: 1, forbidden: 1, whitelist: true}), {
    cards: [{code: 100, limit: 3}, {code: 200, limit: 0}, {code: 300, absent: true}],
    problems: [{code: 200, family: 200, copies: 2, limit: 0}, {code: 300, family: 300, copies: 2, limit: null}],
    lists: LISTS,
  });
  const deck = Object.assign({}, DECK, {banlist_id: 'goat'});
  open(db, deck, goat);
  db.act('db:problems', {dataset: {}});
  const h = db.sheetHTML();
  assert.match(h, /Not allowed in GOAT 2005\.4/);
  assert.match(h, /Not in GOAT 2005\.4 · you have 2/);
  assert.match(h, /2 cards are not allowed in GOAT 2005\.4/);
  assert.match(h, /data-act="db:keep" data-code="300"/);
  assert.match(h, /aria-label="Remove Limited card"|aria-label="Remove .*"/);
});

// ---- Decks list ----

test('the Decks list checks each deck once and shows the list line', () => {
  const {db, sent} = feature();
  db.enter();
  const req = last(sent, 'deck_list').req;
  const row = {id: 'd1', name: 'Test deck', state: 'ready', rev: 7, banlist_id: 'tcg',
    counts: {main: 4, extra: 2, side: 0}, sections: {main: [[100, 2], [200, 2]], extra: [[300, 2]], side: []},
    legal: {ok: true, problems: []}};
  db.onMessage({t: 'user_decks', req, decks: [row], names});
  const ask = last(sent, 'deck_banlist');
  assert.deepEqual({list: ask.list, main: ask.main, extra: ask.extra, side: ask.side},
    {list: 'tcg', main: [100, 100, 200, 200], extra: [300, 300], side: []});
  db.onMessage({t: 'deck_banlist', req: ask.req, banlist: TCG});
  let h = db.panelHTML();
  assert.match(h, /Not legal in TCG 2026\.10 · 2 cards/);
  // A second list refresh with the same revision asks nothing again.
  const before = all(sent, 'deck_banlist').length;
  db.onMessage({t: 'user_decks', req: 'db:list:again', decks: [row], names});
  assert.equal(all(sent, 'deck_banlist').length, before);
  // A new revision asks again and updates the line.
  db.onMessage({t: 'user_decks', req: 'db:list:again2', decks: [Object.assign({}, row, {rev: 8})], names});
  assert.equal(all(sent, 'deck_banlist').length, before + 1);
  const ask2 = last(sent, 'deck_banlist');
  db.onMessage({t: 'deck_banlist', req: ask2.req,
    banlist: Object.assign({}, TCG, {over: 0, problems: [], absent: 0, forbidden: 0})});
  h = db.panelHTML();
  assert.match(h, /Legal in TCG 2026\.10/);
});

test('a deck with no list says "No banlist" and asks for nothing', () => {
  const {db, sent} = feature();
  db.enter();
  db.onMessage({t: 'user_decks', req: last(sent, 'deck_list').req, names, decks: [
    {id: 'd2', name: 'Anything', state: 'ready', rev: 1, banlist_id: 'none',
      counts: {main: 1, extra: 0, side: 0}, sections: {main: [[100, 1]], extra: [], side: []},
      legal: {ok: true, problems: []}},
  ]});
  assert.equal(all(sent, 'deck_banlist').length, 0);
  assert.match(db.panelHTML(), /No banlist/);
});

// ---- choosing a list (revision-checked save) ----

test('picking a list checks the piles, saves banlist_id with the revision, and keeps Ready', () => {
  const {db, sent, said} = feature();
  open(db, DECK, TCG);
  db.act('db:banlist', {dataset: {}});
  db.act('db:listpick', {dataset: {list: 'goat'}});
  const check = last(sent, 'deck_banlist');
  assert.equal(check.list, 'goat');
  const save = last(sent, 'deck_save');
  assert.equal(save.banlist_id, 'goat');
  assert.equal(save.expect_rev, 7);
  assert.deepEqual(save.main, DECK.main);
  const goat = Object.assign({}, LISTS[2], {
    cards: [{code: 100, limit: 3}, {code: 200, limit: 0}],
    problems: [{code: 200, family: 200, copies: 2, limit: 0}], lists: LISTS,
  });
  db.onMessage({t: 'deck_saved', req: save.req, id: 'd1', rev: 8, state: 'ready', banlist_id: 'goat',
    main: DECK.main, extra: DECK.extra, side: DECK.side, legal: {ok: true, problems: []}, banlist: goat});
  assert.equal(db.edit().state, 'ready', 'list legality never changes Ready');
  assert.equal(db.edit().rev, 8);
  assert.equal(db.edit().viewList, 'goat');
  assert.match(db.fullView(), /GOAT 2005\.4/);
  assert.equal(said.length, 0);
});

test('a list picked while a save is in flight is not overwritten by that reply', () => {
  const {db, sent} = feature();
  open(db, DECK, TCG);
  db.act('db:pick', {dataset: {sec: 'main', code: '100'}});
  db.act('db:plus', {dataset: {sec: 'main', code: '100'}});   // dirty, then the autosave is sent now
  db.flush();
  const first = last(sent, 'deck_save');
  assert.equal(first.banlist_id, 'tcg');
  db.act('db:banlist', {dataset: {}});
  db.act('db:listpick', {dataset: {list: 'goat'}});
  assert.equal(db.edit().viewList, 'goat');
  assert.equal(db.edit().banlistId, 'goat');
  // The older save's reply still says tcg; it must not undo the pick.
  db.onMessage({t: 'deck_saved', req: first.req, id: 'd1', rev: 8, state: 'ready', banlist_id: 'tcg',
    main: db.edit().main, extra: DECK.extra, side: DECK.side, legal: {ok: true, problems: []}, banlist: TCG});
  assert.equal(db.edit().banlistId, 'goat');
  const second = last(sent, 'deck_save');
  assert.equal(second.banlist_id, 'goat');
  assert.equal(second.expect_rev, 8);
});

test('tapping the row already shown does nothing; a failed check says why', () => {
  const {db, sent} = feature();
  open(db, DECK, TCG);
  db.act('db:banlist', {dataset: {}});
  const n = sent.length;
  db.act('db:listpick', {dataset: {list: 'tcg'}});
  assert.equal(sent.length, n, 'the checked row is a no-op');
  db.act('db:listpick', {dataset: {list: 'ocg'}});
  const check = last(sent, 'deck_banlist');
  db.onMessage({t: 'error', req: check.req, error: 'The list file could not be read.'});
  assert.match(db.sheetHTML(), /The list file could not be read\./);
});

// ---- page summary is the checked list, not a stale preview ----

test('a preview list is shown without writing until the user picks a row', () => {
  const {db, sent} = feature();
  db.open('d1', {previewList: 'goat'});
  const get = last(sent, 'deck_get');
  assert.equal(get.preview_list, 'goat');
  const preview = Object.assign({}, LISTS[2], {cards: [], problems: [{code: 200, family: 200, copies: 2, limit: 0}],
    lists: LISTS});
  db.onMessage({t: 'user_deck', req: get.req, deck: DECK, legal: {ok: true, problems: []}, banlist: preview, unknown: []});
  assert.equal(db.edit().banlistId, 'tcg');
  assert.equal(db.edit().viewList, 'goat');
  assert.equal(all(sent, 'deck_save').length, 0, 'opening a preview writes nothing');
  assert.match(db.fullView(), /GOAT 2005\.4/);
});
