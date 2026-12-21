// UX5 W2: Remove / Keep N is the contract's revision-checked deck_keep. Pending edits flush first, the new piles and
// revision come from the acknowledgement, and a family spread over printed arts takes one call per code. No DOM.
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

const NAMES = {100: 'Semi card', 200: 'Forbidden card', 300: 'Limited card', 400: 'Family card', 401: 'Family alt art'};
const SUM = (id, name, o = {}) => ({id, status: 'checked', name, hash: 1, whitelist: !!o.whitelist,
  over: o.over || 0, absent: o.absent || 0, forbidden: o.forbidden || 0});
const LIST_ROWS = [SUM('tcg', '2026.10 TCG'), SUM('ocg', '2026.10 OCG'), SUM('goat', '2005.4 GOAT', {whitelist: true}),
  SUM('traditional', '2026.10 Traditional'), SUM('world', '2026.10 Worlds'), SUM('none', null)];
const ban = (problems) => Object.assign(SUM('tcg', '2026.10 TCG'), {
  over: problems.length, forbidden: problems.filter((p) => p.limit === 0).length, problems, lists: LIST_ROWS,
  cards: [{code: 100, limit: 2}, {code: 200, limit: 0}, {code: 300, limit: 1}],
});
const BAN = ban([{code: 200, family: 200, copies: 2, limit: 0}, {code: 300, family: 300, copies: 2, limit: 1}]);
const DECK = {id: 'd1', name: 'Test deck', main: [100, 100, 200, 200], extra: [300, 300], side: [],
  state: 'ready', rev: 7, banlist_id: 'tcg'};

const last = (sent, t) => [...sent].reverse().find((m) => m.t === t);
const all = (sent, t) => sent.filter((m) => m.t === t);

function feature() {
  const sent = [];
  const said = [];
  const db = deckBuilder({send: (m) => sent.push(m), render() {}, say: (x) => said.push(x), mock: false});
  db.sent = sent;
  return {db, sent, said};
}
function open(db, deck = DECK, banlist = BAN, cards = null) {
  db.act('db:open', {dataset: {id: deck.id}});
  const req = last(db.sent, 'deck_get');
  db.onMessage({t: 'user_deck', req, deck, legal: {ok: true, problems: []}, banlist, unknown: []});
  for (const code of new Set([...deck.main, ...deck.extra, ...deck.side])) {
    const extra = cards && cards[code];
    db.onMessage(Object.assign({t: 'card', code, name: NAMES[code] || 'Card ' + code, kind: 'monster', alias: 0}, extra || {}));
  }
}
const saved = (m, over) => ({t: 'deck_saved', req: m.req, id: 'd1', state: 'ready', rev: over.rev,
  updated: '2026-12-13T10:00:00', banlist_id: 'tcg', main: over.main, extra: over.extra, side: over.side,
  legal: {ok: true, problems: []}, banlist: over.banlist});

test('Remove sends one deck_keep with the current revision and applies the returned piles', () => {
  const {db, sent, said} = feature();
  open(db);
  db.act('db:problems', {dataset: {}});
  db.act('db:keep', {dataset: {code: '200'}});
  const keep = last(sent, 'deck_keep');
  assert.deepEqual({id: keep.id, expect_rev: keep.expect_rev, code: keep.code, keep: keep.keep},
    {id: 'd1', expect_rev: 7, code: 200, keep: 0});
  db.onMessage(saved(keep, {rev: 8, main: [100, 100], extra: [300, 300], side: [],
    banlist: ban([{code: 300, family: 300, copies: 2, limit: 1}])}));
  assert.deepEqual(db.edit().main, [100, 100]);
  assert.equal(db.edit().rev, 8);
  assert.equal(db.edit().banlist.problems.length, 1, 'the sheet shows the remaining problem');
  assert.equal(said.length, 0);
  // Removing the last problem closes the sheet and says the deck fits.
  db.act('db:keep', {dataset: {code: '300'}});
  const second = last(sent, 'deck_keep');
  assert.deepEqual({expect_rev: second.expect_rev, code: second.code, keep: second.keep}, {expect_rev: 8, code: 300, keep: 1});
  db.onMessage(saved(second, {rev: 9, main: [100, 100, 300], extra: [], side: [], banlist: ban([])}));
  assert.deepEqual(db.edit().main, [100, 100, 300]);
  assert.equal(db.edit().rev, 9);
  assert.equal(said.length, 1);
  assert.match(said[0], /fits TCG 2026\.10/);
});

test('Keep 1 is the limit for a Limited card; a forbidden card asks for Remove', () => {
  const {db, sent} = feature();
  open(db);
  db.act('db:problems', {dataset: {}});
  const h = db.sheetHTML();
  assert.match(h, /data-code="200"[^>]*>Remove</);
  assert.match(h, /data-code="300"[^>]*>Keep 1</);
});

test('pending edits flush before deck_keep, which carries the revision the save returned', () => {
  const {db, sent} = feature();
  open(db);
  db.act('db:pick', {dataset: {sec: 'main', code: '100'}});
  db.act('db:plus', {dataset: {sec: 'main', code: '100'}});   // a third copy: dirty
  assert.equal(db.edit().dirty, true);
  db.act('db:keep', {dataset: {code: '200'}});
  assert.equal(all(sent, 'deck_keep').length, 0, 'the save goes first');
  const save = last(sent, 'deck_save');
  assert.equal(save.expect_rev, 7);
  assert.deepEqual(save.main, [100, 100, 200, 200, 100]);
  db.onMessage({t: 'deck_saved', req: save.req, id: 'd1', state: 'ready', rev: 8, main: save.main,
    extra: DECK.extra, side: DECK.side, banlist_id: 'tcg', legal: {ok: true, problems: []},
    banlist: ban([{code: 200, family: 200, copies: 2, limit: 0}])});
  const keep = last(sent, 'deck_keep');
  assert.ok(keep, 'the keep runs after the save acknowledgement');
  assert.deepEqual({expect_rev: keep.expect_rev, code: keep.code, keep: keep.keep}, {expect_rev: 8, code: 200, keep: 0});
  assert.deepEqual(keep.main, undefined);
});

test('an alias family takes one deck_keep per printed code, each with the newest revision', () => {
  const {db, sent} = feature();
  const deck = {id: 'd1', name: 'Family', main: [400, 401, 400], extra: [], side: [],
    state: 'ready', rev: 7, banlist_id: 'tcg'};
  const family = Object.assign(SUM('tcg', '2026.10 TCG'), {
    over: 1, cards: [{code: 400, limit: 1}, {code: 401, limit: 1}],
    problems: [{code: 400, family: 400, copies: 3, limit: 1}], lists: LIST_ROWS,
  });
  open(db, deck, family, {401: {alias: 400}});
  db.act('db:problems', {dataset: {}});
  db.act('db:keep', {dataset: {code: '400'}});
  const first = last(sent, 'deck_keep');
  assert.deepEqual({code: first.code, keep: first.keep, expect_rev: first.expect_rev},
    {code: 400, keep: 1, expect_rev: 7});
  // Keeping the earliest 400 leaves [400, 401]; the family is still over until the alt art goes too.
  db.onMessage(saved(first, {rev: 8, main: [400, 401], extra: [], side: [],
    banlist: Object.assign({}, family, {over: 1, cards: [{code: 400, limit: 1}, {code: 401, limit: 1}],
      problems: [{code: 400, family: 400, copies: 2, limit: 1}]})}));
  const second = last(sent, 'deck_keep');
  assert.ok(second, 'the second printed code follows');
  assert.deepEqual({code: second.code, keep: second.keep, expect_rev: second.expect_rev},
    {code: 401, keep: 0, expect_rev: 8});
  db.onMessage(saved(second, {rev: 9, main: [400], extra: [], side: [],
    banlist: Object.assign({}, family, {over: 0, problems: []})}));
  assert.deepEqual(db.edit().main, [400]);
  assert.equal(db.edit().rev, 9);
});

test('a stale keep keeps the local text and offers Reload or Save as copy', () => {
  const {db, sent} = feature();
  open(db);
  db.act('db:problems', {dataset: {}});
  db.act('db:keep', {dataset: {code: '200'}});
  const keep = last(sent, 'deck_keep');
  db.onMessage({t: 'error', req: keep.req, code: 'stale_deck', id: 'd1', rev: 9, state: 'draft',
    error: 'This deck changed elsewhere.'});
  assert.ok(db.edit().conflict, 'the editor keeps the user text and offers the conflict actions');
  assert.match(db.fullView(), /Save as copy/);
  assert.equal(db.sheetOpen(), false, 'the sheet leaves so the conflict banner is reachable');
});

test('a keep failure stays in the sheet and says what happened', () => {
  const {db, sent} = feature();
  open(db);
  db.act('db:problems', {dataset: {}});
  db.act('db:keep', {dataset: {code: '200'}});
  const keep = last(sent, 'deck_keep');
  db.onMessage({t: 'error', req: keep.req, error: 'keep_invalid: code must be a printed passcode'});
  assert.match(db.sheetHTML(), /keep_invalid: code must be a printed passcode/);
  assert.equal(db.edit().rev, 7, 'nothing changed');
});
