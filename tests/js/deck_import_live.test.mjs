// Live tournament import (third source beside paste and file): controller-level tests with manual
// replies, no server and no network. Covers search -> selected -> import -> open Draft, empty,
// provider error, changed list, superseded/cancelled/late frames, repeated click, Back, trimming
// and source persistence through deck_get.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = { search: '' };
globalThis.window = {};
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  createElement() { return { click() {}, remove() {}, style: {} }; },
  body: { appendChild() {} },
};

const { deckBuilder } = await import('../../web/features/deckbuilder/index.js');
const { liveImport } = await import('../../web/features/deckbuilder/liveimport.js');

const ROW = {
  id: 'ygoprodeck:1', name: 'Toon', event: 'Rende WCQ', event_date: '2026-11-01',
  placement: 'Winner', format: 'tcg', url: 'https://ygoprodeck.com/deck/toon-1',
  counts: { main: 40, extra: 15, side: 3 }, list_sha256: 'a'.repeat(64),
};
const LIST = {
  id: ROW.id, name: ROW.name, url: ROW.url, provider: 'YGOPRODeck', event: ROW.event,
  event_date: ROW.event_date, placement: ROW.placement, player: null, format: 'tcg',
  fetched_at: '2026-11-28T12:00:00Z', list_sha256: ROW.list_sha256,
  counts: { main: 40, extra: 15, side: 3 },
  sections: {
    main: { state: 'present', count: 40, cards: [[100, 3], [200, 37]] },
    extra: { state: 'present', count: 15, cards: [[300, 15]] },
    side: { state: 'present', count: 3, cards: [[400, 3]] },
  },
  names: { 100: 'Branded Fusion', 200: 'Ash Blossom & Joyous Spring', 300: 'Apollousa', 400: 'Evenly Matched' },
};
const SOURCE = {
  kind: 'live', provider: 'ygoprodeck', id: ROW.id, url: ROW.url, list_sha256: ROW.list_sha256,
  event: ROW.event, event_date: ROW.event_date, placement: ROW.placement, format: 'tcg',
  fetched_at: '2026-11-28T12:00:00Z',
};

function make() {
  const sent = [];
  const said = [];
  const db = deckBuilder({ send: (m) => sent.push(m), render() {}, say: (t) => said.push(t), mock: false });
  return { db, sent, said };
}
const all = (sent, t) => sent.filter((m) => m.t === t);
const last = (sent, t) => all(sent, t).at(-1);

function openSearch(db) {
  db.act('db:import');
  db.act('db:importlive');
}
function startSearch(db, sent, q) {
  db.input({ target: { dataset: { dbinput: 'liveq' }, value: q } });
  db.act('db:livesearch');
  return last(sent, 'deck_import_live_search');
}
function replyResults(db, req, results, extra = {}) {
  db.onMessage(Object.assign({ t: 'deck_import_live_results', req, provider: 'YGOPRODeck',
    fetched_at: '2026-11-28T12:00:00Z', matched: results.length, returned: results.length,
    complete: true, results }, extra));
}
function select(db, sent, id = ROW.id) {
  db.act('db:liveselect', { dataset: { id } });
  const show = last(sent, 'deck_import_live_show');
  assert.ok(show, 'deck_import_live_show was sent');
  return show;
}
function importSelected(db, sent, id = 'new-live-1') {
  db.act('db:liveimport');
  const imp = last(sent, 'deck_import_live');
  assert.ok(imp, 'deck_import_live was sent');
  db.onMessage({ t: 'deck_saved', req: imp.req, id, state: 'draft', rev: 1,
    updated: '2026-11-28T12:00:00', legal: { ok: true, problems: [] }, sources: [SOURCE] });
  return imp;
}

test('the live source is the third import row in both Ready and Drafts', () => {
  const { db } = make();
  openSearch(db);
  db.act('db:closesheet');
  db.act('db:seg', { dataset: { seg: 'drafts' } });
  db.act('db:import');
  assert.match(db.sheetHTML(), /Find a tournament deck/);
});

test('search trims the query, shows bounded rows with source/event/date/placement', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, '  Toon   table  ');
  assert.equal(req.q, 'Toon table');
  replyResults(db, req.req, [ROW], { matched: 4, returned: 1 });
  const html = db.sheetHTML();
  assert.match(html, /Toon/);
  assert.match(html, /Rende WCQ/);
  assert.match(html, /2026-11-01/);
  assert.match(html, /Winner/);
  assert.match(html, /YGOPRODeck/);
  assert.match(html, /1 of 4 matches/);
});

test('empty results say so and stay usable', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Nothing');
  replyResults(db, req.req, []);
  assert.match(db.sheetHTML(), /No tournament decks matched/);
  assert.match(db.sheetHTML(), /Find a tournament deck/);
});

test('a provider error names the action and never falls back', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Toon');
  db.onMessage({ t: 'error', req: req.req, error: 'the live provider could not finish the search: offline; try again' });
  assert.match(db.sheetHTML(), /offline; try again/);
  assert.doesNotMatch(db.sheetHTML(), /Toon · Rende/);
});

test('search -> selected list -> import -> open the new Draft', () => {
  const { db, sent, said } = make();
  openSearch(db);
  const searchReq = startSearch(db, sent, 'Toon');
  replyResults(db, searchReq.req, [ROW]);
  const show = select(db, sent);
  assert.equal(show.id, ROW.id);
  db.onMessage({ t: 'deck_import_live_list', req: show.req, list: LIST });
  const selected = db.sheetHTML();
  assert.match(selected, /Main 40 · Extra 15 · Side 3/);
  assert.match(selected, /Rende WCQ/);
  assert.match(selected, /ygoprodeck\.com\/deck\/toon-1/);
  assert.match(selected, /Branded Fusion/);

  const imp = importSelected(db, sent);
  assert.equal(imp.id, ROW.id);
  assert.equal(imp.list_sha256, ROW.list_sha256);
  assert.ok(imp.op, 'an idempotency id is sent');
  assert.equal(db.sheetOpen(), false);
  const get = last(sent, 'deck_get');
  assert.equal(get.id, 'new-live-1');

  db.onMessage({ t: 'user_deck', req: get.req,
    deck: { id: 'new-live-1', name: 'Toon', main: [100], extra: [], side: [], cover: 100,
      state: 'draft', rev: 1, sources: [SOURCE] },
    legal: { ok: true, problems: [] }, unknown: [] });
  assert.equal(db.edit().state, 'draft');
  assert.deepEqual(db.edit().sources, [SOURCE]);
  assert.match(said.join(' '), /Imported Toon as a draft/);
  assert.match(db.panelHTML(), /aria-selected="true" class="sel" data-act="db:seg" data-seg="drafts"/);
});

test('a repeated import click sends one request', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Toon');
  replyResults(db, req.req, [ROW]);
  select(db, sent);
  db.onMessage({ t: 'deck_import_live_list', req: last(sent, 'deck_import_live_show').req, list: LIST });
  db.act('db:liveimport');
  const first = all(sent, 'deck_import_live').length;
  db.act('db:liveimport');
  assert.equal(first, 1);
  assert.equal(all(sent, 'deck_import_live').length, 1, 'the second click is ignored while importing');
  assert.match(db.sheetHTML(), /Importing…/);
});

test('a list that changed upstream asks for a new search and imports nothing', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Toon');
  replyResults(db, req.req, [ROW]);
  select(db, sent);
  db.onMessage({ t: 'deck_import_live_list', req: last(sent, 'deck_import_live_show').req, list: LIST });
  db.act('db:liveimport');
  const imp = last(sent, 'deck_import_live');
  db.onMessage({ t: 'error', req: imp.req, code: 'live_list_changed',
    error: 'the live list changed upstream: search again and pick the current list' });
  assert.match(db.sheetHTML(), /changed upstream/);
  assert.equal(db.sheetOpen(), true);
  assert.equal(db.edit(), null);
  assert.equal(db.sheetHTML().includes('Import as draft'), false);
});

test('a superseded search reply is ignored, and the current one wins', () => {
  const { db, sent } = make();
  openSearch(db);
  const first = startSearch(db, sent, 'Toon');
  const second = startSearch(db, sent, 'Branded');
  assert.notEqual(first.req, second.req);
  replyResults(db, first.req, [ROW]);
  assert.doesNotMatch(db.sheetHTML(), /Rende WCQ/);
  replyResults(db, second.req, [{ ...ROW, id: 'ygoprodeck:2', name: 'Branded', event: 'Bordeaux WCQ' }]);
  assert.match(db.sheetHTML(), /Bordeaux WCQ/);
});

test('Stop cancels a search and a late reply is ignored', () => {
  const { db, sent } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Toon');
  db.act('db:livestop');
  assert.match(db.sheetHTML(), /Search stopped/);
  replyResults(db, req.req, [ROW]);
  assert.doesNotMatch(db.sheetHTML(), /Rende WCQ/);
  assert.equal(db.sheetOpen(), true);
});

test('an unrelated frame is left to the deck builder', () => {
  const { db } = make();
  openSearch(db);
  assert.equal(db.onMessage({ t: 'deck_import_live_results', req: 'db:other:1', results: [ROW] }), true);
  assert.doesNotMatch(db.sheetHTML(), /Rende WCQ/);
});

test('Back returns to the import options, where paste and file still are', () => {
  const { db } = make();
  openSearch(db);
  db.act('db:liveback');
  const html = db.sheetHTML();
  assert.match(html, /Paste a list/);
  assert.match(html, /Open a file/);
  assert.match(html, /Find a tournament deck/);
});

test('an import in flight cannot be closed by the sheet chrome', () => {
  const { db, sent, said } = make();
  openSearch(db);
  const req = startSearch(db, sent, 'Toon');
  replyResults(db, req.req, [ROW]);
  select(db, sent);
  db.onMessage({ t: 'deck_import_live_list', req: last(sent, 'deck_import_live_show').req, list: LIST });
  db.act('db:liveimport');
  db.act('db:closesheet');
  assert.equal(db.sheetOpen(), true);
  assert.match(said.join(' '), /import is still running/);
});

test('the mocked backend runs search -> import -> reopen with the source', async () => {
  const mock = JSON.parse(readFileSync('web/mock/deckbuilder.json', 'utf8'));
  globalThis.fetch = async () => ({ok: true, json: async () => mock});
  const sent = [];
  const db = deckBuilder({
    send: (m) => sent.push(m), render() {}, say() {}, mock: true,
  });
  await new Promise((r) => setTimeout(r, 10));
  db.act('db:import');
  db.act('db:importlive');
  db.input({ target: { dataset: { dbinput: 'liveq' }, value: ' Ryzeal ' } });
  db.act('db:livesearch');
  await new Promise((r) => setTimeout(r, 60));
  assert.match(db.sheetHTML(), /Ryzeal test/);
  assert.match(db.sheetHTML(), /Test Event/);
  db.act('db:liveselect', { dataset: { id: 'ygoprodeck:2' } });
  await new Promise((r) => setTimeout(r, 60));
  assert.match(db.sheetHTML(), /Main 36/);
  db.act('db:liveimport');
  await new Promise((r) => setTimeout(r, 120));
  assert.equal(db.sheetOpen(), false);
  assert.ok(db.edit(), 'the imported record opened');
  assert.equal(db.edit().state, 'draft');
  assert.equal(db.edit().sources.length, 1);
  assert.equal(db.edit().sources[0].id, 'ygoprodeck:2');
  assert.equal(db.edit().sources[0].list_sha256.length, 64);
});

test('the live search times out with an action and ignores the late result', async () => {
  const sent = [];
  let sheet = null;
  const live = liveImport({ timeoutMs: 5 });
  live.open({
    openSheet(s) { sheet = s; },
    close() { sheet = null; },
    render() {},
    send(m) { sent.push(m); },
    say() {},
    openImported() { throw new Error('nothing should be imported'); },
  });
  live.input({ target: { dataset: { dbinput: 'liveq' }, value: 'Toon' } });
  live.act('db:livesearch');
  const req = sent.at(-1).req;
  await new Promise((r) => setTimeout(r, 25));
  assert.match(live.sheetHTML(sheet), /took too long/);
  live.onMessage({ t: 'deck_import_live_results', req, provider: 'YGOPRODeck', results: [ROW] });
  assert.doesNotMatch(live.sheetHTML(sheet), /Rende WCQ/);
});
