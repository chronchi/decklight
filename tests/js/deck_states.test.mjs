// Shared Draft/Ready deck library: the matcher, the segment and query behaviour, the edit/autosave revision
// contract and the import path (plan "Shared Draft and Ready decks", review B B5/M3-M5/M9). The feature is driven
// through its own API and message handler; no DOM and no server.
import test from 'node:test';
import assert from 'node:assert/strict';

// render/card.js reads location.search at import time; the feature only needs these browser globals to construct.
globalThis.location = { search: '' };
globalThis.window = {};
globalThis.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelector() { return null; },
  createElement() { return { click() {}, remove() {}, style: {} }; },
  body: { appendChild() {} },
};

const { matchDeck, deckState, groupCodes, filterDecks } = await import('../../web/render/decks.js');
const { deckBuilder } = await import('../../web/features/deckbuilder/index.js');

const NAMES = {
  100: 'Branded Fusion',
  200: 'Ash Blossom & Joyous Spring',
  300: 'Apollousa, Bow of the Goddess',
  400: 'Evenly Matched',
  500: 'Called by the Grave',
};

const READY = {
  id: 'ready-1', name: 'Branded', state: 'ready', rev: 4,
  counts: { main: 5, extra: 1, side: 2 },
  sections: { main: [[100, 3], [200, 2]], extra: [[300, 1]], side: [[400, 2]] },
};
const DRAFT = {
  id: 'draft-1', name: 'Toon draft', state: 'draft', rev: 2,
  counts: { main: 2, extra: 0, side: 1 },
  sections: { main: [[500, 2]], extra: [], side: [[200, 1]] },
};
const LEGACY = { id: 'legacy-1', name: 'Old list', counts: { main: 1, extra: 0, side: 0 },
  sections: { main: [[500, 1]], extra: [], side: [] } };

function make() {
  const sent = [];
  const said = [];
  const db = deckBuilder({ send: (m) => sent.push(m), render() {}, say: (t) => said.push(t), mock: false });
  return { db, sent, said };
}
const last = (sent, t) => [...sent].reverse().find((m) => m.t === t);
const all = (sent, t) => sent.filter((m) => m.t === t);

function load(db, sent, deck, legal = { ok: true, problems: [] }) {
  db.act('db:open', { dataset: { id: deck.id } });
  const req = last(sent, 'deck_get').req;
  db.onMessage({ t: 'user_deck', req, deck, legal, unknown: [] });
  for (const code of new Set([...deck.main, ...deck.extra, ...deck.side])) {
    db.onMessage({ t: 'card', code, name: NAMES[code] || 'Card ' + code, kind: 'monster', alias: 0 });
  }
  return req;
}
function pick(db, code, sec = 'main') {
  db.act('db:pick', { dataset: { sec, code: String(code) } });
}
function ackSave(db, sent, rev, state = 'draft') {
  const saves = all(sent, 'deck_save');
  const m = saves[saves.length - 1];
  db.onMessage({ t: 'deck_saved', req: m.req, id: 'ready-1', state, rev, updated: '2026-11-28T00:00:00',
    legal: { ok: true, problems: [] } });
  return m;
}

// ---- one matcher: deck name, each section, empty query, no match ----

test('matches a deck by name', () => {
  const m = matchDeck(READY, NAMES, 'brand');
  assert.equal(m.ok, true);
  assert.equal(m.by, 'name');
});

test('matches a Main Deck card and names its section and count', () => {
  const m = matchDeck(READY, NAMES, 'ash blossom');
  assert.deepEqual({ ok: m.ok, by: m.by, section: m.section, name: m.name, n: m.n },
    { ok: true, by: 'card', section: 'Main', name: NAMES[200], n: 2 });
});

test('matches an Extra Deck card and names its section and count', () => {
  const m = matchDeck(READY, NAMES, 'apollousa');
  assert.deepEqual({ ok: m.ok, section: m.section, n: m.n }, { ok: true, section: 'Extra', n: 1 });
});

test('matches a Side Deck card and names its section and count', () => {
  const m = matchDeck(READY, NAMES, 'evenly');
  assert.deepEqual({ ok: m.ok, section: m.section, n: m.n }, { ok: true, section: 'Side', n: 2 });
});

test('the first card match wins in Main, Extra, Side order', () => {
  const both = { name: 'Both', sections: { main: [], extra: [[200, 1]], side: [[200, 3]] } };
  assert.deepEqual({ section: matchDeck(both, NAMES, 'ash').section, n: matchDeck(both, NAMES, 'ash').n },
    { section: 'Extra', n: 1 });
});

test('an empty query matches every deck; an absent card matches none', () => {
  assert.equal(matchDeck(READY, NAMES, '  ').ok, true);
  assert.equal(matchDeck(READY, NAMES, 'Bystial').ok, false);
});

test('a missing/unknown state is Ready; an import fallback stays Draft', () => {
  assert.equal(deckState(LEGACY), 'ready');
  assert.equal(deckState({ state: 'draft' }), 'draft');
  assert.equal(deckState(LEGACY, 'draft'), 'draft');
  assert.equal(deckState({ state: 'weird' }), 'ready');
});

test('groupCodes gives first-appearance order and copy counts', () => {
  assert.deepEqual(groupCodes([2, 1, 2, 3, 1]), [[2, 2], [1, 2], [3, 1]]);
});

// ---- the lobby picker uses the same matcher ----

test('the lobby picker finds a Side Deck card and names the section', () => {
  const decks = [{ id: 'u1', name: 'Mine', group: 'saved', legal: true }];
  const index = {
    names: NAMES,
    decks: { u1: { main: [[100, 3]], extra: [], side: [[400, 2]], arch: '', about: '', mech: [], year: 2026,
      origin: 'Built in Decks', sig: [], counts: [3, 0, 2] } },
  };
  const rows = filterDecks(decks, index, { q: 'evenly', f: {}, sort: 'name', src: 'yours' });
  assert.equal(rows.length, 1);
  assert.deepEqual({ hit: rows[0].hit, n: rows[0].n, section: rows[0].section },
    { hit: 'Evenly Matched', n: 2, section: 'Side' });
});

// ---- Ready | Drafts, preserved query, legacy default ----

test('Ready is selected by default; one floating New deck opens the Add a deck sheet with New deck first', () => {
  const { db } = make();
  let html = db.panelHTML();
  assert.match(html, /aria-selected="true" class="sel" data-act="db:seg" data-seg="ready"/);
  assert.equal(html.match(/class="dbfab" data-act="db:add"/g).length, 1);
  assert.doesNotMatch(html, /class="bigbtn" data-act="db:(new|import)"/);
  assert.ok(html.indexOf('dbsearch') < html.indexOf('dblibseg'), 'search sits above Ready | Drafts');
  db.act('db:add', { dataset: {} });
  html = db.sheetHTML();
  assert.match(html, /Add a deck/);
  assert.ok(html.indexOf('data-act="db:new"') < html.indexOf('data-act="db:importpaste"'), 'New deck is the first row');
  db.act('db:new', { dataset: {} });
  assert.doesNotMatch(db.sheetHTML() || '', /Add a deck/);
});

test('the segment filters by state, legacy decks are Ready, and the query survives the switch', () => {
  const { db, sent } = make();
  db.enter();
  const req = last(sent, 'deck_list').req;
  db.onMessage({ t: 'user_decks', req, names: NAMES, decks: [READY, DRAFT, LEGACY] });

  let html = db.panelHTML();
  assert.match(html, /Ready <span class="dbn2">2<\/span>/);
  assert.match(html, /Drafts <span class="dbn2">1<\/span>/);
  assert.match(html, /Old list/);          // no state in the frame: listed under Ready
  assert.doesNotMatch(html, /Toon draft/);

  db.input({ target: { dataset: { dbinput: 'libq' }, value: 'ash' } });
  html = db.panelHTML();
  assert.match(html, /value="ash"/);
  assert.match(html, /Branded/);           // Main card hit
  assert.match(html, /Has Ash Blossom &amp; Joyous Spring ×2 · Main/);
  assert.doesNotMatch(html, /Old list/);   // no card/name match

  db.act('db:seg', { dataset: { seg: 'drafts' } });
  html = db.panelHTML();
  assert.match(html, /aria-selected="true" class="sel" data-act="db:seg" data-seg="drafts"/);
  assert.match(html, /value="ash"/);       // the one in-memory query is kept
  assert.match(html, /Toon draft/);        // its Side card matches
  assert.match(html, /Has Ash Blossom &amp; Joyous Spring ×1 · Side/);
  assert.doesNotMatch(html, /Branded/);
});

test('an empty result keeps the query and shows the empty state, no request', () => {
  const { db, sent } = make();
  db.enter();
  db.onMessage({ t: 'user_decks', req: last(sent, 'deck_list').req, names: NAMES, decks: [READY] });
  const before = sent.length;
  db.input({ target: { dataset: { dbinput: 'libq' }, value: 'Bystial' } });
  const html = db.panelHTML();
  assert.match(html, /No decks match “Bystial”/);
  assert.match(html, /value="Bystial"/);
  assert.equal(sent.length, before);       // pure in-memory filter
});

test('enter() does not flip the segment or drop the query', () => {
  const { db, sent } = make();
  db.act('db:seg', { dataset: { seg: 'drafts' } });
  db.input({ target: { dataset: { dbinput: 'libq' }, value: 'toon' } });
  db.enter();
  const html = db.panelHTML();
  assert.match(html, /aria-selected="true" class="sel" data-act="db:seg" data-seg="drafts"/);
  assert.match(html, /value="toon"/);
});

// ---- autosave: one request in flight, newest acknowledged rev ----

test('autosaves are serialized and each carries the newest acknowledged rev', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 5, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');

  assert.equal(db.flush(), true);
  let saves = all(sent, 'deck_save');
  assert.equal(saves.length, 1);
  assert.equal(saves[0].id, 'ready-1');
  assert.equal(saves[0].expect_rev, 5);

  db.act('db:plus');                 // edited again while the first save is in flight
  assert.equal(db.flush(), false);   // nothing second goes out under the same revision
  assert.equal(all(sent, 'deck_save').length, 1);

  ackSave(db, sent, 6, 'draft');
  saves = all(sent, 'deck_save');
  assert.equal(saves.length, 2);
  assert.equal(saves[1].expect_rev, 6);
  assert.equal(db.edit().rev, 6);

  ackSave(db, sent, 7, 'draft');
  assert.equal(db.edit().rev, 7);
  assert.equal(all(sent, 'deck_save').length, 2);   // no more local edits: nothing else is sent
});

test('a new deck is created without an id or revision and opens as a Draft', () => {
  const { db, sent } = make();
  db.act('db:new');
  assert.equal(db.edit().state, 'draft');
  db.act('db:menu');
  assert.doesNotMatch(db.sheetHTML(), /Mark Ready/);   // no saved record yet
  db.act('db:closesheet');
  db.flush();
  const save = last(sent, 'deck_save');
  assert.equal(save.id, undefined);
  assert.equal(save.expect_rev, undefined);
  db.onMessage({ t: 'deck_saved', req: save.req, id: 'new-2', state: 'draft', rev: 1,
    updated: '2026-11-28T00:00:00', legal: { ok: true, problems: [] } });
  assert.equal(db.edit().id, 'new-2');
  assert.equal(db.edit().state, 'draft');
  assert.match(db.panelHTML(), /aria-selected="true" class="sel" data-act="db:seg" data-seg="drafts"/);  // the list shows it after closing
});

// ---- Mark Ready and delete wait for outstanding writes ----

test('Mark Ready flushes the edit, then sends deck_state with the acknowledged rev', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 3, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');
  db.act('db:ready');
  assert.equal(all(sent, 'deck_state').length, 0);   // the unsaved list goes first
  assert.equal(last(sent, 'deck_save').expect_rev, 3);

  ackSave(db, sent, 4, 'draft');
  const st = last(sent, 'deck_state');
  assert.deepEqual({ id: st.id, state: st.state, expect_rev: st.expect_rev },
    { id: 'ready-1', state: 'ready', expect_rev: 4 });

  db.act('db:ready');                                // no duplicate while it is in flight
  assert.equal(all(sent, 'deck_state').length, 1);
  db.onMessage({ t: 'deck_saved', req: st.req, id: 'ready-1', state: 'ready', rev: 5,
    updated: '2026-11-28T00:00:00', legal: { ok: true, problems: [] } });
  assert.equal(db.edit().state, 'ready');
  db.act('db:ready');                                // already Ready: no request
  assert.equal(all(sent, 'deck_state').length, 1);
});

test('a clean Draft marks Ready immediately; a Ready deck never asks again', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 2, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  db.act('db:ready');
  assert.equal(last(sent, 'deck_state').expect_rev, 2);
  assert.equal(db.flush(), false);                   // Ready is not a save

  const second = make();
  load(second.db, second.sent, { id: 'ready-2', name: 'Ready deck', state: 'ready', rev: 9, main: [200],
    extra: [], side: [], counts: { main: 1, extra: 0, side: 0 } });
  second.db.act('db:ready');
  assert.equal(all(second.sent, 'deck_state').length, 0);
});

test('a server Ready refusal is shown and the state is unchanged', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 2, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  db.act('db:ready');
  const st = last(sent, 'deck_state');
  db.onMessage({ t: 'error', req: st.req, code: 'deck_not_ready', problems: ['Main 1/40 · 39 more'],
    error: 'Mark Ready refused' });
  assert.equal(db.edit().state, 'draft');
  assert.match(db.fullView(), /Mark Ready refused: Main 1\/40/);
});

test('a deck that vanished while opening leaves the editor with the error', () => {
  const { db, sent } = make();
  db.act('db:open', { dataset: { id: 'gone' } });
  const req = last(sent, 'deck_get').req;
  db.onMessage({ t: 'error', req, error: 'unknown deck gone' });
  assert.equal(db.editing(), false);
  assert.equal(last(sent, 'deck_list') !== undefined, true);
});

test('a deck_list error is shown in place of the list, with a reload', () => {
  const { db, sent } = make();
  db.enter();
  db.onMessage({ t: 'error', req: last(sent, 'deck_list').req, error: 'index.json is damaged' });
  assert.match(db.panelHTML(), /index\.json is damaged/);
  assert.match(db.panelHTML(), /data-act="db:reloadlist"/);
});

test('delete waits for the pending save and uses its acknowledged rev', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'ready', rev: 2, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');
  db.act('db:delete');
  assert.equal(all(sent, 'deck_delete').length, 0);
  ackSave(db, sent, 3, 'ready');
  const del = last(sent, 'deck_delete');
  assert.deepEqual({ id: del.id, expect_rev: del.expect_rev }, { id: 'ready-1', expect_rev: 3 });
});

// ---- stale edit: text kept, nothing reloaded or overwritten ----

test('a stale save keeps the local list, shows the conflict and stops autosave', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 1, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');
  const before = db.edit().main.length;
  db.flush();
  const save = last(sent, 'deck_save');
  const gets = all(sent, 'deck_get').length;

  db.onMessage({ t: 'error', req: save.req, code: 'stale_deck', id: 'ready-1', state: 'draft', rev: 2,
    error: 'This deck changed elsewhere. Reload to see the latest, or save your version as a copy.' });

  assert.equal(db.edit().main.length, before);       // the user's text is untouched
  assert.equal(db.edit().rev, 1);                    // no silent adoption of the new revision
  assert.ok(db.edit().conflict);
  assert.equal(all(sent, 'deck_get').length, gets);  // no silent reload
  assert.equal(db.flush(), false);                   // autosave stays halted
  assert.equal(all(sent, 'deck_save').length, 1);

  const html = db.fullView();
  assert.match(html, /changed elsewhere/);
  assert.match(html, /data-act="db:reload"/);
  assert.match(html, /data-act="db:savecopy"/);

  db.act('db:close');                                // leaving would drop the text: the editor stays
  assert.equal(db.editing(), true);

  db.act('db:savecopy');
  assert.equal(db.edit().id, null);
  assert.equal(db.edit().state, 'draft');
  db.flush();
  const copy = last(sent, 'deck_save');
  assert.equal(copy.id, undefined);
  assert.equal(copy.main.length, before);
});

test('an empty segment says what is there and offers the other segment', () => {
  const { db, sent } = make();
  db.enter();
  db.onMessage({ t: 'user_decks', req: last(sent, 'deck_list').req, names: NAMES, decks: [DRAFT] });
  let html = db.panelHTML();
  assert.match(html, /No ready decks yet\. 1 draft\./);
  assert.match(html, /data-act="db:seg" data-seg="drafts">Show drafts/);

  const other = make();
  other.db.enter();
  other.db.onMessage({ t: 'user_decks', req: last(other.sent, 'deck_list').req, names: NAMES, decks: [READY] });
  other.db.act('db:seg', { dataset: { seg: 'drafts' } });
  html = other.db.panelHTML();
  assert.match(html, /No drafts yet\. New decks and imports start here\./);
  assert.match(html, /data-act="db:seg" data-seg="ready">Show ready decks/);
});

test('a save from another writer keeps the local text and shows the conflict', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 1, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');
  const before = db.edit().main.length;
  db.onMessage({ t: 'deck_saved', req: 'db:save:999', id: 'ready-1', state: 'draft', rev: 7,
    updated: '2026-11-28T00:00:00', legal: { ok: true, problems: [] } });
  assert.equal(db.edit().main.length, before);
  assert.ok(db.edit().conflict);
  assert.equal(db.edit().rev, 1);
  assert.match(db.fullView(), /changed elsewhere/);
});

test('Reload fetches the current record on purpose', () => {
  const { db, sent } = make();
  load(db, sent, { id: 'ready-1', name: 'Branded', state: 'draft', rev: 1, main: [200], extra: [], side: [],
    counts: { main: 1, extra: 0, side: 0 } });
  pick(db, 200);
  db.act('db:plus');
  db.flush();
  db.onMessage({ t: 'error', req: last(sent, 'deck_save').req, code: 'stale_deck', id: 'ready-1',
    state: 'draft', rev: 2, error: 'This deck changed elsewhere.' });
  const gets = all(sent, 'deck_get').length;
  db.act('db:reload');
  assert.equal(all(sent, 'deck_get').length, gets + 1);
  assert.equal(last(sent, 'deck_get').id, 'ready-1');
});

// ---- imports: paste and file both open their new Draft ----

function importedAck(db, sent, text, id) {
  db.act('db:import');
  db.act('db:importpaste');
  db.input({ target: { dataset: { dbinput: 'imptext' }, value: text } });
  db.act('db:doimport');
  const imp = last(sent, 'deck_import');
  assert.ok(imp, 'deck_import was sent');
  db.onMessage({ t: 'deck_saved', req: imp.req, id, state: 'draft', rev: 1,
    updated: '2026-11-28T00:00:00', legal: { ok: true, problems: [] }, unknown: [], unknown_lines: [] });
  return imp;
}

test('pasting a list keeps the existing request and opens the new Draft record', () => {
  const { db, sent } = make();
  importedAck(db, sent, '#main\n200\n#extra\n!side\n', 'new-1');
  const get = last(sent, 'deck_get');
  assert.equal(get.id, 'new-1');
  assert.equal(db.sheetOpen(), false);
  assert.equal(db.edit().state, 'draft');
  assert.match(db.panelHTML(), /aria-selected="true" class="sel" data-act="db:seg" data-seg="drafts"/);
});

test('a chosen file fills the paste view and imports as a Draft', async () => {
  const { db, sent } = make();
  db.act('db:import');
  db.input({ type: 'change', target: { dataset: { dbinput: 'file' },
    files: [{ name: 'toon.ydk', text: () => Promise.resolve('#main\n300\n#extra\n!side\n') }] } });
  await new Promise((r) => setTimeout(r, 0));
  db.act('db:doimport');
  const imp = last(sent, 'deck_import');
  assert.ok(imp);
  assert.match(imp.ydk, /^#main\n300/);
  db.onMessage({ t: 'deck_saved', req: imp.req, id: 'new-3', state: 'draft', rev: 1,
    updated: '2026-11-28T00:00:00', legal: { ok: true, problems: [] }, unknown: [] });
  assert.equal(last(sent, 'deck_get').id, 'new-3');
  assert.equal(db.edit().state, 'draft');
});

test('the live tournament row is offered by default and can be replaced', () => {
  const { db } = make();
  db.act('db:import');
  assert.match(db.sheetHTML(), /Find a tournament deck/);
  let seen = null;
  db.setLiveImport({ open(context) { seen = context; } });
  assert.match(db.sheetHTML(), /Find a tournament deck/);
  db.act('db:importlive');
  assert.ok(seen);
  assert.equal(typeof seen.openSheet, 'function');
  assert.equal(typeof seen.openImported, 'function');
  assert.equal(typeof seen.send, 'function');
  db.setLiveImport(null);
  assert.match(db.sheetHTML(), /Find a tournament deck/);
});
