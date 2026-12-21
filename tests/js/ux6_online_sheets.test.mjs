// UX six F1 (docs/briefs/ux6-contract.md): the Online screen's rendering rules — started rooms, size before list,
// each rule fact once, one deck-builder label, error titles by frame class, partial lists, no picker counts.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};

const {onlineFeature} = await import('../../web/features/online/index.js');
const src = (rel) => readFileSync(new URL('../../web/' + rel, import.meta.url), 'utf8');

const SERVERS = [
  {id: 'eu', name: 'EU Central · Casual', kind: 'edopro', custom: false, address: 'eu.example.org', duelport: 7911},
];
const DECKS = [{id: 'user:branded', name: 'Branded', rev: 6, user: true, counts: {main: 30, extra: 7, side: 3},
  meta: {counts: [30, 7, 3]}}];
const tcg = {status: 'known', id: 'tcg', name: '2026.10 TCG', hash: 0x11223344, whitelist: false};
const over = {status: 'over', over: 3, absent: 0, forbidden: 0, problems: [
  {code: 89023486, family: 89023486, copies: 3, limit: 0},
]};

function feature() {
  const sent = [];
  const f = onlineFeature({send: (m) => sent.push(m), render() {}, mock: false,
    decks: () => DECKS, deckPick: () => 'user:branded', cardName: (c) => 'Card ' + c});
  blank(f);
  return {f, sent};
}
function blank(f) {
  f.enter();
  f.onMessage({type: 'online_servers', servers: SERVERS});
}
const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});

const STARTED = {
  id: 1, host: 'Haru', players: ['Haru'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'none', state: 'started',
  list: tcg, fit: over, size: {status: 'ok', reason: null},
  join: {kind: 'refused', why: {msg: 'online.why.started', args: {}}},
  rules: [{msg: 'online.rule.mr5'}, {msg: 'online.rule.best_of', args: {n: 3}}, {text: '8000 LP'}],
  banlist: {known: true, name: '2026.10 TCG'},
};
const UNKNOWN = {
  id: 2, host: 'Aoi', players: ['Aoi'], notes: '', best_of: 1, master_rule: 'mr5', seat: 'open', state: 'unknown',
  list: tcg, fit: over, join: {kind: 'refused', why: {text: 'Tag duels are not supported yet'}},
  rules: [{msg: 'online.rule.mr5'}], banlist: {known: true, name: '2026.10 TCG'},
};
const SIZED = {
  id: 3, host: 'Kaito', players: ['Kaito'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'open', state: 'waiting',
  list: tcg, size: {status: 'failed', reason: {section: 'main', count: 30, min: 40, max: 60}},
  fit: over, banlist: {known: true, name: '2026.10 TCG'},
  join: {kind: 'refused', why: {msg: 'online.why.deck_size', args: {section: 'Main Deck', current: 30, min: 40, max: 60}}},
  rules: [{msg: 'online.rule.mr5'}, {msg: 'online.rule.best_of', args: {n: 3}}, {msg: 'online.rule.pool.tcg'},
    {msg: 'online.rule.normal'}],
};

function load(f, rooms, extra = {}) {
  f.onMessage(Object.assign({type: 'online_rooms', server: 'eu', req: 1, fetched_at_ms: 1765568520000,
    deck: {id: 'user:branded'}, total: rooms.length, unreadable: 0, error: null, error_kind: null, rooms}, extra));
}

test('a started room is "In duel" only: no Why, no fit line; an unknown state says so', () => {
  const {f} = feature();
  load(f, [STARTED, UNKNOWN]);
  const h = f.panelHTML();
  assert.match(h, /In duel/);
  assert.doesNotMatch(h, /This duel has already started/);
  assert.doesNotMatch(h, /data-act="online:why"/, 'no Why control on a started room');
  assert.doesNotMatch(h, /over the limit here/, 'a started room draws no fit line');
  assert.match(h, /State unknown/);
  assert.doesNotMatch(h, /Tag duels are not supported yet/);
  assert.equal((h.match(/over the limit here/g) || []).length, 0, 'an unknown state draws no fit line either');
});

test('the Why sheet shows the size violation before the banlist line', () => {
  const {f} = feature();
  load(f, [SIZED]);
  f.act('online:why', el({'data-room': '3'}));
  const h = f.panelHTML();
  const size = 'Main Deck has 30 cards; this room allows 40-60';
  const list = '3 cards are over the limit of TCG 2026.10';
  assert.ok(h.includes(size), 'the size sentence is drawn');
  assert.ok(h.includes(list), 'the banlist sentence is drawn');
  assert.ok(h.indexOf(size) < h.indexOf(list), 'size comes before the list line (join.rs order)');
  assert.match(h, /Your deck/);
  assert.match(h, /Branded/);
  assert.match(h, /data-act="online:fixdeck"/);
  assert.match(h, /data-act="online:usedeck"/);
});

test('each rule fact appears once: the table and one line for the rest', () => {
  const {f} = feature();
  load(f, [SIZED]);
  f.act('online:why', el({'data-room': '3'}));
  const page = f.panelHTML();
  const h = page.slice(page.indexOf('data-close="online:closewhy"'));
  const count = (re) => (h.match(re) || []).length;
  assert.equal(count(/<dd>Master Rule 5<\/dd>/g), 1, 'the master rule is in the table only');
  assert.equal(count(/<dd>Best of 3<\/dd>/g), 1, 'the match length is in the table only');
  assert.equal(count(/<dd>TCG 2026\.10<\/dd>/g), 1, 'the list name is in the table only');
  assert.equal(count(/TCG cards/g), 1, 'the card pool is a fact, once');
});

test('the list label is the deck builder label everywhere, raw header order included', () => {
  const {f} = feature();
  load(f, [SIZED]);
  const list = f.panelHTML();
  assert.match(list, /TCG 2026\.10/);
  assert.doesNotMatch(list, /2026\.10 TCG/, 'the raw header order never reaches the screen');
  f.act('online:why', el({'data-room': '3'}));
  assert.doesNotMatch(f.panelHTML(), /2026\.10 TCG/);
});

test('the error title follows the frame class, never the message', () => {
  const {f} = feature();
  const title = (error, error_kind) => {
    load(f, [], {error, error_kind, fetched_at_ms: 0});
    return f.panelHTML();
  };
  assert.match(title({msg: 'online.err.timeout'}, 'timeout'), /EU Central · Casual did not answer/);
  assert.match(title({msg: 'online.err.network'}, 'connect'), /EU Central · Casual did not answer/);
  assert.match(title({msg: 'online.err.http', args: {status: 503}}, 'http'), /EU Central · Casual refused the request/);
  assert.match(title({msg: 'online.err.bad_json'}, 'bad_body'), /sent a room list this app can't read/);
  assert.match(title({msg: 'online.err.too_large'}, 'too_large'), /sent a room list this app can't read/);
  assert.match(title({msg: 'online.err.bad_json'}, 'all_unreadable'), /sent a room list this app can't read/);
  assert.match(title({msg: 'online.err.no_server'}, 'no_server'), /is not in the server list/);
  assert.match(title({msg: 'online.err.no_list'}, 'no_list'), /is not in the server list/);
  assert.match(title({msg: 'server.err.stale_deck'}, 'deck'), /Could not check your deck/);
});

test('a partial list counts the skipped rooms and is not an error', () => {
  const {f} = feature();
  load(f, [SIZED], {total: 1, unreadable: 4});
  const h = f.panelHTML();
  assert.doesNotMatch(h, /role="alert"/);
  assert.match(h, /4 rooms could not be read/);
  assert.match(h, /Kaito/);
});

test('the room meta line wraps on Online rows only (the shared LAN row keeps its one line)', () => {
  const css = src("features/online/online.css");
  assert.match(css, /\.olrows \.meta \{[^}]*white-space:\s*normal[^}]*text-overflow:\s*clip/,
    'Online rows wrap the rules line instead of cutting it');
  const shared = src("styles.css");
  assert.match(shared, /\.nearby \.meta \{[^}]*white-space:\s*nowrap/, 'the shared LAN row keeps its one line');
  const online = src("features/online/index.js");
  assert.match(online, /class="nearby olrows"/, 'the Online room list opts in');
  assert.doesNotMatch(online, /class="nearby"/, 'every Online row list opts in (servers included)');
});

test('the deck picker shows only the name, never the composition counts', () => {
  const {f} = feature();
  load(f, [SIZED]);
  let h = f.panelHTML();
  assert.match(h, /Branded/);
  assert.doesNotMatch(h, /30 · 7 · 3/);
  f.act('online:opendeck', el({}));
  h = f.panelHTML();
  assert.match(h, /Branded/);
  assert.doesNotMatch(h, /30 · 7 · 3/);
  assert.doesNotMatch(h, /<span class="sub">/);
});
