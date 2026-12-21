// Online rooms screen (Play > Multiplayer > Online): the list built from the contract reply, the server picker, the
// two filters, the password sheet, the real room_join, the custom-server sheet and the honest states (empty, filtered
// empty, did-not-answer). Pure feature: no DOM and no server; frames follow data/cache/briefs/or-contract.md.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {onlineFeature} = await import('../../web/features/online/index.js');

const SERVERS = [
  {id: 'eu', name: 'EU Central · Competitive', kind: 'edopro', custom: false, address: 'eu.projectignis.org', duelport: 7911},
  {id: 'us', name: 'US West · Casual', kind: 'edopro', custom: false, address: 'us.projectignis.org', duelport: 7911},
  {id: 'home', name: 'My server', kind: 'edopro', custom: true, address: '127.0.0.1', duelport: 7911},
];
const WHEN = new Date(2026, 11, 11, 10, 42).getTime();
const ROOMS = [
  {id: 1, host: 'Kaito', players: ['Kaito'], notes: 'Casual Bo3, any deck', best_of: 3, needpass: false, state: 'waiting',
    rules: [{text: 'MR5'}, {text: 'TCG'}, {text: '8000 LP'}], join: {kind: 'joinable', why: null}, banlist: null},
  {id: 2, host: 'Mirei', players: ['Mirei'], notes: '', best_of: 1, needpass: false, state: 'waiting',
    rules: [{text: 'MR5'}], join: {kind: 'after_join', why: null}, banlist: null},
  {id: 3, host: 'Ren', players: ['Ren'], notes: '', best_of: 3, needpass: true, state: 'waiting',
    rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null},
  {id: 4, host: 'Haru vs Yuki', players: ['Haru', 'Yuki'], notes: '', best_of: 3, needpass: false, state: 'started',
    rules: [{text: 'MR5'}], join: {kind: 'refused', why: {msg: 'online.why.started', args: {}}}, banlist: null},
  {id: 5, host: 'Sora', players: ['Sora'], notes: '', best_of: 3, needpass: false, state: 'waiting',
    rules: [{text: 'MR2'}], join: {kind: 'refused', why: {text: 'Uses a banlist this app does not have'}}, banlist: {known: false, name: null}},
  {id: 6, host: 'Aoi', players: ['Aoi'], notes: 'Tag duel', best_of: 1, needpass: false, state: 'unknown',
    rules: [{text: 'MR5'}], join: {kind: 'refused', why: {text: 'Tag duels are not supported yet'}}, banlist: null},
];
const DECK = {ydk: '#main\n89631139\n'};

function feature() {
  const sent = [];
  const f = onlineFeature({send: (m) => sent.push(m), render() {}, mock: false,
    deck: () => DECK, name: () => 'Tester'});
  return {f, sent};
}
const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});

/** The two replies a live socket would send: servers, then the selected server's rooms. */
function load(f, rooms = ROOMS, extra = {}) {
  f.enter();
  f.onMessage({type: 'online_servers', servers: SERVERS});
  f.onMessage({type: 'online_rooms', server: 'eu', fetched_at_ms: WHEN, total: rooms.length, error: null, rooms, ...extra});
}
const rowCount = (h) => (h.match(/role="listitem"/g) || []).length;

test('the list renders the six row states, titles = hosts, notes on their own line and rules from the reply', () => {
  const {f, sent} = feature();
  f.enter();
  assert.deepEqual(sent, [{t: 'online_servers'}], 'the picker asks for the server list first');
  f.onMessage({type: 'online_servers', servers: SERVERS});
  assert.deepEqual(sent[1], {t: 'online_rooms', server: 'eu', req: 1}, 'the first server is selected and listed');
  f.onMessage({type: 'online_rooms', server: 'eu', fetched_at_ms: WHEN, total: 6, error: null, rooms: ROOMS});

  const h = f.panelHTML();
  assert.equal(rowCount(h), 6);
  assert.match(h, /4 open · checked 10:42/);
  assert.match(h, /EU Central · Competitive/);
  assert.match(h, />6 rooms</);
  // Joinable, locked and checked-after-joining rows are join targets; the lock is decoration beside Join.
  assert.match(h, /data-act="online:join" data-room="1"/);
  assert.match(h, /data-act="online:join" data-room="2"/);
  assert.match(h, /data-act="online:join" data-room="3"/);
  assert.match(h, /aria-label="Join this password-locked room"/);
  // Started is "In duel" only (no Why, no fit line); refusals keep the server's own why.
  assert.match(h, /In duel/);
  assert.doesNotMatch(h, /This duel has already started/, 'a started room never draws join.why');
  assert.match(h, /Uses a banlist this app does not have/);
  // An unknown state says so and carries no Why action or fit line (contract: started rooms / states).
  assert.match(h, /State unknown/);
  assert.doesNotMatch(h, /Tag duels are not supported yet/, 'an unknown state does not draw join.why');
  assert.doesNotMatch(h, /data-act="online:join" data-room="4"/);
  assert.doesNotMatch(h, /data-act="online:join" data-room="5"/);
  assert.doesNotMatch(h, /data-act="online:why"/);
  // Notes are their own line; empty notes render nothing.
  assert.match(h, /class="why olnote">Casual Bo3, any deck</);
  assert.match(h, /class="why olnote">Tag duel</);
  assert.equal((h.match(/class="why olnote"/g) || []).length, 2);
  // Rules are the reply's words, joined after the match length.
  assert.match(h, /Bo3 · MR5 · TCG · 8000 LP/);
  assert.match(h, /Checked after joining/);
});

test('an unknown banlist is joinable and the note names the EDOPro list to update for', () => {
  const {f} = feature();
  load(f, [{id: 8, host: 'Naoki', players: ['Naoki'], notes: '', best_of: 1, needpass: false, state: 'waiting',
    rules: [{text: 'MR5'}], join: {kind: 'joinable', why: {msg: 'online.why.banlist_unknown', args: {list: '1a2b3c4d'}}},
    banlist: {known: false, name: null}}], {total: 1});
  const h = f.panelHTML();
  assert.match(h, /data-act="online:join" data-room="8"/);
  assert.match(h, /This room uses a banlist this app does not have yet \(EDOPro list 1a2b3c4d\)/);
  assert.match(h, /Update the app to check your deck against it/);
  assert.doesNotMatch(h, /No banlist/);
});

test('a known banlist is named from its own list name and hash 0 says "No banlist"', () => {
  const {f} = feature();
  load(f, [
    {id: 11, host: 'Rin', players: ['Rin'], notes: '', best_of: 1, needpass: false, state: 'waiting',
      rules: [{text: 'MR5'}, {text: 'OCG cards'}], join: {kind: 'joinable', why: null},
      banlist: {known: true, name: '2026.10 OCG', hash: 0x8b6aecda}},
    {id: 12, host: 'Jun', players: ['Jun'], notes: '', best_of: 1, needpass: false, state: 'waiting',
      rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null},
  ], {total: 2});
  const h = f.panelHTML();
  assert.match(h, /Bo1 · MR5 · OCG cards · OCG 2026\.10/, 'the deck builder label, date last');
  assert.match(h, /Bo1 · MR5 · No banlist/);
  assert.doesNotMatch(h, /does not have yet/);
});

test('the row shows the match length once when the reply carries both best_of and its rule word', () => {
  const {f} = feature();
  load(f, [{id: 9, host: 'Yui', players: ['Yui'], notes: '', best_of: 3, needpass: false, state: 'waiting',
    rules: [{msg: 'online.rule.best_of', args: {n: 3}}, {text: 'MR5'}],
    join: {kind: 'joinable', why: null}, banlist: null}], {total: 1});
  const h = f.panelHTML();
  assert.match(h, /Bo3 · MR5/);
  assert.doesNotMatch(h, /Best of 3/);
});

test('Waiting only and Joinable only filter the rows and use aria-pressed', () => {
  const {f} = feature();
  load(f);
  f.act('online:filter', el({'data-filter': 'waiting'}));
  let h = f.panelHTML();
  assert.equal(rowCount(h), 4);
  assert.doesNotMatch(h, /Haru vs Yuki/);
  assert.doesNotMatch(h, /Aoi/);
  assert.match(h, /aria-pressed="true"[^>]*>Waiting only|Waiting only[^<]*<\/button>/);

  f.act('online:filter', el({'data-filter': 'joinable'}));
  h = f.panelHTML();
  assert.equal(rowCount(h), 3, 'refused rooms drop out; checked-after-joining stays');
  assert.doesNotMatch(h, /Sora/);
  assert.match(h, /Mirei/);
  assert.match(h, /Kaito/);
  assert.match(h, /Ren/);
});

test('a server that does not answer shows the error card, Retry and the other servers', () => {
  const {f, sent} = feature();
  f.enter();
  f.onMessage({type: 'online_servers', servers: SERVERS});
  f.onMessage({type: 'online_rooms', server: 'eu', fetched_at_ms: 0, total: 0, error: {text: 'No reply after 8 s.'}, rooms: []});
  let h = f.panelHTML();
  assert.match(h, /role="alert"/);
  assert.match(h, /EU Central · Competitive did not answer/);
  assert.match(h, /No reply after 8 s\./);
  assert.match(h, /data-act="online:retry"/);
  assert.match(h, /Other servers/);
  assert.match(h, /US West · Casual/);
  assert.equal(rowCount(h), 2, 'the other two servers are the only rows');
  assert.doesNotMatch(h, /role="list"[^]*?data-act="online:join"/);

  f.act('online:retry', el({}));
  assert.deepEqual(sent[sent.length - 1], {t: 'online_rooms', server: 'eu', req: 2});
});

test('the empty states say which empty it is (none open, none on a known list, filtered out)', () => {
  const a = feature();
  load(a.f, []);
  assert.match(a.f.panelHTML(), /No open rooms on this server\./);

  const b = feature();
  load(b.f, [], {total: 7});
  assert.match(b.f.panelHTML(), /7 rooms are open, but none on a list this app knows/);

  const c = feature();
  load(c.f, [ROOMS[3]], {total: 1});
  c.f.act('online:filter', el({'data-filter': 'waiting'}));
  assert.match(c.f.panelHTML(), /No rooms match these filters\./);
});

test('while loading, "Checking…" appears once (the status line), not again as the list placeholder', () => {
  const {f} = feature();
  f.enter();
  let h = f.panelHTML();
  assert.equal((h.match(/Checking…/g) || []).length, 1);
  assert.doesNotMatch(h, /Not checked yet/);
  f.onMessage({type: 'online_servers', servers: SERVERS});
  h = f.panelHTML();
  assert.equal((h.match(/Checking…/g) || []).length, 1, 'the room request replaced the server request');
  assert.doesNotMatch(h, /Not checked yet/);
});

test('the server sheet closes on its own action, picks a server and asks for its rooms', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:openservers', el({}));
  let h = f.panelHTML();
  assert.match(h, /data-close="online:closeservers"/);
  assert.match(h, /role="listbox"/);
  assert.match(h, /data-act="online:pickserver" data-server="us"/);
  assert.match(h, /My server/);
  assert.match(h, /Custom/);
  assert.match(h, /data-act="online:addserver"/);

  f.act('online:pickserver', el({'data-server': 'us'}));
  assert.deepEqual(sent[sent.length - 1], {t: 'online_rooms', server: 'us', req: 2});
  h = f.panelHTML();
  assert.doesNotMatch(h, /data-close="online:closeservers"/, 'the sheet closed on the pick');
  f.onMessage({type: 'online_rooms', server: 'us', fetched_at_ms: WHEN, total: 0, error: null, rooms: []});
  assert.match(f.panelHTML(), /US West · Casual/);
  assert.match(f.panelHTML(), /No open rooms on this server\./);
});

test('Join on a locked room asks for the password, then sends room_join with the room id in the address', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:join', el({'data-room': '3'}));
  let h = f.panelHTML();
  assert.match(h, /id="onpw"/);
  assert.match(h, /type="password"/);
  assert.match(h, /this room has a password/);
  assert.match(h, /data-act="online:joinpw"/);
  assert.match(h, /data-close="online:closepw"/);

  f.input('hunter2', 'onpw');
  f.act('online:pwshow', el({}));
  h = f.panelHTML();
  assert.match(h, /type="text"/);
  assert.match(h, /value="hunter2"/);
  assert.match(h, /aria-pressed="true"/);

  f.act('online:joinpw', el({}));
  const join = sent[sent.length - 1];
  assert.equal(join.t, 'room_join');
  assert.equal(join.address, 'eu.projectignis.org:7911#3');
  assert.equal(join.password, 'hunter2');
  assert.equal(join.deck, undefined, 'no saved deck selection: the join carries no deck');
  assert.equal(join.name, 'Tester');
  assert.ok(Number.isInteger(join.req), 'the join carries its own request id');
  h = f.panelHTML();
  assert.doesNotMatch(h, /id="onpw"/, 'the password sheet closed');
  assert.match(h, /Joining…/);
});

test('Join on an open room sends room_join with no password; a refusal stays on the list', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:join', el({'data-room': '1'}));
  const join = sent[sent.length - 1];
  assert.equal(join.t, 'room_join');
  assert.equal(join.address, 'eu.projectignis.org:7911#1');
  assert.equal(join.password, '');
  // Connecting: the Online list stays, "Joining…" says what is happening (the attempt is kept).
  assert.equal(f.onMessage({t: 'room', state: 'connecting', join_outcome: null}), true);
  assert.match(f.panelHTML(), /Joining…/);
  // The seat is ours: the app's room screen takes over (the feature lets the frame through).
  assert.equal(f.onMessage({t: 'room', state: 'waiting', join_outcome: {kind: 'seated', terminal: false}}), false);
  assert.doesNotMatch(f.panelHTML(), /Joining…/);

  f.act('online:join', el({'data-room': '1'}));
  assert.equal(f.onMessage({t: 'room', state: 'closed', field: 'address', error: {text: 'That room has closed.'}}), true);
  assert.match(f.panelHTML(), /That room has closed\./);
  assert.doesNotMatch(f.panelHTML(), /Joining…/);
});

test('the custom-server sheet adds an entry and the picker removes only custom entries', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:openservers', el({}));
  f.act('online:addserver', el({}));
  let h = f.panelHTML();
  assert.match(h, /id="onsrvname"/);
  assert.match(h, /id="onsrvaddr"/);
  assert.match(h, /id="onsrvduel"/);
  assert.match(h, /id="onsrvroom"/);
  assert.match(h, /id="onsrvlist"/);
  assert.match(h, /data-act="online:protocol" data-proto="https"/);
  assert.match(h, /data-close="online:closeadd"/);

  f.input('Home table', 'onsrvname');
  f.input('127.0.0.1', 'onsrvaddr');
  f.input('7911', 'onsrvduel');
  f.input('', 'onsrvroom');
  f.input('7922', 'onsrvlist');
  f.act('online:protocol', el({'data-proto': 'https'}));
  assert.match(f.panelHTML(), /aria-pressed="true">HTTPS</);
  f.act('online:saveserver', el({}));
  assert.deepEqual(sent[sent.length - 1], {
    t: 'online_server_add', name: 'Home table', address: '127.0.0.1', duelport: 7911,
    roomaddress: '127.0.0.1', roomlistport: 7922, roomlistprotocol: 'https',
  });

  const added = {id: 'custom-1', name: 'Home table', kind: 'edopro', custom: true, address: '127.0.0.1', duelport: 7911};
  f.onMessage({type: 'online_servers', servers: SERVERS.concat(added)});
  h = f.panelHTML();
  assert.doesNotMatch(h, /id="onsrvname"/, 'the form closes on the reply');

  f.act('online:openservers', el({}));
  h = f.panelHTML();
  assert.match(h, /Home table/);
  assert.match(h, /Custom/);
  assert.match(h, /data-act="online:removeserver" data-server="custom-1"/);
  assert.doesNotMatch(h, /data-act="online:removeserver" data-server="eu"/, 'shipped servers cannot be removed');
  f.act('online:removeserver', el({'data-server': 'custom-1'}));
  assert.deepEqual(sent[sent.length - 1], {t: 'online_server_remove', id: 'custom-1'});
});

test('the custom-server sheet refuses a missing name and a bad port without sending', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:openservers', el({}));
  f.act('online:addserver', el({}));
  f.act('online:saveserver', el({}));
  assert.match(f.panelHTML(), /Give the server a name\./);
  assert.notEqual(sent[sent.length - 1].t, 'online_server_add');

  f.input('Home', 'onsrvname');
  f.input('127.0.0.1', 'onsrvaddr');
  f.input('0', 'onsrvduel');
  f.act('online:saveserver', el({}));
  assert.match(f.panelHTML(), /must be a number from 1 to 65535/);
  assert.notEqual(sent[sent.length - 1].t, 'online_server_add');
});

test('the screen names no server kind and the row control is one shared builder', () => {
  const src = readFileSync(new URL('../../web/features/online/index.js', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /\bkind\s*={2,3}/, 'no kind comparison in UI code');
  assert.doesNotMatch(src, /["']edopro["']/, 'the screen never knows a server kind');
  assert.match(src, /roomRowHTML/, 'the LAN row builder is reused');
  // Frames the rest of the app owns pass through untouched.
  const {f} = feature();
  assert.equal(f.onMessage({t: 'lobby', decks: []}), false);
});
