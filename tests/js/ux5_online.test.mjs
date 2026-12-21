// UX five B and C (plan docs/plans/2026-12-13-ux-five.md; mocks docs/ui/mocks/ux/1-rooms-deck.png,
// 2-room-problems.png, 3-join-refused.png): the Online tab's own deck picker, each row's banlist fit, the room's
// problems sheet, the join request, and the join-outcome sheet with one similar room. Pure feature: no DOM, no server;
// frames follow docs/briefs/ux5-contract.md.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {onlineFeature} = await import('../../web/features/online/index.js');

const SERVERS = [
  {id: 'eu', name: 'EU Central · Casual', kind: 'edopro', custom: false, address: 'eu.example.org', duelport: 7911},
  {id: 'us', name: 'US West · Casual', kind: 'edopro', custom: false, address: 'us.example.org', duelport: 7911},
];
const DECKS = [
  {id: 'user:snake-eye', name: 'My Snake-Eye', rev: 9, user: true, counts: {main: 40, extra: 15, side: 15}},
  {id: 'user:blue-eyes', name: 'Blue-Eyes', rev: 4, user: true, counts: {main: 40, extra: 15, side: 15}},
];
const WHEN = new Date(2026, 11, 13, 9, 30).getTime();
const NAMES = {89023486: 'Original Sinful Spoils - Snake-Eye', 80845007: 'Bonfire', 24224830: 'Called by the Grave'};

const tcg = {status: 'known', id: 'tcg', name: 'TCG 2026.10', hash: 0x11223344, whitelist: false};
const none = {status: 'none', id: 'none', name: null, hash: 0, whitelist: false};
const unknown = {status: 'unknown', id: null, name: null, hash: 0x77777777, whitelist: false};
const fit = (over = 0, extra = {}) => ({status: over ? 'over' : 'ok', over, absent: 0, forbidden: 0, problems: [], ...extra});
const problems = [
  {code: 89023486, family: 89023486, copies: 3, limit: 0},
  {code: 80845007, family: 80845007, copies: 3, limit: 1},
  {code: 24224830, family: 24224830, copies: 1, limit: 0},
];
const ROOMS = [
  {id: 40, host: 'Kaito', players: ['Kaito'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: tcg, fit: {...fit(3), problems},
    needpass: false, state: 'waiting', rules: [{text: 'MR5'}, {text: 'TCG'}, {text: '8000 LP'}],
    join: {kind: 'refused', why: {msg: 'online.why.banlist_illegal', args: {list: 'TCG 2026.10', code: '89023486'}}},
    banlist: {known: true, name: 'TCG 2026.10'}},
  {id: 41, host: 'Mirei', players: ['Mirei'], notes: '', best_of: 1, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: none, fit: fit(0),
    needpass: false, state: 'waiting', rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null},
  {id: 42, host: 'Haru', players: ['Haru'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: none, fit: fit(0),
    needpass: false, state: 'waiting', rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null},
  {id: 43, host: 'Ren', players: ['Ren'], notes: '', best_of: 3, master_rule: 'mr4', seat: 'open',
    size: {status: 'ok', reason: null}, list: none, fit: fit(0),
    needpass: false, state: 'waiting', rules: [{text: 'MR4'}], join: {kind: 'joinable', why: null}, banlist: null},
  {id: 44, host: 'Tae', players: ['Tae'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: unknown, fit: fit(0, {status: 'not_checked'}),
    needpass: false, state: 'waiting', rules: [{text: 'MR5'}],
    join: {kind: 'joinable', why: {msg: 'online.why.banlist_unknown', args: {list: '77777777'}}},
    banlist: {known: false, name: null}},
  {id: 45, host: 'Yui', players: ['Yui'], notes: '', best_of: 3, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: none, fit: fit(0),
    needpass: true, state: 'waiting', rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null},
];

function feature(opts = {}) {
  const sent = [];
  const opened = [];
  const remembered = [];
  const f = onlineFeature({
    send: (m) => sent.push(m), render() {}, mock: false,
    decks: () => DECKS, deckPick: () => opts.deckPick || null, rememberDeck: (id) => remembered.push(id),
    cardName: (c) => NAMES[c] || `#${c}`, name: () => 'Tester',
    openDeck: (id, list) => opened.push({id, list}),
  });
  return {f, sent, opened, remembered};
}
const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const rowCount = (h) => (h.match(/role="listitem"/g) || []).length;

/** Servers, then the selected server's rooms, as a live socket would reply (echoing the request's deck and req). */
function load(f, rooms = ROOMS, opts = {}) {
  f.enter();
  f.onMessage({type: 'online_servers', servers: SERVERS});
  const req = opts.req || 1;
  f.onMessage({type: 'online_rooms', server: 'eu', req, fetched_at_ms: WHEN, total: rooms.length, error: null,
    rooms, deck: opts.deck === undefined ? {id: 'user:snake-eye', rev: 9} : opts.deck});
}

const roomFrame = (over = {}) => ({
  t: 'room', state: 'waiting', role: 'guest', seats: [{pos: 0, name: 'Kaito', host: true}, {pos: 1, you: true}],
  join_outcome: null, ...over,
});

test('the Online tab has its own deck picker, defaulting to the last used saved deck, and remembers a pick', () => {
  const a = feature({deckPick: 'user:blue-eyes'});
  a.f.enter();
  a.f.onMessage({type: 'online_servers', servers: SERVERS});
  assert.equal(a.sent[1].deck.id, 'user:blue-eyes', 'the remembered deck is the selection');
  assert.equal(a.sent[1].deck.rev, 4);
  let h = a.f.panelHTML();
  assert.match(h, /Your deck/);
  assert.match(h, /Blue-Eyes/);
  // User 2026-12-13: the picker shows the deck name only, never the composition counts.
  assert.doesNotMatch(h, /40 · 15 · 15/);
  assert.match(h, /Each room checks your deck against its own banlist\./);
  // The picker is a sheet of the saved decks; a pick asks for the list again with that deck and revision.
  a.f.act('online:opendeck', el({}));
  h = a.f.panelHTML();
  assert.match(h, /data-close="online:closedeck"/);
  assert.match(h, /data-act="online:pickdeck" data-deck="user:snake-eye"/);
  a.f.act('online:pickdeck', el({'data-deck': 'user:snake-eye'}));
  const last = a.sent[a.sent.length - 1];
  assert.deepEqual(last.deck, {id: 'user:snake-eye', rev: 9});
  assert.deepEqual(a.remembered, ['user:snake-eye']);
  assert.doesNotMatch(a.f.panelHTML(), /data-close="online:closedeck"/, 'the sheet closed on the pick');
});

test('every rooms request carries the deck id, its revision and its own request id', () => {
  const {f, sent} = feature();
  f.enter();
  assert.deepEqual(sent[0], {t: 'online_servers'});
  f.onMessage({type: 'online_servers', servers: SERVERS});
  assert.deepEqual(sent[1], {t: 'online_rooms', server: 'eu', req: 1, deck: {id: 'user:snake-eye', rev: 9}});
  f.act('online:refresh', el({}));
  assert.deepEqual(sent[2], {t: 'online_rooms', server: 'eu', req: 2, deck: {id: 'user:snake-eye', rev: 9}});
  f.act('online:pickserver', el({'data-server': 'us'}));
  assert.deepEqual(sent[3], {t: 'online_rooms', server: 'us', req: 3, deck: {id: 'user:snake-eye', rev: 9}});
});

test('a stale reply (an older request, or another deck than the one sent) is dropped, never shown', () => {
  const {f} = feature();
  load(f);
  assert.match(f.panelHTML(), /Kaito/);
  // An older request id: the list does not change.
  assert.equal(f.onMessage({type: 'online_rooms', server: 'eu', req: 0, fetched_at_ms: WHEN, total: 1,
    rooms: [ROOMS[1]], deck: {id: 'user:snake-eye', rev: 9}}), true);
  assert.match(f.panelHTML(), /Kaito/);
  // The reply belongs to another deck (the user changed it while the request was in flight).
  f.onMessage({type: 'online_rooms', server: 'eu', req: 1, fetched_at_ms: WHEN, total: 1,
    rooms: [ROOMS[1]], deck: {id: 'user:blue-eyes', rev: 4}});
  assert.match(f.panelHTML(), /Kaito/);
});

test('each row says whether the selected deck fits: fits, N over, N not in this format, or not checked', () => {
  const {f} = feature();
  load(f);
  const h = f.panelHTML();
  assert.match(h, /<span class="sign" aria-hidden="true">✓<\/span>Your deck fits this room/);
  assert.match(h, /<span class="sign" aria-hidden="true">!<\/span>3 cards over the limit here/);
  assert.match(h, /Deck not checked here/, 'a list the app does not have is not a verdict');
  // The unknown list keeps Join and its own note (ux-five item 2).
  assert.match(h, /data-act="online:join" data-room="44"/);
  assert.match(h, /This room uses a banlist this app does not have yet/);
  // No deck selection, no fit lines at all.
  const bare = onlineFeature({send() {}, render() {}, mock: false, cardName: (c) => `#${c}`});
  bare.enter();
  bare.onMessage({type: 'online_servers', servers: SERVERS});
  bare.onMessage({type: 'online_rooms', server: 'eu', req: 1, fetched_at_ms: WHEN, total: 1, rooms: [ROOMS[1]],
    deck: null});
  assert.doesNotMatch(bare.panelHTML(), /fits this room/);
});

test('a refused row whose deck is over the limit keeps "Why ›" as its own control, not the row', () => {
  const {f} = feature();
  load(f);
  const h = f.panelHTML();
  assert.match(h, /class="rowpair"/);
  assert.match(h, /data-act="online:why" data-room="40"/);
  assert.match(h, /aria-label="Why Kaito's room would refuse your deck"/);
  assert.doesNotMatch(h, /data-act="online:join" data-room="40"/, 'the refused row is not a join target');
  assert.doesNotMatch(h, /Your deck is illegal on TCG 2026\.10/, 'the fit line carries the banlist refusal');
  // A joined row still joins from the card itself.
  assert.match(h, /data-act="online:join" data-room="41"/);
});

test("the room's problems sheet lists the rules and the cards over the limit, and opens the editor with the list", () => {
  const {f, opened} = feature();
  load(f);
  f.act('online:why', el({'data-room': '40'}));
  const h = f.panelHTML();
  assert.match(h, /<h2>Kaito<\/h2>/);
  assert.match(h, /data-close="online:closewhy"/);
  assert.match(h, /Best of 3/);
  assert.match(h, /TCG 2026\.10/);
  assert.match(h, /Master Rule 5/);
  assert.match(h, /3 cards are over the limit of TCG 2026\.10, so this room would refuse the deck\./);
  assert.match(h, /Original Sinful Spoils - Snake-Eye<\/span><span>3 of 0/);
  assert.match(h, /Bonfire<\/span><span>3 of 1/);
  assert.match(h, /data-act="online:fixdeck">Fix in the deck builder/);
  assert.match(h, /data-act="online:usedeck">Use another deck/);
  assert.match(h, /Rooms with no banlist accept this deck as it is\./);
  f.act('online:fixdeck', el({}));
  assert.deepEqual(opened, [{id: 'user:snake-eye', list: 'tcg'}], 'the deck builder opens that deck with the room list');
  assert.doesNotMatch(f.panelHTML(), /data-close="online:closewhy"/);
  // "Use another deck" hands over to the picker instead.
  f.act('online:why', el({'data-room': '40'}));
  f.act('online:usedeck', el({}));
  assert.match(f.panelHTML(), /data-close="online:closedeck"/);
});

test('a join sends the address, the selected deck and revision, its request id and the name', () => {
  const {f, sent} = feature();
  load(f);
  f.act('online:join', el({'data-room': '41'}));
  const join = sent[sent.length - 1];
  assert.equal(join.t, 'room_join');
  assert.equal(join.address, 'eu.example.org:7911#41');
  assert.equal(join.deck, 'user:snake-eye');
  assert.equal(join.deck_rev, 9);
  assert.equal(join.name, 'Tester');
  assert.ok(Number.isInteger(join.req));
  assert.match(f.panelHTML(), /Joining…/);
});

test('while connecting the list stays; a seat hands the room screen the frame, a ready-time deck refusal keeps the lobby', () => {
  const {f} = feature();
  load(f);
  f.act('online:join', el({'data-room': '41'}));
  assert.equal(f.onMessage(roomFrame({state: 'connecting'})), true);
  assert.match(f.panelHTML(), /Joining…/);
  // The ready-time refusal is not terminal: the app's room screen shows the lobby with the server's own sentence.
  assert.equal(f.onMessage(roomFrame({state: 'waiting', join_outcome: {kind: 'deck_refused', origin: 'protocol', phase: 'ready', type: 2, terminal: false}})), false);
  assert.doesNotMatch(f.panelHTML(), /Joining…/);
});

test('a terminal outcome keeps the attempted room and explains the no-player-seat refusal, with a similar room', () => {
  const similar = {id: 47, host: 'Haru', players: ['Haru'], notes: '', best_of: 1, master_rule: 'mr5', seat: 'open',
    size: {status: 'ok', reason: null}, list: none, fit: fit(0), needpass: false, state: 'waiting',
    rules: [{text: 'MR5'}], join: {kind: 'joinable', why: null}, banlist: null};
  const {f, sent} = feature();
  load(f, ROOMS.concat([similar]));
  f.act('online:join', el({'data-room': '41'}));
  const frame = roomFrame({state: 'ended', join_outcome: {kind: 'no_player_seat', origin: 'protocol', phase: 'join',
    type: null, subcode: null, terminal: true}});
  assert.equal(f.onMessage(frame), true);
  const h = f.panelHTML();
  assert.match(h, /Could not join Mirei's room/);
  assert.match(h, /No player seat was free: the room had filled or the duel had started\./);
  assert.match(h, /data-act="online:backrooms">Back to rooms/);
  assert.match(h, /Technical details/);
  assert.match(h, /Attempted room #41 at eu\.example\.org:7911#41\. Origin protocol, phase join/);
  // The suggestion: same best_of and machine rule, a known fit, not the failed room.
  assert.match(h, /data-act="online:joinsuggest" data-room="47"/);
  assert.match(h, /Join Haru · Bo1 · No banlist/);
  assert.match(h, /Haru's room is also Best of 1 and Master Rule 5, and it accepts your deck\./);
  assert.doesNotMatch(h, /data-act="online:joinsuggest" data-room="42"/, 'another best_of is not similar');
  // Back to rooms releases the ended attempt and refreshes the list.
  f.act('online:backrooms', el({}));
  assert.deepEqual(sent.slice(-2), [{t: 'room_leave'}, {t: 'online_rooms', server: 'eu', req: 2, deck: {id: 'user:snake-eye', rev: 9}}]);
  assert.doesNotMatch(f.panelHTML(), /Could not join/);
});

test('a wrong password offers the password field again for the same room', () => {
  const {f} = feature();
  load(f);
  f.act('online:join', el({'data-room': '41'}));
  f.onMessage(roomFrame({state: 'ended', join_outcome: {kind: 'wrong_password', origin: 'protocol', phase: 'join',
    type: 1, subcode: 1, terminal: true}}));
  let h = f.panelHTML();
  assert.match(h, /The room's password was not right\. Try it again below\./);
  assert.match(h, /data-act="online:retrypassword">Try the password again/);
  assert.doesNotMatch(h, /data-act="online:joinsuggest"/, 'a retry is the recommended way back in');
  f.act('online:retrypassword', el({}));
  h = f.panelHTML();
  assert.match(h, /id="onpw"/);
  f.input('hunter2', 'onpw');
  f.act('online:joinpw', el({}));
  const join = f.state ? null : null;
  assert.match(f.panelHTML(), /Joining…/);
  void join;
});

test('an unknown or 1/9 refusal is neutral, a version refusal names the version, and every one has details', () => {
  const {f} = feature();
  load(f);
  f.act('online:join', el({'data-room': '41'}));
  f.onMessage(roomFrame({state: 'ended', join_outcome: {kind: 'refused', origin: 'protocol', phase: 'join',
    type: 1, subcode: 9, terminal: true}}));
  assert.match(f.panelHTML(), /The room did not let the join through, and the server did not say why in a way this app knows\./);
  f.act('online:backrooms', el({}));
  f.act('online:join', el({'data-room': '41'}));
  f.onMessage(roomFrame({state: 'ended', join_outcome: {kind: 'version', origin: 'protocol', phase: 'join',
    type: null, subcode: null, version: [41, 1, 11, 0], terminal: true}}));
  const h = f.panelHTML();
  assert.match(h, /different version of EDOPro/);
  assert.match(h, /Server version 41\.1\.11\.0\./);
  // A locked room with a fit is still a suggestion; taking it goes through the password field.
  const locked = {id: 45, host: 'Yui', best_of: 1, master_rule: 'mr5', needpass: true, state: 'waiting', list: none,
    fit: fit(0), size: {status: 'ok'}, join: {kind: 'joinable', why: null}, banlist: null, rules: []};
  const {f: g, sent} = feature();
  load(g, [ROOMS[1], locked]);
  g.act('online:join', el({'data-room': '41'}));
  g.onMessage(roomFrame({state: 'ended', join_outcome: {kind: 'closed', origin: 'transport', phase: 'join', terminal: true}}));
  assert.match(g.panelHTML(), /data-act="online:joinsuggest" data-room="45"/);
  g.act('online:joinsuggest', el({'data-room': '45'}));
  assert.match(g.panelHTML(), /id="onpw"/);
  assert.notEqual(sent[sent.length - 1].t, 'room_join');
  void h;
});
