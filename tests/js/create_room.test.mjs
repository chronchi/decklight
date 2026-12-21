// Create room (plan docs/plans/2026-12-13-create-room.md rev 2; contract data/cache/briefs/cr-contract.md): the list's
// button, the sheet's check request and its per-field replies, the client's R1/R11 mirror, and the owner's room
// (mock 4) in render/room.js. Pure feature and renderer: no DOM and no server.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {onlineFeature} = await import('../../web/features/online/index.js');
const {roomHTML} = await import('../../web/render/room.js');

const SERVERS = [
  {id: 'eu', name: 'EU Central · Casual', kind: 'edopro', custom: false, address: 'eu.example.org', duelport: 7911},
  {id: 'us', name: 'US West · Casual', kind: 'edopro', custom: false, address: 'us.example.org', duelport: 7911},
];
const DECKS = [{id: 'user:snake', name: 'My Snake-Eye', rev: 4, user: true, counts: {main: 46, extra: 15, side: 15}}];
const TCG = {hash: 0x11223344, name: '2026.10 TCG'};
const OCG = {hash: 0x8b6aecda, name: '2026.10 OCG'};
const OK = {status: 'ok', over: 0, absent: 0, forbidden: 0, problems: []};
const OVER = {status: 'over', over: 6, absent: 0, forbidden: 0, problems: []};

const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const tick = () => new Promise((r) => setTimeout(r, 5));

function feature(opts = {}) {
  const sent = [];
  const f = onlineFeature({send: (m) => sent.push(m), render() {}, mock: false, checkDelay: 0,
    decks: () => DECKS, deckPick: () => 'user:snake', name: () => (opts.name !== undefined ? opts.name : 'Tester')});
  f.enter();
  f.onMessage({type: 'online_servers', servers: SERVERS});
  f.onMessage({type: 'online_rooms', server: 'eu', req: 1, fetched_at_ms: 0, total: 0, error: null, rooms: []});
  return {f, sent};
}

/** Open the sheet and answer the two checks the default banlist needs (hash 0, then the shipped list). */
function open(f, sent, fit = OVER, errors = {}) {
  f.act('online:opencreate', el({}));
  const first = sent[sent.length - 1];
  f.onMessage({type: 'room_create_check', req: first.req, server: 'eu', lists: [TCG, OCG],
    default_hash: TCG.hash, fit: OK, errors: {}});
  const second = sent[sent.length - 1];
  f.onMessage({type: 'room_create_check', req: second.req, server: 'eu', lists: [TCG, OCG],
    default_hash: TCG.hash, fit, errors});
  return {first, second};
}

const lastCheck = (sent) => [...sent].reverse().find((m) => m.t === 'room_create_check');

test('the Create room button sits above the list status and names the selected server', () => {
  const {f} = feature();
  const h = f.panelHTML();
  assert.match(h, /data-act="online:opencreate"/);
  assert.match(h, /Create room/);
  assert.match(h, /On EU Central · Casual, with your deck and the rules you pick\./);
  assert.ok(h.indexOf('data-act="online:opencreate"') < h.indexOf('class="olstat"'), 'above the status line');

  // With no server there is nowhere to create a room: the button is disabled and the caption says why.
  const sent = [];
  const bare = onlineFeature({send: (m) => sent.push(m), render() {}, mock: false, decks: () => DECKS, name: () => 'Tester'});
  const bh = bare.panelHTML();
  assert.match(bh, /data-act="online:opencreate" disabled/);
  assert.match(bh, /No server selected\. Pick one above\./);
});

test('opening the sheet sends room_create_check for the deck and the defaults; the reply fills the lists', () => {
  const {f, sent} = feature();
  f.act('online:opencreate', el({}));
  const req = sent[sent.length - 1];
  assert.equal(req.t, 'room_create_check');
  assert.equal(req.server, 'eu');
  assert.equal(req.deck, 'user:snake');
  assert.equal(req.deck_rev, 4);
  assert.ok(Number.isInteger(req.req));
  assert.deepEqual(req.rules, {mode: 'mr5', best_of: 1, lflist: 0, pool: 'tcg', tcg_rulings: true,
    no_shuffle: false, no_check_content: false, no_check_size: false, lp: 8000, hand: 5, draw: 1, time_limit: 180});

  // The first reply carries the shipped lists and the server's default: the sheet asks again for that list's fit.
  f.onMessage({type: 'room_create_check', req: req.req, server: 'eu', lists: [TCG, OCG],
    default_hash: TCG.hash, fit: OK, errors: {}});
  const second = sent[sent.length - 1];
  assert.equal(second.t, 'room_create_check');
  assert.equal(second.rules.lflist, TCG.hash, 'the newest shipped list is the default, not no banlist');
  f.onMessage({type: 'room_create_check', req: second.req, server: 'eu', lists: [TCG, OCG],
    default_hash: TCG.hash, fit: OVER, errors: {notes: {msg: 'server.room.create.notes'}}});

  const h = f.panelHTML();
  assert.match(h, /data-close="online:closecreate"/);
  assert.match(h, /EU Central · Casual/);
  assert.match(h, /My Snake-Eye/);
  assert.match(h, /6 cards over the limit of TCG 2026\.10/, 'the deck row carries the same fit a room row does');
  assert.match(h, /aria-pressed="true"[^>]*>Bo1</, 'Bo1 by default');
  assert.match(h, /Master Rule 5 · TCG/);
  assert.match(h, /Notes may use at most 199 bytes/, 'the server error is shown on its field');
  assert.match(h, /0\/199/, 'the byte counter starts at 0');
  assert.match(h, /Anyone can read them\./);

  // A reply for an older request is dropped, fit and all.
  f.onMessage({type: 'room_create_check', req: req.req, server: 'eu', lists: [TCG], default_hash: OCG.hash,
    fit: OK, errors: {}});
  assert.match(f.panelHTML(), /6 cards over the limit of TCG 2026\.10/);
});

test('every control changes the rules object of the next check; special modes drop the Master Rule extras', async () => {
  const {f, sent} = feature();
  open(f, sent);

  f.act('online:createbo', el({'data-bo': '3'}));
  assert.equal(lastCheck(sent).rules.best_of, 3);

  f.act('online:createsub', el({'data-sub': 'banlist'}));
  let h = f.panelHTML();
  assert.match(h, /data-act="online:createbanlist" data-hash="0"/);
  assert.match(h, /No banlist/);
  assert.match(h, new RegExp(`data-act="online:createbanlist" data-hash="${OCG.hash}"`));
  f.act('online:createbanlist', el({'data-hash': String(OCG.hash)}));
  assert.equal(lastCheck(sent).rules.lflist, OCG.hash);
  assert.match(f.panelHTML(), /OCG 2026\.10/);

  f.act('online:createsub', el({'data-sub': 'rules'}));
  h = f.panelHTML();
  for (const mode of ['mr1', 'mr2', 'mr3', 'mr4', 'mr5', 'speed', 'rush', 'goat']) {
    assert.match(h, new RegExp(`data-act="online:createmode" data-mode="${mode}"`), mode);
  }
  f.act('online:createmode', el({'data-mode': 'speed'}));
  assert.equal(lastCheck(sent).rules.mode, 'speed');
  assert.equal(lastCheck(sent).rules.tcg_rulings, false, 'a special mode asks for no Master Rule extras');
  assert.equal(lastCheck(sent).rules.no_shuffle, false);
  assert.equal(lastCheck(sent).rules.hand, 4, "a special mode's preset starts with four cards");

  f.act('online:createmore', el({}));
  h = f.panelHTML();
  assert.match(h, /Life points/);
  assert.match(h, /id="oncrhand"[^>]*value="4"/, 'the sheet shows the mode default it sends');
  assert.match(h, /Time limit/);
  assert.match(h, /Card pool/);
  assert.doesNotMatch(h, /TCG rulings/, 'the Master Rule settings are not offered on Speed');
  assert.match(h, /Do not check deck contents/);
  assert.match(h, /Do not check deck sizes/);

  f.act('online:createpool', el({'data-pool': 'both'}));
  assert.equal(lastCheck(sent).rules.pool, 'both');
  f.act('online:createflag', el({'data-flag': 'noCheckSize'}));
  assert.equal(lastCheck(sent).rules.no_check_size, true);
  f.act('online:createflag', el({'data-flag': 'tcgRulings'}));
  assert.equal(lastCheck(sent).rules.tcg_rulings, false, 'not offered on Speed, so never sent');

  // Typing is debounced through the sheet's own delay; the draft keeps what was typed.
  f.input('Bo3, side allowed', 'oncrnotes');
  await tick();
  assert.equal(lastCheck(sent).rules.mode, 'speed', 'a note never changes the rules');
  assert.match(f.panelHTML(), /Bo3, side allowed/);

  // The server row opens the server sheet over the draft; a new server starts from its own default banlist.
  f.act('online:openservers', el({}));
  assert.match(f.panelHTML(), /data-act="online:pickserver" data-server="us"/);
  f.act('online:pickserver', el({'data-server': 'us'}));
  assert.equal(lastCheck(sent).server, 'us');
  assert.equal(lastCheck(sent).rules.lflist, 0, 'the new server decides its own default');
  assert.match(f.panelHTML(), /data-close="online:closecreate"/, 'the draft stayed open');

  // Closing drops the draft: the next open starts again from R12's defaults.
  f.act('online:closecreate', el({}));
  assert.doesNotMatch(f.panelHTML(), /data-close="online:closecreate"/);
  f.act('online:opencreate', el({}));
  const fresh = lastCheck(sent);
  assert.equal(fresh.rules.best_of, 1);
  assert.equal(fresh.rules.mode, 'mr5');
  assert.equal(fresh.rules.pool, 'tcg');
  assert.equal(fresh.rules.lflist, 0, 'the shipped list is chosen again by the next reply');
});

test('R1/R11: the sheet rejects what the server would, names the field, and sends nothing', async () => {
  const {f, sent} = feature({name: 'x'.repeat(20)});
  open(f, sent);
  const before = sent.length;
  f.act('online:create', el({}));
  assert.equal(sent.length, before, 'nothing went out');
  assert.match(f.panelHTML(), /Your name can be at most 19 characters/);

  const emoji = feature({name: '😀'.repeat(10)});   // 20 UTF-16 code units, 10 code points
  open(emoji.f, emoji.sent);
  const emojiBefore = emoji.sent.length;
  emoji.f.act('online:create', el({}));
  assert.equal(emoji.sent.length, emojiBefore, 'the limit counts UTF-16 units, as the wire does');

  const nameless = feature({name: '   '});
  open(nameless.f, nameless.sent);
  const namelessBefore = nameless.sent.length;
  nameless.f.act('online:create', el({}));
  assert.equal(nameless.sent.length, namelessBefore);
  assert.match(nameless.f.panelHTML(), /Enter a duelist name first\./);

  const bad = feature();
  open(bad.f, bad.sent);
  bad.f.input('ab\u0000cd', 'oncrpw');
  await tick();
  bad.f.input('é'.repeat(105), 'oncrnotes');   // 210 UTF-8 bytes
  await tick();
  bad.f.act('online:createmore', el({}));
  bad.f.input('0', 'oncrlp');
  bad.f.input('21', 'oncrhand');
  bad.f.input('11', 'oncrdraw');
  bad.f.input('3601', 'oncrtime');
  await tick();
  const n = bad.sent.length;
  bad.f.act('online:create', el({}));
  assert.equal(bad.sent.length, n, 'validation failures never reach the socket');
  const h = bad.f.panelHTML();
  assert.match(h, /The password cannot contain line breaks or null characters\./);
  assert.match(h, /The notes can be at most 199 bytes\./);
  assert.match(h, /210\/199/, 'the counter shows the bytes used, over the limit');
  assert.match(h, /Life points must be a whole number from 1 to 99999\./);
  assert.match(h, /The starting hand must be a whole number from 1 to 20\./);
  assert.match(h, /The draw must be a whole number from 0 to 10\./);
  assert.match(h, /The time limit must be a whole number from 0 to 3600 seconds\./);

  // A valid draft is sent with the contract's own fields.
  const good = feature();
  open(good.f, good.sent);
  good.f.input('Bo1, open', 'oncrnotes');
  good.f.input('secret', 'oncrpw');
  await tick();
  good.f.act('online:create', el({}));
  const create = good.sent[good.sent.length - 1];
  assert.equal(create.t, 'room_create');
  assert.equal(create.server, 'eu');
  assert.equal(create.deck, 'user:snake');
  assert.equal(create.deck_rev, 4);
  assert.equal(create.name, 'Tester');
  assert.equal(create.password, 'secret');
  assert.equal(create.notes, 'Bo1, open');
  assert.ok(Number.isInteger(create.req));
  assert.equal(create.rules.lflist, TCG.hash);
});

test('Create is disabled in flight; a refusal names its field; an owner frame closes the sheet', () => {
  const {f, sent} = feature();
  open(f, sent);
  f.act('online:create', el({}));
  const create = sent[sent.length - 1];
  let h = f.panelHTML();
  assert.match(h, /data-act="online:create" disabled/);
  assert.match(h, /aria-busy="true">Creating…/);

  const refused = {t: 'room', state: 'closed', field: 'name', req: create.req,
    error: {msg: 'server.room.create.name'}, join_outcome: {kind: 'refused', terminal: true}};
  assert.equal(f.onMessage(refused), true, 'the sheet keeps the refusal');
  h = f.panelHTML();
  assert.match(h, /Enter a duelist name of at most 19 characters/);
  assert.match(h, /data-act="online:create">Create room/, 'Create is enabled again');

  // An older create's refusal is stale and leaves the sheet alone.
  assert.equal(f.onMessage(Object.assign({}, refused, {req: create.req - 1})), true);
  assert.doesNotMatch(f.panelHTML(), /Creating…/);

  f.act('online:create', el({}));
  const again = sent[sent.length - 1];
  assert.notEqual(again.req, create.req, 'each create carries its own request id');
  const seated = {t: 'room', role: 'host', origin: 'created', state: 'connecting', server_name: 'EU Central · Casual',
    room_id: null, notes: '', password: false, addresses: [], seats: []};
  assert.equal(f.onMessage(seated), false, 'the app room screen takes the owner frame');
  assert.doesNotMatch(f.panelHTML(), /data-close="online:closecreate"/, 'the sheet closed');
});

/** The owner's room exactly as cr-contract.md describes it (mock 4). */
function ownerFrame(over = {}) {
  return Object.assign({
    t: 'room', role: 'host', origin: 'created', state: 'waiting', server_name: 'EU Central · Casual', room_id: 41234,
    notes: 'Bo3, side allowed', password: false, addresses: [], start_ready: false, starting: false,
    // room.rs rules_json: the acknowledged HostInfo, field by field, plus the English sentence beside them.
    rules: {text: 'TCG · 8000 LP · Master Rule 5', msg: 'server.room.rules',
      args: {region: 'tcg', lp: 8000, mode: 'mr5'}, mode: 'mr5', pool: 'tcg', best_of: 3, lflist: 287454020,
      start_lp: 8000, start_hand: 5, draw_count: 1, time_limit: 180, no_check: false, no_shuffle: false},
    seats: [{pos: 0, name: 'Tester', host: true, you: true, ready: true}, null],
  }, over);
}

test("the owner's room says where it is listed, its rules, lock and notes, and offers Start from start_ready", () => {
  let h = roomHTML(ownerFrame(), {});
  assert.match(h, /<h1>Your room<\/h1>/);
  assert.match(h, /Created on EU Central · Casual\. It is listed now; it closes when you leave\./);
  assert.match(h, /Bo3 · TCG cards · Master Rule 5 · 8000 LP/, 'the acknowledged fields, not the text');
  assert.match(h, /None · open to anyone/);
  h = roomHTML(ownerFrame({rules: Object.assign({}, ownerFrame().rules, {lflist_name: 'TCG 2026.10'})}), {});
  assert.match(h, /Bo3 · TCG 2026\.10 · TCG cards · Master Rule 5 · 8000 LP/, 'the acknowledged list by name');
  h = roomHTML(ownerFrame(), {});
  assert.match(h, /Bo3, side allowed/);
  assert.match(h, /Waiting for an opponent…/);
  assert.match(h, /The second seat is open/);
  assert.match(h, /class="st ok">Ready</);
  assert.match(h, /data-act="roomleave">Leave</);
  assert.doesNotMatch(h, />Close</);
  // R9: no LAN hint, no addresses to copy, no "no network" note.
  assert.doesNotMatch(h, /Join from decklight or EDOPro/);
  assert.doesNotMatch(h, /data-act="roomcopy"/);
  assert.doesNotMatch(h, /No network found/);
  // Start is the server's own authority: enabled only when start_ready.
  assert.match(h, /id="startbtn" data-act="roomstart" disabled/);
  assert.match(h, /Start duel turns on when your opponent is ready/);
  assert.doesNotMatch(h, /data-act="roomrecreate"/);

  h = roomHTML(ownerFrame({start_ready: true,
    seats: [{pos: 0, name: 'Tester', host: true, you: true, ready: true}, {pos: 1, name: 'Kai', you: false, ready: true}]}), {});
  assert.match(h, /id="startbtn" data-act="roomstart">Start duel</);

  h = roomHTML(ownerFrame({state: 'starting', starting: true, start_ready: true}), {});
  assert.match(h, /aria-busy="true">Starting…/);

  h = roomHTML(ownerFrame({password: true, notes: '<b>public</b> & open'}), {});
  assert.match(h, /Set · only people with the password can join/);
  assert.match(h, /&lt;b&gt;public&lt;\/b&gt; &amp; open/, 'notes are escaped, never markup');

  // R9: pool 4 ("any") must never read as "both"; the text's own word would.
  h = roomHTML(ownerFrame({rules: Object.assign({}, ownerFrame().rules, {pool: 'any'})}), {});
  assert.match(h, /Any cards/);
  assert.doesNotMatch(h, /Both/);
  assert.match(h, /Single duel|Bo3/, 'the match length is named');

  // The server's own created note wins over the client's fallback sentence.
  h = roomHTML(ownerFrame({note: {msg: 'server.room.created_note', args: {server: 'EU Central · Casual'}}}), {});
  assert.match(h, /Listed on EU Central · Casual\. Anyone there can read these notes\./);

  h = roomHTML(ownerFrame({state: 'ended', recreate: true}), {});
  assert.match(h, /data-act="roomrecreate">Create again</);
});

test('local hosting and guest rooms render as before: addresses, Close, no created facts', () => {
  const local = ownerFrame({origin: 'local', server_name: undefined, addresses: ['192.0.2.20:7911']});
  const lh = roomHTML(local, {});
  assert.match(lh, /Join from decklight or EDOPro at:/);
  assert.match(lh, /data-act="roomcopy"/);
  assert.match(lh, /data-act="roomleave">Close</);
  assert.match(lh, /Hints, win chance and undo are off in rooms\./);
  assert.doesNotMatch(lh, /Created on/);
  assert.doesNotMatch(lh, /class="crfacts"/);

  const guest = ownerFrame({role: 'guest', origin: 'joined', room_id: null, start_ready: undefined,
    seats: [{pos: 0, name: 'Kai', host: true, you: false, ready: true}, {pos: 1, name: 'Tester', you: true, ready: false}]});
  const gh = roomHTML(guest, {});
  assert.match(gh, /Kai's room/);
  assert.match(gh, /data-act="roomready"/);
  assert.match(gh, /data-act="roomleave">Leave</);
  assert.doesNotMatch(gh, /Created on/);
  assert.doesNotMatch(gh, /class="crfacts"/);
});
