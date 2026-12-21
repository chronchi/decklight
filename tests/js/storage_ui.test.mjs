// Storage UI (docs/plans/2026-12-11-storage.md rev 7 §4; mocks docs/ui/mocks/storage): the overview states, the
// Saved games screen with Select and the filter, and the shared preview -> confirm -> report state machine,
// including the expired preview and the plural consequence lines.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
globalThis.queueMicrotask = (f) => f();
const {storageFeature} = await import('../../web/features/storage/index.js');

const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const now = Date.now();
const usage = {
  games: {bytes: 245e6, count: 612, protected_bytes: 5e6, reclaimable_bytes: 240e6},
  logs: {bytes: 78e6, count: 940, protected_count: 3, protected_bytes: 3.8e6, full_count: 6, full_bytes: 7.6e6},
  lan: {bytes: 1.2e6, count: 3}, trash: {bytes: 2e6, count: 5}, analysis: {bytes: 18e6, count: 37},
  owned: {art: {bytes: 612e6, files: 8412}, models: {bytes: 264e6, files: 12}, record_overhead: {bytes: 4e6}},
  asset_status: {art: true, models: true, locked: true},
  budget_bytes: 323e6, budget_unavailable: false, limit_mib: 300, suspended: false,
  over_limit_bytes: 23e6,
  over_limit: {msg: 'server.storage.over_limit', args: {size: '23.00 MB'}, text: 'Over your limit by 23.00 MB'},
  last_report: null, notices: [], system_managed: ['share', 'preferences', 'webview_cache'],
};
const list = (total = 40) => ({filter: 'all', more: false, total,
  stats: {days: 30, total: {games: 2, wins: 1, losses: 1, win_rate: 50}, first: [], deck: [], opponent_deck: []},
  games: [
    {id: 'g1', when: new Date(now).toISOString(), your_deck: 'Blue-Eyes', opponent_deck: 'Branded', opponent: 'bot',
      you_went: 'first', result: 'you won', turns: 5, kind: 'duel'},
    {id: 'g2', when: new Date(now - 86400e3).toISOString(), your_deck: 'Snake-Eye', opponent_deck: 'Kashtira',
      opponent: 'remote', you_went: 'second', result: 'you lost', turns: 7, kind: 'duel'},
    {id: 'g3', when: new Date(now - 172800e3).toISOString(), your_deck: 'Blue-Eyes', opponent_deck: 'Snake-Eye',
      opponent: 'remote', you_went: 'hosted', result: 'you won', turns: 4, kind: 'duel'},
  ], samples: []});
const items = (kind, rows) => ({items: rows, total: rows.length});
const gameItems = items('games', [
  {id: 'g1', kind: 'games', bytes: 4e5, when: now, starred: false, protected: false, log: 's1'},
  {id: 'g2', kind: 'games', bytes: 5e5, when: now - 86400e3, starred: true, protected: true, log: 's1'},
  {id: 'g3', kind: 'games', bytes: 4e5, when: now - 172800e3, starred: false, protected: false, log: null},
]);

function feature() {
  const sent = [];
  const s = storageFeature({send: (m) => sent.push(m), render: () => {}, mock: false});
  return {s, sent};
}
function usageReply(s, sent, data = usage) {
  s.html();
  const m = sent.shift();
  assert.equal(m.t, 'storage_usage');
  s.onMessage({t: 'storage_usage', req: m.req, result: data});
}
function lastOf(sent, t) { return [...sent].reverse().find((m) => m.t === t); }

test('the overview shows usage by kind, the over-limit notice and the size limit', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  const h = s.html();
  assert.match(h, /Storage/);
  assert.match(h, /Used on this device/);
  assert.match(h, /Over your limit by 23\.00 MB/);
  assert.match(h, /Saved games and their match logs use 323 MB of 300 MB/);
  assert.match(h, /Saved games/);
  assert.match(h, /612 games/);
  assert.match(h, /Online match logs/);
  assert.match(h, /3 logs \(3\.8 MB\) kept because their games are starred or live/);
  assert.match(h, /6 full logs \(7\.6 MB\) kept/);
  assert.match(h, /Card art/);
  assert.match(h, /8,412 of 8,412 images/);
  assert.match(h, /Analysis/);
  assert.match(h, /Trash \(legacy\)/);
  assert.match(h, /Rebuild records from match logs/);
  assert.match(h, /data-act="storage:capopen"/);
  assert.match(h, /300 MB/);
});

test('notices: recovered lists its games, a backup pauses the limit, Busy disables art', () => {
  const {s, sent} = feature();
  const data = structuredClone(usage);
  data.notices = [
    {msg: 'server.storage.recovered', args: {n: 2}, text: 'Recovered 2 games from match logs', ids: ['g1', 'g2']},
    {msg: 'server.storage.backup', args: {}, text: 'Storage settings were restored from a backup'},
  ];
  data.suspended = true;
  usageReply(s, sent, data);
  let h = s.html();
  assert.match(h, /Recovered 2 games from match logs/);
  assert.match(h, /Recovered/);
  assert.match(h, /storage:capopen/);
  assert.match(h, /Paused/);
  assert.match(h, /The limit stays off until you confirm a new preview/);

  const busy = structuredClone(usage);
  busy.asset_status = {art: true, models: true, locked: false};
  const second = feature();
  usageReply(second.s, second.sent, busy);
  h = second.s.html();
  assert.match(h, /Art and models are managed by another running copy/);
  assert.match(h, /data-kind="art" aria-disabled="true" disabled/);
});

test('Saved games lists the filter, ticks a row and reviews it through the shared sheet', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  const listReq = sent.find((m) => m.t === 'ask_data');
  assert.deepEqual(listReq.args, {filter: 'all', limit: 30, q: ''});
  const itemsReq = sent.find((m) => m.t === 'storage_items');
  s.onMessage({t: 'ask_data', key: listReq.key, result: list()});
  s.onMessage({t: 'storage_items', req: itemsReq.req, result: gameItems});
  let h = s.html();
  assert.match(h, /Blue-Eyes vs Branded/);
  assert.match(h, /HOSTED/);
  assert.match(h, /Kept/);
  assert.match(h, /Long press a game to select/);
  assert.match(h, /data-act="storage:select"/);

  s.act('storage:select', el({}));
  s.act('storage:tick', el({'data-id': 'g1'}));
  h = s.html();
  assert.match(h, /1 selected/);
  assert.match(h, /aria-pressed="true"/);
  s.act('storage:review', el({}));
  const pv = lastOf(sent, 'storage_delete_preview');
  assert.deepEqual(pv.args, {kind: 'games', ids: ['g1']});
  s.onMessage({t: 'storage_delete_preview', req: pv.req, result: {preview_id: 'p1', count: 1, estimated_bytes: 4e5,
    consequences: [
      {msg: 'server.storage.permanent', text: 'Delete permanently'},
      {msg: 'server.storage.slim_effect_one', text: "This game's messages will no longer be available in its match log"},
      {msg: 'server.storage.last_effect_one', text: 'Deleting the last saved game also removes its slim match log'},
    ], protected_count: 0, protected_bytes: 0}});
  h = s.html();
  assert.match(h, /role="alertdialog"/);
  assert.match(h, /Delete 1 game permanently\?/);
  assert.match(h, /1 game \(0\.4 MB\) reviewed/);
  assert.match(h, /This game's messages will no longer be available/);
  assert.match(h, /Deleting the last saved game/);
  assert.match(h, /Permanent\. This cannot be undone\./);

  s.act('storage:confirm', el({}));
  const cf = lastOf(sent, 'storage_delete_confirm');
  assert.deepEqual(cf.args, {preview_id: 'p1'});
  s.onMessage({t: 'storage_delete_confirm', req: cf.req, result: {removed: ['g1'], reclaimed_bytes: 4e5, usage_bytes: 1e6,
    skipped: [], journal_removals: ['s1'], kept: 0}});
  h = s.html();
  assert.match(h, /Removed 1 game \(0\.4 MB\)/);
  assert.match(h, /0\.4 MB reclaimed/);
  assert.match(h, /1 match log removed/);
  assert.doesNotMatch(h, /role="alertdialog"/, 'the sheet closes after the report');
  assert.ok(sent.some((m) => m.t === 'storage_usage'), 'current usage is asked again');
});

test('plural consequence lines follow the preview size', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  s.onMessage({t: 'ask_data', key: sent.find((m) => m.t === 'ask_data').key, result: list()});
  s.onMessage({t: 'storage_items', req: sent.find((m) => m.t === 'storage_items').req, result: gameItems});
  s.act('storage:select', el({}));
  s.act('storage:tick', el({'data-id': 'g1'}));
  s.act('storage:tick', el({'data-id': 'g2'}));
  s.act('storage:review', el({}));
  const pv = lastOf(sent, 'storage_delete_preview');
  s.onMessage({t: 'storage_delete_preview', req: pv.req, result: {preview_id: 'p2', count: 2, estimated_bytes: 9e5,
    consequences: [
      {msg: 'server.storage.permanent', text: 'Delete permanently'},
      {msg: 'server.storage.slim_effect_many', text: "These games' messages will no longer be available in their match logs"},
      {msg: 'server.storage.full_effect_many', text: "The full match logs keep these games' messages"},
      {msg: 'server.storage.last_effect_many', text: 'Deleting the last saved game of a match also removes its slim match log'},
    ], protected_count: 2, protected_bytes: 1e6}});
  const h = s.html();
  assert.match(h, /Delete 2 games permanently\?/);
  assert.match(h, /These games' messages will no longer be available/);
  assert.match(h, /The full match logs keep these games' messages/);
  assert.match(h, /Deleting the last saved game of a match/);
  assert.match(h, /2 games \(1 MB\) kept because they are starred or live/);
});

test('an expired preview offers Review again and resends the reviewed scope', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  s.onMessage({t: 'ask_data', key: sent.find((m) => m.t === 'ask_data').key, result: list()});
  s.onMessage({t: 'storage_items', req: sent.find((m) => m.t === 'storage_items').req, result: gameItems});
  s.act('storage:select', el({}));
  s.act('storage:tick', el({'data-id': 'g1'}));
  s.act('storage:review', el({}));
  const pv = lastOf(sent, 'storage_delete_preview');
  s.onMessage({t: 'storage_delete_preview', req: pv.req,
    error: {msg: 'server.storage.expired', text: 'This preview expired. Review again.'}});
  let h = s.html();
  assert.match(h, /This preview expired\. Review again\./);
  assert.match(h, /data-act="storage:retry"/);
  s.act('storage:retry', el({}));
  const again = lastOf(sent, 'storage_delete_preview');
  assert.deepEqual(again.args, {kind: 'games', ids: ['g1']});
  s.onMessage({t: 'storage_delete_preview', req: again.req, result: {preview_id: 'p3', count: 1, estimated_bytes: 4e5,
    consequences: [{msg: 'server.storage.permanent', text: 'Delete permanently'}]}});
  assert.match(s.html(), /Delete 1 game permanently\?/);
});

test('Select all sends the current filter, never the ids (R7-06)', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  s.onMessage({t: 'ask_data', key: sent.find((m) => m.t === 'ask_data').key, result: list(612)});
  s.onMessage({t: 'storage_items', req: sent.find((m) => m.t === 'storage_items').req, result: gameItems});
  s.act('storage:select', el({}));
  s.act('storage:selall', el({}));
  assert.match(s.html(), /612 selected/);
  s.act('storage:review', el({}));
  const pv = lastOf(sent, 'storage_delete_preview');
  assert.deepEqual(pv.args, {kind: 'games', filter: 'all', q: ''});
  assert.ok(!('ids' in pv.args));
});

test('a replayed confirmation keeps the same report without another write', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  s.onMessage({t: 'ask_data', key: sent.find((m) => m.t === 'ask_data').key, result: list()});
  s.onMessage({t: 'storage_items', req: sent.find((m) => m.t === 'storage_items').req, result: gameItems});
  s.act('storage:select', el({}));
  s.act('storage:tick', el({'data-id': 'g1'}));
  s.act('storage:review', el({}));
  const pv = lastOf(sent, 'storage_delete_preview');
  s.onMessage({t: 'storage_delete_preview', req: pv.req, result: {preview_id: 'p4', count: 1, estimated_bytes: 4e5,
    consequences: [{msg: 'server.storage.permanent', text: 'Delete permanently'}]}});
  s.act('storage:confirm', el({}));
  const cf = lastOf(sent, 'storage_delete_confirm');
  const report = {removed: ['g1'], reclaimed_bytes: 4e5, usage_bytes: 1e6, skipped: [], journal_removals: [], kept: 0};
  s.onMessage({t: 'storage_delete_confirm', req: cf.req, result: report});
  const first = s.html();
  assert.match(first, /Removed 1 game/);
  const writes = sent.filter((m) => m.t === 'storage_delete_confirm').length;
  // The server replays a consumed confirmation with the same report; the screen shows it again and sends nothing.
  s.onMessage({t: 'storage_delete_confirm', req: cf.req, result: report});
  assert.match(s.html(), /Removed 1 game/);
  assert.equal(sent.filter((m) => m.t === 'storage_delete_confirm').length, writes, 'no second confirmation is sent');
});

test('the cap sheet reviews numeric MiB limits, Off sends null, and applies the reviewed policy', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:capopen', el({}));
  let pv = lastOf(sent, 'storage_cap_preview');
  assert.deepEqual(pv.args, {limit_mib: 300});
  s.onMessage({t: 'storage_cap_preview', req: pv.req, result: {preview_id: 'c1', count: 60, estimated_bytes: 24e6,
    limit_mib: 300, consequences: [{msg: 'server.storage.cap_effect', text: 'When the limit is exceeded'}]}});
  s.act('storage:capset', el({'data-v': '500'}));
  pv = lastOf(sent, 'storage_cap_preview');
  assert.deepEqual(pv.args, {limit_mib: 500});
  s.onMessage({t: 'storage_cap_preview', req: pv.req, result: {preview_id: 'c2', count: 0, estimated_bytes: 0,
    limit_mib: 500, consequences: []}});
  s.act('storage:capset', el({'data-v': 'off'}));
  pv = lastOf(sent, 'storage_cap_preview');
  assert.deepEqual(pv.args, {limit_mib: null});
  s.onMessage({t: 'storage_cap_preview', req: pv.req, result: {preview_id: 'c3', count: 0, estimated_bytes: 0,
    limit_mib: null, consequences: []}});
  s.act('storage:confirm', el({}));
  const cf = lastOf(sent, 'storage_cap_confirm');
  assert.deepEqual(cf.args, {preview_id: 'c3'});
  s.onMessage({t: 'storage_cap_confirm', req: cf.req, result: {removed: [], reclaimed_bytes: 0, usage_bytes: 323e6,
    skipped: [], journal_removals: [], kept: 0, notice: {msg: 'server.storage.cap_stopped', args: {n: 0},
      text: 'Stopped: storage is already within your limit. 0 games kept.'}}});
  assert.match(s.html(), /Stopped: storage is already within your limit/);
});

test('the cap sheet applies the matching preset reply with a custom value still in the field', () => {
  const {s, sent} = feature();
  usageReply(s, sent, {...usage, limit_mib: 1});
  s.act('storage:capopen', el({}));
  const custom = lastOf(sent, 'storage_cap_preview');
  s.act('storage:capset', el({'data-v': '500'}));
  const preset = lastOf(sent, 'storage_cap_preview');
  assert.deepEqual(custom.args, {limit_mib: 1});
  assert.deepEqual(preset.args, {limit_mib: 500});
  s.onMessage({t: custom.t, req: custom.req, result: {preview_id: 'custom', limit_mib: 1}});
  assert.match(s.html(), /data-act="storage:confirm" disabled/);
  s.onMessage({t: preset.t, req: preset.req, result: {preview_id: 'preset', limit_mib: 500, count: 0}});
  assert.doesNotMatch(s.html(), /data-act="storage:confirm" disabled/);
  s.act('storage:confirm', el({}));
  assert.deepEqual(lastOf(sent, 'storage_cap_confirm').args, {preview_id: 'preset'});
});

test('an expired cap confirmation replaces the cap sheet and can be reviewed again', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:capopen', el({}));
  s.act('storage:capset', el({'data-v': '500'}));
  const pv = lastOf(sent, 'storage_cap_preview');
  s.onMessage({t: pv.t, req: pv.req, result: {preview_id: 'cap-expiry', count: 0, consequences: []}});
  s.act('storage:confirm', el({}));
  const cf = lastOf(sent, 'storage_cap_confirm');
  s.onMessage({t: cf.t, req: cf.req,
    error: {msg: 'server.storage.expired', text: 'This preview expired. Review again.'}});
  assert.match(s.html(), /This preview expired\. Review again\./);
  assert.doesNotMatch(s.html(), /data-act="storage:capset"/);
  s.act('storage:retry', el({}));
  const retry = lastOf(sent, 'storage_cap_preview');
  assert.notEqual(retry.req, pv.req);
  assert.deepEqual(retry.args, {limit_mib: 500});
  assert.match(s.html(), /data-act="storage:confirm" disabled/);
  s.onMessage({t: retry.t, req: retry.req, result: {preview_id: 'fresh-cap', limit_mib: 500, count: 0}});
  assert.doesNotMatch(s.html(), /data-act="storage:confirm" disabled/);
  s.act('storage:confirm', el({}));
  assert.deepEqual(lastOf(sent, 'storage_cap_confirm').args, {preview_id: 'fresh-cap'});
});

test('cap preview errors are visible and dismissing a pending cap releases its reply', () => {
  const {s, sent} = feature();
  usageReply(s, sent);
  s.act('storage:capopen', el({}));
  const failed = lastOf(sent, 'storage_cap_preview');
  s.onMessage({t: failed.t, req: failed.req, error: {text: 'Cannot review the limit'}});
  assert.match(s.html(), /Cannot review the limit/);
  s.act('storage:close', el({}));
  s.act('storage:capopen', el({}));
  const pending = lastOf(sent, 'storage_cap_preview');
  s.act('storage:close', el({}));
  s.onMessage({t: pending.t, req: pending.req, result: {preview_id: 'abandoned'}});
  assert.deepEqual(lastOf(sent, 'storage_preview_dismiss').args, {preview_id: 'abandoned'});
});
