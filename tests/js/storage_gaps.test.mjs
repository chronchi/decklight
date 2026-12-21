// The storage G4 UI gaps (docs/plans/2026-12-11-storage.md rev 7 §§3.3–5): star controls in Games and Watch, the
// "older than" cleanup, alias-only historical Analysis links, the Busy report, and the owning screens' deletion
// through the shared preview/confirm sheet.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
globalThis.queueMicrotask = (f) => f();
globalThis.requestAnimationFrame = (f) => f();

const {storageFeature} = await import('../../web/features/storage/index.js');
const {gamesFeature} = await import('../../web/features/games/index.js');
const {blockSpecs, blockHTML} = await import('../../web/features/ask/blocks.js');
const {reportCardHTML} = await import('../../web/features/storage/sheet.js');
const {createAssetFlow} = await import('../../web/features/storage/asset-flow.js');
const {describeModel} = await import('../../web/features/describe/index.js');

const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const lastOf = (sent, t) => [...sent].reverse().find((m) => m.t === t);
const now = Date.now();
const usage = {
  games: {bytes: 245e6, count: 612}, logs: {bytes: 78e6, count: 940},
  lan: {bytes: 0, count: 0}, trash: {bytes: 0, count: 0}, analysis: {bytes: 0, count: 0},
  owned: {art: {bytes: 612e6, files: 8412}, models: {bytes: 264e6, files: 12}},
  asset_status: {art: true, models: true, locked: true},
  budget_bytes: 323e6, limit_mib: 300, suspended: false, over_limit_bytes: 0,
  last_report: null, notices: [],
};
const gameList = {filter: 'all', more: false, total: 2,
  stats: {days: 30, total: {games: 2, wins: 1, losses: 1, win_rate: 50}, first: [], deck: [], opponent_deck: []},
  games: [
    {id: 'g1', when: new Date(now).toISOString(), your_deck: 'Blue-Eyes', opponent_deck: 'Branded',
      opponent: 'bot', you_went: 'first', result: 'you won', turns: 5, kind: 'duel', starred: false},
    {id: 'g2', when: new Date(now - 86400e3).toISOString(), your_deck: 'Snake-Eye', opponent_deck: 'Kashtira',
      opponent: 'remote', you_went: 'second', result: 'you lost', turns: 7, kind: 'duel', starred: false},
  ], samples: []};
const gameItems = {items: [
  {id: 'g1', kind: 'games', bytes: 4e5, when: now, starred: false, protected: false, log: null},
  {id: 'g2', kind: 'games', bytes: 5e5, when: now - 86400e3, starred: false, protected: false, log: null},
], total: 2};

function openGames(render = () => {}) {
  const sent = [];
  const g = gamesFeature({send: (m) => sent.push(m), render, mock: false, play: () => {}, ask: () => {}});
  g.panelHTML();
  g.onMessage({t: 'ask_data', key: sent[0].key, result: structuredClone(gameList)});
  return {g, sent};
}

test('Games repaints the reviewed confirmation and report for storage replies without an Ask key', () => {
  let renders = 0;
  const {g, sent} = openGames(() => ++renders);
  g.act('games:hold', el({'data-id': 'g1'}));
  g.act('games:delask', el({}));
  const review = lastOf(sent, 'storage_delete_preview');
  const before = renders;
  g.onMessage({t: review.t, req: review.req, result: {preview_id: 'reviewed', count: 1}});
  assert.equal(renders, before + 1);
  assert.match(g.panelHTML(), /data-act="games:confirm"/);
  g.act('games:confirm', el({}));
  const confirm = lastOf(sent, 'storage_delete_confirm');
  const confirming = renders;
  g.onMessage({t: confirm.t, req: confirm.req, result: {removed: ['g1']}});
  assert.equal(renders, confirming + 1);
  assert.match(g.panelHTML(), /class="gm-done"/);
});

test('Games Select stars and unstars an explicit selection, and the reply updates the rows', () => {
  const {g, sent} = openGames();
  g.act('games:select', el({}));
  g.act('games:tick', el({'data-id': 'g1'}));
  g.act('games:tick', el({'data-id': 'g2'}));
  let h = g.panelHTML();
  assert.match(h, /data-act="games:star"/);
  assert.match(h, />\s*Star\s*</);
  g.act('games:star', el({}));
  const keep = lastOf(sent, 'game_keep');
  assert.deepEqual(keep.args, {ids: ['g1', 'g2'], keep: true});
  g.onMessage({t: 'game_keep', req: keep.req, result: {ids: ['g1', 'g2'], starred: true}});
  h = g.panelHTML();
  assert.match(h, /data-act="games:star" aria-pressed="true"/);
  assert.match(h, />\s*Unstar\s*</);
  assert.equal((h.match(/class="gm-keep"/g) || []).length, 2, 'both rows show the kept star');
  g.act('games:star', el({}));
  assert.deepEqual(lastOf(sent, 'game_keep').args, {ids: ['g1', 'g2'], keep: false});
});

test('Watch offers the same star control and keeps its replay', () => {
  const source = readFileSync(new URL('../../web/features/games/watch.js', import.meta.url), 'utf8');
  assert.match(source, /data-w="keep"/);
  assert.match(source, /aria-label="' \+ esc\(t\(w\.starred \? "games\.unstar" : "games\.star"\)\)/);
  assert.match(source, /if \(w\.onKeep\) w\.onKeep\(w\.starred\)/);
  const games = readFileSync(new URL('../../web/features/games/index.js', import.meta.url), 'utf8');
  assert.match(games, /wv\.open\(id, at, watchOptions\(id\)\)/, 'Watch receives the row star and the keep callback');
});

test('Storage Saved games cleans up by age: a date sheet, then the reviewed cutoff preview', () => {
  const sent = [];
  const s = storageFeature({send: (m) => sent.push(m), render: () => {}, mock: false});
  s.enter();
  const u = sent.find((m) => m.t === 'storage_usage');
  s.onMessage({t: 'storage_usage', req: u.req, result: structuredClone(usage)});
  s.act('storage:open', el({'data-kind': 'games'}));
  s.html();
  s.onMessage({t: 'ask_data', key: sent.find((m) => m.t === 'ask_data').key, result: structuredClone(gameList)});
  s.onMessage({t: 'storage_items', req: sent.find((m) => m.t === 'storage_items').req, result: gameItems});
  let h = s.html();
  assert.match(h, /data-act="storage:ageopen"/);
  assert.match(h, />\s*Older than…\s*</);
  s.act('storage:ageopen', el({}));
  h = s.html();
  assert.match(h, /<input id="stage" type="date"/);
  assert.match(h, /data-act="storage:review"/);
  s.act('storage:review', el({}));
  assert.equal(lastOf(sent, 'storage_delete_preview'), undefined, 'no date yet: nothing is reviewed');
  s.setAge('2026-01-15');
  s.act('storage:review', el({}));
  assert.deepEqual(lastOf(sent, 'storage_delete_preview').args, {kind: 'games', before: '2026-01-15'});
});

test('an alias-only historical Analysis block stays readable with no active link', () => {
  const fixture = JSON.parse(readFileSync(new URL('./fixtures/analysis-sample-1/game_metrics.json', import.meta.url)));
  const call = (result) => ({name: 'game_metrics', result: JSON.stringify(result), done: true, ok: true});
  const pinned = blockSpecs([call(fixture)])[0];
  assert.match(blockHTML(pinned, () => null, () => ({})), /data-act="games:analysis" data-id="sample-1"/);

  const legacy = structuredClone(fixture);
  delete legacy.ref;
  legacy.summary.record = 'game-1';
  legacy.block.record = 'game-1';
  const block = blockSpecs([call(legacy)])[0];
  const h = blockHTML(block, () => null, () => ({}));
  assert.match(h, /This analysis is not linked to a saved game\./);
  assert.match(h, /Unavailable/);
  assert.doesNotMatch(h, /data-act="games:analysis"/, 'no active link to the alias');
  assert.match(h, /You lost on turn 4 by LP/, 'the historical numbers stay');
});

test('the cleanup report says Busy for a refused asset confirmation', () => {
  const busy = reportCardHTML({removed_count: 0, reclaimed_bytes: 0, error: {msg: 'server.storage.busy', text: 'Busy'}}, 'delete');
  assert.match(busy, /Busy/);
  assert.match(busy, /Deletion, downloads and art fetches are paused in this copy\./);
  assert.doesNotMatch(busy, /\[object Object\]/);
});

test('the asset flow is the shared reviewed sheet and carries a Busy report to its owner', () => {
  const sent = [];
  const done = [];
  const flow = createAssetFlow({send: (m) => sent.push(m), render: () => {}, prefix: 'art', onDone: (r) => done.push(r)});
  flow.open('art');
  assert.deepEqual(lastOf(sent, 'storage_delete_preview').args, {kind: 'art'});
  const pv = lastOf(sent, 'storage_delete_preview');
  flow.onMessage({t: 'storage_delete_preview', req: pv.req, result: {preview_id: 'a1', count: 2, estimated_bytes: 1e6,
    consequences: [{msg: 'server.storage.permanent', text: 'Delete permanently'}]}});
  assert.match(flow.html(), /role="alertdialog"/);
  assert.match(flow.html(), /Delete 2 files permanently\?/);
  assert.match(flow.html(), /class="st-scrim pass"/, 'the owning screen keeps its panel usable under the sheet');
  flow.act('art:confirm');
  const cf = lastOf(sent, 'storage_delete_confirm');
  assert.deepEqual(cf.args, {preview_id: 'a1'});
  const report = {removed_count: 0, reclaimed_bytes: 0, error: {msg: 'server.storage.busy', text: 'Busy'}};
  flow.onMessage({t: 'storage_delete_confirm', req: cf.req, result: report});
  assert.deepEqual(done, [report]);
  assert.equal(flow.isOpen, false);
});

test('the Describe model cleans a partial download and an installed model through the shared sheet', () => {
  const sent = [];
  const dm = describeModel({send: (m) => sent.push(m), render: () => {}, mock: false,
    network: () => 'wifi', onReady: () => {}});
  dm.onMessage({t: 'describe_status', installed: false, downloading: false, bytes: 120, total: 900, error: null});
  assert.match(dm.html(), /data-act="dm:remove"/, 'a paused partial download has its own cleanup');
  dm.act('dm:remove');
  const pv = lastOf(sent, 'storage_delete_preview');
  assert.deepEqual(pv.args, {kind: 'models', model: 'qwen3-embed-0.6b-fp16'});
  assert.match(dm.html(), /role="alertdialog"/, 'the shared sheet opens');
  dm.onMessage({t: 'storage_delete_preview', req: pv.req, result: {preview_id: 'm1', count: 1, estimated_bytes: 4e6,
    consequences: [{msg: 'server.storage.permanent', text: 'Delete permanently'}]}});
  dm.act('dm:confirm');
  const cf = lastOf(sent, 'storage_delete_confirm');
  assert.deepEqual(cf.args, {preview_id: 'm1'});
  dm.onMessage({t: 'storage_delete_confirm', req: cf.req, result: {removed_count: 0, reclaimed_bytes: 0,
    error: {msg: 'server.storage.busy', text: 'Busy'}}});
  assert.match(dm.html(), /Busy/);
  dm.closeAssetFlow();
  assert.equal(dm.html().includes('role="alertdialog"'), false);
});
