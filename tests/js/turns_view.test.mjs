// Games > Analysis > Turns, mock C (docs/plans/2026-12-06-turns-view-c.md): LP chart, cached-only review marks, the
// review gate, the turn lane with end board and marked decisions, Raw (for Ask), and Watch's decision panel.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};
globalThis.queueMicrotask = (f) => f();
globalThis.requestAnimationFrame = (f) => f();
const {gamesFeature} = await import('../../web/features/games/index.js');
const {decisionPanelHTML} = await import('../../web/features/games/watch.js');

const fx = (name) => JSON.parse(readFileSync(new URL('./fixtures/analysis-sample-1/' + name + '.json', import.meta.url)));
const timeline = fx('timeline');
for (const t of timeline.summary.turns) if (t && typeof t === 'object') t.summary = 'Summoned Card ' + t.turn + '.';
const board = fx('board');
const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const review = {format: 3, model: 'm', counts: {Good: 1, Blunder: 1, Mistake: 1}, winchance_kept: 50, auto_flags: true, decisions: [
  {k: 10, choice: 7, turn: 2, mark: 'Good', win_pts_lost: 0, your: {label: 'Ash'}, agent: {label: 'Ash'}, note: ''},
  {k: 12, choice: 9, turn: 2, mark: 'Blunder', win_pts_lost: -18, your: {label: 'Pass', card: {code: 0}}, agent: {label: 'Ash Blossom', card: {code: 14558127, name: 'Ash Blossom & Joyous Spring'}}, note: 'You passed; the agent would activate Ash Blossom (-18.0 pp)'},
  {k: 20, choice: 15, turn: 4, mark: 'Mistake', win_pts_lost: -9, your: {label: 'Attack'}, agent: {label: 'Pass'}, note: ''},
  {k: 21, choice: 16, turn: 4, mark: 'Blunder', win_pts_lost: -30, your: {label: 'Set'}, agent: {label: 'Summon'}, note: '', auto_passed: true},
]};

function turnsPage() {
  const sent = [];
  const opened = [];
  const g = gamesFeature({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}});
  g.act('games:analysis', el({'data-id': 'sample-1'}));
  g.panelHTML();
  g.act('games:ansection', el({'data-view': 'turns'}));
  g.panelHTML();
  const answer = () => {
    for (const m of sent.filter((x) => x.t === 'ask_data' && x.what === 'analysis' && !x.done)) {
      m.done = true;
      g.onMessage({t: 'ask_data', key: m.key, result: m.args.tool === 'timeline' ? timeline : m.args.tool === 'board' ? board : {}});
    }
  };
  answer();
  g.panelHTML();
  return {g, sent, answer, opened};
}

test('Turns reads a cached review only and shows the gate when none is cached', () => {
  const {g, sent} = turnsPage();
  const lane = sent.find((m) => m.what === 'analysis' && m.key.endsWith(':l:sample-1'));
  assert.equal(lane.args.limit, 2000, 'the lane reads every turn');
  assert.equal(lane.args.lines, 0, 'the lane reads no lines: only LP and the summary');
  const rq = sent.find((m) => m.what === 'review');
  assert.deepEqual(rq.args, {record: 'sample-1', cached: true}, 'opening Turns never starts a review');
  g.onMessage({t: 'ask_data', key: rq.key, what: 'review', result: {cached: false}});
  const h = g.panelHTML();
  assert.match(h, /class="gm-tchart"/);
  assert.match(h, /<path class="y"/);
  assert.match(h, /<path class="o"/);
  assert.match(h, /Biggest losses: 6000 by you on turn 4, 4800 by you on turn 2/);
  assert.match(h, /Mark your decisions/);
  assert.match(h, /Summoned Card 2\./, 'the lane shows each turn\'s summary line');
  assert.match(h, /You 3200 → -2800/);
  assert.doesNotMatch(h, /gm-tmk/, 'no marks without a review');
  g.act('games:treview', el({'data-id': 'sample-1'}));
  const full = sent.filter((m) => m.what === 'review').at(-1);
  assert.deepEqual(full.args, {record: 'sample-1'}, 'Review asks for the real review');
  g.onMessage({t: 'ask_data', key: full.key, what: 'review', progress: {done: 3, total: 8}});
  const p = g.panelHTML();
  assert.match(p, /Reviewing 3 of 8 decisions/);
  assert.match(p, /games:reviewcancel/);
});

test('a cached review marks the chart and the lane; auto-passes and good picks are not marked', () => {
  const {g, sent} = turnsPage();
  const rq = sent.find((m) => m.what === 'review');
  g.onMessage({t: 'ask_data', key: rq.key, what: 'review', result: review});
  const h = g.panelHTML();
  assert.match(h, /class="gm-tmk"/);
  assert.equal((h.match(/gm-tg blund/g) || []).length, 3, 'one blunder on the chart, its legend, its lane row');
  assert.match(h, /gm-tg mist/);
  assert.doesNotMatch(h, /Mark your decisions/);
  assert.match(h, /2 marked decisions|1 marked decision/);
});

test('selecting a turn on the chart opens its row with the end board, marks, Watch and Export', () => {
  const {g, sent, answer} = turnsPage();
  const rq = sent.find((m) => m.what === 'review');
  g.onMessage({t: 'ask_data', key: rq.key, what: 'review', result: review});
  g.act('games:tsel', el({'data-turn': '2'}));
  g.panelHTML();
  const b = sent.find((m) => m.what === 'analysis' && m.args.tool === 'board');
  assert.deepEqual(b.args, {record: 'sample-1', tool: 'board', turn: 2, when: 'end'});
  answer();
  const h = g.panelHTML();
  assert.match(h, /class="gm-ttip"/, 'the chart says which turn is selected');
  assert.match(h, /gm-trow sel/);
  assert.match(h, /aria-expanded="true"/);
  assert.match(h, /End board/);
  assert.match(h, /data-act="games:tmark" data-id="sample-1" data-mi="1"/, 'the blunder row opens Watch at it');
  assert.doesNotMatch(h, /data-mi="0"/, 'a good pick is not listed');
  assert.match(h, /data-act="games:watch" data-id="sample-1" data-turn="2"/);
  g.act('games:topen', el({'data-turn': '2'}));
  assert.doesNotMatch(g.panelHTML(), /class="gm-ttip"/, 'tapping the open row closes it');
});

test('Raw (for Ask) keeps the old Events/Decisions view behind a toggle', () => {
  const {g, answer} = turnsPage();
  assert.doesNotMatch(g.panelHTML(), /id="ganturn"/);
  g.act('games:traw', el({}));
  g.panelHTML();
  answer();
  const h = g.panelHTML();
  assert.match(h, /aria-expanded="true"><b>Raw \(for Ask\)/);
  assert.match(h, /id="ganturn"/);
});

test('Watch\'s decision panel shows the mark, both picks, the note and walks the marks', () => {
  const marks = review.decisions.filter((e) => e.mark !== 'Good' && !e.auto_passed);
  const h0 = decisionPanelHTML(marks, 0);
  assert.match(h0, /Blunder/);
  assert.match(h0, /−18 <small>pp win chance lost/);
  assert.match(h0, /YOUR PICK/);
  assert.match(h0, /BEST/);
  assert.match(h0, /You passed; the agent would activate Ash Blossom/);
  assert.match(h0, /data-w="mprev" disabled/);
  assert.doesNotMatch(h0, /data-w="mnext" disabled/);
  const h1 = decisionPanelHTML(marks, 1);
  assert.match(h1, /data-w="mnext" disabled/);
  assert.match(h1, /T4 · 2\/2/);
  assert.equal(decisionPanelHTML(marks, 5), '');
  const noChoice = {...review, decisions: review.decisions.map((e) => e.k === 12 ? {...e, choice: undefined} : e)};
  const {g, sent} = turnsPage();
  g.onMessage({t: 'ask_data', key: sent.find((m) => m.what === 'review').key, what: 'review', result: noChoice});
  g.act('games:tsel', el({'data-turn': '2'}));
  assert.match(g.panelHTML(), /data-mi="1" disabled/, 'a mark cached without its choice cannot open Watch');
});
