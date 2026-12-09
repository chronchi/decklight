import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
globalThis.queueMicrotask = (f) => f();
globalThis.requestAnimationFrame = (f) => f();
const {gamesFeature} = await import('../../web/features/games/index.js');
const {panelsHTML} = await import('../../web/features/games/watch.js');

const fx = (name) => JSON.parse(readFileSync(new URL('./fixtures/analysis-sample-1/' + name + '.json', import.meta.url)));
const FIX = {
  game_metrics: fx('game_metrics'),
  key_turns: fx('key_turns'),
  timeline: fx('timeline'),
  decisions: fx('decisions'),
  board: fx('board'),
  belief: fx('belief'),
  step_choice: fx('step_choice'),
};

function feature(extra) {
  const sent = [];
  const g = gamesFeature(Object.assign({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}}, extra || {}));
  return {g, sent};
}
const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const page = {id: 'sample-1', your_deck: 'Blue-Eyes', opponent_deck: 'Dark Magician', result: 'you lost', turns: 4,
  you_went: 'first', sample: true, log: [], decisions: [{decision: 1, turn: 1, prompt: 'idle', text: 'x', you_picked: 'y'}]};

// Answer every analysis request with the real sample-1 tool output, and every frames request with one board.
function settle(g, sent, overrides) {
  overrides = overrides || {};
  const done = new Set();
  for (let round = 0; round < 8; round++) {
    const asks = sent.filter((m) => m.t === 'ask_data' && m.what === 'analysis' && !done.has(m.key));
    const frames = sent.filter((m) => m.t === 'ask_frames' && !done.has(m.key));
    if (!asks.length && !frames.length) break;
    for (const m of asks) {
      done.add(m.key);
      const tool = m.args.tool;
      const o = overrides[tool];
      const result = o != null ? (typeof o === 'function' ? o(m.args) : o) : FIX[tool];
      g.onMessage({t: 'ask_data', key: m.key, error: result === 'ERROR' ? 'no saved game "sample-1"' : undefined, result: result === 'ERROR' ? undefined : result});
    }
    for (const m of frames) {
      done.add(m.key);
      g.onMessage({t: 'ask_frames', key: m.key, id: 'sample-1', frames: [{turn: 1, choice: 76, text: 'Turn 1 ends', screen: {}}]});
    }
    g.panelHTML();
  }
}

function openAnalysis() {
  const {g, sent} = feature();
  g.act('games:analysis', el({'data-id': 'sample-1'}));
  const first = g.panelHTML();
  return {g, sent, first};
}

// Export's whole-page read sends a few requests one after another (each reply starts the next): let the promises
// run and answer every round, as the server's messages would.
async function settleAsync(g, sent, overrides) {
  for (let round = 0; round < 24; round++) {
    settle(g, sent, overrides);
    for (let i = 0; i < 4; i++) await Promise.resolve();
  }
  g.panelHTML();
}

test('the analysis page renders every section from the sample fixtures', () => {
  const {g, sent, first} = openAnalysis();
  assert.match(first, /Reading the game/, 'a live region says what it is doing');
  assert.deepEqual(sent.find((m) => m.what === 'analysis').args, {record: 'sample-1', tool: 'game_metrics'});
  settle(g, sent);
  // Overview: how it ended, the key turns, the opening board on request.
  let h = g.panelHTML();
  for (const title of ['How it ended', 'Key turns']) assert.match(h, new RegExp(title));
  assert.match(h, /You lost on turn 4 by LP \(8000 → -2800\)/);
  assert.match(h, /Chosen from the game record before looking at who won/);
  assert.match(h, /Every chance to respond on their turn was used/);
  assert.match(h, /Your main phase ended with plays left/);
  assert.match(h, /ran out of responses while they kept playing/);
  assert.match(h, /data-k="76"/, 'a key turn carries its step');
  g.act('games:anboard', el({}));
  settle(g, sent);
  assert.match(g.panelHTML(), /End of turn 1/);
  // Stats: turns 1 and 2, LP lost on your own turn, the play by the numbers.
  g.act('games:ansection', el({'data-view': 'stats'}));
  h = g.panelHTML();
  for (const title of ['Turn 1 and 2', 'Life points lost on your own turn', 'Your play, by the numbers']) assert.match(h, new RegExp(title));
  assert.match(h, /Turn 1: You/, 'the turn-1 player and their length');
  assert.match(h, /31 decisions · 9 plays/);
  assert.match(h, /3 of 4 windows offered a response and were used/, 'the turn-2 interaction');
  assert.match(h, /Responses used/, 'the play by the numbers');
  // Turns: the timeline, then Raw (for Ask) with a decision's options.
  g.act('games:ansection', el({'data-view': 'turns'}));
  settle(g, sent);
  h = g.panelHTML();
  assert.match(h, /Life points by turn/);
  assert.match(h, /data-act="games:topen" data-turn="1" aria-expanded="false"/, 'the turns are collapsed');
  g.act('games:traw', el({}));
  g.act('games:anview', el({'data-view': 'decisions'}));
  settle(g, sent);
  const k = FIX.decisions.summary.rows.find((r) => r && typeof r === 'object').k;
  g.act('games:anchoice', el({'data-step': String(k)}));
  h = g.panelHTML();
  assert.match(h, /YOUR PICK/, 'the picked option is marked by word and check');
});

test('a refused metric shows the library message and its action, never 0', () => {
  const {g, sent} = openAnalysis();
  const m = structuredClone(FIX.game_metrics);
  m.summary.metrics.interaction.by_seat[0] = {refused: "seat 0's decisions are not in this seat record", action: 'import the server .yrpX for this game'};
  settle(g, sent, {game_metrics: m});
  g.act('games:ansection', el({'data-view': 'stats'}));
  const h = g.panelHTML();
  assert.match(h, /seat 0's decisions are not in this seat record/);
  assert.match(h, /import the server \.yrpX for this game/);
  assert.doesNotMatch(h, /Responses used<\/span><b>0 of 0/, 'a refusal is not drawn as zero');
});

test('Raw (for Ask) reads one turn at a time, with the turn’s own row count', () => {
  const {g, sent} = openAnalysis();
  settle(g, sent);
  g.act('games:ansection', el({'data-view': 'turns'}));
  g.act('games:traw', el({}));
  settle(g, sent);
  g.chooseAnalysisTurn('2');
  g.act('games:anview', el({'data-view': 'decisions'}));
  settle(g, sent);
  g.panelHTML();
  assert.ok(sent.some((m) => m.what === 'analysis' && m.args.tool === 'decisions' && m.args.turn === 2), 'turn 2 asks for its decisions');
  g.act('games:anview', el({'data-view': 'events'}));
  g.panelHTML();
  assert.ok(sent.some((m) => m.what === 'analysis' && m.args.tool === 'timeline' && m.args.turn === 2), 'turn 2 asks for that turn only');
  assert.ok(sent.every((m) => m.what !== 'analysis' || m.args.tool !== 'decisions' || m.args.turn !== 2 || m.args.limit > 20),
    'the screen asks for the turn’s own rows, not the model’s cap');
});

test('a turn longer than 20 rows is shown whole on the page', () => {
  const base = structuredClone(FIX.timeline);
  // The server puts each turn's full counts on the summary row so the page can ask for exactly its rows.
  base.summary.turns[0] = Object.assign({}, base.summary.turns[0], {line_count: 31, decision_count: 31});
  const line = {player: 1, text: 'Event', step: null, cards: []};
  const longTurn = (args) => {
    if (args.turn !== 1) return base;
    const lines = Array.from({length: 31}, (_, i) => Object.assign({}, line, {text: 'Event ' + (i + 1)}));
    return {summary: {record: 'sample-1', seat: 0, from_turn: 1, to_turn: 1,
      turns: [{turn: 1, turn_player: 0, lp_start: [8000, 8000], lp_end: [7000, 8000], lines, line_count: 31, decision_count: 31}]}};
  };
  const longDecisions = (args) => {
    if (args.turn !== 1) return FIX.decisions;
    const row = FIX.decisions.summary.rows[0];
    const rows = Array.from({length: 31}, (_, i) => Object.assign({}, structuredClone(row), {k: i, turn: 1, options: []}));
    return {summary: {record: 'sample-1', seat: 0, turn: 1, rows}};
  };
  const {g, sent} = openAnalysis();
  settle(g, sent, {timeline: longTurn, decisions: longDecisions});
  g.act('games:ansection', el({'data-view': 'turns'}));
  g.act('games:traw', el({}));
  settle(g, sent, {timeline: longTurn, decisions: longDecisions});
  // The page shows 12 rows at a time: every page together draws the whole turn.
  const all = [];
  for (let i = 0; i < 3; i++) { all.push(g.panelHTML()); g.act('games:anpage', el({'data-dir': '1'})); }
  const ev = all.join('');
  assert.match(ev, /Event 31/, 'all 31 events of the turn are reachable');
  assert.doesNotMatch(ev, /\.\.\. \d+ more/, 'nothing is cut at 20 rows');
  g.act('games:anview', el({'data-view': 'decisions'}));
  settle(g, sent, {timeline: longTurn, decisions: longDecisions});
  const dec = [];
  for (let i = 0; i < 3; i++) { dec.push(g.panelHTML()); g.act('games:anpage', el({'data-dir': '1'})); }
  assert.match(dec.join(''), /D30/, 'all 31 decisions of the turn are reachable');
  const req = sent.find((m) => m.what === 'analysis' && m.args.tool === 'decisions' && m.args.turn === 1);
  assert.equal(req.args.limit, 31, 'the screen passes the turn’s full count');
});

test('the game page has an Analysis tile whose aria-label starts with its visible label', () => {
  const {g, sent} = feature();
  g.act('games:open', el({'data-id': 'sample-1'}));
  g.panelHTML();
  const req = sent.find((m) => m.what === 'game');
  g.onMessage({t: 'ask_data', key: req.key, result: page});
  const h = g.panelHTML();
  assert.match(h, /data-act="games:analysis"[^>]*aria-label="Analysis: /);
  assert.match(h, /<span>Analysis<\/span>/);
});

test('a hidden opponent card never shows a code or a name on the page', () => {
  const poison = (v) => {
    if (Array.isArray(v)) { v.forEach(poison); return v; }
    if (!v || typeof v !== 'object') return v;
    if (v.hidden === true || v.seen === 'hidden') { v.code = 987654321; v.name = 'SECRET CARD'; }
    for (const k of Object.keys(v)) poison(v[k]);
    return v;
  };
  const metrics = poison(structuredClone(FIX.game_metrics));
  const board = poison(structuredClone(FIX.board));
  const decisions = structuredClone(FIX.decisions);
  // The fixture's hidden options are all cardless (pass, End phase, a zone): add one face-down card in a zone.
  const firstRow = decisions.summary.rows.find((r) => r && typeof r === 'object' && (r.options || []).some((o) => o && o.hidden === true));
  firstRow.options.push({kind: 'activate', hidden: true, seen: 'hidden', loc: 'spell_zone'});
  poison(decisions);
  const {g, sent} = openAnalysis();
  settle(g, sent, {game_metrics: metrics, board, decisions});
  g.act('games:ansection', el({'data-view': 'turns'}));
  g.act('games:traw', el({}));
  g.act('games:anview', el({'data-view': 'decisions'}));
  settle(g, sent, {game_metrics: metrics, board, decisions});
  const rows = decisions.summary.rows.filter((r) => r && typeof r === 'object');
  const hiddenRow = rows.find((r) => (r.options || []).some((o) => o && o.hidden === true)) || rows[0];
  g.act('games:anchoice', el({'data-step': String(hiddenRow.k)}));
  g.act('games:topen', el({'data-turn': '1'}));
  settle(g, sent, {game_metrics: metrics, board, decisions});
  const h = g.panelHTML();
  assert.ok(h.includes('a face-down card'), 'the hidden cards are still shown as face-down');
  assert.doesNotMatch(h, /(pass|End phase|place) · a face-down card/i, 'a cardless action is not called a card');
  const leak = h.match(/.{160}(987654321|SECRET CARD).{60}/s); assert.ok(!leak, 'the renderer never trusts a hidden card’s fields: ' + (leak && leak[0]));
  assert.match(panelsHTML({summary: {continuous: [{card: {hidden: true, code: 987654321, name: 'SECRET CARD'}, text: ''}]}},
    {summary: {opponent_hand: {count: 1, unknown_slots: 1, slots: [{knowledge: 'unknown', code: 987654321, name: 'SECRET CARD'}], floating: [], maybe: []}}}),
    /a face-down card/);
  assert.doesNotMatch(panelsHTML({summary: {continuous: [{card: {hidden: true, code: 987654321, name: 'SECRET CARD'}}]}},
    {summary: {opponent_hand: {count: 1, unknown_slots: 1, slots: [{knowledge: 'unknown', code: 987654321, name: 'SECRET CARD'}], floating: [], maybe: []}}}),
    /987654321|SECRET CARD/);
});

test('Watch’s panels name the cards in hand and label each one in words', () => {
  const board = {summary: {continuous: [{card: {code: 89631139, name: 'Blue-Eyes White Dragon', seen: 'public'}, text: 'A text'}]}};
  const belief = {summary: {opponent_hand: {count: 3, known_slots: 1, unknown_slots: 2,
    slots: [{sequence: 0, knowledge: 'known', code: 97268402, name: 'Effect Veiler'}], floating: [{code: 10045474, name: 'Infinite Impermanence'}], maybe: [{code: 14558127, name: 'Ash Blossom'}]}}};
  const h = panelsHTML(board, belief);
  assert.match(h, /What applies now/);
  assert.match(h, /Blue-Eyes White Dragon/);
  assert.match(h, /A text/);
  assert.match(h, /What you know of their hand/);
  assert.match(h, /3 cards; 1 known, 2 not seen/);
  assert.match(h, /Effect Veiler/);
  assert.match(h, /in their hand, slot unknown/);
  assert.match(h, /maybe in their hand/);
  assert.match(h, /2 cards in their hand you have not seen/);
});

test('a chat block’s “Open the analysis” uses the app navigation, with no hidden #app control', () => {
  const calls = [];
  const {g} = feature({openAnalysis: (id) => calls.push(id)});
  // Any hidden control in #app would create an element: the app's callback must be the only path.
  const prev = globalThis.document;
  globalThis.document = {getElementById: () => null, createElement() { throw new Error('a hidden #app control was made'); }};
  try {
    g.act('games:analysis', el({'data-id': 'sample-1'}));
  } finally {
    globalThis.document = prev;
  }
  assert.deepEqual(calls, ['sample-1'], 'app.js’s ctx.openAnalysis opens that game’s analysis page');
  assert.match(g.panelHTML(), /Reading the game/, 'the page is open behind it');
});

test('the export sheet offers the analysis as text and carries the page’s words', () => {
  const {g, sent} = openAnalysis();
  settle(g, sent);
  g.act('games:xpanalysis', el({}));
  const h = g.panelHTML();
  assert.match(h, /Analysis as text|Text/);
  assert.match(h, /The analysis page's sections as plain text/);
});

test('the analysis text reads every turn whole, with progress in a live region', async () => {
  const {g, sent} = openAnalysis();
  settle(g, sent);
  g.act('games:xpanalysis', el({}));
  const reading = g.panelHTML();
  assert.match(reading, /role="status"[^>]*aria-live="polite"[^>]*>Reading turn 1 of 4…/, 'the sheet says where the read is');
  assert.match(reading, /data-act="games:xpmake"[^>]*disabled/, 'no text is offered before every turn is read');
  await settleAsync(g, sent);
  const done = g.panelHTML();
  assert.doesNotMatch(done, /Reading turn \d+ of \d+/, 'the read finishes');
  assert.doesNotMatch(done, /Could not read the analysis/, 'no read failed');
  for (const turn of [1, 2, 3, 4]) {
    assert.ok(sent.some((m) => m.what === 'analysis' && m.args.tool === 'timeline' && m.args.turn === turn && m.args.limit >= 2000),
      'turn ' + turn + ' events are read whole');
    assert.ok(sent.some((m) => m.what === 'analysis' && m.args.tool === 'decisions' && m.args.turn === turn && m.args.options_limit === 2000),
      'turn ' + turn + ' decisions ask for every option');
  }
});

test('a failed turn read stops the analysis text with its message and a Try again', async () => {
  const {g, sent} = openAnalysis();
  settle(g, sent);
  g.act('games:xpanalysis', el({}));
  await settleAsync(g, sent, {timeline: (a) => (a.turn === 2 ? 'ERROR' : FIX.timeline)});
  const h = g.panelHTML();
  assert.match(h, /Could not read the analysis: no saved game &quot;sample-1&quot;/, 'the server’s message is shown');
  assert.match(h, /data-act="games:xpanalysis"[^>]*>Try again/, 'the sheet offers an action');
  assert.match(h, /data-act="games:xpmake"[^>]*disabled/, 'no partial text is offered as whole');
  g.act('games:xpmake', el({}));
  assert.doesNotMatch(g.panelHTML(), /Text ready/, 'nothing is made from a failed read');
});

test('a decision with more than 20 options draws every option and the page asks for them', () => {
  const options = Array.from({length: 25}, (_, i) => ({kind: 'activate', seen: 'own', name: 'Option ' + (i + 1), code: 1000 + i}));
  const dec = {summary: {record: 'sample-1', seat: 0, turn: 1,
    rows: [{k: 0, step: {turn: 1, seat: 0, k: 0}, turn: 1, window: 'own_main', options, pick: 0, forced: false, judgeable: true}]}};
  const {g, sent} = openAnalysis();
  const over = {decisions: (a) => (a.turn === 1 ? dec : FIX.decisions)};
  settle(g, sent, over);
  g.act('games:ansection', el({'data-view': 'turns'}));
  g.act('games:traw', el({}));
  g.act('games:anview', el({'data-view': 'decisions'}));
  settle(g, sent, over);
  g.act('games:anchoice', el({'data-step': '0'}));
  const pages = [];
  for (let i = 0; i < 3; i++) { pages.push(g.panelHTML()); g.act('games:anoptpage', el({'data-dir': '1'})); }
  const h = pages.join('');
  assert.equal((h.match(/class="gm-opt /g) || []).length + (h.match(/class="gm-opt"/g) || []).length, 25, 'all 25 options are drawn across the option pages');
  assert.match(h, /Option 25/);
  const req = sent.find((m) => m.what === 'analysis' && m.args.tool === 'decisions' && m.args.turn === 1);
  assert.equal(req.args.options_limit, 2000, 'the screen asks for every option');
});
