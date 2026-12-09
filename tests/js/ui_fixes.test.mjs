// The 2026-12-05 app fixes, web half: reveal caption, long-press details target, Analysis Review,
// pass-until-end-of-turn. Pure renderers/helpers plus the Games feature (no browser).
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
globalThis.queueMicrotask = (f) => f();
globalThis.requestAnimationFrame = (f) => f();

const {cardHTML, thumbHTML} = await import('../../web/render/card.js');
const {confirmCaption} = await import('../../web/cues.js');
const {reviewPanelHTML} = await import('../../web/render/stats.js');
const {passChipHTML, passTurnMsg} = await import('../../web/render/board.js');
const {sheetHTML} = await import('../../web/render/hand.js');
const {gamesFeature} = await import('../../web/features/games/index.js');

const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const card = (over) => Object.assign({uid: 'u1', code: 14558128, name: 'Ash Blossom & Joyous Spring', faceup: true,
  pos: null, atk: 0, def: 1800, level: 3, rank: 0, link: 0, counters: 0, overlays: []}, over || {});
const review = {
  format: 3, model: 'tw40', auto_flags: false, winchance_kept: 67,
  counts: {Good: 2, Mistake: 1},
  decisions: [
    {k: 0, choice: 12, turn: 3, phase: 'main1', kind: 'activate', mark: 'Good', win_pts_lost: 4,
      your: {label: 'Activate Ash Blossom'}, agent: {label: 'Activate Ash Blossom'}},
    {k: 1, choice: 18, turn: 5, phase: 'battle', kind: 'attack', mark: 'Mistake', win_pts_lost: -6,
      your: {label: 'Attack directly'}, agent: {label: 'End the turn'}},
  ],
};

test('a revealed row carries one caption line; the full names stay in aria-label', () => {
  const c = confirmCaption([
    {code: 1, name: 'Ash Blossom & Joyous Spring'},
    {code: 2, name: 'Mitsurugi Great Purification'},
    {code: 3, name: 'Snake-Eyes Flamberge Dragon'},
  ]);
  assert.equal(c.text, 'Ash Blossom & Joyous Spring, Mitsurugi Great Purification, Snake-Eyes Flamberge Dragon');
  assert.equal(c.aria, 'Revealed: ' + c.text);
  assert.equal(confirmCaption([]).text, '');
});

test('the long-press target is the visible card itself; option thumbs carry their code', () => {
  assert.match(cardHTML(card(), {}), /data-uid="u1"[^>]*data-hold="detail"/);
  assert.doesNotMatch(cardHTML(card({uid: 'u2', code: 0, name: null, faceup: false}), {}), /data-hold/,
    'a face-down card has nothing to show');
  assert.doesNotMatch(cardHTML(card({uid: null}), {}), /data-hold/, 'no uid too');
  // An option row is a .thumb without a uid: the hold carries the code instead.
  const th = thumbHTML(card(), false, '', {hold: true});
  assert.match(th, /data-hold="detail"/);
  assert.match(th, /data-code="14558128"/);
  assert.doesNotMatch(thumbHTML(card(), false), /data-hold/, 'other thumbs are not hold targets');
  // The prompt row uses that form.
  const prompt = {kind: 'chain', text: 'Chain?', options: [
    {index: 0, verb: 'yes', label: 'Chain Ash Blossom', card: card()},
    {index: 1, verb: 'no', label: "Don't chain", card: null},
  ]};
  assert.match(sheetHTML(prompt, false, [], null, {}), /class="thumb"[^>]*data-hold="detail"[^>]*data-code="14558128"/);
});

test('the Analysis review renders saved-game rows, local filters and no live chrome', () => {
  const h = reviewPanelHTML(review, {winChance: true, filter: 'all', rowAct: 'games:watchat',
    filterAct: 'games:reviewfilter', showResult: false, emptyText: 'No review has been computed for this game.',
    autoFlags: review.auto_flags});
  assert.match(h, /data-act="games:watchat" data-choice="12"/);
  assert.match(h, /data-act="games:watchat" data-choice="18"/);
  assert.doesNotMatch(h, /data-reviewk|data-reviewfilter/, 'no live duel handlers inside Games');
  assert.doesNotMatch(h, /data-act="showresult"/, 'the Result button is live-only');
  assert.match(h, /data-act="games:reviewfilter" data-filter="mistakes"/);
  assert.match(h, /Win chance kept 67/);
  assert.match(h, /Auto-passes were not recorded for this game/);
  assert.match(h, /T5 · Attack directly/);
  // The live panel still uses its own anchors and shows Result when asked.
  const live = reviewPanelHTML(review, {winChance: false, filter: 'mistakes', showResult: true});
  assert.match(live, /data-reviewk="1"/);
  assert.match(live, /data-reviewfilter="mistakes"/);
  assert.match(live, /data-act="showresult"/);
  assert.doesNotMatch(live, /Win chance kept/, 'win chance off hides the win-chance-kept tag');
  // A saved game with no cache is not told to finish a game.
  assert.match(reviewPanelHTML(null, {emptyText: 'No review has been computed for this game.'}),
    /No review has been computed for this game/);
});

function feature() {
  const sent = [];
  const g = gamesFeature({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}});
  return {g, sent};
}

test('Games > Analysis asks for a Review with progress and a cancel, then draws Watch rows', () => {
  const {g, sent} = feature();
  g.act('games:analysis', el({'data-id': 'g1'}));
  g.panelHTML();
  g.act('games:ansection', el({'data-view': 'review'}));
  assert.match(g.panelHTML(), /Reviewing this game/);
  const ask = sent.find((m) => m.t === 'ask_data' && m.what === 'review');
  assert.ok(ask, 'the Review section asks what:"review"');
  assert.deepEqual(ask.args, {record: 'g1'});

  g.onMessage({t: 'ask_data', key: ask.key, progress: {done: 1, total: 2}});
  assert.match(g.panelHTML(), /Reviewing… 1\/2/);
  // A cancel that found no running job acknowledges `cancelled:false`; it must not stick on "Stopping…".
  g.onMessage({t: 'ask_data', key: ask.key, cancelled: false});
  assert.match(g.panelHTML(), /Reviewing… 1\/2/);
  assert.doesNotMatch(g.panelHTML(), /Stopping/);
  g.act('games:reviewcancel', el({'data-id': 'g1'}));
  const cancel = sent.find((m) => m.what === 'review_cancel');
  assert.ok(cancel, 'Cancel asks the server to stop');
  assert.equal(cancel.key, ask.key, 'Cancel carries the review job key so the server can stop it');
  assert.equal(cancel.args.record, 'g1');
  assert.match(g.panelHTML(), /Stopping/);
  g.onMessage({t: 'ask_data', key: ask.key, cancelled: true});
  assert.match(g.panelHTML(), /Stopping/);
  g.onMessage({t: 'ask_data', key: ask.key, error: 'stopped'});
  assert.match(g.panelHTML(), /Review stopped\./);
  assert.match(g.panelHTML(), /games:reviewretry/);

  // The reply lands in `data` (brief B's shape); a `result` is accepted too.
  g.onMessage({t: 'ask_data', key: ask.key, data: review});
  const h = g.panelHTML();
  assert.match(h, /data-act="games:watchat" data-choice="12"/);
  assert.match(h, /Win chance kept 67/);
  assert.match(h, /Auto-passes were not recorded/);
  assert.doesNotMatch(h, /data-act="showresult"/);
  // A local filter changes the list without sending a check or touching the live review.
  g.act('games:reviewfilter', el({'data-filter': 'mistakes'}));
  const filtered = g.panelHTML();
  assert.match(filtered, /data-choice="18"/);
  assert.doesNotMatch(filtered, /data-choice="12"/,
    'the Good row leaves the Mistakes+ list');
});

test('a failed Review says why and offers a retry', () => {
  const {g, sent} = feature();
  g.act('games:analysis', el({'data-id': 'g1'}));
  g.panelHTML();
  g.act('games:ansection', el({'data-view': 'review'}));
  g.panelHTML();
  const ask = sent.find((m) => m.what === 'review');
  g.onMessage({t: 'ask_data', key: ask.key, error: 'the model is busy'});
  assert.match(g.panelHTML(), /Could not review this game: the model is busy/);
  g.act('games:reviewretry', el({'data-id': 'g1'}));
  g.panelHTML();
  assert.equal(sent.filter((m) => m.what === 'review').length, 2, 'Try again asks once more');
});

test('pass-until-end-of-turn has a chip with Undo and a chain-prompt button', () => {
  const chip = passChipHTML(true);
  assert.match(chip, /Passing until end of turn/);
  assert.match(chip, /data-act="passturnoff"/);
  assert.match(chip, /Undo/);
  assert.equal(passChipHTML(false), '');
  assert.deepEqual(passTurnMsg(true), {t: 'pass_turn', on: true});
  assert.deepEqual(passTurnMsg(false), {t: 'pass_turn', on: false});
  const prompt = {kind: 'chain', text: 'Chain?', options: [{index: 1, verb: 'no', label: "Don't chain", card: null}]};
  const h = sheetHTML(prompt, false, [], null, {});
  assert.match(h, /data-act="passturn"/);
  assert.match(h, /Pass until end of turn/);
});
