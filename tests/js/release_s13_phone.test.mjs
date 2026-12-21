// The v0.4.0 phone fixes (user 2026-12-09): the games list's text was laid out by the turn chart's axis rule (bug 1),
// a 64-character review model key widened the Analysis page (bug 2), and a replay, a second document, could not
// learn the main screen's card-art choice (bug 4).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
globalThis.queueMicrotask = (f) => f();
globalThis.requestAnimationFrame = (f) => f();
const {gamesFeature} = await import('../../web/features/games/index.js');
const {artNotice, ART_NOTE_MS} = await import('../../web/features/games/watch.js');

const el = (attrs) => ({getAttribute: (k) => (k in attrs ? attrs[k] : null)});
const gamesCss = readFileSync(new URL('../../web/features/games/games.css', import.meta.url), 'utf8');
const appCss = readFileSync(new URL('../../web/styles.css', import.meta.url), 'utf8');
const fullModel = 'e72b00474def2e30993f2dac2a2a03caf6cd8e9f46d32683a1cb2f4f0a6bd123';

function feature() {
  const sent = [];
  const g = gamesFeature({send: (m) => sent.push(m), render: () => {}, mock: false, play: () => {}, ask: () => {}});
  return {g, sent};
}
const list = {filter: 'all', more: false, total: 1, stats: {days: 30, total: {games: 1, wins: 1, losses: 0, win_rate: 100}, first: [], deck: [], opponent_deck: []},
  games: [{id: 'g1', when: new Date().toISOString(), your_deck: 'Blue-Eyes', opponent_deck: 'Branded', opponent: 'bot',
    you_went: 'first', result: 'you won', turns: 7, kind: 'duel', lp: [[8000, 8000], [8000, 0]]}],
  samples: [{id: 'sample-1', sample: true, your_deck: 'Blue-Eyes', opponent_deck: 'Branded', you_went: 'first', turns: 4,
    lp: [[8000, 8000], [0, 8000]]}]};

test('the list row text keeps its own column layout; only the turn chart axis uses absolute labels', () => {
  assert.match(gamesCss, /\.gm-tx \{ display: flex; flex-direction: column; min-width: 0; \}/,
    'the row title/subtitle stay a flex column');
  assert.doesNotMatch(gamesCss, /\.gm-tx span\b/, 'the chart rule must not position the row spans');
  assert.match(gamesCss, /\.gm-taxis span\b/, 'the chart axis has its own class');
  assert.match(gamesCss, /\.gm-ti \{[^}]*overflow-wrap: anywhere/);
  assert.match(gamesCss, /\.gm-mi \{[^}]*overflow-wrap: anywhere/);
});

test('the list rows render title, SAMPLE badge and subtitle as separate stacked lines', () => {
  const {g, sent} = feature();
  g.panelHTML();
  g.onMessage({t: 'ask_data', key: sent[0].key, result: list});
  const h = g.panelHTML();
  assert.match(h, /<span class="gm-tx"><span class="gm-ti">Blue-Eyes vs Branded<\/span>/);
  assert.match(h, /<span class="gm-mi">Bot vs bot · 4 turns · went 1st<\/span><\/span>/);
  assert.match(h, /<span class="gm-res gm-s" aria-hidden="true">SAMPLE<\/span>/);
});

test('a long review model key is shortened and any long note wraps instead of widening the page', () => {
  const {g, sent} = feature();
  g.act('games:analysis', el({'data-id': 'g1'}));
  g.panelHTML();
  g.act('games:ansection', el({'data-view': 'review'}));
  g.panelHTML();
  const ask = sent.find((m) => m.t === 'ask_data' && m.what === 'review');
  g.onMessage({t: 'ask_data', key: ask.key, data: {model: fullModel, counts: {}, decisions: [], auto_flags: true}});
  const h = g.panelHTML();
  assert.match(h, /Reviewed with e72b00474def…\./);
  assert.doesNotMatch(h, /Reviewed with e72b00474def2e30/);
  assert.match(h, /title="e72b00474def2e30[^"]*"/, 'the full key is still in the title');
  assert.match(gamesCss, /\.gm-note \{[^}]*overflow-wrap: anywhere/);
  assert.match(appCss, /\.lscroll \{[^}]*overflow-x: clip/);
});

test('Watch explains art that waits for Wi-Fi, and stays quiet when art is on/saved', () => {
  assert.equal(ART_NOTE_MS, 12000);
  assert.match(artNotice({state: 'waiting_wifi', have: 12, total: 100}, true), /waits for Wi-Fi[\s\S]*Download on mobile data/);
  assert.equal(artNotice({state: 'waiting_wifi', have: 12, total: 100}, false), '', 'art off: no note');
  assert.equal(artNotice({state: 'done', have: 100, total: 100}, true), '');
  assert.equal(artNotice({state: 'waiting_wifi', have: 100, total: 100}, true), '', 'all saved: no note');
  assert.equal(artNotice(null, true), '');
  // The replay document cannot see the main document's state: the player carries it, and app.js reads it.
  const player = readFileSync(new URL('../../web/lib/player.js', import.meta.url), 'utf8');
  const app = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
  assert.match(player, /cardart=" \+ \(cardArtOn\(\) \? "1" : "0"\)/);
  assert.match(app, /const artParam = qs\.get\("cardart"\);/);
  assert.match(app, /if \(artParam === "0" \|\| artParam === "1"\) \{ cardArt = artParam === "1"; cardArtChosen = true; \}/);
});

test('the error notice has a dismiss control and a timeout', () => {
  const app = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
  assert.match(app, /const NOTICE_MS = 12000;/);
  assert.match(app, /function showNotice\(text\)/);
  assert.match(app, /banner\.dataset\.notice = "1"/);
  assert.match(app, /banner-x" aria-label="' \+\n    esc\(t\("app\.common\.dismiss"\)\)/);
  assert.match(app, /showNotice\(msgText\(msg\) \|\| t\("app\.notice\.generic"\)\)/);
  assert.match(app, /showNotice\(msgText\(m\) \|\| t\("app\.notice\.generic"\)\)/);
  assert.match(appCss, /#banner \.banner-x \{[^}]*min-width: 44px; min-height: 44px/);
});
