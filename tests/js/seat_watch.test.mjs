// A saved online room duel (a `seat` record) reaches Watch as the same play-screen frames a full record's replay
// sends: `web/lib/player.js` and Watch read `frames` only, never the record's kind (plan 2026-12-11-online-rooms §8.2,
// gate G7). The Rust opener's own test builds these frames from tests/fixtures/seat/live4-duel.match.json.gz.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {framesOf, Player} = await import('../../web/lib/player.js');
const {exportSheet} = await import('../../web/features/games/export.js');

const here = (p) => new URL(p, import.meta.url);
const source = (p) => readFileSync(here(p), 'utf8');

// One frame of a seat record as the server sends it: the play screen's `state`, from the viewer's own stream. No
// `kind`, no seats, nothing a full record's frames do not carry.
const seatFrame = (k, turn) => ({
  t: 'state',
  view: {
    turn, phase: 'main1', turn_player: 'you',
    you: {lp: 8000, deck: 35, extra_count: 15, hand: [], mzone: [null, null, null, null, null], emz: [null, null],
      szone: [null, null, null, null, null], field: null, gy: [], banished: [], extra: []},
    bot: {lp: 8000, deck: 35, extra_count: 15, hand: [null, null, null, null, null], mzone: [null, null, null, null, null],
      emz: [null, null], szone: [null, null, null, null, null], field: null, gy: [], banished: [], extra: []},
    chain: [],
  },
  prompt: null, log: [], cues: [], stats: null, thinking: null,
  result: k === 3 ? {winner: 'Blue-Eyes', reason: 'win'} : null,
  caption: k === 0 ? null : {actor: 'Blue-Eyes', text: 'Normal Summons Sage with Eyes of Blue'},
  names: ['Blue-Eyes', 'opponent'], turn, choice: k, stop: k === 0 || k === 3,
});

test('a seat record\'s frames are the player\'s frames: same shape, no kind, nothing to branch on', () => {
  const frames = [seatFrame(0, 1), seatFrame(1, 1), seatFrame(2, 2), seatFrame(3, 2)];
  // `games:watch` replies `{frames, title, day, last_turn, you_went}` (a seat record adds `seat` for the sheet); the
  // player takes the list, whatever the record was.
  assert.equal(framesOf({frames, title: {text: 'Blue-Eyes vs opponent'}, last_turn: 2}), frames, 'the same list, unchanged');
  assert.equal(framesOf(frames), frames, 'a bare array still works (the old replay route)');
  for (const f of frames) {
    assert.equal(f.t, 'state');
    for (const key of ['view', 'prompt', 'log', 'cues', 'stats', 'thinking', 'result', 'caption', 'names', 'turn', 'choice', 'stop']) {
      assert.ok(key in f, `a play-screen frame carries ${key}`);
    }
    assert.ok(!('kind' in f) && !('seats' in f) && !('record' in f), 'no record kind or seat model leaks into the frames');
  }
  // The screen reads exactly these: the board, the log built from frames 0..i, the cues of the frame, its stop.
  assert.equal(frames[2].turn, 2);
  assert.equal(frames[0].stop, true, 'a turn starts on a stop');
  assert.equal(frames[3].result.winner, 'Blue-Eyes');
});

test('Watch and the player never ask how the record was saved', () => {
  for (const file of ['../../web/lib/player.js', '../../web/features/games/watch.js']) {
    const src = source(file);
    assert.doesNotMatch(src, /\.kind\b/, `${file} must not branch on a record kind`);
    assert.doesNotMatch(src, /kind\s*(===|==|!==|!=)/, `${file} must not compare a record kind`);
  }
  assert.match(source('../../web/features/games/watch.js'), /framesOf\(r\)/, 'Watch takes the reply through framesOf');
});

test('the player embeds snapshot fonts as CSS data URLs', async (t) => {
  const data = 'data:font/woff2;base64,d09GMg==';
  const fetch = t.mock.method(globalThis, 'fetch', async () => ({ok: true, blob: async () => new Blob()}));
  const previous = globalThis.FileReader;
  globalThis.FileReader = class {
    readAsDataURL() {
      this.result = data;
      this.onload();
    }
  };
  try {
    const doc = {
      baseURI: 'http://localhost/',
      styleSheets: [{cssRules: [{cssText: '@font-face { src: url("fonts/atkinson.woff2"); }'}]}],
    };
    const css = await Player.prototype.styles.call({css: null}, doc);
    assert.equal(css, `@font-face { src: url(${data}); }`);
    assert.equal(fetch.mock.calls[0].arguments[0], 'http://localhost/fonts/atkinson.woff2');
  } finally {
    globalThis.FileReader = previous;
  }
});

test('the Export sheet omits the EDOPro replay for a seat record and says why', () => {
  const sent = [];
  const xp = exportSheet({send: (m) => sent.push(m), render: () => {}, mock: true});
  xp.open({ids: ['01a2674c-10c0-7ee2-85f8-3bf160049e5a'], info: {seat: true, lastTurn: 36}, turn: 1, play: null, what: 'turn'});
  const h = xp.html();
  assert.doesNotMatch(h, /data-f="yrp"/, 'no .yrpX row for a seat record');
  assert.match(h, /saved as one seat&#39;s stream|saved as one seat's stream/, 'the sheet says why');
  assert.match(h, /data-f="txt"/, 'the text export stays');

  // A full record's sheet still offers it.
  const full = exportSheet({send: () => {}, render: () => {}, mock: true});
  full.open({ids: ['g1'], info: {lastTurn: 7}, turn: 1, play: null, what: 'turn'});
  assert.match(full.html(), /EDOPro replay/, 'a full record keeps its replay row');
});
