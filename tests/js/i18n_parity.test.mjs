// Parity: for every frame object that carries a `msg`, rendering the message must
// reproduce the English `text`/`label` the producer sends beside it (schema §1.7/§5.1).
//
// Frames come from the JSON files in FILES. P0-6 adds the 43 web/mock frames to this
// list; until some file carries a `msg`, the test skips instead of passing vacuously.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

import { msgText, setCardNameResolver, t } from '../../web/lib/i18n.js';

const FILES = ['frames-51.json'];

/** Depth-first walk of every object and array in a frame file. */
function* objects(value) {
  if (Array.isArray(value)) {
    for (const item of value) yield* objects(item);
  } else if (value && typeof value === 'object') {
    yield value;
    for (const item of Object.values(value)) yield* objects(item);
  }
}

test('every frame with a msg renders its own English text', (ctx) => {
  let checked = 0;
  let nested = 0;
  for (const file of FILES) {
    const data = JSON.parse(readFileSync(new URL(`./fixtures/i18n/${file}`, import.meta.url), 'utf8'));
    const cards = data.cards || {};
    // §5.4: a card argument is a passcode; the client renders the name.
    setCardNameResolver((code) => cards[String(code)] ?? (code ? `#${code}` : ''));
    for (const o of objects(data.frames)) {
      if (typeof o.msg !== 'string') continue;
      const shown = typeof o.text === 'string' ? o.text : typeof o.label === 'string' ? o.label : null;
      if (shown === null) {
        // A message-valued argument (§5.2): it has no text of its own, only a rendering.
        assert.equal(typeof msgText(o), 'string');
        nested += 1;
        continue;
      }
      assert.equal(msgText(o), shown, `${file}: ${o.msg} with ${JSON.stringify(o.args ?? {})}`);
      checked += 1;
    }
  }
  if (checked === 0) {
    ctx.skip('no frame carries msg yet; P0-6 adds the web/mock fixtures to FILES');
    return;
  }
  assert.ok(checked >= 10, `only ${checked} frame objects carry msg`);
  assert.ok(nested >= 1, 'the fixture exercises a nested message argument (§5.2)');
});

// P0-6: every mock frame in `web/mock/` is now in the new wire shape. Its `msg`/`args` must render
// back to the English `text`/`label` the frame carries, with card args resolved from the file's own
// card objects (§5.4). Nested message-valued args (§5.2: a chain prompt's `said`, a review note's
// `agent`) carry no text of their own and only need to render.
const MOCK_DIR = new URL('../../web/mock/', import.meta.url);
const DATA_FILES = new Set(['card-text.json', 'deckbuilder.json', 'deck-index.json']);

function collectCards(value, out) {
  if (Array.isArray(value)) {
    for (const item of value) collectCards(item, out);
  } else if (value && typeof value === 'object') {
    if (typeof value.code === 'number' && value.code && typeof value.name === 'string' && value.name) {
      out[String(value.code)] = value.name;
    }
    for (const item of Object.values(value)) collectCards(item, out);
  }
  return out;
}

test('every web/mock frame with a msg renders its own English', () => {
  let checked = 0;
  let nested = 0;
  const files = readdirSync(MOCK_DIR).filter((f) => f.endsWith('.json') && !DATA_FILES.has(f)).sort();
  assert.ok(files.length >= 39, `only ${files.length} mock frame files`);
  for (const file of files) {
    const data = JSON.parse(readFileSync(new URL(file, MOCK_DIR), 'utf8'));
    const cards = collectCards(data, {});
    setCardNameResolver((code) => cards[String(code)] ?? (code ? `#${code}` : ''));
    for (const o of objects(data)) {
      if (typeof o.msg !== 'string') continue;
      const shown = typeof o.text === 'string' ? o.text : typeof o.label === 'string' ? o.label : null;
      if (shown === null) {
        // A message-valued argument (§5.2): no text of its own, only a rendering.
        assert.equal(typeof msgText(o), 'string');
        nested += 1;
        continue;
      }
      assert.equal(msgText(o), shown, `${file}: ${o.msg} with ${JSON.stringify(o.args ?? {})}`);
      checked += 1;
    }
  }
  assert.ok(checked >= 100, `only ${checked} mock frame objects carry msg`);
  assert.ok(nested >= 1, 'the mocks exercise a nested message argument (§5.2)');
});

// The `decklight-analysis` dump (schema §3.7, P0-3): `config/i18n/analysis_cases.tsv` is written by the
// crate's `dump_analysis_cases` test from the timeline/step/key-turn frames it produces.
// The default card resolver is the crate's own fallback (`#<passcode>`), so no card map is needed.
test('the decklight-analysis dump renders its own English', () => {
  setCardNameResolver(undefined);
  const file = readFileSync(new URL('../../config/i18n/analysis_cases.tsv', import.meta.url), 'utf8');
  const lines = file.split('\n').filter((line) => line.length);
  assert.equal(lines.shift(), 'key\targs\ten');
  let checked = 0;
  for (const line of lines) {
    const [key, args, en] = line.split('\t');
    assert.equal(t(key, JSON.parse(args)), en, `${key} with ${args}`);
    checked += 1;
  }
  assert.ok(checked >= 40, `only ${checked} analysis cases`);
});

// The `decklight-view` dump (schema §2, P0-1): `config/i18n/view_cases.tsv` is written by the
// crate's `dump_view_cases` test from the frames it produces (key<TAB>args-json<TAB>en).
test('the decklight-view dump renders its own English', () => {
  setCardNameResolver(undefined);
  const file = readFileSync(new URL('../../config/i18n/view_cases.tsv', import.meta.url), 'utf8');
  const lines = file.split('\n').filter((line) => line.length);
  assert.equal(lines.shift(), 'key\targs\ten');
  let checked = 0;
  for (const line of lines) {
    const [key, args, en] = line.split('\t');
    assert.equal(t(key, JSON.parse(args)), en, `${key} with ${args}`);
    checked += 1;
  }
  assert.ok(checked >= 100, `only ${checked} view cases`);
});

// The `decklight-server` dump (schema §3, P0-2): `config/i18n/server_cases.tsv` is written by the crate's
// `dump_server_cases` test from the messages it puts on the wire (key<TAB>args-json<TAB>en).
test('the decklight-server dump renders its own English', () => {
  setCardNameResolver(undefined);
  const file = readFileSync(new URL('../../config/i18n/server_cases.tsv', import.meta.url), 'utf8');
  const lines = file.split('\n').filter((line) => line.length);
  assert.equal(lines.shift(), 'key\targs\ten');
  const keys = new Set();
  for (const line of lines) {
    const [key, args, en] = line.split('\t');
    assert.equal(t(key, JSON.parse(args)), en, `${key} with ${args}`);
    keys.add(key);
  }
  assert.ok(lines.length >= 200, `only ${lines.length} server cases`);
  for (const key of ['server.review.missed_note', 'server.export.header', 'ask.err.stopped']) {
    assert.ok(keys.has(key), `the dump carries ${key}`);
  }
});
