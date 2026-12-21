// Locale loading and the start-up resolution order (docs/plans/i18n.md §2, §4; brief i18n-runtime steps 1-2, 7).
// The runtime is DOM-free: loadLocale takes the document/window and the module loader through its options, so the
// whole chain runs under `node --test` without a browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  fallbackCount, fmtNum, languageOptions, loadLocale, loadRegistry, locale, nativeName, normalizeTag,
  pseudoText, resolveTag, setLocale, t, PSEUDO,
} from '../../web/lib/i18n.js';
import ptBR from '../../web/i18n/pt-BR.js';

const REGISTRY = [
  { tag: 'en', native_name: 'English' },
  { tag: 'pt-BR', native_name: 'Português (Brasil)' },
  { tag: 'es', native_name: 'Español' },
];

const doc = () => ({ documentElement: { lang: '' } });
const windowStub = () => new EventTarget();

test('start resolution: ?lang= > stored > Android > navigator.languages > en', () => {
  const pick = (o) => resolveTag({ registry: REGISTRY, ...o });
  assert.equal(pick({ query: 'pt-BR', stored: 'en', android: 'en', languages: ['en'] }), 'pt-BR');
  assert.equal(pick({ stored: 'pt-BR', android: 'en', languages: ['en'] }), 'pt-BR');
  assert.equal(pick({ stored: 'system', android: 'pt-BR', languages: ['en'] }), 'pt-BR');
  assert.equal(pick({ android: 'pt-BR', languages: ['en'] }), 'pt-BR');
  assert.equal(pick({ stored: '', android: '', languages: ['fr-FR', 'pt-BR', 'en'] }), 'pt-BR');
  assert.equal(pick({}), 'en');
  // A stored tag that left the registry falls through to the platform instead of pinning a dead catalog.
  assert.equal(pick({ stored: 'xx-YY', android: 'es', languages: [] }), 'es');
  // The base language matches a listed regional tag; an unlisted region does not invent one.
  assert.equal(pick({ query: 'pt', languages: [] }), 'pt-BR');
  assert.equal(pick({ query: 'pt-PT', languages: [] }), 'pt-BR');
  assert.equal(pick({ query: 'de', languages: [] }), 'en');
});

test('the pseudo-locale is debug-only: ?lang=en-XA resolves to en without the flag', () => {
  assert.equal(resolveTag({ query: PSEUDO, registry: REGISTRY, debug: false }), 'en');
  assert.equal(resolveTag({ query: PSEUDO, registry: REGISTRY, debug: true }), PSEUDO);
  assert.equal(locale(), 'en', 'resolving a tag does not activate it');
});

test('normalizeTag, nativeName and the picker rows in en and pt-BR', () => {
  assert.equal(normalizeTag('PT-br', REGISTRY), 'pt-BR');
  assert.equal(normalizeTag('de', REGISTRY), null);
  assert.equal(nativeName('pt-BR', REGISTRY), 'Português (Brasil)');
  assert.equal(nativeName('fr', REGISTRY), 'fr');

  setLocale('en');
  const en = languageOptions(REGISTRY, 'en');
  assert.deepEqual(en.map((o) => o.value), ['system', 'en', 'pt-BR', 'es']);
  assert.equal(en[0].label, 'System default (English)');
  assert.equal(en[2].label, 'Português (Brasil)');
  assert.equal(en[2].lang, 'pt-BR');

  setLocale('pt-BR', ptBR);
  const pt = languageOptions(REGISTRY, 'pt-BR');
  assert.equal(pt[0].label, 'Padrão do sistema (Português (Brasil))');
  assert.equal(t('app.settings.language.app'), 'Idioma do app');
  assert.equal(t('app.settings.language.same'), 'Igual ao app');
  assert.equal(t('app.settings.language.english'), 'Inglês');
  assert.equal(t('app.settings.language.card'), 'Texto das cartas');
  assert.equal(t('app.settings.language.card_note'), 'O texto das cartas está em inglês por enquanto.');
  setLocale('en');
  assert.equal(t('app.settings.language.system', { name: 'English' }), 'System default (English)');
  assert.equal(t('app.settings.language.card_note'), 'Card text is in English for now.');
});

test('loadLocale imports a listed module, sets document.lang and emits exactly one i18n-change', async () => {
  const loaded = [];
  const page = doc();
  const win = windowStub();
  const events = [];
  win.addEventListener('i18n-change', (e) => events.push(e.detail.tag));
  const tag = await loadLocale('pt-BR', {
    registry: REGISTRY, document: page, window: win,
    load: async (wanted) => { loaded.push(wanted); return { default: { 'test.hello': 'Olá' } }; },
  });
  assert.equal(tag, 'pt-BR');
  assert.deepEqual(loaded, ['pt-BR']);
  assert.equal(page.documentElement.lang, 'pt-BR');
  assert.deepEqual(events, ['pt-BR']);
  assert.equal(t('test.hello'), 'Olá');
  assert.equal(locale(), 'pt-BR');

  // An unlisted tag falls back to en (and still imports nothing).
  const back = await loadLocale('de-DE', { registry: REGISTRY, document: doc(), window: windowStub(), load: async () => assert.fail('no import') });
  assert.equal(back, 'en');
});

test('fallback chain: tag -> base -> en, counted; an unlisted key stays the key', async () => {
  await loadLocale('pt-BR', {
    registry: REGISTRY, load: async () => ({ default: { 'test.base': 'Base do catálogo' } }),
  });
  setLocale('pt', { 'test.base': 'Base', 'test.only': 'Só' });
  setLocale('pt-BR', { 'test.base': 'Base do catálogo' });
  assert.equal(t('test.base'), 'Base do catálogo');
  assert.equal(fallbackCount(), 0);
  assert.equal(t('test.only'), 'Só');       // pt-BR -> pt
  assert.equal(fallbackCount(), 1);
  assert.equal(t('view.label.pass'), 'Pass'); // pt-BR -> pt -> en
  assert.equal(fallbackCount(), 2);
  const errors = [];
  const real = console.error;
  console.error = (...args) => errors.push(args.join(' '));
  try {
    assert.equal(t('no.such.key.at.all'), 'no.such.key.at.all');
  } finally {
    console.error = real;
  }
  assert.equal(errors.length, 1);
  setLocale('en');
});

test('en-XA: accented, ~35 % padded text with arguments and numbers intact', async () => {
  const win = windowStub();
  const tag = await loadLocale(PSEUDO, { registry: REGISTRY, pseudo: true, window: win, document: doc() });
  assert.equal(tag, PSEUDO);
  const shown = t('view.label.pass');
  assert.notEqual(shown, 'Pass');
  assert.ok(shown.length >= Math.ceil('Pass'.length * 1.35), shown);
  assert.match(shown, /[Á-ž]/);
  // ICU arguments are rendered, never accented (they are data, not UI copy).
  assert.match(t('view.zone.mzone', { side: 'you', col: 3 }), /3/);
  assert.match(fmtNum(4300), /4[.,]300/);
  const plain = pseudoText('Card text');
  assert.ok(plain.length >= Math.ceil('Card text'.length * 1.35));
  assert.match(plain, /Ć/);
  setLocale('en');
});

test('loadRegistry reads locales.json through fetch, once', async () => {
  let calls = 0;
  const list = await loadRegistry({ cache: false, fetch: async (url) => {
    calls += 1;
    assert.match(String(url), /i18n\/locales\.json$/);
    return { ok: true, status: 200, json: async () => REGISTRY };
  } });
  assert.deepEqual(list, REGISTRY);
  assert.equal(calls, 1);
});

test('the language change re-renders in place: no reload, no state reset', () => {
  const src = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
  const start = src.indexOf('async function setLanguage(');
  const end = src.indexOf('\n}\n', start);
  assert.ok(start >= 0 && end > start);
  const body = src.slice(start, end);
  assert.match(body, /await applyLocale\(next\)/);
  assert.doesNotMatch(src, /location\.reload/);
  assert.doesNotMatch(body, /resetGameUi|resetCues|msg = null|lobby = null/);
  const apply = src.slice(src.indexOf('async function applyLocale('), src.indexOf('\n}\n', src.indexOf('async function applyLocale(')));
  assert.match(apply, /if \(!opts \|\| !opts\.silent\) render\(\)/);
});
