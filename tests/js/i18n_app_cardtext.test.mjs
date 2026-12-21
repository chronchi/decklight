// Card text in the app language (plan docs/plans/i18n.md §6, brief i18n-extract-app step 2): the localized payload,
// the per-field English fallback with its "EN" marker, and the client's language-keyed cache and name resolver.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

import {setLocale} from '../../web/lib/i18n.js';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import
const {cardBody, cardTextHTML, enMarkHTML, isFallback} = await import('../../web/render/card.js');

const app = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');

test('an old payload without lang renders exactly its text (no marker, no wrapper)', () => {
  assert.equal(cardBody({text: 'Old English text'}), 'Old English text');
  assert.equal(cardTextHTML({name: 'Ash', text: 'Old English text', type_str: 'Tuner'}, null, ''), 'Old English text');
  assert.equal(cardTextHTML(null, null, 'falls back'), 'falls back');
  assert.equal(isFallback({text: 'x'}, 'desc', null), false, 'no active card language: never a fallback');
});

test('the localized payload uses desc, and a Pendulum card adds pend_desc under its heading', () => {
  setLocale('pt-BR', {'app.card.pendulum': 'Efeito Pêndulo', 'app.card.en_title': 'Ainda não traduzido; exibido em inglês'});
  const ct = {name: 'Dragão', text: 'texto do monstro', desc: 'texto do monstro', pend_desc: 'efeito de pêndulo',
    lang: {name: 'pt-BR', desc: 'pt-BR', pend_desc: 'pt-BR'}};
  assert.equal(cardBody(ct), 'texto do monstro');
  const html = cardTextHTML(ct, 'pt-BR', '', null);
  assert.match(html, /texto do monstro/);
  assert.match(html, /Efeito Pêndulo/);
  assert.match(html, /efeito de pêndulo/);
  assert.doesNotMatch(html, />EN</, 'a translated card carries no marker');
  assert.doesNotMatch(html, /lang="en"/);
});

test('only a field that fell back to English gets the EN marker and lang="en"', () => {
  setLocale('pt-BR', {'app.card.pendulum': 'Efeito Pêndulo', 'app.card.en_title': 'Ainda não traduzido; exibido em inglês'});
  const ct = {name: 'Dragão', text: 'English monster text', desc: 'English monster text',
    pend_desc: 'Efeito em português', lang: {name: 'pt-BR', desc: 'en', pend_desc: 'pt-BR'}};
  const html = cardTextHTML(ct, 'pt-BR', '', null);
  assert.equal((html.match(/>EN</g) || []).length, 1);
  assert.match(html, /<span lang="en">English monster text<\/span>/);
  assert.match(html, /title="Ainda não traduzido; exibido em inglês"/);
  assert.doesNotMatch(html, /<span lang="en">Efeito em português/);
  assert.equal(isFallback(ct, 'desc', 'pt-BR'), true);
  assert.equal(isFallback(ct, 'pend_desc', 'pt-BR'), false);
  assert.match(enMarkHTML(), /<abbr class="muted enmark"[^>]*lang="en"/);
});

test('the client caches card text by language, requests lang and clears the cache on a change', () => {
  // The request tag: English (or "Same as app" without a table) sends no lang; otherwise the listed tag.
  assert.match(app, /function cardTextLang\(\) \{\n  if \(cardLang === "en"\) return null;/);
  assert.match(app, /return locales\.includes\(app\) \? app : null;/);
  assert.ok(app.includes('const key = (lang || "") + "|" + code;'));
  assert.match(app, /if \(lang\) params\.set\("lang", lang\);/);
  assert.match(app, /fetch\("\/card\/" \+ code \+ \(q \? "\?" \+ q : ""\)\)/);
  // The name resolver reads the same language-keyed entry.
  assert.ok(app.includes('texts.get((cardTextLang() || "") + "|" + code)'));
  // A language or Card-text change drops the old entries.
  assert.match(app, /clearCardTexts\(\);\s+\/\/ names and text are in the card-text language/);
  assert.match(app, /clearCardTexts\(\);\n      render\(\);/);
  // The localized shape keeps desc/pend_desc and the per-field lang; the old payload keeps `text`.
  assert.match(app, /const text = typeof j\.desc === "string" \? j\.desc : \(j\.text \|\| ""\);/);
  assert.match(app, /pend_desc: typeof j\.pend_desc === "string" \? j\.pend_desc : "", lang: j\.lang \|\| null/);
});
