// Settings › Language rows and language transport, at their sources (brief i18n-runtime steps 3-4, 7): the markup
// uses the approved mock's classes, the first client frame and the Ask/export requests carry `lang`, and the Android
// event only moves the page while the in-app choice is "system".
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
const fn = (name) => {
  const start = src.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name + ' exists');
  const end = src.indexOf('\n}\n', start);
  assert.ok(end > start, name + ' has a body');
  return src.slice(start, end);
};

test('General puts the language rows above Theme', () => {
  const settings = fn('settingsHTML');
  const general = settings.slice(settings.indexOf('id="set-general"'), settings.indexOf('id="set-gameplay"'));
  const at = general.indexOf('languageRowsHTML()');
  assert.ok(at > 0, 'the rows are rendered in General');
  assert.ok(at < general.indexOf('id="set-theme"'), 'above Theme');
});

test('the rows reuse the approved picker classes and catalog keys', () => {
  const rows = fn('languageRowsHTML');
  assert.match(rows, /class="pickbtn/);
  assert.match(rows, /class="pickpanel"/);
  assert.match(rows, /class="deckrow/);
  assert.match(rows, /role="listbox"/);
  assert.match(rows, /role="option"/);
  assert.match(rows, /data-act="langset"/);
  assert.match(rows, /data-act="cardset"/);
  for (const key of ['app', 'system_short', 'hint', 'card', 'same', 'english', 'card_note']) {
    assert.ok(rows.includes(`t("app.settings.language.${key}"`), key + ' comes from the catalog');
  }
  assert.match(rows, /lobby\.card_locales/);
  assert.match(rows, /Array\.isArray\(lobby && lobby\.card_locales\)/);
});

test('the first client frame and the Ask/export requests carry the resolved language', () => {
  const send = fn('sendSettings');
  assert.match(send, /t: "settings"/);
  assert.match(send, /lang: locale\(\)/);
  const onOpen = src.slice(src.indexOf('onOpen() {'), src.indexOf('onDrop()'));
  assert.match(onOpen, /sendSettings\(\)/, 'every (re)connect sends it');
  assert.match(src, /const withLang = \(m\) => \(m && \(m\.t === "ask_send" \|\| m\.t === "ask_data"\)\)/);
  assert.match(src, /askFeature\(\{send: \(m\) => \{ if \(ws\) ws\.send\(withLang\(m\)\); \}/);
  assert.match(src, /gamesFeature\(\{send: \(m\) => \{ if \(ws\) ws\.send\(withLang\(m\)\); \}/);
  assert.match(src, /Object\.assign\(\{\}, m, \{lang: locale\(\)\}\)/);
});

test('Android decklight-locale only moves the page while the choice is system', () => {
  const at = src.indexOf('window.addEventListener("decklight-locale"');
  const listener = src.slice(at, at + 600);
  assert.match(listener, /appLang !== "system"/);
  assert.match(listener, /applyLocale\(tag\)/);
  const set = fn('setLanguage');
  assert.match(set, /localeBridge\.set\(/);
  assert.match(set, /wanted = value === "system" \? "" : value/);
});
