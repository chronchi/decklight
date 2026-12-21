// Translations against the `en` source catalog (plan docs/plans/i18n.md, Gates 2): every translated message parses,
// uses exactly the source's argument names, keeps the source's select branches and an `other` plural branch, and a
// namespace a locale translates (a `web/i18n/<tag>/<namespace>.json` fragment) is complete, except the keys listed
// in `config/i18n/<tag>.english.tsv` (key<TAB>reason) as intentionally English.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { parse } from '../../web/lib/i18n.js';

const here = (p) => new URL(p, import.meta.url);
const read = (p) => readFileSync(here(p), 'utf8');
const LOCALES = JSON.parse(read('../../web/i18n/locales.json')).map((l) => l.tag).filter((tag) => tag !== 'en');
const fragments = (tag) => {
  const dir = here(`../../web/i18n/${tag}/`);
  if (!existsSync(dir)) return {};
  const out = {};
  for (const f of readdirSync(dir).filter((f) => f.endsWith('.json')).sort()) {
    out[f.replace(/\.json$/, '')] = JSON.parse(read(`../../web/i18n/${tag}/${f}`));
  }
  return out;
};
const EN = fragments('en');
const EN_KEYS = Object.assign({}, ...Object.values(EN));

/** The argument names of a message, as a sorted set, and its select nodes by name → sorted branch keys. */
function shape(nodes, out = { args: new Set(), selects: {}, plurals: [] }) {
  for (const node of nodes) {
    if (node.name !== undefined && ['arg', 'plural', 'select', 'number'].includes(node.type)) out.args.add(node.name);
    if (node.type === 'select') out.selects[node.name] = Object.keys(node.options).sort().join('|');
    if (node.type === 'plural') out.plurals.push(node.options);
    if (node.options) for (const branch of Object.values(node.options)) shape(branch, out);
  }
  return out;
}

function intentionallyEnglish(tag) {
  const path = `../../config/i18n/${tag}.english.tsv`;
  if (!existsSync(here(path))) return new Set();
  return new Set(read(path).split('\n').filter((l) => l && !l.startsWith('key\t')).map((l) => l.split('\t')[0]));
}

for (const tag of LOCALES) {
  const TR = fragments(tag);

  test(`${tag}: every translated message parses and matches the source's arguments`, () => {
    const bad = [];
    for (const [ns, messages] of Object.entries(TR)) {
      for (const [key, message] of Object.entries(messages)) {
        if (!(key in EN_KEYS)) { bad.push(`${ns}: ${key} is not an en key`); continue; }
        if (!key.startsWith(ns + '.')) bad.push(`${key} is in the ${ns} fragment`);
        let a, b;
        try { a = shape(parse(EN_KEYS[key])); b = shape(parse(message)); } catch (e) { bad.push(`${key}: ${e.message}`); continue; }
        const sa = [...a.args].sort().join(','), sb = [...b.args].sort().join(',');
        if (sa !== sb) bad.push(`${key}: args {${sb}} != en {${sa}}`);
        for (const [name, branches] of Object.entries(a.selects)) {
          if (b.selects[name] !== branches) bad.push(`${key}: select ${name} branches ${b.selects[name]} != en ${branches}`);
        }
        for (const options of b.plurals) if (!('other' in options)) bad.push(`${key}: plural without other`);
      }
    }
    assert.deepEqual(bad, []);
  });

  test(`${tag}: a translated namespace is complete (or the key is listed as intentionally English)`, () => {
    const english = intentionallyEnglish(tag);
    const missing = [];
    for (const ns of Object.keys(TR)) {
      if (ns === 'app' && Object.keys(TR[ns]).length <= 8 && !TR[ns]['app.settings.title']) continue; // language rows only, until the draft lands
      for (const key of Object.keys(EN[ns] || {})) if (!(key in TR[ns]) && !english.has(key)) missing.push(key);
    }
    assert.deepEqual(missing.slice(0, 20), [], `${missing.length} keys missing`);
  });
}
