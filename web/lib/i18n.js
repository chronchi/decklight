// Localization runtime: an ICU MessageFormat subset and the catalog fallback chain.
// Pure ES module: no DOM, no dependencies. Messages live in web/i18n/<tag>/*.json,
// merged into web/i18n/<tag>.js by scripts/app/i18n_build.py.
//
// Supported ICU subset (docs/plans/i18n-phase0-schema.md §5.3):
//   {name}                              an argument, rendered verbatim
//   {n, plural, one {…} other {…}}      Intl.PluralRules; `#` is the number
//   {x, select, a {…} other {…}}        a string-keyed choice
//   {x, number}                         Intl.NumberFormat (grouping)
//   {x, number, signed1}                sign always, one decimal (pp)
//   '{' … '}'                           a quoted literal; '' is one apostrophe
// Arguments may be message objects ({msg, args}), rendered before substitution (§5.2).
// A `card` or `target` number is a passcode (§1.5), turned into a name by the
// resolver the client installs (default: "#<code>").

import en from '../i18n/en.js';

/** Registered catalogs by tag (excluding `en`, which is the generated module). */
const catalogs = new Map();
/** Parsed messages, keyed by their source text. */
const parsed = new Map();
/** Intl.PluralRules per locale tag. */
const plurals = new Map();
/** Keys already reported as missing from `en`, so one bug logs once. */
const reported = new Set();

const PSEUDO_TAG = 'en-XA';
let activeTag = 'en';
let fallbacks = 0;
let nameOf = (code) => (code ? `#${code}` : '');

/**
 * Install the card-passcode → name resolver used for `{card}` / `{target}` args.
 * The client wires this to its card cache (web/lib/cards.js); the default prints "#code".
 */
export function setCardNameResolver(fn) {
  nameOf = typeof fn === 'function' ? fn : (code) => (code ? `#${code}` : '');
}

/** The active BCP 47 tag. */
export function locale() {
  return activeTag;
}

/** How many lookups fell back to another catalog since the locale was set. */
export function fallbackCount() {
  return fallbacks;
}

/**
 * Activate `tag` and, when given, register `catalog` (a `{key: message}` object) under it.
 * Lookup order is `tag` → its base language (`pt-BR` → `pt`) → `en`.
 */
export function setLocale(tag, catalog) {
  if (typeof tag !== 'string' || !tag) throw new Error('i18n: locale tag must be a non-empty string');
  if (catalog !== undefined) catalogs.set(tag, catalog || {});
  activeTag = tag;
  fallbacks = 0;
}

// ---------------------------------------------------------------- locale loading (docs/plans/i18n.md §2, §4)

/** The debug-only pseudo-locale: accented, ~35 % padded `en` to expose hard-coded strings and clipping. */
export const PSEUDO = PSEUDO_TAG;

/** `web/i18n/locales.json`, once per page: `[{tag, native_name}, …]`. */
let registryCache = null;

/**
 * Load the shipped-locale registry (`web/i18n/locales.json`). Cached; `opts.fetch` and `opts.cache = false` exist for
 * tests and for a page served from `file:`.
 */
export async function loadRegistry(opts = {}) {
  if (registryCache && opts.cache !== false) return registryCache;
  const fetchImpl = opts.fetch || (typeof fetch === 'function' ? fetch : null);
  if (!fetchImpl) throw new Error('i18n: no fetch to load locales.json');
  const response = await fetchImpl(new URL('../i18n/locales.json', import.meta.url));
  if (!response || !response.ok) throw new Error(`i18n: locales.json HTTP ${response ? response.status : '?'}`);
  const list = await response.json();
  if (!Array.isArray(list) || !list.length || !list.every((l) => l && typeof l.tag === 'string' && l.tag)) {
    throw new Error('i18n: locales.json must be a non-empty array of {tag, native_name}');
  }
  registryCache = list;
  return list;
}

/** The listed tag matching `tag` exactly, else the first listed tag with the same base language; null when none. */
export function normalizeTag(tag, registry) {
  if (typeof tag !== 'string' || !tag.trim() || !Array.isArray(registry)) return null;
  const want = tag.trim().toLowerCase();
  const exact = registry.find((l) => l.tag.toLowerCase() === want);
  if (exact) return exact.tag;
  const base = want.split('-')[0];
  const same = registry.find((l) => l.tag.toLowerCase().split('-')[0] === base);
  return same ? same.tag : null;
}

/**
 * The tag to start in (§2 resolution order): `?lang=` > stored `ygo-lang` (a tag, or `system`) > the Android per-app
 * locale > `navigator.languages` > `en`. A value that is not a listed tag falls through; `en-XA` needs `debug`.
 */
export function resolveTag({ query, stored, android, languages, registry = [], debug = false } = {}) {
  const pick = (tag) => {
    if (!tag) return null;
    if (typeof tag === 'string' && tag.trim().toLowerCase() === PSEUDO_TAG.toLowerCase()) {
      return debug ? PSEUDO_TAG : 'en';
    }
    return normalizeTag(tag, registry) || null;
  };
  if (query) return pick(query) || 'en';
  if (stored && stored !== 'system') {
    const tag = pick(stored);
    if (tag) return tag;
  }
  const androidTag = pick(android);
  if (androidTag) return androidTag;
  for (const language of languages || []) {
    const tag = pick(language);
    if (tag) return tag;
  }
  return 'en';
}

/** The native name of a listed tag (the tag itself when it is not listed). */
export function nativeName(tag, registry) {
  const entry = (registry || []).find((l) => l.tag === tag);
  return entry ? entry.native_name || entry.tag : tag;
}

/**
 * The App-language picker's rows (one implementation for Settings and tests): "System default (<native name>)" then
 * every listed locale by its native name. `translate` defaults to `t`, so the caller's active catalog decides.
 */
export function languageOptions(registry, resolved, translate = t) {
  const rows = [{value: 'system', label: translate('app.settings.language.system', { name: nativeName(resolved, registry) }), lang: ''}];
  for (const entry of registry || []) {
    rows.push({value: entry.tag, label: entry.native_name || entry.tag, lang: entry.tag});
  }
  return rows;
}

/**
 * Activate a listed locale: import its generated module (`web/i18n/<tag>.js`), register it, set
 * `document.documentElement.lang` and emit one `i18n-change` event. A tag that is not listed falls back to its base
 * language and then `en`; `en-XA` is accepted only with `opts.pseudo` (the debug build's flag).
 * `opts.registry`, `opts.load`, `opts.document` and `opts.window` exist so `node --test` can drive it without a DOM.
 */
export async function loadLocale(tag, opts = {}) {
  const registry = opts.registry || await loadRegistry(opts);
  const wantsPseudo = typeof tag === 'string' && tag.trim().toLowerCase() === PSEUDO_TAG.toLowerCase();
  let chosen = wantsPseudo ? (opts.pseudo ? PSEUDO_TAG : 'en') : normalizeTag(tag, registry);
  if (!chosen) chosen = 'en';
  if (chosen === 'en') {
    setLocale('en');
  } else if (chosen === PSEUDO_TAG) {
    setLocale(PSEUDO_TAG);   // every lookup falls back to `en`, rendered accented and padded
  } else {
    const mod = await (opts.load ? opts.load(chosen) : import('../i18n/' + chosen + '.js'));
    setLocale(chosen, (mod && mod.default) || {});
  }
  const doc = opts.document || (typeof document !== 'undefined' ? document : null);
  if (doc && doc.documentElement) {
    doc.documentElement.lang = chosen;
    if (doc.documentElement.setAttribute) doc.documentElement.setAttribute('lang', chosen);
  }
  const win = opts.window || (typeof window !== 'undefined' ? window : null);
  if (win && typeof win.dispatchEvent === 'function' && typeof CustomEvent === 'function') {
    win.dispatchEvent(new CustomEvent('i18n-change', { detail: { tag: chosen } }));
  }
  return chosen;
}

/** Accented, ~35 % padded text for the `en-XA` pseudo-locale; arguments and numbers stay as they are rendered. */
const ACCENTS = {
  a: 'á', b: 'ƀ', c: 'ć', d: 'đ', e: 'é', f: 'ƒ', g: 'ğ', h: 'ĥ', i: 'í', j: 'ĵ', k: 'ķ', l: 'ĺ', m: 'ɱ',
  n: 'ñ', o: 'ó', p: 'þ', q: 'ǫ', r: 'ŕ', s: 'š', t: 'ţ', u: 'ú', v: 'ṽ', w: 'ŵ', x: 'ẋ', y: 'ý', z: 'ž',
  A: 'Á', B: 'Ɓ', C: 'Ć', D: 'Đ', E: 'É', F: 'Ƒ', G: 'Ğ', H: 'Ĥ', I: 'Í', J: 'Ĵ', K: 'Ķ', L: 'Ĺ', M: 'Ṁ',
  N: 'Ñ', O: 'Ó', P: 'Þ', Q: 'Ǫ', R: 'Ŕ', S: 'Š', T: 'Ţ', U: 'Ú', V: 'Ṽ', W: 'Ŵ', X: 'Ẋ', Y: 'Ý', Z: 'Ž',
};

export function pseudoText(text) {
  if (!text || !/[A-Za-z]/.test(text)) return text;
  let out = '';
  for (const c of text) out += ACCENTS[c] || c;
  return out + ' ' + '·'.repeat(Math.max(1, Math.ceil(text.length * 0.35)));
}

/** `tag`, its base language and `en`, without repeats. */
function chain(tag) {
  const out = [tag];
  const base = tag.split('-')[0];
  if (base && base !== tag) out.push(base);
  if (!out.includes('en')) out.push('en');
  return out;
}

/** The message source for `key` in the active locale, or null. */
function lookup(key) {
  for (const tag of chain(activeTag)) {
    const catalog = tag === 'en' ? en : catalogs.get(tag);
    if (catalog && Object.prototype.hasOwnProperty.call(catalog, key)) {
      if (tag !== activeTag) fallbacks += 1;
      return catalog[key];
    }
  }
  return null;
}

/**
 * Format `key` with `args` in the active locale. A missing `en` key is a bug:
 * it is logged once and the key itself is returned (tests treat that as a failure).
 */
export function t(key, args = {}) {
  const source = lookup(key);
  if (source === null) {
    if (!reported.has(key)) {
      reported.add(key);
      console.error(`i18n: missing key ${key}`);
    }
    return key;
  }
  return render(parse(source), args || {}, activeTag, null);
}

/** The text of a frame value: `{msg, args}` renders; a bare `{text}` is untranslatable content. */
export function msgText(o) {
  if (!o) return '';
  if (!o.msg) return o.text || '';
  return t(o.msg, messageArgs(o));
}

/**
 * The frame's own card object carries the current name (`option.card`); when an arg names that
 * card by passcode, hand the renderer the object too, so a label never flashes "#code" while the
 * per-code cache loads (§5.4 source 1). Otherwise the cache/resolver decides.
 */
function messageArgs(o) {
  const args = o.args || {};
  if (!o.card || typeof o.card.name !== 'string' || !o.card.name || args.card == null) return args;
  return Object.assign({}, args, {card: {code: o.card.code || 0, name: o.card.name}});
}

/**
 * Accept both wire shapes Phase 0 sees: a bare string (old mocks) or a Text object `{text, msg, args}`.
 * Empty `msg` (servers that always emit the field) falls back to `text`, like an absent one.
 */
export function asText(v) {
  if (v === undefined || v === null) return '';
  if (typeof v === 'string') return v;
  if (typeof v === 'number') return String(v);
  return v.msg ? t(v.msg, messageArgs(v)) : (v.text ?? '');
}

/** A field that is a Text object under another name (`label`, `title`, `rule`, `error`, `message`). */
export function fieldText(o, field = 'text') {
  if (o === undefined || o === null) return '';
  if (typeof o === 'string') return o;
  if (typeof o === 'number') return String(o);
  return o.msg ? t(o.msg, messageArgs(o)) : (o[field] ?? '');
}

/** The message key of a Text object (empty for a bare string or an absent key). */
export function msgKey(o) {
  return o && typeof o === "object" && typeof o.msg === "string" ? o.msg : '';
}

/** `msgText` as HTML: escaped, and wrapped in `<span lang="en">` when there is no `msg` (WCAG 3.1.2). */
export function textHTML(o) {
  if (o && o.msg) return esc(msgText(o));
  return '<span lang="en">' + esc(o ? o.text : '') + '</span>';
}

/** `fieldText` as HTML, with the same `lang="en"` wrapper for untranslatable data. */
export function fieldHTML(o, field = 'text') {
  if (o && o.msg) return esc(fieldText(o, field));
  return '<span lang="en">' + esc(o ? (o[field] ?? '') : '') + '</span>';
}

function esc(text) {
  return String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}

/** A number in the active locale (grouping and digits). */
export function fmtNum(value, options) {
  return new Intl.NumberFormat(activeTag, options).format(value);
}

/** A date in the active locale; accepts a Date or anything `new Date` reads. */
export function fmtDate(value, options) {
  const date = value instanceof Date ? value : new Date(value);
  return new Intl.DateTimeFormat(activeTag, options).format(date);
}

// ---------------------------------------------------------------- parser

/**
 * Parse a message into nodes: `text`, `arg`, `plural`, `select`, `pound`.
 * Throws on a syntax error or an unsupported argument type, so a catalog typo fails a test.
 */
export function parse(source) {
  if (parsed.has(source)) return parsed.get(source);
  if (typeof source !== 'string') throw new Error('i18n: message must be a string');
  const at = { src: source, i: 0 };
  const nodes = block(at, false, false);
  if (at.i !== source.length) throw new Error(`i18n: unexpected "}" at ${at.i} in ${JSON.stringify(source)}`);
  parsed.set(source, nodes);
  return nodes;
}

/** Text and placeholders up to the closing brace of a plural/select branch (or the end). */
function block(at, nested, inPlural) {
  const out = [];
  let text = '';
  const flush = () => {
    if (text) out.push({ type: 'text', value: text });
    text = '';
  };
  while (at.i < at.src.length) {
    const c = at.src[at.i];
    if (c === '}') {
      if (!nested) throw new Error(`i18n: unexpected "}" at ${at.i} in ${JSON.stringify(at.src)}`);
      break;
    }
    if (c === '{') {
      flush();
      out.push(argument(at, inPlural));
      continue;
    }
    if (c === '#') {
      if (inPlural) {
        flush();
        out.push({ type: 'pound' });
        at.i += 1;
        continue;
      }
      text += c;
      at.i += 1;
      continue;
    }
    if (c === "'") {
      // ICU quoting: '' is one apostrophe; a quote opens only before a special character.
      if (at.src[at.i + 1] === "'") {
        text += "'";
        at.i += 2;
        continue;
      }
      const next = at.src[at.i + 1];
      if (next === '{' || next === '}' || next === '#') {
        at.i += 1;
        while (at.i < at.src.length && at.src[at.i] !== "'") text += at.src[at.i++];
        if (at.i < at.src.length) at.i += 1;
        continue;
      }
    }
    text += c;
    at.i += 1;
  }
  flush();
  return out;
}

function skipSpace(at) {
  while (at.i < at.src.length && /\s/.test(at.src[at.i])) at.i += 1;
}

/** `{name}` or `{name, plural|select, …}`; the caller has seen `{`. */
function argument(at, inPlural) {
  at.i += 1;
  skipSpace(at);
  const name = word(at, /[A-Za-z0-9_]/);
  if (!name) throw new Error(`i18n: argument name expected at ${at.i} in ${JSON.stringify(at.src)}`);
  skipSpace(at);
  if (at.src[at.i] === '}') {
    at.i += 1;
    return { type: 'arg', name };
  }
  expect(at, ',');
  skipSpace(at);
  const kind = word(at, /[A-Za-z]/);
  if (kind === 'number') {
    // `{x, number}` or `{x, number, signed1}`: no branches, only an optional style.
    skipSpace(at);
    let style = null;
    if (at.src[at.i] === ',') {
      at.i += 1;
      skipSpace(at);
      style = word(at, /[A-Za-z0-9_]/);
      if (!style) throw new Error(`i18n: number style expected at ${at.i} in ${JSON.stringify(at.src)}`);
      skipSpace(at);
    }
    expect(at, '}');
    return { type: 'number', name, style };
  }
  if (kind !== 'plural' && kind !== 'select') {
    throw new Error(`i18n: unsupported argument type ${JSON.stringify(kind)} in ${JSON.stringify(at.src)}`);
  }
  skipSpace(at);
  expect(at, ',');
  if (kind === 'plural' && at.src.startsWith('offset:', at.i)) {
    at.i += 'offset:'.length;
    skipSpace(at);
    word(at, /[0-9]/);
    skipSpace(at);
    expect(at, ',');
  }
  const options = {};
  for (;;) {
    skipSpace(at);
    if (at.src[at.i] === '}') {
      at.i += 1;
      break;
    }
    const selector = at.src[at.i] === '=' ? '=' + word(at, /[0-9]/) : word(at, /[^\s{}]/);
    if (!selector) throw new Error(`i18n: ${kind} selector expected at ${at.i} in ${JSON.stringify(at.src)}`);
    skipSpace(at);
    expect(at, '{');
    options[selector] = block(at, true, kind === 'plural' || inPlural);
    expect(at, '}');
  }
  if (!options.other) throw new Error(`i18n: ${kind} without "other" in ${JSON.stringify(at.src)}`);
  return { type: kind, name, options };
}

function word(at, re) {
  let out = '';
  while (at.i < at.src.length && re.test(at.src[at.i])) out += at.src[at.i++];
  return out;
}

function expect(at, c) {
  if (at.src[at.i] !== c) throw new Error(`i18n: expected ${JSON.stringify(c)} at ${at.i} in ${JSON.stringify(at.src)}`);
  at.i += 1;
}

// ---------------------------------------------------------------- render

function render(nodes, args, tag, number) {
  let out = '';
  for (const node of nodes) {
    if (node.type === 'text') out += activeTag === PSEUDO_TAG ? pseudoText(node.value) : node.value;
    else if (node.type === 'pound') out += number == null ? '' : String(number);
    else if (node.type === 'arg') out += argumentText(node.name, args);
    else if (node.type === 'number') out += numberText(node.name, node.style, args, tag);
    else if (node.type === 'select') {
      const key = String(args[node.name] ?? '');
      out += render(node.options[key] ?? node.options.other, args, tag, number);
    } else {
      const value = Number(args[node.name]);
      let chosen = null;
      for (const selector of Object.keys(node.options)) {
        if (selector.startsWith('=') && Number(selector.slice(1)) === value) chosen = node.options[selector];
      }
      const category = Number.isFinite(value) ? pluralRule(tag).select(value) : 'other';
      out += render(chosen ?? node.options[category] ?? node.options.other, args, tag, Number.isFinite(value) ? value : 0);
    }
  }
  return out;
}

function argumentText(name, args) {
  let value = args[name];
  if (value && typeof value === 'object' && typeof value.msg === 'string') return msgText(value);
  if (value === undefined || value === null) return '';
  if ((name === 'card' || name === 'target') && typeof value === 'number') {
    return value === 0 ? '' : nameOf(value);   // §1.5: 0 is hidden; never look it up
  }
  // A card object handed straight in (`{code, name}`): its name wins, the passcode is the fallback.
  if (value && typeof value === 'object' && ('code' in value || 'name' in value)) {
    if (typeof value.name === 'string' && value.name) return value.name;
    return value.code ? nameOf(value.code) : '';
  }
  return String(value);
}

/** `{x, number}` (grouping) and `{x, number, signed1}` (sign always, one decimal). */
function numberText(name, style, args, tag) {
  const value = args[name];
  if (value === undefined || value === null || value === '') return '';
  let n = typeof value === 'number' ? value : Number(String(value).replace(/,/g, ''));
  if (!Number.isFinite(n)) return asText(value);   // a pre-formatted string the producer already wrote
  if (style === 'signed1') {
    return numberFormat(tag, { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: 'always' }).format(n);
  }
  if (style) throw new Error(`i18n: unknown number style ${JSON.stringify(style)}`);
  return numberFormat(tag, {}).format(n);
}

const numberFormats = new Map();

function numberFormat(tag, options) {
  const key = tag + '|' + JSON.stringify(options);
  let format = numberFormats.get(key);
  if (!format) {
    try {
      format = new Intl.NumberFormat(tag, options);
    } catch {
      format = new Intl.NumberFormat('en', options);
    }
    numberFormats.set(key, format);
  }
  return format;
}

function pluralRule(tag) {
  let rule = plurals.get(tag);
  if (!rule) {
    try {
      rule = new Intl.PluralRules(tag);
    } catch {
      rule = new Intl.PluralRules('en');
    }
    plurals.set(tag, rule);
  }
  return rule;
}
