// Extraction gate (brief i18n-extract-features): every key the Ask, Cards and Deck builder sources ask the
// catalog for exists and renders, the English those screens show is unchanged, and the enum families
// (`askui.kind.*`, `askui.grade.*`, `decks.section.*`, …) cover every value the code can ask for.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

import en from '../../web/i18n/en.js';
import {parse, setLocale, t} from '../../web/lib/i18n.js';
const {attachSheetHTML, chipHTML} = await import('../../web/features/ask/attach.js');
const {blockHTML, blockSpecs, keyTurnsHTML, terminationText, playNumbers, KEY_WORDS, grade} = await import('../../web/features/ask/blocks.js');
const {deckBlockHTML} = await import('../../web/features/ask/deck-block.js');
const {trailHTML, toolArg, toolLabel, errHTML, branchHTML} = await import('../../web/features/ask/view.js');
const {analysisOutput} = await import('../../web/features/ask/tool-output.js');
const ask = await import('../../web/features/ask/index.js');
const search = await import('../../web/features/cards/search.js');
const decks = await import('../../web/features/deckbuilder/view.js');

const here = (p) => new URL(p, import.meta.url);
const SOURCES = [
  'features/ask/attach.js', 'features/ask/blocks.js', 'features/ask/deck-block.js', 'features/ask/index.js',
  'features/ask/markdown.js', 'features/ask/tool-output.js', 'features/ask/view.js',
  'features/cards/search.js', 'features/deckbuilder/index.js', 'features/deckbuilder/liveimport.js',
  'features/deckbuilder/view.js',
];

/** Every argument name a message uses. */
function names(nodes, out = []) {
  for (const node of nodes) {
    if (['arg', 'plural', 'select', 'number'].includes(node.type)) out.push(node.name);
    if (node.options) for (const branch of Object.values(node.options)) names(branch, out);
  }
  return out;
}

/** Values that make every branch render: a number for a plural/number arg, a selector key for a select. */
function sampleArgs(nodes, args = {}) {
  for (const node of nodes) {
    if (node.type === 'plural' || node.type === 'number') args[node.name] = 3;
    else if (node.type === 'arg' && args[node.name] === undefined) args[node.name] = 'x';
    else if (node.type === 'select') {
      args[node.name] = Object.keys(node.options).find((k) => k !== 'other') || 'other';
    }
    if (node.options) for (const branch of Object.values(node.options)) sampleArgs(branch, args);
  }
  return args;
}

/** The static keys one source file asks for (a template's prefix is checked by prefixOf below). */
function keysOf(text) {
  const out = new Set();
  for (const m of text.matchAll(/"((?:askui|decks)\.[a-zA-Z0-9_.]+)"/g)) out.add(m[1]);
  return out;
}

/** The dynamic key families a source builds by concatenation: prefix -> the values it appends. */
const FAMILIES = {
  'askui.kind.': ['deck', 'game', 'card', 'photo'],
  'askui.grade.': ['inaccuracy', 'mistake', 'blunder', 'missed'],
  'askui.block.failed_': ['turn', 'decision', 'board', 'step'],
  'decks.section.': ['main', 'extra', 'side'],
  'decks.state.': ['ready', 'draft'],
};

const catalog = (ns) => Object.fromEntries(Object.entries(en).filter(([k]) => k.startsWith(ns + '.')));

test('every key asked for by the Ask, Cards and Deck builder sources exists in the catalog', () => {
  const missing = [];
  for (const file of SOURCES) {
    const text = readFileSync(here(`../../web/${file}`), 'utf8');
    for (const key of keysOf(text)) {
      if (key.endsWith('.') || key.endsWith('_')) continue;   // a concatenated prefix, checked below
      if (!(key in en)) missing.push(`${file}: ${key}`);
    }
    for (const [prefix, values] of Object.entries(FAMILIES)) {
      if (!text.includes(`"${prefix}"`)) continue;
      for (const value of values) if (!(prefix + value in en)) missing.push(`${file}: ${prefix + value}`);
    }
  }
  assert.deepEqual(missing, []);
  for (const key of ['askui.chip.remove', 'askui.deck.view_all', 'askui.term.quit_lp', 'decks.list.hit',
    'decks.search.add_now', 'decks.export.title', 'decks.filters.show']) {
    assert.ok(key in en, key);
  }
});

test('every askui and decks key parses and renders (no key comes back, no brace is left)', () => {
  const messages = Object.assign({}, catalog('askui'), catalog('decks'));
  assert.ok(Object.keys(catalog('askui')).length > 200, `only ${Object.keys(catalog('askui')).length} ask keys`);
  assert.ok(Object.keys(catalog('decks')).length > 150, `only ${Object.keys(catalog('decks')).length} deck keys`);
  for (const [key, message] of Object.entries(messages)) {
    const out = t(key, sampleArgs(parse(message)));
    assert.notEqual(out, key, `${key} is missing from en`);
    assert.ok(out.length > 0, `${key} renders empty`);
    assert.doesNotMatch(out, /\{[a-zA-Z]/, `${key} left an unresolved argument: ${out}`);
  }
});

test('no Ask, Cards or Deck builder key concatenates English: whole sentences live in the catalog', () => {
  // A message that is only a fragment (no verb, a leading lowercase word after a space) is the smell a reviewer
  // catches; these must stay whole sentences with their arguments.
  assert.equal(t('askui.attach.full', {max: 5}), 'A question takes up to 5: remove one to add another.');
  assert.equal(t('askui.term.quit', {side: 'you', turn: 3}), 'You left on turn 3 (counted as a quit, not a win)');
  assert.equal(t('askui.term.quit', {side: 'other', turn: 3}),
    'The opponent left on turn 3 (counted as a quit, not a win)');
  assert.equal(t('askui.term.quit_lp', {side: 'other', turn: 3, lp: 400}), 'The opponent left on turn 3 with 400 LP (counted as a quit, not a win)');
  assert.equal(t('askui.deck.view_all', {n: 40, section: 'Main'}), 'View all 40 Main Deck cards ›');
  assert.equal(t('askui.deck.view_all', {n: 1, section: 'Extra'}), 'View all 1 Extra Deck card ›');
  assert.equal(t('decks.filters.show', {n: 2}), 'Show results · 2 filters');
  assert.equal(t('decks.live.matches_fetched_bounded', {shown: 5, matched: 59, provider: 'YGOPRODeck', fetched: '2026-11-27'}),
    '5 of 59 matches · YGOPRODeck · fetched 2026-11-27 · bounded window');
  assert.equal(t('decks.live.matches', {shown: 5, matched: 59, provider: 'YGOPRODeck'}), '5 of 59 matches · YGOPRODeck');
  assert.equal(t('decks.toast.imported_unknown', {n: 2, codes: '#1, #2'}),
    'Imported as a draft. 2 unknown card codes were kept: #1, #2.');
  assert.equal(t('decks.toast.added', {card: 'Ash Blossom', section: t('render.deck.section_main'), n: 2}),
    'Added Ash Blossom to the Main Deck, 2 in the deck.');
  assert.equal(t('decks.toast.is_ready', {name: 'Toon'}), 'Toon is Ready.');
  assert.equal(t('decks.list.hit', {card: 'Ash Blossom', n: 2, section: t('render.deck.section_side')}),
    'Has Ash Blossom ×2 · Side');
  assert.equal(t('askui.chat.tokens', {n: '1.2k'}), '1.2k tokens');
});

test('the attach sheet keeps its English and its limit sentence', () => {
  const menu = attachSheetHTML({attach: 'menu'}, false, false);
  assert.match(menu, />Attach to your question</);
  assert.match(menu, />A deck</);
  assert.match(menu, /One of your saved decks: the list, counts and legality/);
  assert.match(menu, /Photos need a model that accepts images\./);
  assert.doesNotMatch(menu, /A question takes up to/);
  const full = attachSheetHTML({attach: 'menu'}, true, true);
  assert.match(full, /A question takes up to 5: remove one to add another\./);
  const photo = attachSheetHTML({attach: 'photo'}, false, false);
  assert.match(photo, />Take a photo</);
  assert.match(photo, />Choose from your photos</);
  const deck = attachSheetHTML({attach: 'deck', rows: [{id: 'd1', name: 'Toon', counts: {main: 40, extra: 15, side: 3}}]}, false, false);
  assert.match(deck, />Toon</);
  assert.match(deck, /40 main · 15 extra · 3 side/);
  const game = attachSheetHTML({attach: 'game', q: '', rows: [{id: 'g1', your_deck: 'Toon', result: 'you won', turns: 4, you_went: 'first'}]}, false, false);
  assert.match(game, /Toon vs opponent/);
  assert.match(game, />WON</);
  assert.match(game, /Bot · 4 turns · went 1st/);
  const none = attachSheetHTML({attach: 'card', q: 'zzz', rows: []}, false, false);
  assert.match(none, /No card matches “zzz”\./);
  assert.match(chipHTML({kind: 'deck', label: 'Toon'}, 0), /^<span class="ak-chip"><b class="k">DECK<\/b>Toon/);
  assert.match(chipHTML({kind: 'deck', label: 'Toon'}, 0), /aria-label="Remove Toon"/);
  assert.match(chipHTML({kind: 'photo'}, 1), /aria-label="Remove the photo"/);
});

test('game blocks keep their English: key turns, the ending, the play numbers', () => {
  const hits = {hits: [{criterion: 2, turn: 4, steps: [{k: 7}, {k: 8}]}, {criterion: 3, turn: 6, steps: [{k: 9}]}]};
  const h = keyTurnsHTML(hits, 'g1');
  assert.match(h, /Chosen from the game record before looking at who won\./);
  assert.match(h, /You ran out of responses while they kept playing/);
  assert.match(h, /aria-label="Turn 4: You ran out of responses while they kept playing\. Opens the replay at this step"/);
  assert.match(h, /· 2 steps/);
  assert.match(h, />Watch ›</);
  assert.match(keyTurnsHTML({hits: []}, 'g1'), /No key turns in this game\./);
  assert.equal(KEY_WORDS[1], 'Every chance to respond on their turn was used');
  assert.equal(KEY_WORDS[5], "This step's record is uncertain: shown, not judged");

  assert.equal(terminationText({seat: 0, metrics: {}}, 8000), 'The game has no recorded ending.');
  assert.equal(terminationText({seat: 0, metrics: {termination: {end: {turn: 2, winner: 1, lp: [0, 4000], kind: 'lp0'}}}}, 8000),
    'You lost on turn 2 by LP (8000 → 0)');
  assert.equal(terminationText({seat: 0, metrics: {termination: {end: {turn: 5, winner: 0, lp: [4000, 0], kind: 'lp0'}}}}, 8000),
    'You won on turn 5 by LP (the opponent 8000 → 0)');
  assert.equal(terminationText({seat: 0, metrics: {termination: {end: {turn: 3, kind: 'no_response'}}}}, 8000),
    'The game ended on turn 3 (no response).');

  const rows = playNumbers({seat: 0, metrics: {interaction: {by_seat: [[{windows: [{offered: 4, used: 3}]}]]}}});
  assert.deepEqual(rows[0], {label: 'Responses used', value: '3 of 4', detail: 'when a card could answer', step: null});
  assert.equal(grade(-4), 'INACCURACY');
  assert.equal(grade(-20), 'BLUNDER');
  assert.equal(grade(0, 'missed'), 'MISSED RESPONSE');
  assert.equal(grade(0, 'good'), '');
});

test('the deck card, the trail and the tool output keep their English', () => {
  const list = {block: {kind: 'tournament_deck', list_id: 'ygoprodeck:7', list_sha256: 'a'.repeat(64), name: 'Despia Branded',
    placement: 'Top 4', event: 'Zenica WCQ Regional', sections: {main: [{code: 7, name: 'Aluber', n: 40}]}},
    summary: {counts: {main: 40, extra: 15, side: 0}}};
  const h = deckBlockHTML(list, {}, null, null);
  assert.match(h, /aria-label="Tournament deck Despia Branded, Top 4 · Zenica WCQ Regional, Main 40 · Extra 15 · Side 0"/);
  assert.match(h, /Main 40 · Extra 15 · Side 0/);
  assert.match(h, />Save as Draft</);
  assert.doesNotMatch(h, /Mark Ready/, 'a list offer is not a saved deck');
  const saved = {block: {kind: 'saved_deck', id: 'd1', name: 'Toon', state: 'draft', rev: 3,
    sections: {main: [{code: 7, name: 'Aluber', n: 2}]}}, summary: {counts: {main: 2, extra: 0, side: 0}}};
  const savedH = deckBlockHTML(saved, {}, null, null);
  assert.match(savedH, /aria-label="Saved deck Toon, Draft, Main 2 · Extra 0 · Side 0"/);
  assert.match(savedH, />Mark Ready</);
  const staleH = deckBlockHTML(saved, {stale: {rev: 4}}, null, null);
  assert.match(staleH, /Edited in Decks · now revision 4\. Open it to review; nothing here was changed\./);
  assert.doesNotMatch(staleH, /Mark Ready/, 'a stale card only offers the editor');

  const trail = trailHTML('q1', [{id: 'c1', name: 'search_cards', arg: 'toon', done: true}], {open: false, outs: new Set(), running: false, secs: 2});
  assert.match(trail, /aria-label="1 tool call"/);
  assert.match(trail, />1 tool call · 2 s</);
  assert.match(trail, /Searched cards/);
  assert.equal(toolLabel('deck_draft'), 'Deck draft');
  assert.equal(toolLabel('something_new'), 'something_new', 'an unknown tool keeps its own name');
  assert.equal(toolArg('deck_odds', JSON.stringify({hand: 5, deck_size: 40})), '5 cards, deck of 40');
  assert.equal(toolArg('deck_save', '{}', JSON.stringify({summary: {name: 'Toon', state: 'draft', created: true, edit: {changes: 1}}, block: {}})),
    'Toon, created as Draft, 1 change');
  assert.match(errHTML({message: 'boom', action: 'retry'}), />Try again</);
  assert.match(branchHTML(0, 2, 'ask:abranch', 'q1'), /aria-label="Previous version"/);
});

test('the search bar, the filter sheet and the deck list keep their English', () => {
  const bar = search.searchBarHTML(search.searchState(), 'db:s-');
  assert.match(bar, /aria-label="Card kind"/);
  assert.match(bar, /aria-label="Search mode: Names &amp; text"/);
  assert.match(bar, /placeholder="Search cards…"/);
  assert.match(bar, /aria-label="More filters"/);
  const describe = search.searchBarHTML({...search.searchState(), mode: 'describe'}, 'db:s-');
  assert.match(describe, /placeholder="Describe a card…"/);
  assert.match(describe, />Search</);
  const open = search.searchBarHTML({...search.searchState(), menu: true}, 'db:s-');
  assert.match(open, /aria-label="Search mode"/);
  assert.match(open, /Runs when you tap Search\./);
  const sheet = search.filterSheetHTML(search.searchState(), 'db:s-');
  assert.match(sheet, />Monster card</);
  assert.match(sheet, />Beast-Warrior</);
  assert.match(sheet, />Divine-Beast</);
  assert.match(sheet, /aria-label="ATK at least"/);
  assert.match(sheet, /aria-label="ATK at most"/);
  assert.match(sheet, />Quick-Play</);
  const results = search.resultsHTML({...search.searchState(), rows: [], total: 0}, {p: 'db:s-'});
  assert.match(results, /No cards match\./);
  const listed = search.resultsHTML({...search.searchState(), rows: [{code: 7, name: 'Ash', line: 'Zombie', kind: 'monster', extra: false}],
    total: 2}, {p: 'db:s-', add: true, countOf: () => 0, countIn: () => 1});
  assert.match(listed, /2 cards, showing 1|2 cards/);
  assert.match(listed, /aria-label="Add Ash to the Main Deck, 1 there now"/);

  const st = {decks: [{id: 'a', name: 'Blue Eyes', state: 'ready', counts: {main: 40, extra: 15, side: 0}, sections: {}}],
    seg: 'ready', libq: '', names: {}, kindOf: () => 'monster'};
  const list = decks.listHTML(st);
  assert.match(list, />Your decks</);
  assert.match(list, /Build decks, then play them against the bot or people\./);
  assert.match(list, />New deck</);
  assert.match(list, /1 deck/);
  assert.match(list, />Ready <span class="dbn2">1<\/span></);
  const drafts = decks.listHTML({...st, decks: [{id: 'b', name: 'Toon', state: 'draft', counts: {}, sections: {}}]});
  assert.match(drafts, /No ready decks yet\./);
  assert.match(drafts, />Show drafts</);
});
