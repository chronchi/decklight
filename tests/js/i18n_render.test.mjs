// Extraction gate (brief i18n-extract-render): every key the render, cue, lib and Games sources
// ask the catalog for exists and renders, and the English those screens show is unchanged
// except the cue rephrasings listed in RESULT.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

import en from '../../web/i18n/en.js';
import {parse, t} from '../../web/lib/i18n.js';
const {cardLabel} = await import('../../web/render/card.js');
const {midHTML, phaseBtnsHTML, chainHTML} = await import('../../web/render/board.js');
const {pileTitle, statsLine, sheetHTML} = await import('../../web/render/hand.js');
const {tabStripHTML, tilesHTML} = await import('../../web/render/stats.js');
const {deckSheetHTML, DECK_FILTERS} = await import('../../web/render/decks.js');
const {logHTML} = await import('../../web/render/log.js');
const {peopleHTML, HANDS, HAND_ICON} = await import('../../web/render/room.js');
const {stepText, recapItem, confirmCaption} = await import('../../web/cues.js');
const {labelParts, placeTwins} = await import('../../web/lib/prompt.js');
const {negTag} = await import('../../web/lib/neg.js');
const {deckTileHTML} = await import('../../web/render/deck-tiles.js');

const here = (p) => new URL(p, import.meta.url);
const SOURCES = [
  'render/board.js', 'render/card.js', 'render/deck-tiles.js', 'render/decks.js', 'render/hand.js',
  'render/log.js', 'render/room.js', 'render/stats.js', 'cues.js', 'glossary.js',
  'lib/neg.js', 'lib/player.js', 'lib/prompt.js', 'lib/stills.js',
  'features/games/index.js', 'features/games/export.js', 'features/games/watch.js',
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

/** The keys one source file asks for (string literals, including the ones picked by a ternary). */
function keysOf(text) {
  const out = new Set();
  for (const m of text.matchAll(/"((?:render|games)\.[a-zA-Z0-9_.]+)"/g)) out.add(m[1]);
  return out;
}

const catalog = (ns) => Object.fromEntries(Object.entries(en).filter(([k]) => k.startsWith(ns + '.')));

test('every key asked for by the render/games sources exists in the catalog', () => {
  const missing = [];
  for (const file of SOURCES) {
    const text = readFileSync(here(`../../web/${file}`), 'utf8');
      for (const key of keysOf(text)) {
      if (key.endsWith('.') || key.endsWith('_')) continue;   // a concatenated prefix, checked below
      if (!(key in en)) missing.push(`${file}: ${key}`);
    }
  }
  assert.deepEqual(missing, []);
  for (const key of ['render.board.gy', 'render.board.deck', 'render.board.extra',
    'render.phase.draw', 'render.phase.battle', 'render.deck.section_main', 'render.deck.section_extra']) {
    assert.ok(key in en, key);
  }
});

test('every render/games key parses and renders (no key comes back, no brace is left)', () => {
  const messages = Object.assign({}, catalog('render'), catalog('games'));
  assert.ok(Object.keys(messages).length > 500, `only ${Object.keys(messages).length} keys`);
  for (const [key, message] of Object.entries(messages)) {
    const out = t(key, sampleArgs(parse(message)));
    assert.notEqual(out, key, `${key} is missing from en`);
    assert.ok(out.length > 0, `${key} renders empty`);
    assert.doesNotMatch(out, /\{[a-zA-Z]/, `${key} left an unresolved argument: ${out}`);
  }
});

test('no concatenated English: the twin rows say where a card is in one message', () => {
  const a = {verb: 'select', card: {code: 7}, where: {side: 'you', zone: 'hand', seq: 0}, label: 'Copy'};
  const b = {verb: 'select', card: {code: 7}, where: {side: 'bot', zone: 'deck', seq: 3}, label: 'Copy'};
  const out = placeTwins([a, b]);
  assert.equal(out[0].twinPlace, 'you_hand');
  assert.equal(out[1].twinPlace, 'bot_deck');
  assert.equal(labelParts(out[0])[0], 'Copy · in hand');
  assert.equal(labelParts(out[1])[0], "Copy · opponent's, in the Deck");
});

test('cards, piles and stats keep their English', () => {
  assert.equal(cardLabel({name: 'Ash Blossom', pos: 'def', atk: 600, def: 1800, overlays: [1], counters: 2},
    {stat: true, selected: true}), 'Ash Blossom, Defense Position, DEF 1800, 1 material, 2 counters, selected');
  assert.equal(cardLabel({name: 'Ash', faceup: false}), 'Set card: Ash');
  assert.equal(cardLabel(null), '');
  assert.equal(pileTitle('gy:you', null), 'Your Graveyard');
  assert.equal(pileTitle('extra:bot', ['Kai', 'Ana']), 'Ana’s Extra Deck');
  assert.equal(pileTitle('chain:you', null), 'Chain');
  assert.equal(statsLine({name: 'Blue Eyes', pos: 'atk', atk: 2500, def: 2100, level: 7}), 'Level 7 · ATK 2500 · DEF 2100');
  assert.equal(statsLine({name: 'Apollousa', pos: 'atk', atk: 2500, link: 3}), 'Link 3 · ATK 2500');
});

test('the board, prompt sheet and log keep their English', () => {
  const view = {turn_player: 'you', phase: 'main1', turn: 4, you: {emz: [null, null]}, bot: {emz: [null, null]}};
  const mid = midHTML(view, {});
  assert.match(mid, />Your turn</);
  assert.match(mid, />Main 1</);
  assert.match(mid, />Turn</);
  assert.match(midHTML({...view, turn_player: 'bot', phase: 'battle'}, {}), />Bot's turn</);
  assert.match(midHTML({...view}, {names: ['Kai', 'Ana']}), /Kai’s turn/);
  assert.match(phaseBtnsHTML({kind: 'idle', options: [{index: 1, verb: 'to_battle', label: 'Battle Phase'}]},
    false, {}, true, {show: true, enabled: true}), />Hint</);
  assert.match(phaseBtnsHTML({kind: 'idle', options: [{index: 1, verb: 'end_turn', label: 'End turn'}]}, false, {}, false, null),
    />End turn</);
  const chain = chainHTML([{card: {name: 'Ash Blossom'}, controller: 'you'}, {card: {name: 'Called by the Grave'}, controller: 'bot'}],
    false, new Set([2]));
  assert.match(chain, /aria-label="Chain 1: Ash Blossom, yours"/);
  assert.match(chain, /aria-label="Chain 2: Called by the Grave, decklight's, negated"/);
  assert.match(chain, /title="Called by the Grave \(negated\)"/);
  assert.match(chain, />Chain</);
  const sheet = sheetHTML({kind: 'card', text: 'Choose the card(s) to send', min: 1, max: 2,
    options: [{index: 0, verb: 'select', card: {code: 7, name: 'Ash Blossom'}},
      {index: 1, verb: 'unselect', card: {code: 8, name: 'Droll'}}, {index: 2, verb: 'finish'}, {index: 3, verb: 'cancel'}]},
    true, [0], null, {});
  assert.match(sheet, />Cancel</);
  assert.match(sheet, /Choose 1–2 cards to send/);
  assert.match(sheet, /, picked 1/);
  assert.match(sheet, />Confirm</);
  assert.match(sheet, />Confirm<span class="cnt">1/);
  assert.match(logHTML([], false), /Nothing yet\./);
  assert.match(logHTML([{actor: 'you', text: 'Draw'}], true, 'Bot'), /You: /);
});

test('the stats, decks and room screens keep their English', () => {
  assert.match(tabStripHTML('log', 'd'), />Log</);
  assert.match(tabStripHTML('review', 'd'), />Review</);
  const tiles = tilesHTML({lp_you: 8000, lp_bot: 5600, dealt_you: 2400, dealt_bot: 0, adv_you: 2, adv_bot: 1, adv_diff: 1,
    windows_used: 3, windows_total: 5, neg_you: 1, neg_were_you: 0});
  assert.match(tiles, /you dealt 2400, took 0/);
  assert.match(tiles, /2 cards vs the bot's 1/);
  assert.match(tiles, /3 <span class="of">of 5 used/);
  assert.match(tiles, /you negated 1, were negated 0/);
  for (const [, label] of DECK_FILTERS) assert.ok(label.startsWith('render.'), label);
  const decks = deckSheetHTML({side: 'you', q: '', f: {forge: [], mech: [], era: []}, sort: 'name', view: null},
    [{id: 'a', name: 'Blue Eyes', group: 'saved'}, {id: 'b', name: 'Branded', group: 'tuned'}],
    {names: {}, decks: {}}, 'a', {art: false, forgeNote: () => ''});
  assert.match(decks, /Your deck/);
  assert.match(decks, /Search decks or cards/);
  assert.match(decks, /1 deck</);
  assert.match(decks, /Paste a deck list/);
  const people = peopleHTML({deck: '', paste: '', name: 'Kai', form: {address: '', password: '', showPw: false, err: '', busy: ''},
    rooms: [], scanning: false, scanErr: '', note: null});
  assert.match(people, /Duel other people: host a room or join one\./);
  assert.match(people, /Nearby rooms/);
  assert.match(people, /No rooms on this network yet\./);
  assert.equal(HANDS[0][1], 'Rock');
  assert.match(HAND_ICON[2], /^<svg/);
  assert.match(deckTileHTML({code: 7, name: 'Ash Blossom', count: 3}), /Ash Blossom, 3 copies/);
  assert.match(deckTileHTML({code: 7}), /Card 7/);
  assert.match(negTag({kind: 'by', card: {code: 1, name: 'Called by the Grave'}}), /negated by Called by the Grave/);
  assert.match(negTag('by Called by the Grave'), /negated by Called by the Grave/);
  assert.match(negTag({kind: 'effect'}), /negated/);
});

test('cue lines are whole sentences; the phrase rephrasings are the listed ones', () => {
  const names = ['Kai', 'Ana'];
  assert.equal(stepText({kind: 'draw', cues: [{player: 'me', count: 2}]}, names), 'Kai draws 2 cards');
  assert.equal(stepText({kind: 'draw', cues: [{player: 'me', count: 1}]}, null), 'You draw 1 card');
  assert.equal(stepText({kind: 'activate', link: 2, cues: [{card: {owner: 'me', name: 'Ash Blossom'}}]}, names),
    'Kai activates Ash Blossom, chain 2');
  assert.equal(stepText({kind: 'activate', link: 1, cues: [{card: {owner: 'opp', name: 'Ash Blossom'}}]}, names),
    'Ana activates Ash Blossom, chain 1');
  assert.equal(stepText({kind: 'summon', how: 'tribute', cues: [{card: {owner: 'me', name: 'Aleister'}}]}, names),
    'Kai, Tribute Summon: Aleister');
  assert.equal(stepText({kind: 'moves', reason: 'destroyed', cues: [{card: {owner: 'me', name: 'Aleister'}}]}, null),
    'Destroyed: your Aleister');
  assert.equal(stepText({kind: 'solve', link: 2, cues: [{}]}, names), 'Chain 2 resolves');
  assert.equal(stepText({kind: 'negate', link: 2, disabled: true, card: {name: 'Ash Blossom'},
    by: {name: 'Called by the Grave'}, cues: [{}]}, names), 'Chain 2, effect negated: Ash Blossom, by Called by the Grave');
  assert.equal(stepText({kind: 'lp', cues: [{t: 'damage', player: 'me', amount: 1200, lp_after: 6800}]}, names),
    'Kai takes 1200 damage, 6800 LP left');
  assert.equal(stepText({kind: 'banner', turn: 3, player: 'me', cues: []}, names), 'Turn 3, Kai’s turn');
  assert.equal(stepText({kind: 'banner', phase: 'Battle', cues: []}, names), 'Battle Phase');
  assert.equal(stepText({kind: 'attack', cues: [{attacker: {name: 'Ash'}, target: {name: 'Aleister'}}]}, names),
    'Ash attacks Aleister');
  assert.equal(stepText({kind: 'confirm', cues: [{cards: [{name: 'Ash'}, {name: 'Droll'}]}]}, names), 'Revealed: Ash, Droll');

  assert.deepEqual(recapItem({t: 'move', reason: 'destroyed', card: {name: 'Aleister'}}).text, 'Destroyed: Aleister');
  assert.deepEqual(recapItem({t: 'move', reason: 'destroyed', card: {name: 'Aleister', owner: 'opp'}}).text, 'Destroyed: Aleister');
  assert.deepEqual(recapItem({t: 'move', reason: 'banished', card: {name: 'Aleister', owner: 'me'}}).text, 'Banished: Aleister');
  assert.deepEqual(recapItem({t: 'move', reason: 'spsummon', card: {name: 'Aleister', owner: 'opp'}}).text, 'Summoned: Aleister');
  assert.deepEqual(recapItem({t: 'chain_disabled', link: 2}, {card: {name: 'Ash'}, by: {name: 'Called by the Grave'}}),
    {text: 'Effect negated: Ash', sub: 'by Called by the Grave', card: {name: 'Ash'}, neg: true});
  assert.deepEqual(recapItem({t: 'chain_negated', link: 2}, null).text, 'Negated: chain 2');
  assert.deepEqual(recapItem({t: 'activate', card: {name: 'Ash', owner: 'opp'}}).text, 'Activated: Ash');
  assert.deepEqual(recapItem({t: 'activate', card: {name: 'Ash', owner: 'me'}}).text, 'You activated Ash');
  assert.deepEqual(recapItem({t: 'move', reason: 'set', card: {name: 'Ash', code: 7, owner: 'opp'}}).text, 'Set: Ash');
  assert.deepEqual(recapItem({t: 'move', reason: 'set', card: {owner: 'opp'}}).text, 'Set a card');
  assert.deepEqual(recapItem({t: 'summon', how: 'synchro', card: {name: 'Baronne', owner: 'opp'}}).text, 'Synchro Summoned: Baronne');
  assert.deepEqual(confirmCaption([{name: 'Ash'}, {name: 'Droll'}]).aria, 'Revealed: Ash, Droll');
});
