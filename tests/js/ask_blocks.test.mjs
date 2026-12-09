import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
const {blockSpecs, blockHTML, framesNeeded} = await import('../../web/features/ask/blocks.js');
const {deckBlockHTML} = await import('../../web/features/ask/deck-block.js');

const call = (name, result, ok = true) => ({name, result: JSON.stringify(result), done: true, ok});
const summary = {id: 'g1', result: 'you lost', your_deck: 'A', opponent_deck: 'B', turns: 40, you_went: 'first',
  final_lp: {you: 0, opponent: 6200}, log: Array.from({length: 40}, (_, i) => ({turn: i + 1, lp_at_start: [8000 - i * 200, 8000]}))};

test('one block per game, turn and decision, in call order, at most three', () => {
  const calls = [call('replay', summary), call('replay', {id: 'g1', turn: 2, events: []}), call('replay', summary),
    call('bot_view', {id: 'g1', decision: 4, turn: 2, bot_top: []}), call('replay', {id: 'g1', turn: 3, events: []}),
    call('replay', {error: 'x'}, false)];
  const bs = blockSpecs(calls);
  assert.deepEqual(bs.map((b) => b.key), ['g:g1', 't:g1:2', 'b:g1:4']);
  assert.ok(bs[0].hot.has(2) && bs[0].hot.has(3), 'the game card marks the turns the answer replayed');
  assert.deepEqual(framesNeeded(bs[1]), {key: 't:g1:2', record: 'g1', turn: 2});
  assert.deepEqual(framesNeeded(bs[2]), {key: 'd:g1:4', record: 'g1', decision: 4});
  assert.equal(blockSpecs([call('replay', {games: []})]).length, 0, 'the game list draws no block');
});

test('the game card draws a 40-turn chart without NaN', () => {
  const h = blockHTML(blockSpecs([call('replay', summary)])[0], () => null, () => ({}));
  assert.ok(h.includes('LOST') && h.includes('A vs B'));
  assert.ok(!h.includes('NaN'));
});

test("the bot's view grades your pick like the review", () => {
  const r = {id: 'g1', decision: 4, turn: 2, phase: 'main1', win_chance_now: 44,
    bot_top: [{option: 'Battle', bot_prob: 52, win_chance: 47}, {option: 'Set', bot_prob: 9, win_chance: 41}],
    you_picked: {option: 'Destroy', bot_prob: 3, win_chance: 29, code: 123}};
  const b = blockSpecs([call('bot_view', r)])[0];
  const h = blockHTML(b, () => ({pending: true}), () => ({}));
  assert.ok(h.includes("BOT'S PICK") && h.includes('YOUR PICK'));
  assert.ok(h.includes('−18 PP · BLUNDER'), 'an 18-point loss is a blunder (review: < -15)');
  assert.ok(h.includes('Replaying the game'), 'the board waits for its frames');
  const err = blockHTML(b, () => ({error: 'no saved game'}), () => ({}));
  assert.ok(err.includes('Try again') && err.includes('no saved game'), 'a failed board says why and offers Try again');
});

test('the sequence shows one play at a time as a still of the play screen that opens Watch', () => {
  const screen = (t) => ({t: 'state', view: {turn: 2}, caption: {text: t}});
  const fr = {id: 'g1', player: 'you', frames: [{who: '', text: 'Turn 2', choice: 7, screen: screen('')},
    {who: 'you', text: 'Tributes X', card: 5, choice: 9, screen: screen('Tributes X')}]};
  const b = blockSpecs([call('replay', {id: 'g1', turn: 2, events: []})])[0];
  const h = blockHTML(b, () => fr, () => ({i: 1}));
  assert.ok(h.includes('2 / 2') && h.includes('Tributes X'));
  // No document in node: the still waits (the app draws it with lib/player.js).
  assert.ok(h.includes('Drawing the board') && h.includes('Board, turn 2, play 2 of 2: Tributes X'), h);
  assert.ok(!h.includes('ab-mb'), 'the small board is gone');
});

test("two options with the same label: your pick is the one with your index", () => {
  const r = {id: 'g1', decision: 5, turn: 3, phase: 'main1', win_chance_now: 50,
    bot_top: [{option: 'Summon X', index: 0, bot_prob: 60, win_chance: 55}, {option: 'Summon X', index: 1, bot_prob: 30, win_chance: 40}],
    you_picked: {option: 'Summon X', index: 1, bot_prob: 30, win_chance: 40}};
  const h = blockHTML(blockSpecs([call('bot_view', r)])[0], () => ({pending: true}), () => ({}));
  const rows = h.split(/<div class="ab-opt[ "]/).slice(1);
  assert.equal(rows.length, 2, 'the pick is not added twice');
  assert.ok(!rows[0].includes('YOUR PICK') && rows[1].includes('YOUR PICK'));
  assert.ok(rows[1].includes('−15 PP · MISTAKE'));
});

test('the six analysis tools give key-turn, metrics and board blocks (the page and Watch)', async () => {
  const {readFileSync} = await import('node:fs');
  const fx = (n) => JSON.parse(readFileSync(new URL('./fixtures/analysis-sample-1/' + n + '.json', import.meta.url)));
  const calls = [call('key_turns', fx('key_turns')), call('game_metrics', fx('game_metrics')), call('board', fx('board'))];
  const bs = blockSpecs(calls);
  assert.deepEqual(bs.map((b) => b.kind), ['keyturns', 'metrics', 'aboard']);
  const kt = blockHTML(bs[0], () => null, () => ({}));
  assert.match(kt, /Your main phase ended with plays left/);
  assert.match(kt, /data-act="games:watstep" data-id="sample-1" data-k="76"/);
  assert.match(kt, /Chosen from the game record before looking at who won/);
  const me = blockHTML(bs[1], () => null, () => ({}));
  assert.match(me, /You lost on turn 4 by LP \(8000 → -2800\)/);
  assert.match(me, /Open the analysis/);
  assert.equal((me.match(/ab-metrics.*?<\/div>/s) || [''])[0].split('<span>').length - 1, 3, 'three headline numbers');
  const fr = {id: 'sample-1', frames: [{turn: 1, choice: 76, text: 'Turn 1 ends', screen: {}}]};
  const ab = blockHTML(bs[2], () => fr, () => ({}));
  assert.match(ab, /Board<\/span>Turn 1/);
  assert.match(ab, /Drawing the board|Board at turn 1, step 76/);
});

// ---- the saved-deck card (ask/deck-block.js; mock docs/ui/mocks/ask/ask-deck-states.png) --------------------------
const DECK_ID = "toon-a1b2c3";
const MAIN = [{code: 55144522, name: "Book of Moon", count: 3}].concat(
  Array.from({length: 36}, (_, i) => ({code: 2000 + i, name: "Main card " + (i + 1), count: 1})),
  [{code: 71000000, name: "Toon Mask", count: 1}]);   // 38 tiles, 40 copies (3 + 36 + 1)
const EXTRA = Array.from({length: 15}, (_, i) => ({code: 3000 + i, name: "Extra card " + (i + 1), count: 1}));
const SIDE = Array.from({length: 15}, (_, i) => ({code: 4000 + i, name: "Side card " + (i + 1), count: 1}));
const savedBlock = (over) => Object.assign({kind: "saved_deck", id: DECK_ID, rev: 4, state: "draft", name: "Toon",
  sections: {main: MAIN, extra: EXTRA, side: SIDE}}, over || {});
function savedResult(over) {
  const over0 = over || {};
  return Object.assign({
    summary: {id: DECK_ID, name: "Toon", state: "draft", rev: 4, counts: {main: 40, extra: 15, side: 15},
      edit: {applied: true, changes: 2,
        diff: {cards: [{section: "main", code: 55144522, from: 0, to: 1}, {section: "main", code: 71000000, from: 1, to: 0}],
          total: 2, sections: []}},
      list_sha256: "a".repeat(64), validation: {ok: true}, editor: {tab: "decks", deck: DECK_ID}},
    ref: {deck: DECK_ID, rev: 4, state: "draft"},
    block: savedBlock(),
  }, over0);
}
const deckHTML = (b, deck) => blockHTML(b, () => null, () => ({}), {deck: deck || {}, names: new Map()});

test("a saved_deck block draws the mock's art card: name, state, counts, tiles, diff and actions", () => {
  const bs = blockSpecs([call("deck_save", savedResult())]);
  assert.equal(bs.length, 1);
  assert.equal(bs[0].kind, "deck");
  assert.equal(bs[0].key, "deck:" + DECK_ID);
  const h = deckHTML(bs[0]);
  assert.match(h, />Toon</);
  assert.match(h, /class="dbstate" data-state="draft">Draft</);
  assert.match(h, /Main 40 · Extra 15 · Side 15/);
  assert.match(h, /data-act="ask:card" data-code="55144522"/, "a tile opens the existing card details");
  assert.match(h, /×3/, "a copy count over one is drawn");
  assert.match(h, /View all 40 Main Deck cards/);
  assert.match(h, /class="add">\+ Book of Moon ×1/);
  assert.match(h, /class="del">− Toon Mask ×1/);
  assert.match(h, /data-act="ask:opendeck" data-id="toon-a1b2c3"/);
  assert.match(h, /data-act="ask:ready" data-key="deck:toon-a1b2c3" data-id="toon-a1b2c3" data-rev="4"/);
  assert.equal((h.match(/class="dbtile/g) || []).length, 12, "the default card is two rows, not the whole list");
  assert.ok(!h.includes("a".repeat(64)), "no raw hash on the card");
  assert.ok(!h.includes("list_sha256"), "tool metadata stays in the tool call");
  assert.match(h, /role="group" aria-label="Saved deck Toon, Draft, Main 40 · Extra 15 · Side 15"/);
  // Without a carried diff the card reads the result's own summary.edit.diff (the same bytes the trail stores).
  assert.match(deckBlockHTML(savedResult(), {}), /\+ Book of Moon ×1/);
});

test("the read detail (the legacy flat shape) draws the same card with n counts, Ready included", () => {
  const detail = {id: "branded-123", name: "Branded", state: "ready", rev: 7, counts: {main: 2, extra: 1, side: 1},
    sections: {main: [{code: 68468459, name: "Fallen of Albaz", n: 2}],
      extra: [{code: 33760966, name: "Albion", n: 1}], side: [{code: 14558127, name: "Ash Blossom", n: 1}]}};
  const bs = blockSpecs([call("deck", detail)]);
  assert.equal(bs.length, 1);
  assert.equal(bs[0].key, "deck:branded-123");
  const h = deckHTML(bs[0]);
  assert.match(h, />Branded</);
  assert.match(h, /class="dbstate" data-state="ready">Ready</);
  assert.match(h, /Main 2 · Extra 1 · Side 1/);
  assert.match(h, /×2/);
  assert.match(h, /data-act="ask:opendeck" data-id="branded-123"/);
  assert.ok(!h.includes("Mark Ready"), "a Ready deck has no Mark Ready");
  assert.ok(!h.includes("ab-ddiff"), "a read has no edit diff");
  // A deck list (no id, no sections) is not a saved-deck card.
  assert.equal(blockSpecs([call("deck", {decks: [{id: "x", name: "X"}]})]).length, 0);
});

test("a missing or foreign block draws nothing", () => {
  assert.equal(blockSpecs([call("deck_save", {summary: {id: "x"}})]).length, 0);
  assert.equal(blockSpecs([call("deck_save", {block: {kind: "saved_deck"}})]).length, 0, "no id, no card");
  assert.equal(blockSpecs([call("deck_save", {block: {kind: "deck", id: "x"}})]).length, 0, "not the saved_deck kind");
  assert.equal(blockSpecs([call("deck_save", {error: "stale_deck: ..."}, false)]).length, 0, "a failed call is not a card");
  assert.equal(deckHTML({kind: "deck", key: "deck:x", r: {summary: {}}}), "");
});

test("identical cards in a section are one tile with their copies added", () => {
  const r = savedResult({
    summary: {name: "Toon", state: "draft", rev: 1, counts: {main: 3, extra: 0, side: 0}, edit: null},
    block: savedBlock({sections: {main: [{code: 1, name: "Book of Moon", count: 2}, {code: 1, name: "Book of Moon", count: 1},
      {code: 2, name: "Toon Mask", count: 1}], extra: [], side: []}}),
  });
  const h = deckHTML(blockSpecs([call("deck_save", r)])[0]);
  assert.equal((h.match(/data-code="1"/g) || []).length, 1, "one tile per card");
  assert.match(h, /×3/);
});

test("sections switch and expand, and an empty section says so", () => {
  const b = blockSpecs([call("deck_save", savedResult())])[0];
  const extra = deckHTML(b, {sec: "extra"});
  assert.match(extra, /aria-selected="true"[^>]*data-sec="extra"/);
  assert.equal((extra.match(/class="dbtile/g) || []).length, 12);
  assert.match(extra, /View all 15 Extra Deck cards/);
  const all = deckHTML(b, {sec: "main", all: {main: true}});
  assert.equal((all.match(/class="dbtile/g) || []).length, 38, "expanded: every card of the section");
  assert.match(all, /aria-expanded="true">Show fewer/);
  const empty = deckHTML({kind: "deck", key: "deck:x", edit: null,
    r: {block: savedBlock({sections: {main: [], extra: [], side: []}})}}, {sec: "side"});
  assert.match(empty, /No cards in the Side Deck/);
});

test("Mark Ready is guarded: pending, refused, stale and already Ready", () => {
  const b = blockSpecs([call("deck_save", savedResult())])[0];
  const pending = deckHTML(b, {pending: true});
  assert.match(pending, /Marking Ready…/);
  assert.match(pending, /data-act="ask:ready"[^>]* disabled/);
  const refused = deckHTML(b, {err: "Not marked Ready: Main 39/40-60"});
  assert.match(refused, /role="alert">Not marked Ready: Main 39\/40-60/);
  const stale = deckHTML(b, {stale: {rev: 9, state: "ready"}});
  assert.match(stale, /Edited in Decks · now revision 9/);
  assert.match(stale, /data-act="ask:opendeck"/);
  assert.ok(!stale.includes("data-act=\"ask:ready\""), "a stale card never offers Mark Ready again");
  const ready = deckHTML(blockSpecs([call("deck_state", savedResult({block: savedBlock({state: "ready", rev: 9})}))])[0]);
  assert.ok(!ready.includes("Mark Ready"));
  // A draft with no revision cannot be guarded, so it never offers the button either.
  const noRev = {id: "old-1", name: "Old", state: "draft", sections: {main: [{code: 1, name: "A", n: 1}], extra: [], side: []}};
  assert.ok(!deckHTML(blockSpecs([call("deck", noRev)])[0]).includes("Mark Ready"));
});

test("a save then a state in one answer is one card, Ready, still showing the save's diff", () => {
  const save = savedResult();
  const state = {summary: {id: DECK_ID, name: "Toon", state: "ready", rev: 9, counts: {main: 40, extra: 15, side: 15}},
    ref: {deck: DECK_ID, rev: 9, state: "ready"}, block: savedBlock({state: "ready", rev: 9})};
  const bs = blockSpecs([call("deck_save", save), call("deck_state", state)]);
  assert.equal(bs.length, 1, "one card per deck, not one per call");
  assert.equal(bs[0].edit.total, 2, "the save's edit diff is carried");
  const h = deckHTML(bs[0]);
  assert.match(h, /class="dbstate" data-state="ready">Ready</);
  assert.match(h, /\+ Book of Moon ×1/);
  assert.ok(!h.includes("Mark Ready"));
});

test('a tile carries the clean card name for the existing detail sheet', () => {
  const b = blockSpecs([call("deck_save", savedResult())])[0];
  assert.match(deckHTML(b), /data-name="Book of Moon"/);
});
