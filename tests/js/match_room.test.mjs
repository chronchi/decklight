// The match (plan §7): the score line in the room screen, the siding sheet's rule and its Done button, and the final
// score in the game-over box. Pure renderers: no DOM, no server; the frames are the ones room.rs sends.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {roomHTML, roomOverHTML, sideDeck, sideIllegal, sideSwap, sidingHTML, matchLineHTML, matchFinalHTML, clock} =
  await import('../../web/render/room.js');
const {setLocale, t} = await import('../../web/lib/i18n.js');

// The card names a page resolves through its card cache (`roomUi.name = nameOf`); an unknown code prints #code.
const NAMES = {89631139: 'Blue-Eyes White Dragon', 46986414: 'Dark Magician'};
const name = (code) => NAMES[code] || `#${code}`;

const MAIN = [89631139, 89631139, 46986414, 46986414, 1, 2];
const EXTRA = [3, 4];
const SIDE = [5, 6];

/** A room frame as room.rs builds it (`room_frame`), with the match and the siding step the test is about. */
function roomFrame({state = 'siding', bestOf = 3, you = 1, opponent = 0, duel = 2, phase = 'siding', siding = null, seats = null} = {}) {
  return {
    t: 'room', role: 'guest', state, name: 'Kaito', server: 'mr.example:7911',
    seats: seats || [{pos: 0, name: 'Kaito', host: true, you: false, ready: true}, {pos: 1, name: 'You', host: false, you: true, ready: true}],
    ask: null, hand_result: null, rules: {text: 'TCG · 8000 LP · Master Rule 5'},
    match: {best_of: bestOf, needed: Math.ceil(bestOf / 2), you, opponent, duel, duels: duel, phase},
    siding,
    note: null, error: null,
  };
}

const siding = (over = {}) => ({
  after: 1,
  deck: {main: [...MAIN], extra: [...EXTRA], side: [...SIDE]},
  original: {main: [...MAIN], extra: [...EXTRA], side: [...SIDE]},
  accepted: false, locked: false, seconds_left: 118,
  ...over,
});

const sheet = (over = {}, ui = {}) => sidingHTML(siding(over), {name, ...ui});

test('the room screen carries the match score and the duel number, and nothing for a single duel', () => {
  const bo3 = roomHTML(roomFrame(), {name});
  assert.match(bo3, /class="matchline"/);
  assert.match(bo3, /Best of 3/);
  assert.match(bo3, /Duel 2/);
  assert.match(bo3, /<span class="mscore"[^>]*><b>1<\/b><span aria-hidden="true"> — <\/span><b>0<\/b><\/span>/);
  // The score is the match's own field, never the last duel's result.
  assert.doesNotMatch(bo3, /gameover/);
  // A single duel has no score to show, only its name.
  const bo1 = roomHTML(roomFrame({bestOf: 1, state: 'dueling', phase: 'duel', duel: 1}), {name});
  assert.match(bo1, /Single duel/);
  assert.doesNotMatch(bo1, /class="mscore"/);
  // The frame's numbers are shown as they come (a decided match reads 2-0).
  const two = roomHTML(roomFrame({you: 2, opponent: 0, duel: 3, state: 'ended', phase: 'match_over'}), {name});
  assert.match(two, /<b>2<\/b>/);
});

test('the score line is built from the room frame alone and a room without one draws nothing', () => {
  assert.equal(matchLineHTML({}), '');
  assert.equal(matchLineHTML(null), '');
  assert.match(matchLineHTML(roomFrame()), /Best of 3/);
});

test("the siding sheet shows the three piles with their counts and the deck's cards", () => {
  const h = sheet({}, {pile: 'main'});
  assert.match(h, /id="sd-h"/);
  assert.match(h, /Side deck/);
  // Tabs: main, extra, side, each with its own count.
  for (const [pile, n] of [['main', 6], ['extra', 2], ['side', 2]]) {
    assert.match(h, new RegExp(`data-act="sidepile" data-pile="${pile}">\\s*(Main|Extra|Side) <span class="dkn">${n}</span>`), pile);
  }
  // The visible pile is the main deck, as rows over the same card-list markup the deck sheet uses: one row per card
  // with its copies (plan ux5 item 6: "the summary with multiplicities").
  assert.match(h, /aria-selected="true"[^>]*data-pile="main"/);
  assert.equal((h.match(/data-act="sidepick"/g) || []).length, 4, 'four rows: six cards, four distinct codes');
  assert.match(h, /Blue-Eyes White Dragon ×2/);
  assert.match(h, /Dark Magician ×2/);
  // The countdown, the swap summary against the registered deck, and the edit tools.
  assert.match(h, /1:58 left/);
  assert.match(h, /Changes from your registered deck/);
  assert.match(h, /No changes from your registered deck · Main 6 · Extra 2 · Side 2/);
  assert.match(h, /data-act="sideundo" disabled/);
  assert.match(h, /data-act="sidereset">As registered/);
  // Done is the primary action, Leave always works.
  assert.match(h, /data-act="sidesend">Done/);
  assert.match(h, /data-act="roomleave">Leave the match/);
  // A pile tab shows that pile's cards.
  const side = sheet({}, {pile: 'side'});
  assert.equal((side.match(/data-act="sidepick"/g) || []).length, SIDE.length);
  assert.match(side, /#5/);
});

test('Done is enabled only while the deck keeps the server rule', () => {
  // The unchanged deck (Keep deck) is legal.
  assert.equal(sideIllegal(sideDeck(siding().deck), sideDeck(siding().original)), null);
  assert.match(sheet(), /data-act="sidesend">Done/);
  assert.doesNotMatch(sheet(), /data-act="sidesend" disabled/);
  // A changed main count is illegal and names both numbers.
  const short = siding({deck: {main: MAIN.slice(1), extra: [...EXTRA], side: [...SIDE]}});
  const why = sideIllegal(sideDeck(short.deck), sideDeck(short.original));
  assert.equal(why.msg, 'match.side.reason.main');
  assert.deepEqual(why.args, {n: 6, now: 5});
  const h = sheet(short);
  assert.match(h, /data-act="sidesend" disabled/);
  assert.match(h, /Main must stay 6 cards \(5 now\)/);
  // A changed extra count is refused too.
  const extra = siding({deck: {main: [...MAIN], extra: [3], side: [...SIDE]}});
  assert.equal(sideIllegal(sideDeck(extra.deck), sideDeck(extra.original)).msg, 'match.side.reason.extra');
  assert.match(sheet(extra), /data-act="sidesend" disabled/);
  // A card that appeared and one that disappeared break the multiset (Multirole compares main+extra+side as one map).
  const invented = {main: [...MAIN.slice(0, 5), 7], extra: [...EXTRA], side: [...SIDE]};
  assert.equal(sideIllegal(sideDeck(invented), sideDeck(siding().original)).msg, 'match.side.reason.cards');
  const dropped = {main: [...MAIN], extra: [...EXTRA], side: [5, 8]};
  assert.equal(sideIllegal(sideDeck(dropped), sideDeck(siding().original)).msg, 'match.side.reason.cards');
  // A deck the frame has not loaded yet is not silently legal.
  assert.equal(sideIllegal(null, sideDeck(siding().original)).msg, 'match.side.reason.missing');
  // Duplicate codes are a multiset: three copies of a card that was there twice is not the same deck.
  const three = {main: [89631139, 89631139, 89631139, 46986414, 1, 2], extra: [...EXTRA], side: [...SIDE]};
  assert.equal(sideIllegal(sideDeck(three), sideDeck(siding().original)).msg, 'match.side.reason.cards');
});

test('a swap by tap moves one card between main and side, or extra and side, and keeps every count', () => {
  const deck = sideDeck(siding().deck);
  const swapped = sideSwap(deck, 'side', 'main', 0, 4);
  assert.deepEqual(swapped.main, [89631139, 89631139, 46986414, 46986414, 5, 2]);
  assert.deepEqual(swapped.side, [1, 6]);
  assert.equal(swapped.main.length, deck.main.length);
  assert.equal(sideIllegal(swapped, sideDeck(siding().original)), null, 'a swap is always legal');
  // extra <-> side.
  const up = sideSwap(deck, 'extra', 'side', 1, 0);
  assert.deepEqual(up.extra, [3, 5]);
  assert.deepEqual(up.side, [4, 6]);
  assert.equal(sideIllegal(up, sideDeck(siding().original)), null);
  // main <-> extra is not a pair the sheet offers: it would turn a main-deck card into an extra-deck one.
  assert.equal(sideSwap(deck, 'main', 'extra', 0, 0), null);
  assert.equal(sideSwap(deck, 'extra', 'main', 0, 0), null);
  // Out of range, or the same pile, is nothing.
  assert.equal(sideSwap(deck, 'side', 'main', 9, 0), null);
  assert.equal(sideSwap(deck, 'side', 'main', 0, 9), null);
  assert.equal(sideSwap(deck, 'side', 'side', 0, 1), null);
  assert.equal(sideSwap(null, 'side', 'main', 0, 0), null);
  // The frame's arrays are never edited in place.
  assert.deepEqual(deck.side, [...SIDE]);
});

test('the sheet renders the selection, honours accepted and locked, and sends nothing after either', () => {  // A selected card in another pile: the swap bar names it, and the visible pile's rows are untouched.
  const sel = sheet({}, {pile: 'side', sel: {pile: 'main', i: 2}});
  assert.match(sel, /Tap a side card to swap with/);
  assert.match(sel, /Dark Magician/);
  assert.match(sel, /data-act="sidecancel">Cancel/);
  const toSide = sheet({}, {pile: 'main', sel: {pile: 'side', i: 0}});
  assert.match(toSide, /Tap a main or extra card to swap with/);
  // A selection in the visible pile is marked for assistive tech.
  const same = sheet({}, {pile: 'main', sel: {pile: 'main', i: 1}});
  // Aggregated rows: the selected copy's card row is the one marked, whichever copy of it was picked.
  assert.match(same, /class="dkcard on" aria-pressed="true" data-act="sidepick" data-pile="main" data-i="0"/);
  // Once our deck is in, and once the countdown sent the unchanged deck, the sheet is read-only.
  const accepted = sheet({accepted: true}, {opp: 'Kaito'});
  assert.match(accepted, /Your deck is in\. Waiting for Kaito…/);
  assert.match(accepted, /data-act="sidesend" disabled/);
  assert.match(accepted, /data-act="sidepick"[^>]* disabled|disabled[^>]*data-act="sidepick"/);
  assert.doesNotMatch(accepted, /left · your opponent is waiting/, 'no countdown once the deck is in');
  const locked = sheet({locked: true, seconds_left: 0}, {sel: {pile: 'side', i: 0}, opp: 'Kaito'});
  assert.match(locked, /The unchanged deck was sent\. Waiting for Kaito…/);
  assert.match(locked, /data-act="sidesend" disabled/);
  assert.doesNotMatch(locked, /data-act="sidecancel"/, 'nothing left to cancel');
  // A tap the sheet cannot turn into a swap says why, in the sheet itself.
  const note = sheet({}, {note: t('match.side.pair')});
  assert.match(note, /Main and extra cards do not swap with each other/);
  assert.match(note, /role="alert"/);
});

test('the game-over box shows the final score only for a decided match', () => {
  const state = (match, winner, reason) => ({
    t: 'state', view: {turn: 12, you: {lp: 0}, bot: {lp: 2100}}, room: {opponent: 'Kaito', role: 'guest'},
    match, result: {winner, reason},
  });
  const bo3 = state({best_of: 3, needed: 2, you: 2, opponent: 1, duel: 3, duels: 3, phase: 'match_over'}, 'you', 'win');
  const box = roomOverHTML(bo3, null, bo3.match);
  assert.match(box, /You won the match/);
  assert.match(box, /Match 2–1/);
  assert.match(box, /id="gameover"/);
  // A lost match names the opponent.
  const lost = state({best_of: 3, needed: 2, you: 1, opponent: 2, duel: 3, duels: 3, phase: 'match_over'}, 'opponent', 'win');
  assert.match(roomOverHTML(lost, null, lost.match), /Kaito won the match/);
  assert.match(roomOverHTML(lost, null, lost.match), /Match 1–2/);
  // A single duel keeps the duel's own words and no match line.
  const bo1 = state({best_of: 1, needed: 1, you: 1, opponent: 0, duel: 1, duels: 1, phase: 'match_over'}, 'you', 'win');
  const single = roomOverHTML(bo1, null, bo1.match);
  assert.match(single, /Victory/);
  assert.doesNotMatch(single, /Match 1–0/);
  assert.equal(matchFinalHTML({best_of: 1, you: 1, opponent: 0}), '');
  // A match that ends on a drop keeps the score it had and invents no winner.
  const drop = state({best_of: 3, needed: 2, you: 1, opponent: 1, duel: 3, duels: 2, phase: 'ended'}, null, 'disconnect');
  assert.match(roomOverHTML(drop, null, drop.match), /Match 1–1/);
  // The box falls back to the frame's own match when the caller does not pass one.
  assert.match(roomOverHTML(bo3, null), /Match 2–1/);
});

test('the match words are translated in pt-BR', () => {
  setLocale('pt-BR', {'match.box.score': 'Partida {you}–{opp}', 'match.best_of': 'Melhor de {n}'});
  assert.equal(t('match.box.score', {you: 2, opp: 1}), 'Partida 2–1');
  assert.equal(t('match.best_of', {n: 3}), 'Melhor de 3');
  setLocale('en');
});

test('the countdown clock renders minutes and seconds', () => {
  assert.equal(clock(120), '2:00');
  assert.equal(clock(118), '1:58');
  assert.equal(clock(7), '0:07');
  assert.equal(clock(0), '0:00');
  assert.equal(clock(-5), '0:00');
  assert.equal(clock(undefined), '0:00');
});

test('the room note is a Text object from room.rs and renders as its sentence, never [object Object]', () => {
  const frame = roomFrame({state: 'lobby', bestOf: 1, phase: 'lobby'});
  frame.note = {msg: 'server.room.note_shared', args: {}, text: 'Games may be shared anonymously for research'};
  const h = roomHTML(frame, {name});
  assert.doesNotMatch(h, /object Object/);
  assert.match(h, /Games may be shared anonymously for research/);
});

test('the rule line names the mode from the duel flags: a master rule or GOAT/Rush/Speed/Custom', () => {
  const rule = (mode) => t('server.room.rules', {region: 'both', lp: 8000, mode});
  assert.equal(rule('4'), 'OCG/TCG · 8000 LP · Master Rule 4');
  assert.equal(rule('goat'), 'OCG/TCG · 8000 LP · GOAT');
  assert.equal(rule('custom'), 'OCG/TCG · 8000 LP · Custom rules');
});
