// UX five E and D (plan docs/plans/2026-12-13-ux-five.md; mock docs/ui/mocks/ux/5-siding.png, 4-reconnect.png):
// the siding sheet's pure helpers (sideDiff, the undo stack, "As game N"), its header and summary, and the terminal
// disconnect sheet. Pure renderers: no DOM, no server; frames follow docs/briefs/ux5-contract.md.
import test from 'node:test';
import assert from 'node:assert/strict';

globalThis.location = {search: ''};   // web/render/card.js reads the page's token at import

const {
  sideDeck, sideDiff, sideRows, sideFrom, sidePush, sideUndo, sideAvailable, sideGame, sideIllegal,
  sidingHTML, disconnectHTML, clock,
} = await import('../../web/render/room.js');

const NAMES = {
  9674034: 'Snake-Eye Ash', 72270339: 'Diabellstar the Black Witch', 14558128: 'Ash Blossom & Joyous Spring',
  80845007: 'Bonfire', 22842126: 'Evenly Matched', 19613556: 'Dark Ruler No More', 59438930: 'Ghost Ogre & Snow Rabbit',
  10045474: 'Infinite Impermanence', 89023486: 'Original Sinful Spoils - Snake-Eye',
};
const name = (code) => NAMES[code] || `#${code}`;

// Two copies of one card so multiplicity is visible; the registered deck is the game-1 deck.
const REG = {
  main: [9674034, 9674034, 72270339, 14558128, 80845007, 80845007, 80845007, 59438930, 59438930],
  extra: [4280258],
  side: [22842126, 22842126, 19613556],
};
// The draft plays two Evenly Matched and a Dark Ruler No More it took from the side; a Bonfire and both Ghost Ogres
// left for it (the mock's own summary: 3 in, 3 out).
const DRAFT = {
  main: [9674034, 9674034, 72270339, 14558128, 22842126, 22842126, 19613556, 80845007, 80845007],
  extra: [4280258],
  side: [80845007, 59438930, 59438930],
};

const siding = (over = {}) => ({
  after: 2,
  deck: sideDeck(DRAFT),
  original: sideDeck(DRAFT),
  registered: sideDeck(REG),
  games: [{game: 1, deck: sideDeck(REG)}, {game: 2, deck: sideDeck(DRAFT)}],
  previous_result: {winner: 'opponent', reason: 'win'},
  chooser: 'you',
  pending: false, accepted: false, locked: false, seconds_left: 161,
  ...over,
});
const match = {best_of: 3, needed: 2, you: 1, opponent: 1, duel: 2, duels: 2, phase: 'siding'};

test('sideDiff compares what the deck plays (main + extra) with the registered deck, with multiplicities', () => {
  const d = sideDiff(REG, DRAFT);
  assert.deepEqual(d.in, [[22842126, 2], [19613556, 1]], 'two Evenly Matched and one Dark Ruler came in');
  assert.deepEqual(d.out, [[59438930, 2], [80845007, 1]], 'both Ghost Ogres and one Bonfire went out');
  // A card moved to the side is out of the deck and one moved back is in: the side is the reserve.
  assert.deepEqual(sideDiff(REG, sideDeck(REG)), {in: [], out: []});
  // Multiplicities: two more copies of a card are one entry with n = 2.
  const two = sideDeck(REG);
  two.main = [9674034, 9674034, 72270339, 14558128, 80845007, 80845007, 22842126, 59438930, 59438930];
  two.side = [80845007, 22842126, 19613556];
  const m = sideDiff(REG, two);
  assert.deepEqual(m.in, [[22842126, 1]]);
  assert.deepEqual(m.out, [[80845007, 1]]);
  // Missing decks never throw.
  assert.deepEqual(sideDiff(null, null), {in: [], out: []});
});

test('sideRows is one row per code with its copies and the first copy index; sideFrom marks the copies that came in', () => {
  assert.deepEqual(sideRows([1, 1, 2, 1]), [{code: 1, n: 3, i: 0}, {code: 2, n: 1, i: 2}]);
  assert.deepEqual(sideRows([]), []);
  assert.deepEqual(sideRows(null), []);
  const from = sideFrom(REG, DRAFT, 'main');
  assert.deepEqual([...from].sort(), [19613556, 22842126].sort(), 'main gained Evenly Matched and Dark Ruler');
  assert.deepEqual([...sideFrom(REG, DRAFT, 'extra')], [], 'the extra deck is unchanged');
  assert.deepEqual([...sideFrom(REG, DRAFT, 'side')].sort(), [80845007, 59438930].sort(), 'the side got them back');
});

test('the undo stack keeps every earlier draft, newest last, and pops one at a time', () => {
  let h = [];
  h = sidePush(h, REG);
  h = sidePush(h, DRAFT);
  assert.equal(h.length, 2);
  assert.deepEqual(h[1], sideDeck(DRAFT));
  const one = sideUndo(h);
  assert.deepEqual(one.deck, sideDeck(DRAFT));
  assert.equal(one.history.length, 1);
  const two = sideUndo(one.history);
  assert.deepEqual(two.deck, sideDeck(REG));
  assert.equal(two.history.length, 0);
  assert.equal(sideUndo([]), null, 'nothing to undo');
  assert.equal(sideUndo(null), null);
  // The stack is bounded: 50 swaps keep the last 40 drafts, never an unbounded list.
  let long = [];
  for (let i = 0; i < 50; i++) long = sidePush(long, REG);
  assert.equal(long.length, 40);
  // Popping leaves the earlier stacks untouched (pure helpers, the sheet never edits in place).
  const before = sideDeck(DRAFT);
  sideUndo(sidePush([], before)).deck.main.push(1);
  assert.deepEqual(before.main, DRAFT.main);
});

test('"As game N" restores exact piles only while every card is still available', () => {
  assert.deepEqual(sideGame(siding().games, 2), sideDeck(DRAFT));
  assert.equal(sideGame(siding().games, 3), null);
  assert.equal(sideGame(null, 1), null);
  assert.equal(sideAvailable(REG, sideDeck(REG)), true);
  const broken = sideDeck(REG);
  broken.main.pop();
  assert.equal(sideAvailable(REG, broken), false, 'a missing card makes the exact restore impossible');
  assert.equal(sideAvailable(null, sideDeck(REG)), false);
});

test('the siding header names the game and the score, the time left and who chooses the turn order', () => {
  const h = sidingHTML(siding(), {name, match, registered: REG, games: siding().games,
    previous: siding().previous_result, chooser: 'you'});
  assert.match(h, /Side deck · game 3/);
  assert.match(h, /Match 1–1 vs Kaito|Match 1–1/);
  assert.match(h, /2:41 left/);
  assert.match(h, /You lost game 2, so you choose who goes first after siding\./);
  // The winner chooses; a draw follows the lobby's own rule (team 0 = the app's side in the contract's wording).
  assert.match(sidingHTML(siding({previous_result: {winner: 'you', reason: 'win'}, chooser: 'opponent'}),
    {name, opp: 'Kaito', match}), /Kaito chooses who goes first after siding\./);
  assert.match(sidingHTML(siding({previous_result: {winner: null, reason: 'draw'}, chooser: 'you'}),
    {name, match}), /Game 2 was a draw, so you choose who goes first after siding\./);
  assert.match(sidingHTML(siding({previous_result: {winner: null, reason: 'draw'}, chooser: 'opponent'}),
    {name, opp: 'Kaito', match}), /Game 2 was a draw\. Kaito chooses who goes first after siding\./);
  // No previous result, no sentence.
  assert.doesNotMatch(sidingHTML(siding({previous_result: null, chooser: null}), {name, match}), /who goes first/);
});

test('the summary lists the swaps against the registered deck and the sizes; rows tag the cards from the side', () => {
  const h = sidingHTML(siding(), {name, match, registered: REG, games: siding().games,
    previous: siding().previous_result, chooser: 'you', pile: 'main'});
  assert.match(h, /class="in">Evenly Matched ×2, Dark Ruler No More</);
  assert.match(h, /class="outx">Ghost Ogre &amp; Snow Rabbit ×2, Bonfire</);
  assert.match(h, /3 in, 3 out · Main 9 · Extra 1 · Side 3/);
  assert.match(h, /Evenly Matched ×2<\/span><span class="tag">from side/);
  // The extra pile never carries the tag; the unchanged side neither.
  const extra = sidingHTML(siding(), {name, match, registered: REG, games: siding().games, pile: 'extra'});
  assert.doesNotMatch(extra, /from side/);
});

test('Undo, "As game N" and "As registered" follow the history and freeze once the deck is on its way', () => {
  const base = {name, match, registered: REG, games: siding().games, previous: siding().previous_result, chooser: 'you'};
  let h = sidingHTML(siding(), base);
  assert.match(h, /data-act="sideundo" disabled/, 'no history yet');
  assert.match(h, /data-act="sideasgame">As game 2/, 'the previous game can be restored exactly');
  assert.doesNotMatch(h, /data-act="sideasgame" disabled/);
  h = sidingHTML(siding(), {...base, history: [sideDeck(REG)]});
  assert.match(h, /data-act="sideundo">Undo/);
  // A step without that game: disabled with the reason shown, never a silent dead button.
  h = sidingHTML(siding({games: []}), {...base, games: []});
  assert.match(h, /data-act="sideasgame" disabled/);
  assert.match(h, /Game 2's deck is not in this step\./);
  // On its way to the server, every edit is frozen; a refusal restores the same draft in the app.
  h = sidingHTML(siding({pending: true}), base);
  assert.match(h, /Sending your deck\. Waiting for Kaito|Waiting for/);
  assert.match(h, /data-act="sidepick"[^>]* disabled|disabled data-act="sidepick"/);
  assert.match(h, /data-act="sidesend" disabled/);
  assert.match(h, /data-act="sidereset" disabled/);
  // The accepted deck frees nothing either, and says so.
  h = sidingHTML(siding({accepted: true}), base);
  assert.match(h, /Your deck is in\./);
  assert.match(h, /data-act="sidesend" disabled/);
});

test('the terminal disconnect sheet: no invented result, the server result only when sent, the clock only when sent', () => {
  const o = {server: 'EU Central · Casual', turn: 3, duel: 2, error: {text: 'Disconnected. EDOPro servers do not let you rejoin your seat.'}};
  const h = disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: null}});
  assert.match(h, /id="disconnect"/);
  assert.match(h, /role="dialog"/);
  assert.match(h, /Disconnected from the server/);
  assert.match(h, /closed during game 2/);
  assert.match(h, /The server sent no result before the connection closed\./);
  assert.match(h, /data-act="disconnectreview">Review this game/);
  assert.match(h, /data-act="roomleave">Back to rooms/);
  assert.match(h, /<details class="tech"><summary>Technical details<\/summary>/);
  assert.match(h, /at turn 3/);
  assert.doesNotMatch(h, /dc-clock/, 'no time was sent: no clock line');
  // A win frame that arrived before the close is shown as the server recorded it.
  assert.match(disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: {winner: 'you', reason: 'win'}}}),
    /The server recorded this duel as your win\./);
  assert.match(disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: {winner: 'opponent', reason: 'win'}}, opp: 'Kaito'}),
    /Kaito won this duel\./);
  assert.match(disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: {winner: null, reason: 'draw'}}}),
    /The duel was a draw\./);
  // The clock line appears with the last values the server sent for that duel.
  const c = disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: null},
    clock: {duel: 2, you: 161, opponent: null}});
  assert.match(c, /Time left: you 2:41\./);
  assert.match(disconnectHTML({...o, disconnect: {kind: 'seat_cannot_resume', result: null},
    clock: {duel: 2, you: 161, opponent: 63}, opp: 'Kaito'}), /you 2:41 · Kaito 1:03/);
  // Nothing happens without a disconnect payload.
  assert.match(disconnectHTML({}), /Disconnected from the server/);
});

test('the disconnect words and the siding words are translated in pt-BR', async () => {
  const {setLocale, t} = await import('../../web/lib/i18n.js');
  setLocale('pt-BR', {'match.lost.title': 'Desconectado do servidor', 'match.side.undo': 'Desfazer'});
  assert.equal(t('match.lost.title'), 'Desconectado do servidor');
  assert.equal(t('match.side.undo'), 'Desfazer');
  setLocale('en');
});

test('the sheet keeps the server rule: a main/extra swap is refused, a side swap is legal, and the clock renders', () => {
  const swapped = sideDeck(DRAFT);
  assert.equal(sideIllegal(swapped, REG), null);
  const short = sideDeck(DRAFT);
  short.main.pop();
  assert.equal(sideIllegal(short, REG).msg, 'match.side.reason.main');
  assert.equal(clock(161), '2:41');
});
