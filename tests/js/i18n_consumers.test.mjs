// Phase 0 client consumers (docs/plans/i18n-phase0-schema.md §4): the client reads the
// typed fields and renders `{msg, args}`; old mock shapes still work.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { asText, fieldText, msgKey, msgText, setCardNameResolver, setLocale, t } from '../../web/lib/i18n.js';
import { zonePicks, labelParts, twinKey, placeTwins } from '../../web/lib/prompt.js';
import { markInfo, markKey, markWord, markCount, MARK_ORDER } from '../../web/lib/marks.js';
import { negTag } from '../../web/lib/neg.js';
import { errorInfo } from '../../web/lib/errors.js';

const here = (p) => new URL(p, import.meta.url);

test('C1 zonePicks reads option.args, never the English label', () => {
  const opt = (index, side, zone, seq = null, col = null, slot = null) => ({
    index, verb: 'place', label: 'ignored English',
    args: {side, zone, seq, col, slot},
  });
  const p = {
    kind: 'place',
    options: [
      opt(0, 'you', 'mzone', 2, 3),
      opt(1, 'opp', 'mzone', 0, 5),
      opt(2, 'you', 'szone', 4, 5),
      opt(3, 'you', 'field'),
      opt(4, 'bot', 'field'),
      opt(5, 'you', 'pendulum', null, null, 'left'),
      opt(6, 'opp', 'pendulum', null, null, 'left'),
      opt(7, 'you', 'emz', null, null, 'right'),
      {index: 8, verb: 'cancel', label: 'Cancel'},
    ],
  };
  const zp = zonePicks(p, {0: {rank: 1}});
  assert.equal(zp.you.m[2].index, 0);
  assert.equal(zp.you.m[2].hint.rank, 1);
  assert.equal(zp.bot.m[0].index, 1);
  assert.equal(zp.you.s[4].index, 2);
  assert.equal(zp.you.f.index, 3);
  assert.equal(zp.bot.f.index, 4);
  assert.equal(zp.you.s[0].index, 5);   // your left pendulum = slot 0
  assert.equal(zp.bot.s[4].index, 6);   // the opponent's left is mirrored
  assert.equal(zp.emz.right.index, 7);
});

test('C1 falls back to the old English labels for Phase 0 mocks', () => {
  const p = {
    kind: 'place',
    options: [
      {index: 0, verb: 'place', label: 'Your Monster Zone 3'},
      {index: 1, verb: 'place', label: "Opponent's Spell & Trap Zone 1"},
      {index: 2, verb: 'place', label: 'Extra Monster Zone (left)'},
    ],
  };
  const zp = zonePicks(p);
  assert.equal(zp.you.m[2].index, 0);
  assert.equal(zp.bot.s[4].index, 1);
  assert.equal(zp.emz.left.index, 2);
});

test('C2 splitLabel is gone; an activation with an effect renders its plain label plus the effect', () => {
  const hand = readFileSync(here('../../web/render/hand.js'), 'utf8');
  assert.doesNotMatch(hand, /function splitLabel/);
  setCardNameResolver((code) => (code === 14558127 ? 'Ash Blossom & Joyous Star' : `#${code}`));
  const [label, effect] = labelParts({
    msg: 'view.label.activate_effect', args: {card: 14558127, effect: 'negate it'}, label: 'ignored',
    effect: 'negate it',
  });
  assert.equal(label, 'Activate Ash Blossom & Joyous Star');
  assert.equal(effect, 'negate it');
  const [same, none] = labelParts({msg: 'view.label.option_effect', args: {effect: 'destroy it'}, label: 'destroy it', effect: 'destroy it'});
  assert.equal(same, 'destroy it');
  assert.equal(none, null);
});

test('C3 twins count by structure (verb|card|where), not by label text', () => {
  const a = {verb: 'select', card: {code: 7}, where: {side: 'you', zone: 'hand', seq: 0}, label: 'Copy'};
  const b = {verb: 'select', card: {code: 7}, where: {side: 'you', zone: 'deck', seq: 3}, label: 'Copy'};
  const c = {verb: 'select', card: {code: 8}, where: {side: 'you', zone: 'hand', seq: 0}, label: 'Copy'};
  assert.equal(twinKey(a), twinKey(b), 'same card and verb: twins');
  assert.notEqual(twinKey(a), twinKey(c), 'a different card is not a twin');
  const out = placeTwins([a, b]);
  assert.equal(out[0].twinPlace, 'you_hand', 'the place is a catalog select key, not English glued on');
  assert.equal(out[1].twinPlace, 'you_deck');
  assert.equal(labelParts(out[0])[0], 'Copy · in hand');
  assert.equal(labelParts(out[1])[0], 'Copy · in the Deck');
  assert.equal(out[0].msg, undefined, 'structure survives the suffix');
});

test('C7-C11 marks: enum keys, old words mapped once, counts from either key', () => {
  assert.deepEqual(MARK_ORDER, ['good', 'inaccuracy', 'mistake', 'blunder', 'missed']);
  assert.equal(markKey('Good'), 'good');
  assert.equal(markKey('Missed response'), 'missed');
  assert.equal(markKey('mistake'), 'mistake');
  assert.equal(markInfo('Blunder').cls, 'blund');
  assert.equal(markWord('Good'), 'Good');
  assert.equal(markWord('inaccuracy'), 'Inaccuracy');
  assert.equal(markWord('missed'), 'Missed response');
  assert.equal(markCount({good: 2, mistake: 1}, 'good'), 2);
  assert.equal(markCount({Good: 3}, 'good'), 3);
  assert.equal(markCount({}, 'blunder'), 0);
});

test('C16 neg is an object with a typed kind; the old string still renders', () => {
  const object = negTag({kind: 'by', card: {code: 24224830, name: 'Called by the Grave'}});
  assert.match(object, /negated by Called by the Grave/);
  assert.match(negTag({kind: 'effect', card: null}), /negated/);
  assert.doesNotMatch(negTag({kind: 'effect', card: null}), / by /);
  assert.match(negTag('by Called by the Grave'), /negated by Called by the Grave/);
});

test('C15 Stopped is the message key, not the English prefix', () => {
  assert.equal(errorInfo({message: {text: 'Stopped.', msg: 'ask.err.stopped', args: {}}, action: 'none'}).stopped, true);
  assert.equal(errorInfo({message: {text: 'Stopped waiting.', msg: 'ask.err.stopped'}, action: 'none'}).text, 'Stopped.');
  assert.equal(errorInfo({message: 'Stopped.'}).stopped, true, 'old bare string keeps the quiet case');
  assert.equal(errorInfo({message: {text: 'boom', msg: 'ask.err.fatal', args: {detail: 'boom'}}}).text, 'boom; try again');
});

test('Text objects under other field names: title, caption, rule, error, message', () => {
  assert.equal(asText('plain'), 'plain');
  assert.equal(asText({text: 'engine text'}), 'engine text');
  assert.equal(asText({text: 'x', msg: 'view.caption.win', args: {}}), 'Wins the duel');
  assert.equal(fieldText({label: 'Pass', msg: 'view.label.pass', args: {}}), 'Pass');
  assert.equal(fieldText({label: 'Cancel'}, 'label'), 'Cancel');
  assert.equal(fieldText({rule: 'x', msg: 'server.room.rules', args: {region: 'ocg', lp: 8000, mode: '5'}}, 'rule'),
    'OCG · 8000 LP · Master Rule 5');
  // The frame's own card object supplies the name before the per-code cache loads (§5.4 source 1).
  assert.equal(msgText({msg: 'view.label.activate', args: {card: 14558128}, card: {code: 14558128, name: 'Ash Blossom'}}),
    'Activate Ash Blossom');
  // `/__ready` (§11.3): `msg` is the key, empty when the sentence has none; `text` is the English.
  assert.equal(asText({msg: '', msg_args: {}, text: 'Unpacking…'}), 'Unpacking…');
  assert.equal(msgKey({msg: 'view.label.pass', args: {}}), 'view.label.pass');
  assert.equal(msgKey('x'), '');
});

test('C5 a hidden card (passcode 0) never reaches the name resolver', () => {
  const looked = [];
  setCardNameResolver((code) => { looked.push(code); return code ? `#${code}` : ''; });
  assert.equal(t('view.label.activate', {card: 0}), 'Activate ');
  assert.deepEqual(looked, []);
  assert.equal(t('view.label.activate', {card: 14558127}), 'Activate #14558127');
  // A card object is rendered by the name it already carries.
  assert.equal(t('view.stats.by', {card: {code: 24224830, name: 'Called by the Grave'}}), 'by Called by the Grave');
  setCardNameResolver(undefined);
});

test('{x, number} groups and {x, number, signed1} signs with one decimal', () => {
  setCardNameResolver(undefined);
  assert.equal(t('server.puzzle.goal', {kind: 'win', lp: 4300}), 'Win this turn · opponent has 4,300 LP');
  assert.equal(t('server.puzzle.goal', {kind: 'win', lp: '8,000'}), 'Win this turn · opponent has 8,000 LP');
  assert.equal(
    t('server.review.missed_note', {agent: {msg: 'view.label.activate', args: {card: 14558127}}, pp: -4.2}),
    'You passed; the agent would activate Activate #14558127 (-4.2 pp)',
  );
  assert.equal(
    t('server.review.missed_note', {agent: {msg: 'view.label.pass', args: {}}, pp: 1}),
    'You passed; the agent would activate Pass (+1.0 pp)',
  );
  setLocale('pt-BR', {});
  assert.equal(t('server.puzzle.goal', {kind: 'win', lp: 4300}), 'Win this turn · opponent has 4.300 LP');
  setLocale('en', {});
});
