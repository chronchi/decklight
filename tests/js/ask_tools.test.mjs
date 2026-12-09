import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
const {analysisOutput} = await import('../../web/features/ask/tool-output.js');
const {trailHTML, toolArg, toolLabel, cardsIn} = await import('../../web/features/ask/view.js');

// Field names below are the server's serialized shapes:
//   search/show: rust/crates/decklight-catalog/src/live.rs (run_search / show_result) and tools.v3.json
//   draft:       rust/crates/decklight-catalog/src/ask.rs (deck_draft) and tools.v3.json
// The numbers are the measured live/pinned data (NOTEBOOK 2026-11-27 15:48, ask-deck-b findings) or the approved
// mock's live counts; no edge or count is invented by the renderer.
const record = (over) => Object.assign({
  id: 'ygoprodeck:743591', name: 'Sky Striker', event: 'YCS Orlando', event_date: '2026-11-07',
  date_source: 'provider_description', format: 'tcg', format_source: 'provider_description',
  placement: 'Top 16', placement_rank: 16, player: null, url: 'https://ygoprodeck.com/deck/sky-striker-743591',
  counts: {main: 40, extra: 15, side: 15}, list_sha256: 'a'.repeat(64),
}, over);

const toonRecords = [
  record({id: 'ygoprodeck:1', name: 'Toon', event: 'Rende WCQ', event_date: '2026-11-01', placement: 'Winner', placement_rank: 1}),
  record({id: 'ygoprodeck:2', name: 'Tri-Brigade Toon', event: 'Bordeaux WCQ', event_date: '2026-10-25', format: null, format_source: null, placement: 'Top 8', placement_rank: 8}),
  record({id: 'ygoprodeck:3', name: 'Toon', event: 'Doha WCQ', event_date: '2026-10-20', placement: 'Winner', placement_rank: 1}),
  record({id: 'ygoprodeck:4', name: 'Toon', event: 'Lisbon WCQ', event_date: '2026-10-12', placement: 'Top 4', placement_rank: 4}),
  record({id: 'ygoprodeck:5', name: 'Toon', event: 'Madrid WCQ', event_date: '2026-10-05', placement: 'Top 16', placement_rank: 16}),
];

function searchSummary(over) {
  return Object.assign({
    source: 'live', provider: 'YGOPRODeck', category: 'TCG + OCG', categories: ['tcg', 'ocg'],
    fetched_at: '2026-11-27T15:00:00Z',
    query: {archetype: 'Toon', archetype_match: null, format: null, from: null, to: null, rank_max: null, event: null, limit: 5},
    pages_scanned: 4, rows_seen: 140, matched: 59, returned: 5, truncated: true, complete: false,
    oldest_event_date: '2026-09-26', newest_event_date: '2026-11-07',
    by_format: {tcg: 4, unknown: 1}, excluded: {name_mismatch: 30}, records: toonRecords,
    note: 'the scan matched more lists than the requested limit; narrow the filters for the rest',
  }, over);
}

const search = (summary) => ({summary, ref: {records: summary.records.map((r) => r.id), provider: 'ygoprodeck'}});
const call = (name, result, over) => Object.assign({
  id: 'call-' + name, name, args: JSON.stringify({mode: 'search', archetype: 'Toon'}),
  result: JSON.stringify(result), done: true, ok: true, arg: '',
}, over || {});
const ui = (over) => Object.assign({dataKey: 'data:u:call', rowsKey: 'rows:u:call', label: 'Tournament lists',
  rawId: 'ak-raw-u-call', rowsId: 'ak-rows-u-call'}, over || {});

test('the mock tournament result: provider, live coverage, rows and View 5 results', () => {
  const h = analysisOutput('tournament_decks', search(searchSummary()), ui());
  assert.ok(h.includes('<strong>YGOPRODeck</strong>'), h);
  assert.ok(h.includes('Live · TCG and OCG · 5 of 59 matches'));
  assert.ok(h.includes('Toon · Rende WCQ') && h.includes('>Winner</span>'));
  assert.ok(h.includes('Tri-Brigade Toon · Bordeaux WCQ') && h.includes('>Top 8</span>'));
  assert.ok(h.includes('View 5 results'));
  assert.ok(h.includes('data-act="ask:out-rows"') && h.includes('aria-expanded="false"'));
  assert.ok(h.includes('aria-controls="ak-rows-u-call"'));
  assert.ok(h.includes('Showing 5 of 59; ask a narrower question.'));
  assert.ok(h.includes('Rows scanned') && h.includes('140'));
  assert.ok(h.includes('TCG 4, format unknown 1'));
  assert.ok(h.includes('data-act="ask:out-data"') && h.includes('aria-controls="ak-raw-u-call"'));
});

test('View N results expands every returned row, not another page', () => {
  const h = analysisOutput('tournament_decks', search(searchSummary()), ui({rowsOpen: true}));
  assert.ok(h.includes('Show fewer results'));
  assert.ok(h.includes('aria-expanded="true"'));
  assert.ok(h.includes('Doha WCQ') && h.includes('Lisbon WCQ') && h.includes('Madrid WCQ'));
  assert.ok(h.includes('2026-11-01 · TCG'), 'the detail line uses the returned date and format');
  assert.ok(!h.includes('Bordeaux WCQ</span><span class="ak-tour-place">Top 8</span><span class="ak-tour-detail">2026-10-25 · OCG'),
    'a null format is never called OCG');
});

test('the measured 12 of 82 coverage and a 20 of 59 truncated page are shown honestly', () => {
  const sky = [record({format: 'tcg'}), record({format: null}), record({format: null})];
  const h = analysisOutput('tournament_decks', search(searchSummary({
    matched: 82, returned: 12, truncated: true, by_format: {tcg: 12, unknown: 70}, records: sky,
  })), ui());
  assert.ok(h.includes('12 of 82 matches'));
  assert.ok(h.includes('TCG 12, format unknown 70'));
  const page = analysisOutput('tournament_decks', search(searchSummary({
    matched: 59, returned: 20, truncated: true, records: toonRecords,
  })), ui());
  assert.ok(page.includes('20 of 59 matches'));
  assert.ok(page.includes('Showing 20 of 59; ask a narrower question.'));
  assert.ok(!page.includes('Showing 20 of 20'), 'the denominator is matched, never rows.length');
});

test('a miss, a missing provider and a provider error stay readable', () => {
  const miss = analysisOutput('tournament_decks', search(searchSummary({
    matched: 0, returned: 0, truncated: false, complete: true, records: [],
    note: 'no list in the scanned window matched these filters; this is not the provider\'s whole result set',
  })), ui());
  assert.ok(miss.includes('No list in the scanned window matched these filters. Try a different deck name or event.'));
  assert.ok(miss.includes("no list in the scanned window matched these filters"));
  const noProvider = analysisOutput('tournament_decks', search(searchSummary({provider: null, records: [toonRecords[0]]})), ui());
  assert.ok(noProvider.includes('<strong>Tournament lists</strong>'));
  assert.ok(!noProvider.includes('YGOPRODeck'));
  const err = analysisOutput('tournament_decks', {error: 'YGOPRODeck is limiting or blocking tournament lookups (HTTP 429); try again later'}, ui({dataOpen: true}));
  assert.ok(err.includes('Could not get this result: YGOPRODeck is limiting'));
  assert.ok(err.includes('id="ak-raw-u-call"'));
  assert.ok(err.includes('&quot;error&quot;') || err.includes('&quot;error&quot;'));
});

test('a show card lists the fields and sections it has, and never a game link', () => {
  const summary = {
    source: 'live', provider: 'YGOPRODeck',
    record: record({name: 'Sky Striker', event: 'YCS Orlando', event_date: '2026-11-07', format: 'tcg',
      placement: 'Top 16', player: 'A Player', counts: {main: 40, extra: 0, side: null}}),
    sections: {
      main: {state: 'present', count: 40, unique: 2,
        cards: [{code: 14558127, name: 'Ash Blossom & Joyous Spring', n: 3}, {code: 424242, name: null, n: 1}]},
      extra: {state: 'empty', count: 0, unique: 0, cards: []},
      side: {state: 'absent', count: null, unique: 0, cards: []},
    },
    unresolved: [424242], unresolved_total: 1,
    note: 'live YGOPRODeck page; event, date, format and player are shown only when the provider recorded them',
  };
  const h = analysisOutput('tournament_decks', {summary, ref: {records: ['ygoprodeck:743591']}}, ui({label: 'Tournament lists'}));
  assert.ok(h.includes('<strong>Sky Striker</strong>') && h.includes('YGOPRODeck · Live'));
  assert.ok(h.includes('YCS Orlando') && h.includes('2026-11-07') && h.includes('Top 16') && h.includes('A Player'));
  assert.ok(h.includes('Main') && h.includes('40 cards') && h.includes('Extra') && h.includes('0 cards'));
  assert.ok(h.includes('Side') && h.includes('absent'));
  assert.ok(h.includes('Ash Blossom &amp; Joyous Spring ×3') && h.includes('#424242'));
  assert.ok(h.includes("1 passcode not in the app's card data: #424242"));
  assert.ok(h.includes('Empty.') && h.includes('Not recorded in this list.'));
  assert.ok(!h.includes('games:analysis') && !h.includes('[object Object]'), 'show.record is not a game id');
  const noFormat = analysisOutput('tournament_decks', {
    summary: {source: 'live', provider: 'YGOPRODeck', record: record({format: null, format_source: null}),
      sections: {main: {state: 'present', count: 40, cards: []}}, unresolved: [], unresolved_total: 0},
  }, ui());
  assert.ok(noFormat.includes('Format not recorded'));
  assert.ok(!noFormat.includes('>OCG<'));
});

test('show and draft card rows feed the known-name link fallback', () => {
  const showResult = {summary: {record: {id: 'ygoprodeck:743591'}, sections: {main: {cards: [
    {code: 14558127, name: 'Ash Blossom & Joyous Spring', n: 3}, {code: 424242, name: null, n: 1},
  ]}}}};
  const cards = cardsIn([JSON.stringify(showResult)]);
  assert.equal(cards.get('Ash Blossom & Joyous Spring'), 14558127);
  assert.ok(![...cards.keys()].includes('null'), 'an unnamed passcode is not a link');
  const draftResult = {summary: {diff: {cards: [{section: 'main', code: 26077387, name: 'Sky Striker Mobilize - Engage!', from: 2, to: 3}]}}};
  assert.equal(cardsIn([JSON.stringify(draftResult)]).get('Sky Striker Mobilize - Engage!'), 26077387);
});

test('the analysis footer still opens a game, but only for the six analysis tools', () => {
  const analysis = analysisOutput('timeline', {summary: {record: 'g1', turns: []}, ref: {}}, ui({label: 'Timeline'}));
  assert.ok(analysis.includes('data-act="games:analysis" data-id="g1"'));
  const show = analysisOutput('tournament_decks', {summary: {record: {name: 'x'}, sections: {}}, ref: {}}, ui());
  assert.ok(!show.includes('games:analysis'));
});

test('draft: empty, catalog, saved and live bases with exact diff, validation and the preview note', () => {
  const diff = [
    {section: 'main', code: 14558127, name: 'Ash Blossom & Joyous Spring', from: 2, to: 3},
    {section: 'main', code: 26077387, name: 'Sky Striker Mobilize - Engage!', from: 3, to: 2},
    {section: 'extra', code: 424242, name: null, from: 0, to: 1},
  ];
  const baseSummary = (base, over) => Object.assign({
    base, base_list_sha256: 'b'.repeat(64), list_sha256: 'c'.repeat(64),
    counts: {main: 5, extra: 0, side: null}, sections: {}, diff: {cards: diff, total: 3, sections: []},
    validation: {ruleset: 'standard-structural', ok: true,
      label: 'structurally valid (banlist, card database, aliases and card types not checked)',
      problems: [], coverage: {banlist: 'unavailable: no banlist is pinned or consulted'}},
    unresolved: [424242], unresolved_total: 1,
    references: [{id: 'ygoprodeck:743591', list_sha256: 'd'.repeat(64)}],
    note: 'preview only: nothing was saved, and this is not a banlist or card-database legality check',
  }, over || {});
  const empty = analysisOutput('deck_draft', {summary: baseSummary({kind: 'empty', list_sha256: 'e'.repeat(64)})}, ui({label: 'Deck draft'}));
  assert.ok(empty.includes('<strong>Deck draft</strong>') && empty.includes('Empty list'));
  assert.ok(empty.includes('Main') && empty.includes('5 cards') && empty.includes('Extra') && empty.includes('0 cards') && empty.includes('absent'));
  assert.ok(empty.includes('Ash Blossom &amp; Joyous Spring') && empty.includes('#424242'));
  assert.ok(empty.includes('2 → 3') && empty.includes('0 → 1'));
  assert.ok(empty.includes('structurally valid (banlist, card database, aliases and card types not checked)'));
  assert.ok(empty.includes('Preview only — nothing saved.'));
  assert.ok(empty.includes('1 passcode not in the app\'s card data: #424242'));
  assert.ok(empty.includes('ygoprodeck:743591 · dddddddddddddddd…'));
  assert.ok(!/\blegal\b/i.test(empty), 'a structural check is never called legal');

  const catalog = analysisOutput('deck_draft', {summary: baseSummary({kind: 'catalog', id: 'ygoprodeck:9', list_sha256: 'f'.repeat(64)})}, ui());
  assert.ok(catalog.includes('ygoprodeck:9'), 'the catalog base names itself (the old live/empty bug)');
  const saved = analysisOutput('deck_draft', {summary: baseSummary({kind: 'saved', id: 'sky-striker', name: 'Sky Striker', list_sha256: '1'.repeat(64)})}, ui());
  assert.ok(saved.includes('Sky Striker'));
  const live = analysisOutput('deck_draft', {summary: baseSummary({kind: 'live', id: 'ygoprodeck:1', name: 'Toon', list_sha256: '2'.repeat(64)})}, ui());
  assert.ok(live.includes('Toon') && live.includes('Tournament list'));
});

test('a long draft diff hides behind View all changes with aria state', () => {
  const many = Array.from({length: 10}, (_, i) => ({section: 'main', code: 1000 + i, name: 'Card ' + i, from: i, to: i + 1}));
  const summary = {
    base: {kind: 'saved', id: 'd', name: 'Deck', list_sha256: 'a'.repeat(64)}, base_list_sha256: 'a'.repeat(64),
    list_sha256: 'b'.repeat(64), counts: {main: 50, extra: 0, side: 0}, sections: {},
    diff: {cards: many, total: many.length, sections: []}, validation: {ok: true, label: 'structurally valid (banlist, card database, aliases and card types not checked)', problems: []},
    unresolved: [], unresolved_total: 0, references: [], note: 'preview only: nothing was saved',
  };
  const closed = analysisOutput('deck_draft', {summary}, ui({label: 'Deck draft'}));
  assert.ok(closed.includes('View all 10 changes') && closed.includes('aria-expanded="false"'));
  assert.ok(!closed.includes('Card 9'));
  const open = analysisOutput('deck_draft', {summary}, ui({label: 'Deck draft', rowsOpen: true}));
  assert.ok(open.includes('Show fewer changes') && open.includes('Card 9'));
});

test('tool output escapes every field, including diff names and section text', () => {
  const summary = {
    base: {kind: 'saved', id: 'x', name: '<img src=x onerror=alert(1)>', list_sha256: 'a'.repeat(64)},
    base_list_sha256: 'a'.repeat(64), list_sha256: 'b'.repeat(64), counts: {main: 1, extra: null, side: null},
    sections: {}, diff: {cards: [{section: '<script>', code: 1, name: '<b>x</b>', from: 0, to: 1}], total: 1},
    validation: {ok: false, label: 'structural problems', problems: [{text: '<img src=x>'}], coverage: {}},
    unresolved: [], unresolved_total: 0, references: [], note: 'preview only',
  };
  const h = analysisOutput('deck_draft', {summary}, ui({label: 'Deck draft'}));
  assert.ok(!h.includes('<img src=x') && !h.includes('<script>') && !h.includes('<b>x</b>'));
  assert.ok(h.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(h.includes('&lt;b&gt;x&lt;/b&gt;'));
});

test('the tool trail wires the third-level rows disclosure and raw data ids', () => {
  const result = search(searchSummary());
  const c = call('tournament_decks', result, {arg: 'Toon'});
  const closed = trailHTML('u', [c], {open: true, outs: new Set(['call-tournament_decks']), running: false, secs: 0});
  assert.ok(closed.includes('data-act="ask:out-rows" data-id="rows:u:call-tournament_decks"'), closed);
  assert.ok(closed.includes('aria-controls="ak-rows-u-call-tournament_decks"'));
  assert.ok(closed.includes('data-act="ask:out-data" data-id="data:u:call-tournament_decks"'));
  assert.ok(closed.includes('aria-controls="ak-raw-u-call-tournament_decks"'));
  assert.ok(closed.includes('role="group" aria-label="Tool result: Tournament lists"'));
  const open = trailHTML('u', [c], {open: true, outs: new Set(['call-tournament_decks', 'rows:u:call-tournament_decks']), running: false, secs: 0});
  assert.ok(open.includes('Show fewer results'));
});

test('the tool line names a catalog draft base and its change count', () => {
  const args = JSON.stringify({base: {kind: 'catalog', id: 'ygoprodeck:9'}, changes: [{op: 'add', section: 'main', code: 1}]});
  const result = JSON.stringify({summary: {base: {kind: 'catalog', id: 'ygoprodeck:9'}, diff: {cards: [{code: 1}]}}});
  assert.equal(toolArg('deck_draft', args, result), 'ygoprodeck:9, 1 change');
});

test('ask CSS keeps the narrow-screen contract and the mock typography', () => {
  const css = readFileSync(new URL('../../web/features/ask/ask.css', import.meta.url), 'utf8');
  assert.match(css, /\.ak-thread[^{]*\{[^}]*min-width:\s*0/);
  assert.match(css, /\.ak-a \.ak-tablewrap[^{]*\{[^}]*max-width:\s*100%[^}]*overflow-x:\s*auto/);
  assert.match(css, /\.ak-a table[^{]*\{[^}]*width:\s*max-content/);
  assert.match(css, /\.ak-a h3\s*\{\s*font-size:\s*20px/);
  assert.match(css, /\.ak-a strong/);
  assert.match(css, /\.ak-a blockquote/);
  assert.match(css, /\.ak-a \.ak-pre[^{]*\{[^}]*overflow-x:\s*auto/);
  assert.match(css, /\.ak-tool-data[^{]*\{[^}]*overflow:\s*auto/);
});

test('the writing deck tools name the deck, its state and the change count in the trail', () => {
  const saved = JSON.stringify({summary: {name: 'Toon', state: 'draft', created: true, edit: {changes: 2}},
    block: {kind: 'saved_deck', id: 'toon-a1b2c3', name: 'Toon', state: 'draft'}});
  assert.equal(toolArg('deck_save', '{}', saved), 'Toon, created as Draft, 2 changes');
  const updated = JSON.stringify({summary: {name: 'Toon', state: 'draft', created: false, edit: {diff: {total: 1}}},
    block: {kind: 'saved_deck', id: 'toon-a1b2c3', name: 'Toon', state: 'draft'}});
  assert.equal(toolArg('deck_save', '{}', updated), 'Toon, saved as Draft, 1 change');
  const ready = JSON.stringify({summary: {name: 'Toon', state: 'ready'}, block: {name: 'Toon', state: 'ready'}});
  assert.equal(toolArg('deck_state', '{}', ready), 'Toon, Ready');
  assert.equal(toolLabel('deck_save'), 'Deck saved');
  assert.equal(toolLabel('deck_state'), 'Deck state');
});
