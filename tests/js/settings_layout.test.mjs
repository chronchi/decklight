// Settings layout (docs/plans/i18n.md Revision 1, mock docs/ui/mocks/settings/settings-compare.png): General ->
// Gameplay -> Learning aids -> Cards -> Downloads & storage -> About, with the pack details collapsed and the app's
// version, links and licence sheet in About. settingsHTML() needs the browser globals, so this checks the rendered
// markup at its source (the mock page itself is the DOM check); the visible English comes from the catalog.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';

import en from '../../web/i18n/en.js';

const src = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
const fn = (name) => {
  const start = src.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name + ' exists');
  const end = src.indexOf('\n}\n', start);
  assert.ok(end > start, name + ' has a body');
  return src.slice(start, end);
};
const settings = fn('settingsHTML');
const pack = fn('packPanelHTML');

test('the sections are in the approved order and the removed placeholders are gone', () => {
  const order = ['set-general', 'set-gameplay', 'set-learning', 'set-cards', 'set-downloads', 'set-about'];
  let last = -1;
  for (const id of order) {
    const at = settings.indexOf('id="' + id + '"');
    assert.ok(at > last, id + ' comes after the previous section');
    last = at;
  }
  for (const gone of ['set-appearance', 'set-profile', 'set-sound', '>Sound<', '>Appearance<', '>Profile<']) {
    assert.ok(!settings.includes(gone), gone + ' is removed');
  }
  const general = settings.slice(settings.indexOf('id="set-general"'), settings.indexOf('id="set-gameplay"'));
  const rows = general.indexOf('languageRowsHTML()');
  assert.ok(rows > 0, 'the language rows are rendered in General');
  assert.ok(rows < general.indexOf('id="set-theme"'), 'above Theme');
});

test('General holds Theme and the Duelist name; Cards only the art switch', () => {
  const cards = settings.slice(settings.indexOf('id="set-cards"'), settings.indexOf('id="set-downloads"'));
  assert.match(cards, /toggleRow\("cardart", cardArt, t\("app\.menu\.card_art"\), t\("app\.settings\.card_art_hint"\)\)/);
  assert.doesNotMatch(cards, /artSyncHTML|packPanelHTML|dm\.html/, 'downloads moved out of Cards');
  assert.match(settings, /id="set-theme">' \+ esc\(t\("app\.settings\.theme\.label"\)\)/);
  assert.match(settings, /for="sname">' \+ esc\(t\("app\.settings\.duelist"\)\)/);
  assert.match(settings, /id="sname" class="rinput"/);
  assert.equal(en['app.settings.theme.label'], 'Theme');
  assert.equal(en['app.settings.duelist'], 'Duelist name');
  assert.equal(en['app.menu.card_art'], 'Card art');
  assert.equal(en['app.settings.card_art_hint'], 'Card images from YGOPRODeck, saved on this device.');
});

test('Downloads & storage carries the art, the pack and the Describe download', () => {
  const downloads = settings.slice(settings.indexOf('id="set-downloads"'), settings.indexOf('id="set-about"'));
  assert.match(downloads, /aria-labelledby="lb-art"><h3 class="flabel" id="lb-art">' \+/);
  assert.match(downloads, /esc\(t\("app\.menu\.card_art"\)\)/);
  assert.match(downloads, /\(art \? '<section class="field-group"/);
  assert.match(downloads, /art \+ "<\/section>"/);
  assert.match(settings, /const art = artSyncHTML\(\)/);
  assert.match(downloads, /packPanelHTML\(\)/);
  assert.match(downloads, /dm\.html\(\)/);
});

test('the pack panel shows the date, collapses the details and keeps progress and warnings outside', () => {
  assert.match(fn('packDate'), /Intl\.DateTimeFormat\(undefined, utc \? \{dateStyle: "medium", timeZone: "UTC"\} : \{dateStyle: "medium"\}\)/);
  assert.match(pack, /t\("app\.pack\.up_to_date_installed", \{date: installed\}\)/);
  assert.match(pack, /t\("app\.pack\.up_to_date"\)/);
  assert.match(pack, /t\("app\.pack\.using_stock"\)/);
  assert.match(pack, /<details class="setmore"><summary>' \+ esc\(t\("app\.pack\.version_details"\)\)/);
  assert.match(pack, /t\("app\.pack\.rollback", \{pack: packRef\(p\.previous_id\)\}\)/);
  assert.match(pack, /data-act="packupdate"/);
  assert.match(pack, /data-act="packrollback"/);
  assert.doesNotMatch(pack, /embeddings/, 'embeddings leave the visible counts');
  assert.doesNotMatch(pack, /New cards arrive as a versioned pack/, 'the old note is dropped');
  // Warnings, progress and the in-duel note are rendered before the details element.
  const details = pack.indexOf('<details');
  for (const outside of ['packprog', 'app.pack.rolled_back', 'app.pack.restart', 'app.pack.note_after_duel']) {
    assert.ok(pack.indexOf(outside) < details, outside + ' stays outside Version details');
  }
  assert.equal(en['app.pack.up_to_date'], 'Up to date');
  assert.equal(en['app.pack.using_stock'], 'Using the built-in cards.');
  assert.equal(en['app.pack.version_details'], 'Version details');
  assert.equal(en['app.pack.note_after_duel'], 'A card pack can be updated when the duel is over.');
});

test('About has the version, the two external links and the licences row', () => {
  const about = settings.slice(settings.indexOf('id="set-about"'));
  assert.match(about, /decklight<span class="sub">v' \+ esc\(version\) \+ "<\/span>/);
  assert.match(settings, /const version = \(lobby && typeof lobby\.version === "string" && lobby\.version\) \|\| APP_VERSION/);
  assert.match(about, /href="https:\/\/github\.com\/chronchi\/decklight" target="_blank" rel="noopener noreferrer" data-ext/);
  assert.match(about, /t\("app\.settings\.source"\)/);
  assert.match(about, /href="https:\/\/ygoprodeck\.com\/" target="_blank" rel="noopener noreferrer" data-ext/);
  assert.match(about, /t\("app\.settings\.card_data"\)/);
  assert.match(about, /t\("app\.settings\.licences"\)/);
  assert.match(about, /t\("app\.settings\.licences_sub"\)/);
  assert.match(fn('licencesHTML'), /t\("app\.licences\.body1"\)/);
  assert.match(src, /const APP_VERSION = "0\.4\.0"/);
  assert.equal(en['app.settings.source'], 'Source code (GitHub)');
  assert.equal(en['app.settings.card_data'], 'Card data and images: YGOPRODeck');
  assert.equal(en['app.settings.licences'], 'Open-source licences');
  assert.equal(en['app.settings.licences_sub'], 'AGPL-3.0 and others');
  assert.match(en['app.licences.body1'], /AGPL-3\.0/);
});
