import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

globalThis.location = {search: ''};  // web/render/card.js reads the page's token at import
const {mdHTML, plainText, externalUrl, markdown, MARKDOWN_IT_VERSION} =
  await import('../../web/features/ask/markdown.js');

const vendor = new URL('../../web/vendor/markdown-it/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', vendor), 'utf8'));
const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

const CARDS = new Map([
  ['Ash Blossom & Joyous Spring', 14558127],
  ['Number 39: Utopia', 84013237],
  ['Toon', 16306932],
  ['Tri-Brigade Toon', 72503000],
  ['Sky Striker Mobilize - Engage!', 26077387],
]);
const noCards = new Map();

test('the vendored parser is the pinned artifact', () => {
  assert.equal(MARKDOWN_IT_VERSION, '15.0.3');
  assert.equal(manifest.version, MARKDOWN_IT_VERSION);
  assert.equal(manifest.npm_integrity,
    'sha512-+Az7Ojz3iRGu8KYMvJ6xVhvrxP3eE+vEtJX75Ow88XBpcQNV/0lGX5ZynIIBftREo4DC2jsveAMDaeltmm8QvQ==');
  assert.equal(sha256(readFileSync(new URL('markdown-it.esm.min.mjs', vendor))), manifest.vendored_sha256);
  assert.equal(markdown.options.html, false, 'raw HTML must stay disabled');
  assert.equal(markdown.options.breaks, true, 'a single newline keeps the current answer line behaviour');
});

test('the HTTP(S)-only link policy rejects every other form', () => {
  assert.equal(externalUrl('https://example.com/a?b=1'), 'https://example.com/a?b=1');
  assert.equal(externalUrl(' HTTP://example.com/x '), 'http://example.com/x');
  for (const bad of ['javascript:alert(1)', 'data:text/html,x', 'file:///etc/passwd', 'mailto:a@b.c',
    'tel:+1234', 'ftp://example.com/x', '//example.com/x', '/relative', '../x', 'example.com/x',
    'https://example.com/a b', 'https://']) {
    assert.equal(externalUrl(bad), null, bad);
  }
});

test('raw HTML, active links and remote images never become markup', () => {
  const h = mdHTML([
    '<script>alert(1)</script>',
    '<img src=x onerror=alert(1)>',
    '[bad](javascript:alert(1)) [data](data:text/html,x) [file](file:///etc/passwd)',
    '[mail](mailto:a@b.c) [tel](tel:+1) [ftp](ftp://e/x) [rel](/x) [proto](//e/x)',
    '![remote *alt* & <b>](https://example.com/x.png)',
  ].join('\n\n'), CARDS, false);
  assert.ok(!/<script|<img|<a\b/i.test(h), h);
  assert.ok(!/href="(?:javascript|data|file|mailto|tel|ftp|https?:)?\/?\//i.test(h), h);
  assert.ok(h.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
  assert.ok(h.includes('&lt;img src=x onerror=alert(1)&gt;'));
  assert.ok(h.includes('remote alt &amp; &lt;b&gt;'), 'image alt is escaped text');
  assert.ok(h.includes('[bad](javascript:alert(1))'), 'an invalid link stays source text');
});

test('links are HTTP(S), open externally and keep escaped attributes', () => {
  const h = mdHTML('[site](https://example.com/a?b=1 "a title with \\"quote\\"") and <https://example.com/x> ' +
    'and https://example.com/bare and www.example.com/not-a-link', noCards, false);
  const anchors = h.match(/<a\b[^>]*>/g) || [];
  assert.equal(anchors.length, 3, h);
  for (const a of anchors) {
    assert.match(a, /href="https:\/\/example\.com\//);
    assert.match(a, /target="_blank"/);
    assert.match(a, /rel="noopener noreferrer"/);
    assert.ok(!/javascript:|data:|mailto:/.test(a));
  }
  assert.ok(h.includes('www.example.com/not-a-link'), 'fuzzy bare domains stay text');
});

test('the screenshot answer: heading, prose, card marks, GFM table and list', () => {
  const text = `# Recent Toon tops

Two [[Toon]] winners and a [[Tri-Brigade Toon|Tri-Brigade Toon]] Top 8 from the live search.

| Deck | Event | Finish | Main |
|---|---|---|---|
| Toon | Rende WCQ | Winner | 40 |
| Tri-Brigade Toon | Bordeaux WCQ | Top 8 | 44 |
| Toon | Doha WCQ | Winner | 44 |

- **Toon** took Rende and Doha.
- *Tri-Brigade Toon* took the Bordeaux Top 8.
`;
  const h = mdHTML(text, CARDS, false);
  assert.ok(h.includes('<h3>Recent <button class="ak-card" data-act="ask:card" data-code="16306932">Toon</button> tops</h3>'), h);
  assert.ok(h.includes('<strong><button class="ak-card" data-act="ask:card" data-code="16306932">Toon</button></strong>'));
  assert.ok(h.includes('<em><button class="ak-card" data-act="ask:card" data-code="72503000">Tri-Brigade Toon</button></em>'));
  assert.ok(h.includes('<table>'));
  assert.ok(h.includes('<th scope="col">Deck</th>'));
  assert.ok(h.includes('<td>Rende WCQ</td>'));
  assert.ok(h.includes('<ul>') && h.includes('<li>'));
  assert.ok(h.includes('ak-tablewrap') && h.includes('role="region"') && h.includes('tabindex="0"'));
  assert.ok(h.includes('aria-label="Table, scrolls sideways"'));
  assert.ok(h.includes('Scroll or swipe the table sideways for more columns'));
});

test('GFM tables stay semantic and scroll locally with stable keys', () => {
  const wide = mdHTML('| A | B | C |\n|---|---|---|\n| 1 | 2 | 3 |', noCards, false);
  const two = mdHTML('| A | B |\n|---|---|\n| 1 | 2 |\n\n| C | D |\n|---|---|\n| 3 | 4 |', noCards, false);
  assert.match(wide, /data-key="ak-table-1"/);
  assert.match(two, /data-key="ak-table-1"/);
  assert.match(two, /data-key="ak-table-2"/);
  assert.ok(wide.includes('<thead>') && wide.includes('scope="col"'));
  // The wrapper, not the page, owns the horizontal overflow.
  assert.match(wide, /class="ak-tablewrap"[^>]*tabindex="0"/);
  assert.ok(wide.includes('ak-table-hint') && wide.indexOf('</table></div>') < wide.indexOf('ak-table-hint'));
  assert.ok(!two.includes('ak-table-hint'), 'a two-column table does not claim hidden columns');
  const grown = mdHTML('| A | B | C |\n|---|---|---|\n| 1 | 2 | 3 |\n| 4 | 5 | 6 |', noCards, false);
  assert.match(grown, /data-key="ak-table-1"/, 'a streamed table keeps the same key (and its scroll position)');
});

test('card names with & and :, aliases, overlaps and code/fence/link positions', () => {
  const text = [
    'Ash Blossom & Joyous Spring and Number 39: Utopia.',
    '[[Ash Blossom & Joyous Spring|Ash]] and [[Number 39: Utopia]].',
    'Tri-Brigade Toon and Toon.',
    '`[[Ash Blossom & Joyous Spring]]` and ```not a fence```',
    '[see [[Ash Blossom & Joyous Spring]]](https://example.com/x)',
    '```',
    '[[Ash Blossom & Joyous Spring]] | Toon',
    '```',
  ].join('\n\n');
  const h = mdHTML(text, CARDS, false);
  assert.ok(h.includes('data-code="14558127">Ash Blossom &amp; Joyous Spring</button>'));
  assert.ok(h.includes('data-code="84013237">Number 39: Utopia</button>'));
  assert.ok(h.includes('data-code="14558127">Ash</button>'), 'alias is the label');
  assert.ok(h.includes('data-code="72503000">Tri-Brigade Toon</button>'));
  assert.ok(h.includes('<code>[[Ash Blossom &amp; Joyous Spring]]</code>'), 'code spans are not linked');
  assert.ok(h.includes('<a href="https://example.com/x" target="_blank" rel="noopener noreferrer">see Ash Blossom &amp; Joyous Spring</a>'),
    'a card inside a link label is plain text, never a nested button');
  assert.ok(!/data-code="14558127">Ash Blossom &amp; Joyous Spring<\/button><\/a>/.test(h));
  assert.match(h, /<pre class="ak-pre" tabindex="0" aria-label="Code block"><code>\s*\[\[Ash Blossom &amp; Joyous Spring\]\] \| Toon\s*<\/code><\/pre>/,
    'a fence keeps its source and adds no card buttons');
});

test('marked cards inside tables survive the pipe separator, escaped pipes and code', () => {
  const h = mdHTML('| Deck | Event |\n|---|---|\n| [[Ash Blossom & Joyous Spring|Ash]] | Rende WCQ |\n| Toon | A \\| B |',
    CARDS, false);
  assert.ok(h.includes('<td><button class="ak-card" data-act="ask:card" data-code="14558127">Ash</button></td>'), h);
  assert.ok(h.includes('<td>A | B</td>'), 'an escaped pipe is a literal pipe');
  assert.equal((h.match(/<td>/g) || []).length, 4, 'the alias pipe did not split a cell');
  const code = mdHTML('| A | B |\n|---|---|\n| `[[Toon\\|T]]` | x |', CARDS, false);
  assert.ok(code.includes('<code>[[Toon|T]]</code>'), 'a GFM-escaped pipe inside inline code stays code');
});

test('unresolved marks: plain while streaming, a find button when saved', () => {
  const live = mdHTML('It is [[Branded|Branded]] here.', noCards, true);
  const saved = mdHTML('It is [[Branded|Branded]] here.', noCards, false);
  assert.ok(live.includes('It is Branded here.') && !live.includes('<button'), live);
  assert.ok(saved.includes('<button class="ak-card unres" data-act="ask:find" data-name="Branded">Branded</button>'), saved);
});

test('rendered markup is never reprocessed as answer text', () => {
  const h = mdHTML('`<button data-act="ask:card" data-code="1">` and <button data-act="ask:card">', noCards, false);
  assert.ok(!h.includes('<button'));
  assert.ok(h.includes('&lt;button data-act=&quot;ask:card&quot;') && h.includes('&lt;button data-act=&quot;ask:card&quot;&gt;'));
});

test('a crafted mark cannot inject an attribute or a tag', () => {
  const h = mdHTML('[["><img src=x onerror=alert(1)>|boom]]', noCards, false);
  assert.ok(!h.includes('<img') && !h.includes('onerror="'));
  assert.ok(h.includes('data-name="&quot;&gt;&lt;img src=x onerror=alert(1)&gt;"'), h);
  assert.ok(h.includes('>boom</button>'));
  const short = mdHTML('Ash [[x|y]] [[unclosed', CARDS, false);
  assert.ok(!short.includes('<img'));
  assert.ok(short.includes('[[unclosed'));
});

test('partial streamed input is always valid escaped HTML', () => {
  const full = '# T\n\n| Deck | Event |\n|---|---|\n| [[Toon|T]] | Rende |\n\n[[Ash Blossom & Joyous Spring]] and **bold**';
  for (let i = 0; i <= full.length; i += 1) {
    const h = mdHTML(full.slice(0, i), CARDS, true);
    assert.ok(!/<script|<img|<a\s[^>]*javascript:/i.test(h), 'prefix ' + i + ': ' + h);
    assert.doesNotThrow(() => mdHTML(full.slice(0, i), CARDS, false));
  }
  const h = mdHTML(full, CARDS, false);
  assert.ok(h.includes('<table>') && h.includes('data-code="16306932"'));
});

test('lists, bullets, breaks and heading levels keep the old line behaviour', () => {
  const h = mdHTML('line one\nline two\n\n• one\n• two\n\n1) first\n2) second\n\n# A\n\n## B\n\n##### C\n## D', noCards, false);
  assert.ok(h.includes('line one<br>'), h);
  assert.ok(h.includes('<ul>') && h.includes('<li>one</li>') && h.includes('<li>two</li>'));
  assert.ok(h.includes('<ol>') && h.includes('<li>first</li>'));
  assert.ok(h.includes('<h3>A</h3>'), 'the answer starts below the screen h2');
  assert.ok(h.includes('<h4>B</h4>'));
  assert.ok(h.includes('<h6>C</h6>'), 'levels cap at h6');
  assert.ok(h.includes('<h4>D</h4>'), 'a closing heading keeps its mapped level');
});

test('Copy removes the card marks only', () => {
  assert.equal(plainText('[[Ash Blossom & Joyous Spring|Ash]] and **bold**'), 'Ash and **bold**');
  assert.equal(plainText('[[Branded]]'), 'Branded');
});
