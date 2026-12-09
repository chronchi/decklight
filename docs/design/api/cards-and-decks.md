# Cards and decks API

The lobby WebSocket takes JSON messages with a `t` field. These messages work in the lobby and during a duel.
Every request may carry `req` (any JSON value); every reply echoes it unchanged. Errors are
`{"t": "error", "req": ..., "error": "<plain English>"}`.

`cards_search` and `card_get` are the card services the deck builder and a future in-app LLM ("Ask" tab) share.
`deck_*` manage saved user decks (`decks/user/*.ydk` + `decks/user/index.json`).

## Card search

### `cards_search`

```json
{"t": "cards_search", "req": 7, "q": "ash blosom", "filters": {"kind": "monster"}, "offset": 0, "limit": 40}
```

```json
{"t": "cards", "req": 7, "q": "ash blosom", "total": 1, "rows": [
  {"code": 14558127, "name": "Ash Blossom & Joyous Spring", "kind": "monster",
   "line": "Level 3 · FIRE · Zombie · 0/1800", "extra": false,
   "match": {"by": "name", "snippet": ""}}
]}
```

- `q`: search text (default `""`). Names are fuzzy (accents and punctuation ignored, `"snakeye"` finds
  `Snake-Eye`, `"ash blosom"` finds `Ash Blossom & Joyous Spring`). Effect text is searched with BM25.
  Double-quoted phrases (`"banish face-down"`) are required substrings of the effect text.
- `mode`: `"names_text"` (default) or `"describe"` (semantic search; see below). `"describe"` answers
  `describe mode not installed` until the model is downloaded, and ranks on its own thread (the reply arrives
  later, still echoing `req`).
- `filters` (all optional, applied before ranking):
  - `kind`: `monster` | `spell` | `trap` (string or array).
  - `attribute`: `EARTH` | `WATER` | `FIRE` | `WIND` | `LIGHT` | `DARK` | `DIVINE` (string or array).
  - `race`: race name, e.g. `Spellcaster`, `Beast-Warrior`, `Cyberse` (string or array).
  - `level`: `[min, max]` over Level/Rank (Link rating for Link monsters).
  - `atk`: `[min, max]` inclusive. Monsters only; a `?` ATK (stored as -2) never matches a range.
  - `def`: `[min, max]` inclusive. Monsters only; Link monsters have no DEF and never match, and `?` DEF never
    matches.
  - `st_type`: Spell/Trap subtype: `normal` | `quickplay` | `continuous` | `equip` | `field` | `ritual` | `counter`
    (string or array). Matches Spells and Traps only; `normal` is a Spell/Trap with none of the other subtype bits.
  - `frame`: `normal` | `effect` | `ritual` | `fusion` | `synchro` | `xyz` | `pendulum` | `link` | `token`
    (string or array).
  - `archetype`: one setcode, decimal or `0x` hex.
  - `extra_only`: `true` restricts to Fusion/Synchro/Xyz/Link monsters.
  - Any other key is an error, never ignored. Ranges must be `[min, max]` integers with `min <= max`; a bad range
    or an unknown `st_type` value is an error.
- `offset` (default 0), `limit` (default 40, maximum 200).
- `total` is the number of matches before the page. `match.by` is `name`, `text` or `archetype`; `match.snippet`
  is the matching effect sentence (at most 160 characters) for text hits, else `""`.

### `mode: "describe"` (semantic search)

```json
{"t": "cards_search", "req": 8, "mode": "describe",
 "q": "a light tuner that special summons itself and searches", "limit": 20}
```

The query is encoded with the optional Qwen3-Embedding-0.6B fp16 model (with the query instruction). It is
split into clauses on `and` and commas; a card's score is the mean, over clauses, of its best-matching effect
embedding. That ranking is fused with the BM25 text ranking by reciprocal rank fusion (k = 60). Filters,
`offset`, `limit` and `total` work as in `names_text`; `match.by` is `"describe"` and `match.snippet` is the
best-matching effect sentence for the first clause (or the BM25 snippet when the text cannot be split).

If the model is not installed the reply is still the `names_text` error shape (`describe mode not installed`).

### `card_get`

```json
{"t": "card_get", "req": "c1", "code": 14558127}
```

```json
{"t": "card", "req": "c1", "code": 14558127, "name": "Ash Blossom & Joyous Spring", "kind": "monster",
 "line": "Level 3 · FIRE · Zombie · 0/1800", "text": "When a card or effect is activated ...",
 "archetypes": [], "extra": false, "alias": 14558127}
```

Unknown codes are an error (`unknown card <code>`).

## Describe-a-card model

The semantic model (~1.2 GB) is an optional download, not part of the app bundle. It installs into
`models/qwen3-embed-0.6b-fp16/` (pinned Hugging Face revision `c25a394`, three SHA-256-checked files) and is
downloaded one file at a time, resuming an interrupted `.part` with an HTTP `Range` request. Every reply
echoes `req`.

### `describe_status`

```json
{"t": "describe_status", "installed": false, "downloading": true, "bytes": 421345678,
 "total": 1211544523, "error": null, "rev": "c25a394"}
```

`installed` is true only when `installed.json` is present and all three files have the pinned sizes.

### `describe_download`

Starts (or resumes) the download and replies with the current `describe_status`. While it runs the server
pushes `describe_status` frames to the requesting connection at most every 500 ms and once at the end
(installed, cancelled or error). Only one download runs at a time; a second request while running is a no-op
that still answers with the status. If the disk lacks room the reply is an error
(`Not enough free space: needs X GB`).

### `describe_cancel`

Cancels a running download between chunks and keeps the `.part` file for a later resume. Replies with
`describe_status`.

### `describe_remove`

Deletes the install directory and drops the loaded encoder session. Replies with `describe_status`
(`installed: false`, `bytes: 0`).

## Saved decks

A deck is `{main: [code], extra: [code], side: [code]}`. Legality uses the Standard format (Main 40–60,
Extra 0–15, Side 0–15, 3 copies max counting alternate arts together). `counts` are raw card counts.

Every saved deck has a workflow `state`, `"draft"` or `"ready"`, and a monotonic integer `rev`. The state is
the user's intent and is stored; it is **not** a legality claim. Legality is the structural Standard check
(counts, per-alias copies) recomputed on every read; banlist legality is not checked. `rev` is the
compare-and-swap token: an edit or transition carries the revision it was based on, a stale one is refused
with the current revision and writes nothing. Records written before revisions existed read as `"ready"`,
`rev: 0`; shipped starters are Ready; New deck, Import and Ask saves create Drafts. A `.ydk` dropped into
`decks/user/` opens by id and lists as Ready at `rev: 0`.

### `deck_list`

```json
{"t": "deck_list", "req": 1}
```

```json
{"t": "user_decks", "req": 1, "names": {"14558127": "Ash Blossom & Joyous Spring", "9674034": "..."},
 "decks": [
  {"id": "my-snake-eye-a1b2c3", "name": "My Snake-Eye", "updated": "2026-11-13T10:20:31",
   "cover": 9674034, "state": "ready", "rev": 4,
   "counts": {"main": 40, "extra": 15, "side": 3},
   "sections": {"main": [[14558127, 3], [9674034, 1]], "extra": [[10000000, 1]], "side": [[1292364, 2]]},
   "legal": {"ok": true, "problems": []}}
]}
```

Newest first. `updated` is local ISO time (`YYYY-MM-DDTHH:MM:SS`). `sections` are `[code, copies]` in
first-appearance order across Main, Extra and Side; the frame-level `names` map holds the names of the
codes present, so the Decks library and the lobby picker can search card names in any section without a
second request. A malformed `index.json` or an unreadable indexed `.ydk` answers an `error` naming the
file, not a silently shortened list.

### `deck_get`

```json
{"t": "deck_get", "req": 2, "id": "my-snake-eye-a1b2c3"}
```

```json
{"t": "user_deck", "req": 2,
 "deck": {"id": "my-snake-eye-a1b2c3", "name": "My Snake-Eye", "main": [1, 2], "extra": [], "side": [],
          "updated": "2026-11-13T10:20:31", "cover": 9674034, "state": "ready", "rev": 4,
          "sources": []},
 "legal": {"ok": false, "problems": [
   {"kind": "main_count", "text": "Main 38/40 · 2 more", "codes": []}
 ]},
 "unknown": [99999999]}
```

`legal.problems` here are full objects (`kind`, `text`, `codes`); `deck_list` uses only their texts.
`unknown` lists codes that are not in the card store (they are kept in the deck). An id with a `.ydk` but
no index entry opens (the row the list showed), fixing the old "listed but unknown" case.
`sources` is the typed import provenance: an empty array for decks that were not imported, otherwise one
entry per import source (`kind`, `provider`, `id`, `url`, `list_sha256` and the event fields the provider
recorded). It is stored in `index.json` and survives a restart; old records read it as `[]`.

### `deck_save`

```json
{"t": "deck_save", "req": 3, "id": "my-snake-eye-a1b2c3", "expect_rev": 4, "name": "My Snake-Eye",
 "main": [1, 2], "extra": [100], "side": [], "cover": 9674034}
```

```json
{"t": "deck_saved", "req": 3, "id": "my-snake-eye-a1b2c3", "state": "ready", "rev": 5,
 "updated": "2026-11-13T10:22:05", "legal": {"ok": true, "problems": []}, "sources": []}
```

Without `id` a new id is generated (`<slug>-<6 hex>`) and the deck is created as `"draft"`; `expect_rev`
is ignored on create. With an `id`, `expect_rev` is required and must equal the current `rev`.
`cover` omitted keeps the stored cover (subject to the card still being in Main or Extra), `null` clears
it, a code sets it. `name` omitted keeps the stored name. A Ready deck that is edited stays Ready when the
structural check still passes and drops to Draft when it does not, so autosave can still store incomplete
work. More than 200 cards, or a code that is not a positive integer, is rejected. A deck that is not
legal can still be saved.

A stale save answers an error that keeps the request and adds the winner:

```json
{"t": "error", "req": 3, "code": "stale_deck", "id": "my-snake-eye-a1b2c3",
 "state": "draft", "rev": 6, "error": "this deck changed (now revision 6 · draft); reload it and try again"}
```

Nothing is overwritten.

### `deck_state`

```json
{"t": "deck_state", "req": 9, "id": "my-snake-eye-a1b2c3", "state": "ready", "expect_rev": 5}
```

```json
{"t": "deck_saved", "req": 9, "id": "my-snake-eye-a1b2c3", "state": "ready", "rev": 6,
 "updated": "2026-11-13T10:24:10", "legal": {"ok": true, "problems": []}}
```

`state` is `"ready"` or `"draft"`; `expect_rev` is required. Marking Ready runs the same structural check
on the committed list under the store lock and refuses with `code: "deck_not_ready"` and a `problems`
array when it fails (the state is unchanged). Marking the state already held at the same revision is a
no-op success. A stale transition answers `code: "stale_deck"` like a stale save. Success pushes a fresh
`lobby_decks` frame, like every mutation.

### `deck_delete`

```json
{"t": "deck_delete", "req": 4, "id": "my-snake-eye-a1b2c3", "expect_rev": 6}
```

```json
{"t": "deck_deleted", "req": 4, "id": "my-snake-eye-a1b2c3"}
```

`expect_rev` is required; a stale delete answers `code: "stale_deck"`. The `.ydk` file is moved to
`decks/user/.trash/`, never hard-deleted.

### `deck_import`

```json
{"t": "deck_import", "req": 5, "ydk": "#created by decklight\n#main\n14558127\n", "name": "Ash"}
```

```json
{"t": "deck_saved", "req": 5, "id": "ash-d4e5f6", "state": "draft", "rev": 1,
 "updated": "2026-11-13T10:23:44",
 "legal": {"ok": false, "problems": ["Main 1/40 · 39 more"]},
 "unknown": [], "unknown_lines": ["some junk line"]}
```

Accepts `.ydk` text or a `ydke://` URL. The deck is stored exactly as given: Extra-Deck monsters found in
`#main` are not rearranged; legality reports the result. `unknown_lines` are non-comment lines that were not
positive card codes.

### Live tournament import

The import sheet's third source searches the same bounded live provider Ask and the CLI use. The
provider is the fixed YGOPRODeck category; there is no pinned-list fallback and no caller-supplied URL.
Each request echoes `req`; the provider work runs on its own thread and the reply goes only to the
connection that asked.

#### `deck_import_live_search`

```json
{"t": "deck_import_live_search", "req": "db:live:search:1", "q": "Toon", "limit": 5}
```

```json
{"t": "deck_import_live_results", "req": "db:live:search:1", "source": "live",
 "provider": "YGOPRODeck", "fetched_at": "2026-11-28T12:00:00Z",
 "matched": 59, "returned": 5, "complete": false, "note": "the scan stopped at its page/row/time bound…",
 "results": [{"id": "ygoprodeck:746747", "name": "Toon", "event": "Rende WCQ",
   "event_date": "2026-11-01", "placement": "Winner", "format": "tcg",
   "url": "https://ygoprodeck.com/deck/toon-746747",
   "counts": {"main": 40, "extra": 15, "side": 3}, "list_sha256": "…64 hex…"}]}
```

`q` is trimmed and must be 1–80 characters; `limit` is capped at 5. Event, date, placement, format
and counts are present only when the provider recorded them. `complete: false` or a `note` means the
scan was bounded; it is never presented as the provider's whole result set. An empty result is a
successful empty window, not an error.

#### `deck_import_live_show`

```json
{"t": "deck_import_live_show", "req": "db:live:show:2", "id": "ygoprodeck:746747"}
```

```json
{"t": "deck_import_live_list", "req": "db:live:show:2", "list": {
 "id": "ygoprodeck:746747", "name": "Toon", "url": "https://ygoprodeck.com/deck/toon-746747",
 "provider": "ygoprodeck", "event": "Rende WCQ", "event_date": "2026-11-01", "placement": "Winner",
 "player": null, "format": "tcg", "fetched_at": "2026-11-28T12:00:00Z", "list_sha256": "…64 hex…",
 "counts": {"main": 40, "extra": 15, "side": 3},
 "sections": {"main": {"state": "present", "count": 40, "cards": [[14558127, 3]]}, "extra": {}, "side": {}},
 "names": {"14558127": "Ash Blossom & Joyous Spring"}
}}
```

The sections are the provider's exact passcodes and counts; `list_sha256` is the app's digest of
that multiset. The sheet shows the source, the recorded event fields, the counts and the list before
Import.

#### `deck_import_live`

```json
{"t": "deck_import_live", "req": "db:live:import:3", "id": "ygoprodeck:746747",
 "list_sha256": "…the hash the show result displayed…", "op": "live-import-m3x9-3"}
```

```json
{"t": "deck_saved", "req": "db:live:import:3", "id": "toon-8f21ac", "state": "draft", "rev": 1,
 "updated": "2026-11-28T12:00:03", "legal": {"ok": false, "problems": ["Main 39/40 · 1 more"]},
 "sources": [{"kind": "live", "provider": "ygoprodeck", "id": "ygoprodeck:746747",
   "url": "https://ygoprodeck.com/deck/toon-746747", "list_sha256": "…64 hex…",
   "event": "Rende WCQ", "event_date": "2026-11-01", "placement": "Winner", "format": "tcg",
   "fetched_at": "2026-11-28T12:00:00Z"}]}
```

The server re-fetches the list by `id`, recomputes `list_sha256` from the provider's cards and refuses
a mismatch with `code: "live_list_changed"` and no write. The request's `url`, card list or hash are
never trusted: only the provider id is used to fetch, and the stored source is the provider's own
record. A successful import always creates a new Draft (never a new revision of an existing deck),
opens by the returned `id`, and pushes a fresh `lobby_decks` frame. `op` is optional; a repeated
click with the same `op` replays the same Draft instead of creating a second one. The request has the
same 3 s connect / 8 s request / 10 s total provider bounds and one lookup at a time as the rest of
the live provider.

### `deck_export`

```json
{"t": "deck_export", "req": 6, "id": "my-snake-eye-a1b2c3"}
```

```json
{"t": "deck_ydk", "req": 6, "id": "my-snake-eye-a1b2c3", "name": "My Snake-Eye",
 "ydk": "#created by decklight\n#main\n...", "ydke": "ydke://...!"}
```

### `lobby_decks` (server → client)

```json
{"t": "lobby_decks", "decks": [ /* the lobby's full deck list */ ],
 "names": {"14558127": "Ash Blossom & Joyous Spring"}}
```

`names` maps the card codes used by saved decks to their names, so the lobby picker's "search decks or
cards" finds a saved card in Main, Extra or Side.

Sent after every successful `deck_save`, `deck_state`, `deck_import` or `deck_delete`, so the Bot /
Multiplayer / Puzzles pickers and the Decks tab update without a reload. Rows come in three groups:

- `"group": "saved"`: the user's decks, newest first. These rows come **first**; `"user": true` and carry
  the record's `"state"` (`"draft"`/`"ready"`) and integer `"rev"`.
- `"group": "prebuilt"`: the curated bundle set, in `config/app/prebuilt_decks.txt` order.
- `"group": "tuned"`: decks found for fine-tuned models.

```json
{"id": "user:my-snake-eye-a1b2c3", "name": "My Snake-Eye", "group": "saved", "user": true,
 "legal": true, "problems": [],
 "meta": {"arch": "", "style": "", "about": "", "origin": "Built in Decks", "year": 0,
          "mech": ["Fusion", "Link", "Ritual"], "counts": [24, 14, 2], "sig": [9674034, 14558127, 10000000],
          "main": [[14558127, 3], [9674034, 1], /* ... */], "extra": [[10000000, 1], /* ... */]}}
```

`legal` and `problems` use the same validation as `deck_list` (`problems` are only their texts). A deck pasted in
this session (not saved) still appears with `"group": "user"`.

Saved rows carry a `meta` object in the same shape as a `deck_index.json` entry, so the client renders them with the
same row and deck-list view as the prebuilt decks:

- `main` / `extra` / `side`: `[code, copies]` pairs in first-appearance order, so a saved row can be
  searched by a card in any section.
- `counts`: `[monsters, spells, traps]`, copies counted, from the card DB's type bits (unknown cards count nowhere).
- `mech`: summon mechanics present in the deck, in this order and each at most once: `"Fusion"`, `"Synchro"`,
  `"Xyz"`, `"Link"` (any Extra card with that frame), `"Ritual"` (a Main-deck Ritual monster), `"Pendulum"`
  (any Main or Extra Pendulum card).
- `sig`: up to 3 cards for the row's art: the saved cover first (if it is in the deck), then Main cards by copies
  (ties: first appearance), then Extra cards; duplicates are dropped.
- `arch`, `style`, `about` are empty, `year` is `0`, and `origin` is `"Built in Decks"` for a normal saved deck
  or `"Live tournament list · <provider> · <id>"` for a live import (no primer for saved decks).
- An empty deck has `counts: [0, 0, 0]`, `mech: []` and `sig: []`.

## Starting a game with a saved deck

`new_game` and `room_host` accept a saved deck next to the pool decks:

```json
{"t": "new_game", "deck": {"user": "my-snake-eye-a1b2c3"}}
```

The lobby row id works directly, in its `"user:<id>"` string form (same id validation and errors as
`{"user": "<id>"}`):

```json
{"t": "new_game", "deck": "user:my-snake-eye-a1b2c3"}
```

`{"ydk": "<text>"}` still accepts a pasted deck.
