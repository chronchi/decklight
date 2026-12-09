# Ask tab: tools and eval set (v5)

Plan: `docs/plans/ask-tab.md`; decklists and drafts: `docs/plans/ask-decklists-and-editing.md`. Prompts, tools and
evals are versioned files here; every chat message records the versions it ran with.

- `prompts/system.v9.md` is v8's text plus the metric-names-and-units paragraph: the glossary ids
  (`t2_interruptions`, `winchance_kept`, `win_pts_lost`, `mark`, ...), points for a level and pp for a change.
  `prompts/system.v8.md` is v7's text plus the tournament-list presentation rule: one found tournament list is drawn
  as its deck card in the chat, the text gives the short summary (name, event, placement, player, date, URL, source
  note), and the card list is written only when the user asks for it. v7 is the v6 live-lookup and draft text plus the
  saved-deck section: `deck` state/revision, `deck_save` create/copy/update, follow-up saves on the returned id and
  `rev`, `deck_state` only on request, and the stale (`stale_deck`) and refused (`deck_not_ready`) answers. Older
  versioned files stay unchanged. The composed prompt is v2 + v4 + v9 + the bundled game-analysis skill, so the
  game-analysis rules and the 32-call budget are unchanged. Both Ask and `ask_eval` embed the skill and its references
  directly from `skills/game-analysis/` at build time.
- `tools.v5.json`: v4's tools with the glossary's metric ids in the `game_metrics` description (counts of distinct
  activations for `t2_interruptions`, `t2_handtraps` and `first_window_interruptions`; win chance in points, changes
  in pp). v4 was the 15 v3 tools plus `deck_save` and `deck_state` (both `"writes": true`), `deck` at version 2 with
  `state`, `rev`, `sections` and `list_sha256`, their JSON schemas (OpenAI function format), what server call each maps
  to, and the shape of `{summary, ref, block}`. `limits.tool_calls_per_answer` stays 32 and `limits.rows_per_result`
  stays 20. `tools.v1.json`, `tools.v2.json` and `tools.v3.json` are kept for the chats that ran with them.
- There is no compiled tournament snapshot in the app. `tournament_decks` asks the fixed
  `https://ygoprodeck.com/api/decks/getDecks.php` category, scans a bounded newest window and reports `source`,
  `fetched_at`, `pages_scanned`, `rows_seen`, `oldest_event_date`, `complete`/`truncated` and the per-field exclusions.
  A search result is not a meta ranking: no percentage, "most played", tier or win rate comes from it. A record's
  `format` is parsed from the provider's category line; `null` means not recorded. A `show` result also carries a
  `tournament_deck` block (list id, hash, name, event, placement, player, event date, URL and the named sections)
  that the chat draws as the deck card; a search result stays text-only. The offline `decklight catalog` CLI still
  reads `config/catalog/tournament.v2.json` for pinned, reproducible lookups; Ask does not.

## Saving decks (`deck_save`, `deck_state`)

The writing tools are thin wrappers over `decklight_deck::store`, the same engine-free store the Decks editor,
the `deck_*` WebSocket messages and the `decklight` CLI use (`docs/design/api/cards-and-decks.md`). Ask never opens a
second store and never writes a `.ydk` path it chose.

- `deck_save` is explicit about the operation. `kind: "create"` takes `base.kind: "empty"` or a live list
  (`base.kind: "live"` + `expect_list_sha256`); `kind: "copy"` takes `base.kind: "saved"`; `kind: "update"` takes `id`
  and `expect_rev` and no `base`. A create/copy never accepts `id`, and an update never accepts `base`.
- `changes` are the `deck_draft` operations parsed by the shared `Change` parser and applied in order with the draft
  rules to the stored card order. An omitted `count` is 1; amounts as `6.0` or `"6"` are accepted as elsewhere.
- A create and a copy are Drafts. An update keeps the stored name and cover when they are omitted and keeps the state:
  a Ready deck that still passes the structural check stays Ready, one that fails drops to Draft (the store's rule).
- `deck_state` sets `"ready"` or `"draft"` after the compare-and-swap. Ready runs
  `crate::userdecks::legality` (Standard shape + the app's aliases) under the store lock; a failure answers
  `deck_not_ready` with the problems and writes nothing. Ready remains the user's marker, never a legality claim.
- Live lists are fetched once with the existing provider and must match the pinned `list_sha256`; a mismatch, a
  provider error or a Stop before the write leaves the store untouched. The result's `base` is the citation.

### Result schema (for the chat block)

Both tools return the Ask envelope:

```json
{
  "summary": {
    "id": "toon-a1b2c3", "name": "Toon", "state": "draft", "rev": 2,
    "updated": "2026-11-28T10:20:31", "counts": {"main": 41, "extra": 3, "side": 2},
    "list_sha256": "<64 hex>", "created": true, "requested": "create",
    "base": {"kind": "live", "id": "ygoprodeck:743591", "name": "Sky Striker",
             "url": "https://…", "list_sha256": "<64 hex>", "event": "…", "source_stored": true},
    "edit": {"applied": true, "replayed": false, "changes": 2,
             "diff": {"cards": [{"section": "extra", "code": 76072561, "from": 1, "to": 0}],
                      "total": 1, "sections": []}},
    "validation": {"ruleset": "standard-structural", "ok": true, "label": "…",
                   "problems": [], "coverage": {"ruleset_source": "…", "banlist": "unavailable: …"}},
    "unknown": [], "editor": {"tab": "decks", "deck": "toon-a1b2c3"}
  },
  "ref": {"deck": "toon-a1b2c3", "rev": 2, "state": "draft", "list_sha256": "<64 hex>",
          "base": {"…": "…"}, "references": [{"id": "ygoprodeck:743591", "list_sha256": "<64 hex>"}],
          "editor": {"tab": "decks", "deck": "toon-a1b2c3"}},
  "block": {
    "kind": "saved_deck", "id": "toon-a1b2c3", "rev": 2, "state": "draft", "name": "Toon",
    "sections": {
      "main":  [{"code": 14558127, "name": "Ash Blossom & Joyous Spring", "count": 3}],
      "extra": [{"code": 76072561, "name": "…", "count": 1}],
      "side":  []
    }
  }
}
```

`summary.id` is the top-level deck id and `block.id` is the same string: the block carries no link, message or display
name in that field. Section items are grouped by code in first-appearance order. `deck_state`'s summary carries
`requested` and `changed` instead of `created`/`edit`.

### Retries and the exactly-once guarantee

A mutation's operation id is `sha256(chat id, stored user-message id, tool name, canonical normalized request)`. The
stored user message survives Retry and Regenerate (both reuse its row); the provider's tool-call id does not, so it is
never used. `expect_rev` and citations are outside the identity: a retry that re-reads the deck at a newer revision is
still the same request.

The store remembers the applied operations per deck (newest 32; the create entry is never evicted, so a retried create
returns the same id after later edits). Against that history Ask guarantees:

- one create/copy per `(chat, question, normalized create request)`, even after the deck was edited later;
- one update per `(chat, question, normalized update request)`: a retry whose first result was dropped replays the
  current record and writes nothing instead of applying the edit twice;
- a genuinely different request gets a different operation id, so it is not swallowed by the replay;
- a stale `expect_rev` is refused as `stale_deck` and never rebased; a `deck` re-read is required first.

A replayed result is the deck as it stands now: `edit.replayed` is true, `edit.applied` is false and no `diff` is
reported (`deck_state` carries a top-level `replayed: true`). The `note` says nothing was written again.

Beyond the remembered history (more than 32 later operations on the same deck), a retry behaves like a fresh request:
an update then still hits the revision check, and only a create could add a second deck. That bound is the store's
`OP_HISTORY`. Deleting a deck also deletes its remembered operations (the move to `.trash/` removes the index entry),
so a retried create after a delete makes a new deck instead of replaying the deleted one.

### Deferred

- The saved record keeps the live-list provenance as typed `sources` on the record (id, URL, verified hash and the
  provider's event fields), so `source_stored` is true for a live create. The result's `base`/`references` remain the
  chat citation.
- `deck_import_live_*` (the Decks import sheet) and the chat block renderer are separate scopes; the block schema above
  is what the chat wiring reads.
- `ask_eval` calls `run_turn` without a stored chat question, so writing tools refuse there by design ("needs an Ask chat
  turn"). The eval set has no save questions.

- `eval/v1.jsonl`: 20 questions (user, 2026-11-14: "tab first with ~20, grow the set from use"; Claude drafts, the
  user reviews a sample). One JSON object per line:
  - `q`: the question; `context`: the id of an earlier question in the same chat (follow-ups).
  - `tools`: expected calls, in order. `args` is a subset: every key given must match; text args match
    case-insensitively as substrings; missing keys are free; `null` means the key must be absent.
  - `answer.must`: each entry must appear in the reply; `|` separates alternatives.
  - `answer.numbers`: a percentage in the reply within `tol` points (values computed exactly, hypergeometric).
  - `answer.numbers_from_fixture`: the expected number comes from the fixture's records.
  - `answer.must_not_invent`: every card name in the reply must be one the tools returned this turn.
  - `answer.language`: the reply's language; `answer.max_tool_calls`: sets an optional per-question scoring cap.
  - `fixture`: `starters` = the two starter decks (`blue-eyes-83b783`, `branded-b27239`, copied in
    `eval/fixtures/decks/`); `records-small` = 12 bot games in the record index layout (`eval/fixtures/records-small.sql`;
    going first 5–2, going second 1–3 plus one undecided, all 54.5%). Every run gets a fresh copy of both.
- Scoring per question: tool score (expected calls made, in order, no call with a bad schema) and answer score
  (all checks pass). A model passes the v1 bar at ≥ 90% on both; local models are measured against the same bar.

## Running it
From `ygo-zero/`, after `cargo build --release -p decklight-server`:

    rust/target/release/ask_eval [--only s01,o01] [--model M] [--base-url URL] [--auth opencode|opencode-go | --key-env VAR]

The runner (`rust/crates/decklight-server/src/bin/ask_eval.rs`, scoring in `src/ask/eval.rs`) builds the real app on the
fixtures, runs each question through the real chat loop and tools, prints `[i/N] id: tools ok|FAIL answer ok|FAIL` and
writes one JSON line per question (answer, calls with results, checks, usage) to `data/cache/ask_eval/`. The key is read
from opencode's `auth.json` (or the variable) and never printed. Defaults: OpenCode Zen, `deepseek-v4.1-flash-free`.
OpenCode Go: `--base-url https://opencode.ai/inference/go/openai/v1 --auth opencode-go --model deepseek-v4.1-flash`.
Exit 2 when every answer is empty, 3 when the provider refuses for good.
`--preset opencode-go` (providers.v1.json) takes the base URL, model and key as the app does, the key from this
machine's credential store: `rust/target/release/ask_key set opencode-go` (no echo), or
`ask_key import-opencode opencode-go` to copy opencode's key without showing it; `ask_key status` shows
hints only.
