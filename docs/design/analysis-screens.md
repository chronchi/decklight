# Analysis screens (step 3e-3 of the game-analysis toolkit)

Status: design, 2026-11-25 (Claude). Plan: docs/plans/2026-11-24-game-analysis-toolkit.md. Why: AGENTS "the user can
see everything the LLM can": the six Ask tools added in 3e-2 (`board`, `belief`, `timeline`, `decisions`,
`game_metrics`, `key_turns`, rust/crates/decklight-server/src/ask/analysis.rs) each need a screen. Constraints: AGENTS core
principles (one implementation, replays look like the game, sheets behave like the phone's, export anything, fail
loud with an action), the night design (memory: minimalist Japanese, soothing dark, nothing bright) and WCAG 2.2 AA.

## Where it lives
One new tile on a saved game's page (Games, `actsHTML` in web/features/games/index.js), after Check decisions:
**Analysis**. It opens the game's analysis page in the Games feature (a page like the game page, with its back
button), not a new tab or a second board design. Data comes over the existing `ask_data` channel with a new
`what: "analysis"` and `args: {record, tool, ...the tool's own args}`: the server runs the same function as the Ask
tool and returns its result. One code path: the screen and the model read identical JSON.

## The analysis page

- **Overview** opens first. It shows how the game ended and up to three key-turn findings. Each finding opens its
  replay step in Watch. Expand the list to see more findings or choose **Show opening board** to load the turn 1
  replay preview through the play screen. Tap the board to open it in Watch.
- **Turns** has a turn picker, a **Watch turn** button, and separate **Events** and **Decisions** views. Both
  lists show 12 rows at a time. A decision shows the recorded pick and expands to reveal the available options
  and its Watch link. The app requests the selected turn's detailed rows.
- **Stats** shows opening-turn plays and decisions, turn 2 responses, life points lost on the player's own turns,
  and the per-game counts from `game_metrics`. Metrics with replay steps link to Watch. Refused metrics show the
  reason and any available action.

## Step links and Watch
Watch (web/features/games/watch.js) opens at `{choice}` or `{turn}` today. Add `{k}` (index into the record's
responses, the analysis step id's k): the server maps k to Watch's own frame (watch already replays the responses); Watch has a frame at every pick of both seats, so an opponent's step opens at its own frame too (`step_choice`, 2026-11-25).
At an open step, Watch's existing bottom sheet gains two read-only panels from the same tools:
- **What applies now** (`board.continuous`): the face-up cards with their texts, as a list of card rows (reuse the
  card row markup of the Ask card block / web/render/card.js), tap → the card sheet the app already has.
- **What you know of their hand** (`belief`): hand count, known slots (card rows), "in their hand, slot unknown"
  codes, "maybe" codes, each labelled with words.
No new board drawing: the board is Watch's play-screen frame.

## Ask chat blocks
`key_turns` and `game_metrics` results in an answer get a block like the existing game card (ask/blocks.js
blockSpecs): key turns as the same rows as the page (tap → Watch at the step), metrics as the termination line + 3
headline numbers + "Open the analysis" (→ the page). `board` results reuse the existing board block (Watch frame at
k). `belief`, `timeline`, `decisions` get no new block (their screen is the page; the answer links "Open the
analysis").

The tool activity trail gives these six tools their own expanded summaries. Each result links to the game's
Analysis page and can disclose its exact tool data.

## Export
The page's header gets the Export button (export.js): "Analysis as text" exports the page's sections as plain text
(same strings as on screen); the Watch still/GIF/MP4 paths already cover boards. If text export does not fit
export.js's current kinds, list the gap in docs/plans/export.md.

## Look and accessibility
Reuse the existing colors, log, card rows, and replay renderer. Use visible focus, headings, native turn selection,
accessible disclosure controls, and live loading and error states. Show the server's error message with a retry action.
