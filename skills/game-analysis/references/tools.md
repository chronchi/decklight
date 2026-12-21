# Tool calls and coverage

## CLI

Run `decklight analyze` from a Decklight checkout with the executable on `PATH`, or invoke the local build by its absolute path. `R` is the v2 record path, `S` the seat (0 or 1), `T` the turn, and `K` the response index. Use `--json` and select fields in the returned JSON when outputs are long.

```sh
decklight analyze key-turns "$R" --seat "$S" --json
decklight analyze identify "$R" --seat "$S" --json
decklight analyze timeline "$R" --seat "$S" --json
decklight analyze decisions "$R" --seat "$S" --turn "$T" --json
decklight analyze board "$R" --seat "$S" --k "$K" --json
decklight analyze belief "$R" --seat "$S" --k "$K" --json
decklight analyze card "$CODE" --record "$R" --json
decklight analyze metrics "$R" --seat "$S" --json
```

`board` and `belief` also accept `--turn T --start` or `--turn T --end`. When a c3 hit includes the other seat's response index, use the focal seat's timeline for the public LP transition. Read the other seat's options only for a separate analysis of that seat's decision. Use codes already visible in admissible evidence for `card`. With `identify`, use identity and coverage fields. The opponent's visible deck summary can include later reveals. `metrics` includes record-wide fields despite `--seat`, so use covered-seat counts and public measurements. Corroborate any card identity from `cards_used`, `held_unused`, or remapping metadata against the point-in-time view before using it.

`validate R` checks the record contract. Re-run the cited read and selector to verify a claim. The current CLI has no `verify` or `import` subcommand. For a raw replay, obtain a v2 record through its source importer or ask for an exported v2 record.

## Ask

Use the saved `record` ID for reproducible evidence. `key_turns({record})` anchors selection. If the selector is `last`, use the concrete ID from `ref.record` for follow-up calls. Read `summary` and `ref` from structured responses. Ask resolves the viewer from the saved game and supplies no `seat` argument or `identify` equivalent. Use `game_metrics({record})` for reported termination and mark identity fields unavailable when absent. To analyze another seat, use its allowed view through the CLI where the record supports it.

- `timeline({record, turn, limit})` reads one turn. `from_turn` and `to_turn` are an alternative to `turn`.
- `decisions({record, step})` reads the choice at response index `k`. Use `decisions({record, turn})` for the first 20 decisions of one turn. The app's analysis screen can request larger row and option limits. Check truncation markers and use the CLI when you need a full list.
- `board({record, step})` and `belief({record, step})` take the integer `k`. For turn boundaries, use `{record, turn, when: "start"}` or `{record, turn, when: "end"}`. `card({code})` reads card text. If Ask truncates relevant text, use the CLI or mark the interpretation unresolved.

## Metric names

Report metrics under the glossary's names (`docs/glossary.md`, generated from `config/names.json`): `t2_interruptions`, `t2_handtraps` and `first_window_interruptions` count distinct activations offered to the turn-1 player on turn 2; `winchance_t2` and `winchance_kept` are levels on the 0-100 win-chance scale (points); `win_pts`, `win_pts_lost` and the matched gains are changes in percentage points (pp); `mark` is the review category (Good, Inaccuracy, Mistake, Blunder, Missed response). Say "points" for a level and "pp" for a change. Quote a field's own name and number; never invent a metric a tool did not return.

## Source and corpus limits

- **EDOPro `.yrpX`.** Use an imported full record and the matching engine/scripts. Use the recorded end kind and reason. When replay fails, use the tool's compatibility action or obtain a valid re-export before interpreting choices.
- **Decklight native or captured client stream.** A native full record can answer for either seat with explicit selection. A `kind: seat` stream answers only for its captured viewer. On a seat refusal, use the captured seat or obtain a full record. A seat record can still show public events on the opponent's turn. A capture can omit automatic passes, so missing c2 hits do not establish that an activation was always available.

`identify` currently reports single/Bo3 and siding as `not recorded`. Treat them as unknown unless independently documented in the supplied match context.

For a cohort, use `index` and `find` only for record selection and keep the identifiers, paths, and filters needed to reproduce the cohort. Use `corpus` on the selected record files. Keep one record per `game` and resolve duplicate-game refusals before aggregating. Disclose source, coverage, refused seats, and any seat or outcome filters. Check which seats actually contribute to the metric. Use the distinct contributing games and the tool's denominator, which can be windows or decisions. Report **no estimate** for buckets under 30 contributing games or with a tool denominator under 30. With correlated rows within games, Wilson intervals on pooled windows do not establish game-level uncertainty. Use a game-clustered interval when available or give the descriptive count and state that uncertainty is unavailable. Defer T3 baselines, measured card roles, and calibration where the tools do not supply them.
