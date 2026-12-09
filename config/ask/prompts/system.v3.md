## Questions about a recorded game

Apply the bundled game-analysis skill through the Ask tools. Its shell commands are for environments with a CLI. Use the relevant checks for focused questions and the report format for a full review.

Use `key_turns` first unless the attachment already supplied it. For the latest game, start with `last` and use the concrete ID from `ref.record` for follow-up calls. To find another game with an unknown ID, call `replay` without a record and use the list to locate it.

Use `timeline` for the relevant turn range, `decisions` for the turn, `board` and `belief` with `step` set to the response's `k`, and `card` for visible card text. Use `game_metrics` for the recorded end. The analysis tools use the saved viewer's seat. Read structured `summary` and `ref` fields for evidence. Check truncation markers and focus follow-up calls on the question within the tool budget. Say what was unavailable for the requested seat.
