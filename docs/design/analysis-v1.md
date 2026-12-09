# Game analysis v1: record fields, decision table, metric catalogue (step 1 of the toolkit plan)

Plan: docs/plans/2026-11-24-game-analysis-toolkit.md (v2). Inventory: docs/plans/game-analysis-inventory.{md,tsv}.
Principles: docs/reference/joshua-schmidt/principles.md. Status: design, 2026-11-25. v0 clean slate applies: the record
format changes in place (`decklight.match/2`), old app records are dropped, no migration.

## 1. Record: what changes from match record v1 (ADR 0010)

| field | v2 | why |
|---|---|---|
| `format` | `decklight.match/2` | fields below |
| `source` | + `"mycard"` | MyCard replays are a source (review A#2) |
| `engine` | + `scripts` (date or commit of the card scripts); MyCard: `core:"mycard/<rev>"` | a MyCard record replays only in MyCard's core of its date |
| `importer` | `{name, version}` | the derived views depend on our filter and translation (A#2) |
| `game` | sha256 of the source file (MyCard .yrp, .yrpX) or of the record's replay key | one key per duel; corpus tools count distinct `game` and exit 3 on a repeat (A#1, B#2) |
| `kind` | `full` (replays in `engine`) or `seat` (one seat's stream, no replay; captured client streams only) | MyCard is `full` |
| `end` | `{kind: "lp0"\|"win_msg"\|"surrender"\|"disconnect"\|"no_response"\|"deck_out"\|"turn_limit", winner, lp:[a,b], turn, reason?}`; surrender/disconnect only when the source records them (a server .yrpX) | honest end: MyCard's last response missing is `no_response`, never "surrender" (A#6, B#10) |
| `codes` | `{remapped, unknown:[codes]}` | deck lists and option codes are remapped at import (`mycard/code_map.tsv` + alias); unknown codes stay raw and never crash (A#7) |
| `table` | the decision table (§2), stored | what every corpus metric reads; ~1 KB/game gz (A#4) |
| `truth` | derived, corpus only, dropped on sharing: per turn end, both hands (codes) and deck counts; per decision, the true hidden cards when the engine knows them | statistics that need hidden information; no reading tool returns it (B#1) |
| `messages` | `kind:"seat"` only; `full` regenerates them | ADR 0001: store the replay, regenerate |

The `result` object stays (winner, turns) and must agree with `end`; the import replays every `full` record and refuses
it when they disagree (ADR 0010 §4, now also for MyCard in its own core).

## 2. The decision table

One row per decision of either seat, in engine order. A decision = a select message with ≥ 1 option and the response
to it (forced single-option selects are kept, flagged `forced`).

| column | type | notes |
|---|---|---|
| `k` | int | index into the record's `responses`; **step id = (turn, seat, k)** everywhere (A#10) |
| `turn`, `seat`, `tp` | int | turn number (1-based), deciding seat, turn player |
| `phase`, `msg` | int | core phase and select message type |
| `window` | str | `own_main \| battle \| own_chain \| opp_chain \| handtrap \| select \| yesno \| other` (the 8-way split of `card_use.window`, one definition) |
| `chain` | int | chain length at the decision |
| `lp` | [int,int] | both seats, seat 0 first |
| `count` | per seat: hand, deck, extra, gy, banished, mzone, szone | public counts only |
| `opts` | list of `[kind, code, loc, seq]` | as `behaviour_log` (`kind` activate/summon/spsummon/set/attack/pass/to_battle/to_end/select ...) |
| `pick` | int or list | index into `opts` |
| `valid` | `{opts: bool, board: bool, codes: bool}` | MyCard: `opts_mismatch`, `board_mismatch_*`, `codes_unknown` of `stream_replay`; ours: all true. A row with any false is shown, never judged (B#2) |
| `forced` | bool | single legal option |

Extensions, written by laptop jobs and kept apart from the stored table (they depend on a net version):
`p_opts` (policy probabilities over `opts`, `policy` id) and `v` (value of the deciding seat, `value` id, with the
net's ECE on that deck/format, §5).

**Seat records are first-class, not an edge case.** Most joined duels are recorded as `seat`: either a server
`.yrpX` was kept for the game, or it exists only as our client's `stream.jsonl.gz`. From a seat stream the table is
built for the viewer only (the opponent's rows are absent, their
counts come from public messages), T and V metrics are computed for the viewer, and E metrics refuse with an action.
When a `.yrpX` exists the game is imported as `full` and the stream is only a cross-check.

The **seat view** at a step (T0 `board`, `decisions`, `belief`) is derived from the record by replaying to `k` and
filtering for `seat`: every card has `seen: public | own | revealed | hidden`; hidden cards appear as hidden, never with
their code. `belief(seat)` adds what that seat could know about the other's hand (`engine/knowledge.py` HandMemory:
known / known-slot / maybe / floating).

## 3. Metric catalogue v1

Input: **T** = decision table only (any source, cheap, corpus-ready) · **V** = seat view (replay to a step; any `full`
record) · **E** = engine what-if (our engine: decklight and yrpX records only; refuses MyCard with an action) ·
**N** = a net (laptop). Scope: **d** decision · **g** game · **c** corpus (with n, Wilson CI or game-clustered SE;
n < 30 → "no estimate").

### Game facts (T1)
| metric | definition | in | scope | from |
|---|---|---|---|---|
| `identify` | source, kind, engine, format (single/Bo3, sided), seats and types, first player, both lists with counts, codes unknown | record | g | new |
| `termination` | `end` as recorded; a quit (no_response with LP > 0) is not a won game | record | g | new (A#6) |
| `t1_length` | decisions of the turn-1 player on turn 1, excluding forced; also both seats' turn-1 decisions (long-S2 plan's `t1`) | T | g,c | `turn1.py`, `t1_dump_stats.py` |
| `t1_plays` | turn-1 player's picks of activate/summon/spsummon on turn 1 (≤ 2 = brick) | T | g,c | `turn1_board.py` |
| `t1_end_board` | at the end of turn 1: the turn-1 player's field as the opponent sees it, hand count, GY/banished counts | V | g | new (from `turn1_boards.py` idea) |
| `t2_interaction` | the turn-1 player's opponent-turn-2 windows offering an activation, distinct non-hand / hand activations offered, windows used, first-window board | T | g,c | `turn1_board.py` |
| `interaction` | per seat and turn: windows offering an activation by `window`, how many used | T | g,c | `behaviour_metrics.py` |
| `held_unused` | hand cards offered on the opponent's turn and never activated in the game | T | g,c | `behaviour_metrics.py`, `card_use.py` |
| `ended_with_plays` | main phase ended (to_battle/to_end) while a summon or activation was legal | T | d,c | `behaviour_metrics.py` |
| `attack_when_able` | attacks / battle decisions offering one | T | d,c | `behaviour_metrics.py`, `board_use.py` |
| `lp_lost_own_turn` | LP the turn player lost during their own turn, with the source card of each damage | V | g | new (B#8) |
| `resources` | per seat at each turn end: hand + field count (public), cards spent this turn | T | g,c | new (counts) |
| `kill_turn` | turn the game ended, and the turns in which the loser's LP fell | T | g,c | new (the game log) |
| `cards_used` | per seat: codes activated / summoned / set, with the windows they were offered in | T | g,c | `card_use.py` |

### Key-turn criteria (chosen before the outcome is read; B#3)
Printed by `key_turns(record, seat)`, each with its step ids: (1) the opponent's board was fully answered (every
window that offered an activation was used; a turn with none offered is not a hit); (2) **spent early**: on an
opponent's turn, the seat's last activation of that turn was followed, later in the same turn, by ≥ 1 chain window
of the seat that offered no activation (it had nothing left while the opponent kept playing); steps = the activation
and those windows; (3) the first own-turn LP loss, steps = the last decision row before the drop and the row
that shows it (any seat's row, in table order), so its first step is the damage step the timeline names; (4)
**plays left**: a main phase ended (to_battle/to_end) while a
`summon`/`spsummon` option, or an `activate` option of a card in the hand, was legal; (5) a decision with `valid`
false (shown, not judged). Only within this set may `value_swing` (N) rank turns.
(2) and (4) were tightened on 2026-11-25 after step 3d-1: the first wording ("last interruption spent while a legal
alternative existed"; "plays left" = any legal activation) hit 394 and 343 times in 305 games, since pass is always
an alternative and always-legal field effects count as plays.

### Bot-backed (T2, laptop until measured on the phone)
| metric | definition | in | scope | from |
|---|---|---|---|---|
| `bot_view` | policy top-3 with probabilities and win chance at a step | N,V | d | exists (Ask) |
| `value_curve` | `v` per decision for one seat, with the net's ECE on that deck/format | N,T | g | `value_added.py` |
| `win_pts` | change in win chance across a decision, `50 x dv` in pp (`v` from this decision to the seat's next) | N,T | d,c | `value_added.py` |
| `prove_alternative` | force option j at step k, play on with the bot, report the outcome over seeds | E | d | `interrupt_oracle.py` |
A difference from the bot's top option is never a finding by itself: it needs `prove_alternative` or a paired corpus
statistic (B#4).

### Corpus (T3)
| metric | definition | in | from |
|---|---|---|---|
| `first_player_win` | by t1_length bucket (<20, 20-44, 45-69, ≥70), Wilson CI, archetype-clustered | T | `first_player_advantage.py` + long-S2 plan |
| `card_use_table` | per card: offered, used rate, policy p (N), win chance change (`win_pts`, N) | T(+N) | `card_use.py` |
| `behaviour_rates` | the T1 rates by winners vs losers, by seat | T | `behaviour_metrics.py` |
| `matchups`, `deck_strength` | win rate by deck/opponent/seat; logistic archetype rating with first-player bonus | T | `matchups.py`, `deck_strength.py` |
| `value_calibration` | Brier/ECE by turn, length bucket, archetype | N,T | `leaf_compare.py` |

### Deck (no tags: measured axes; B#5)
| axis | definition | in | from |
|---|---|---|---|
| `from_hand_quick` | card has an effect usable from the hand on the opponent's turn | Lua | `cards/lua_effects.py`, `principles.py` HandTraps |
| `engine_links` | cards in the list that this card searches/summons/uses as cost or material, and that reference it | Lua/DB | new |
| `p_open` | P(≥1 card with t1_plays ≥ 3 in its turn-1 line) over ≥ 200 simulated hands (5 and 6 cards) | E,N | new (his ~90% starter benchmark) |
| `deck_odds` | hypergeometric chance of a hand holding groups | DB | exists (Ask, `odds.rs`) |
| `composition` | engine share, non-engine count, from_hand_quick count, p_open | above | new |

## 4. Principles by scope (for the skill)
From principles.md (ids there). **d** (one decision, with its seat view): D2, D3, D4, D6, D8, G3, G5. **g** (one game):
G6, G7, and S1 only in a Bo3 with sides. **c** (many games, n and CI): all R*, T*, S*, other G*. A reading prints every
out-of-scope principle as "out of scope for this record", never answers it.

## 5. Invariants (fail loud)
- import: `result` ≠ `end` after replay → refuse; deck code unknown → raw code + `codes.unknown`, never a crash.
- table: `pick` outside `opts`; `k` not strictly increasing; a turn with no decision of the turn player → exit 3.
- corpus: a repeated `game` → exit 3; 0 rows of a requested window → exit 3; a bucket n < 30 → "no estimate".
- a judged decision with `valid` false, or touching a code with no card text → refused ("hypothesis only").
- a bot value printed without its ECE on that deck/format → refused; ECE above 0.10 → value omitted.
- `verify(claims)` re-runs each `tool(args) -> selector` and exits 1 on any changed value.

## 6. Next (step 2)
The fixture set: 200 MyCard games (laptop: the review measured ~4 s per 30 games through `StreamReplay`), the product6
games (19 as `full` from .yrpX, the rest as `seat` from the client streams) and a few decklight games, written as v2 records with the table; tests own them. This is where the
alt-art crash (8 of 40) gets fixed. Delegated to DeepSeek with this file as the contract.
