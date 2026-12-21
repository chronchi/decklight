# Glossary

Metrics and model ids used by decklight's code, documents and app. The *id* is what code and JSON use,
the *name* is what the app and docs say, the *definition* gives the unit, and *old ids* are the labels in
records, NOTEBOOK entries and briefs before the rename. Percentages are percentage points (pp); a level on
the 0-100 win-chance scale is `50 x (1 + v)` and a change is `50 x dv`, with the model's `v` in [-1, 1].

Generated from `config/names.json` by `scripts/dev/gen_glossary.py`; do not edit by hand.

| id | name | definition | old ids |
|---|---|---|---|
| `win_pts` | Win chance change | Change in the win-chance model's estimate from one decision to the same seat's next, oriented to the actor: 50 x the change in v, with v in [-1, 1] (percentage points). | `value_added`, `VA` |
| `t2_interruptions` | Turn-2 interruptions available | Distinct (card code, zone) activations offered to the turn-1 player from the field, Graveyard or banished during the opponent's turn 2 (count). | `board_cards`, `H0` |
| `t2_handtraps` | Turn-2 hand traps available | Distinct (card code, zone) activations offered to the turn-1 player from the hand during the opponent's turn 2 (count). | `hand_cards` |
| `first_window_interruptions` | Interruptions at the first chance | Distinct non-hand activations offered in the first turn-2 window that offers any activation; 0 when no window does (count). | `first_window_board` |
| `winchance_t2` | Win chance at turn 2 | The win-chance model's level at the turn-1 player's first turn-2 decision, from that player's side: 50 x (1 + v), with v in [-1, 1] (points, 0-100). | `v_t2` |
| `handtrap_gain` | Hand-trap timing gain | Win-chance change of using a hand trap rather than holding it on the opponent's turn, in windows matched on the turn player's plays already made and the actor's seat (percentage points). | `H1`, `H4a`, `hand-trap k gap` |
| `follow_through_gain` | Follow-through gain | Win-chance change of a turn that ended with plays left minus one that played out, matched on the plays left and the win chance; a negative value is the cost of stopping early (percentage points). | `H2`, `N1` |
| `plays_stopped` | Plays stopped per interruption | Opponent plays still made after a used response window minus after matched windows that passed, in count per window; a negative value is plays prevented (count per window). | `H3`, `N2` |
| `handtrap_use_rate` | Hand-trap use rate | Share of the opponent's-turn windows that offered a hand trap in which one was activated (share, 0-1). | `firing rate` |
| `opp_turn_activation_diff` | Opponent-turn activation contrast | Winner minus loser activation rate at opponent-turn chain windows, matched on win-chance quintile, seat and turn (share difference, -1 to 1). | `H4b` |
| `human_match` | Human move match | Share of decisions where the bot's pick matches the human's: the equivalence set of the human's card or action, or the exact option when the exact measure is asked for (share, 0-1). | `agreement`, `set/exact agreement` |
| `winchance_bot` | Win-chance model (bot games) | Value net trained on bot-vs-bot outcomes: v in [-1, 1] is the expected result from the actor's side, read through the committed win-chance calibration as a win chance (points, 0-100). | `value_p2` |
| `winchance_human` | Win-chance model (human games) | Value net trained on recorded human game outcomes: v in [-1, 1] is the expected result from the actor's side, read through the committed win-chance calibration as a win chance (points, 0-100). | `human value`, `V_h`, `value_human` |
| `turn_end_reward` | Turn-end win-chance reward | PPO advantage from the change in human value across a turn window, v in [-1, 1] (a change of 0.1 v is 5 percentage points; PPO trains in v units). | `turn-window value reward` |
| `concession_prob` | Concession predictor | The model's probability that the opponent concedes in the current turn, from the actor's side (share, 0-1). | `concession critic` |
| `win_pts_lost` | Win chance lost | The player's pick's win chance minus decklight's best pick's in the same position, 0 or negative (percentage points). | `delta_pts` |
| `mark` | Review mark | Category from win_pts_lost: good at -3 or above, inaccuracy at -7 or above, mistake at -15 or above, blunder below -15, shown as Good, Inaccuracy, Mistake and Blunder; missed replaces it when a passed response window offered an activation, the policy put at least half its mass on activating and activating scored higher (category; wire enums good, inaccuracy, mistake, blunder, missed). | `Review marks`, `mark_for_delta thresholds` |
| `winchance_kept` | Win chance kept | Mean over marked decisions of the larger of 0 and 100 + win_pts_lost, and 100 when there are none (points, 0-100). | `accuracy` |
