# Model card: decklight v0.4.0

## What it is
A Yu-Gi-Oh! TCG duelist for the EDOPro engine. Given any legal deck it plays both its own turns
and the opponent's turn (hand traps, chain responses). It has these parts, shipped as the release bundle
`decklight-models-v0.4.0.tar.gz`:

| part | file | size | role |
|---|---|---|---|
| policy **ppoB40** | `data/cache/ppoB40/best.pt` | 9.0 MB | transformer over the board, hand, chain, the history the player can observe and the legal options; scores each legal option. The product since v0.4.0 (H22k++ line: A100k behaviour cloning + 40 PPO iterations; [results.md](results.md)) |
| policy ppoB40 for the app | `data/cache/onnx/ppoB40/` | 31 MB | ppoB40 and value_p2 exported to ONNX (the app's Rust runtime) |
| value net **value_p2** | `data/cache/value_p2/best.pt` | 9.1 MB | estimates the win chance of a position; judges the products and the search |
| win-chance net | `data/cache/winchance_human/best.pt` | 9.1 MB | win-chance head used by the analysis views; trained on the recorded human demonstrations |
| concession net | `data/cache/concession/best.pt` | 9.3 MB | estimates when a recorded human position is resigned; analysis only, never used to act |
| card embeddings | `data/cards/emb/*.npz`, `data/cards/lua_desc.npz` | 50 MB | per-card vectors from card text (Qwen3-0.6B) and script features, so unseen cards get a representation |

At play time, **honest search** runs on top of ppoB40:
- it samples belief worlds consistent only with what the player has seen, drawing the opponent's list from a
  public deck prior;
- it plays each of the policy's top 4 moves to the end of the turn;
- it scores the end positions with value_p2;
- it replaces the policy's move only when the gap is statistically significant (the honest override, `--ho`).

Settings: `scripts/app/product.sh`.

## How it was trained
1. **Behaviour cloning** on:
   - ygo-agent's self-play games (most of the labels);
   - verified combo lines written from public deck guides with an LLM's help, then checked move by move in the
     engine;
   - games where an LLM played turns.
2. **PPO self-play** on a pool of ~180 deck lists, KL-anchored to the BC policy.
3. **Value-only RL** for value_p2, with the policy frozen.
4. **The Forge**: per-archetype fine-tunes of the current release, distilled back into one policy by behaviour
   cloning (KL to each specialist on its own decks, KL to the release itself on ~140 other decks). See
   [results.md](results.md#the-forge).
5. **The H22k++ line to ppoB40** (v0.4.0): 100k behaviour-cloning steps, then 40 PPO iterations on the observable
   history with league opponents and a belief-search bot; each step passed a paired no-loss gate. See
   [results.md](results.md).

The win-chance and concession nets were trained on the human demonstrations recorded on MyCard's server. No replay,
deck list, card list or player handle from that data is distributed, and the models carry no such record.

Card text and scripts come from Project Ignis' BabelCDB and CardScripts. No card art is used anywhere.

## How it was evaluated
See [results.md](results.md).
- ppoB40: 0.599 against ygo-agent in the product card (744 paired deals), 0.586 for the previous policy tw40;
  paired difference +1.3 pp [-2.6, +5.2] (the preregistered rule: at least 0 and a lower bound above −3 pp).
- ppoB40 raw (no product search): 0.538 against tw40 over 1,632 paired games; 0.440 against ygo-agent and 0.437
  for tw40 in the same sample.
- Agreement with held-out human demonstrations: 0.817 for ppoB40, 0.768 for tw40.
- Search gains carry to deck lists and archetypes the policy never trained on.
- No human-strength evaluation exists yet.

## Limits and known weaknesses
- **Not shown to be superhuman.** The external benchmarks are two bots (ygo-agent and a search bot).
- Weaker going first than going second.
- Some hand-trap timing habits come from the teacher data: it fires Maxx "C" on its own turn (mostly Draw/Standby)
  in a noticeable fraction of games without search.
- The value net was trained on earlier policies' games, not ppoB40's: on the Forge archetypes it judges positions
  ppoB40 reaches more often than its training policy did.
- Decks far from the training pool (new mechanics, heavy counters) are less reliable. Card embeddings give unseen
  cards a representation, but the policy has not seen how they are played.
- The belief worlds draw the opponent's deck from a public prior; a list far from it is modelled less accurately.
- Search costs ~10–15 s per searched decision on one laptop CPU core (much less on a GPU). A full game on a laptop
  takes 10+ minutes.
- One game per match: no side decking or match strategy.
- The card-embedding tables were generated before this release's card-data update; codes added in the window fall
  back to the unknown-card rows, so embedding-derived features are slightly staler than the card data.

## Intended use
Practice and study (the web client's hints, primers and puzzles), and research on game-playing agents under hidden
information. Not for online play against people without their consent.

## License
AGPL-3.0, like the code (see LICENSE and NOTICE).
