# Results

Every number below comes from a paired evaluation on fixed deals. The run name in each row identifies the job that
produced it. Win rates are for our seat; 95% confidence intervals are in brackets.

## The benchmark
- **Opponent:** [ygo-agent](https://github.com/sbl1996/ygo-agent), an open-source reinforcement-learning Yu-Gi-Oh!
  agent (checkpoint `0546_26550M`), playing its own deck lists.
- **Deals:** 31 decks, each against its next 4, 6 seeds per pairing, both seats. That is 1,488 games per card on the
  same deals for every arm, paired by (decks, seed, seat).
- **Rules:** one game per deal (no side decking). The engine is EDOPro's core (edo9300 ygopro-core).
- ygo-agent is the only external opponent measured so far. **Nothing here shows human-level or superhuman play**;
  human feedback games are the next step.

## Reproduce the benchmark
From a source checkout (README "Install", steps 1–2):
```bash
uv sync --group dev --group ml --group web --group gauntlet   # + ygo-agent's tflite runtime (uv sync is exact)
curl -fL --create-dirs -o data/models/0546_26550M.tflite \
    https://github.com/sbl1996/ygo-agent/releases/download/v0.1/0546_26550M.tflite
curl -fL -o data/models/code_list.txt \
    https://raw.githubusercontent.com/sbl1996/ygo-agent/dbf5142d49aab2e6beb4150788d4fffec39ae3e5/scripts/code_list.txt
sha256sum -c <<'EOF'
d4ad2a78b6a2a2c1a4560f8f12da6f4b3abb24735657115969e96d71a2364b10  data/models/0546_26550M.tflite
7b96f32845710b62a2f5ac1aa2a8c22e3af0ca780b5069532a06204f7dbdde78  data/models/code_list.txt
EOF
YGO_CORE=rust scripts/dev/build_ext.sh   # Rust-core extension for belief adoption; uses the fetched build/rust core
. scripts/app/product.sh
uv run python scripts/eval/search_match.py --ckpt "$PRODUCT_CKPT" --value "$PRODUCT_VALUE" $PRODUCT_SEARCH \
    --opp ygoagent --ga-seeds 6 --deal-seed0 9000 --out runs/my-card
```
- That is 1,488 searched games: hours on a many-core box with a GPU (`--nproc/--proc` to shard).
- `--device cuda` needs a CUDA build of PyTorch: the project pins the CPU wheel by default.
- `scripts/eval/audit/paired_sm.py` compares two runs on the same deals.

## The product today
**decklight = policy ppoB40 + value net value_p2 + belief search over a public opponent-deck prior + the honest
override (`--ho`).** ppoB40 is the H22k++ line of the model card: 100k behaviour-cloning steps, then 40 PPO
iterations on the history the player can observe, with league opponents and a belief-search bot, each step gated on
paired no-loss games. The search samples belief worlds that are consistent with what the player has seen, drawing the
opponent's list from a public prior of 500 tournament lists (YGOPRODeck data), and replaces the policy's move only
when the win-chance gap of a searched alternative is statistically significant.

| | vs ygo-agent | n | run |
|---|---|---|---|
| **decklight (ppoB40 + value_p2 + search + prior + ho)** | **0.599** | 744 | `product-ppob40-20261205-2159` |
| tw40 + value_p2 + search + prior + ho (tw40: the unreleased policy between Y and ppoB40) | 0.586 | 744 | `product-ppob40-20261205-2159` |

- Both arms are paired on the same 744 games (124 deck pairs, 3 seeds, both seats; gauntlet ring 4, seeds 9000-9002).
  Going first, ppoB40 scores 0.573 and tw40 0.559; going second, 0.625 and 0.613.
- **Why ppoB40 is the product:** paired, ppoB40 − tw40 = +1.3 pp [−2.6, +5.2] (bootstrap over 124 deck pairs). The
  preregistered rule was a difference of at least 0 and a lower bound above −3 pp; it passed. That is "not worse" at
  this sample size, not a demonstrated gain.
- **Gate diagnostics:** the run's G1 diagnostic bands were exceeded (the S1 trigger share in both arms, triggered
  decisions per game for ppoB40); these bands belong to an earlier gate, the product card's preregistered void rule is the
  belief skip share > 0.40, and the skip shares were 0.239 / 0.228.
- **Raw policy (no search):** ppoB40 0.538 against tw40 over 1,632 paired games. Against ygo-agent, 0.440 for ppoB40
  and 0.437 for tw40 on 1,488 paired gauntlet games.
- **Human move match** (the glossary's name for the share of decisions where the bot's pick matches the recorded
  human's) on held-out demonstrations: 0.817 for ppoB40, 0.768 for tw40.

**The opponent-deck prior.** The shipped prior is the 500-list public unit (public tournament lists from YGOPRODeck).
A screen played it against an alternative prior on the same 124 deck pairings, both seats (248 games per arm)
(`prior-screen-20261208-1411`):

| comparison | difference | 95% CI | n |
|---|---|---|---|
| public prior − alternative prior | +1.21 pp | [−3.63, +6.05] | 248 games per arm |

The clustered standard error is 2.40 pp. The fixed rule was to ship the public prior when the difference was at least
−2 pp; it shipped. At this sample size the result is non-inferiority, not a gain.

### The v0.3.0 product (policy Y)
**decklight = policy Y + value net value_p2 + honest search with the honest override (`--ho`).**
Y comes from r1 (the earlier policy P with 16 archetype specialists distilled into it, [The Forge](#the-forge)) through
four more steps, each gated on paired games:
1. **A**: league PPO from r1 with a second search bot (tsoj's ygopro-core-rust MCTS bot) as 20% of the opponents:
   +6.9 pp [+4.0, +9.8] over P against that bot on 1,568 held-out games.
2. **X**: PPO focused on the opponent's turn (chain and interrupt windows): +7.7 pp [+4.9, +10.5] over A against the
   same bot, held out; no loss against P (0.516 [0.498, 0.534], 2,880 games).
3. **X2**: a second Forge round, 25 archetype specialists distilled into X, with the history the player can observe
   (what a live client sees) instead of the engine's.
4. **Y**: X2 + 80 iterations of league PPO. No loss against X (0.527 [0.509, 0.544]).

| | vs ygo-agent | n | run |
|---|---|---|---|
| **decklight (Y + value_p2 + search + ho)** | **0.630** [0.595, 0.664] | 744 | `product-y-20261111-2057` |
| X + value_p2 + search + ho | 0.624 [0.588, 0.658] | 744 | `product-x-20261108-2059` |
| r1 + value_p2 + search + ho (the v0.2.0 product) | 0.624 [0.599, 0.648] | 1,488 | `full-r1-20261030-1609` |
| previous product (P + value_p2 + search + ho) | 0.623 [0.598, 0.647] | 1,488 | `full-p-ho-20261021-1204` |
| P + value_p2 + search, without the override rule | 0.629 [0.604, 0.653] | 1,488 | `value-p2-20261015-2044` |
| P alone (no search) | 0.487 [0.456, 0.518] | 992 | `guardfix-20261014-1704` |

- **Why Y is the product:** paired on the same 744 games with search, X − r1 = +2.3 pp [−1.3, +5.9] and Y − X =
  +0.7 pp [−2.8, +4.2]: level or better against ygo-agent, and stronger against the second bot and on the Forge
  archetypes. Y is also the policy the app runs (ONNX export, parity 9.5e-6).
- **Why r1 replaced P:** against ygo-agent it is level with P (paired +0.1 pp, SE 1.3), and on the Forge archetypes
  it is much stronger (+11.0 pp with search, below). Same value net and search settings; only the policy changed.

- **The override rule:** search replaces the policy's move only when the gap is statistically significant.
  - Paired against the version without it: −0.6 pp (SE 1.2), so the same strength within noise.
  - Overrides drop from 54% to 10% of searched decisions.
  - Games where the bot fires Maxx "C" on its own turn drop from 23% to 16%.
- **What search adds:** on the same deals, P + search beats P alone by +11.9 pp [+8.7, +15.1]
  (`guardfix-20261014-1704`, with value_p).

## How it got here (vs ygo-agent, same benchmark)

| step | vs ygo-agent | run / note |
|---|---|---|
| first behaviour-cloning policy | ≈ 0.08 | 160 gauntlet games analysed |
| + ygo-agent's own games as teacher data | 0.250 | `rc-20261005-1636` |
| base_r3 (BC + PPO) | 0.410 | `final-20261010-1227` |
| base_r3 + honest search | 0.512 [0.486, 0.537] | `final-20261010-1227` |
| P (rebuilt BC + PPO), alone | 0.487 | `guardfix-20261014-1704` |
| P + search + value_p | 0.606 [0.575, 0.636] | `guardfix-20261014-1704` |
| P + search + value_p2 | 0.629 [0.604, 0.653] | `value-p2-20261015-2044` |
| P + search + value_p2 + override rule | 0.623 [0.598, 0.647] | `full-p-ho-20261021-1204` |
| r1 (Forge release) + search + value_p2 + override rule | 0.624 [0.599, 0.648] | `full-r1-20261030-1609` |
| X + search + value_p2 + override rule (744 games) | 0.624 [0.588, 0.658] | `product-x-20261108-2059` |
| Y + search + value_p2 + override rule (744 games) | 0.630 [0.595, 0.664] | `product-y-20261111-2057` |

Rows before `guardfix` were measured with a loop-guard bug that cost our side about 4 pp. Relative comparisons within
that period are fair; absolute numbers are understated.

## Decks it never trained on
- **Holdout decks** (17 deck lists never trained on; their cards mostly seen) and **new-card decks** (6 archetypes with
  zero cards in any training data).
- Search vs the raw policy (raw vs raw would be 0.5), `final-20261010-1227`:
  - holdout 0.676 [0.647, 0.703] (n 1,080);
  - new-card 0.656 [0.628, 0.684] (n 1,080).
- P vs base_r3, raw policies, Stage P card:
  - holdout 0.528 [0.507, 0.549] (n 2,176);
  - new-card 0.514 [0.492, 0.536] (n 2,058).

## Fine-tuning on one deck
`scripts/train/finetune_deck.py` continues the product's self-play PPO (policy and value head, KL-anchored to the base
model) with one deck in half the seats. The runs below started from P, the product at the time. Pilot: 0.75 GPU-hour
per deck on an RTX 4060 Ti 16 GB (~66 iterations), then
`scripts/eval/deck_card.py`: the deck against the other 30 benchmark decks piloted by ygo-agent, both seats, the same deals
for base and fine-tuned (paired).

| deck | mode | games per model | base | fine-tuned | difference (95% CI) |
|---|---|---|---|---|---|
| Blue-Eyes | raw policy | 480 | 0.277 | 0.315 | +3.8 pp (−0.3, +7.8) |
| Blue-Eyes | product (search) | 180 | 0.367 | 0.444 | +7.8 pp (+0.6, +14.9) |
| Branded | raw policy | 480 | 0.567 | 0.644 | +7.7 pp (+2.9, +12.5) |
| Branded | product (search) | 180 | 0.611 | 0.772 | +16.1 pp (+8.8, +23.4) |

- The gains are broad: the fine-tuned Branded model does better against 20 of 30 opponents and worse against 2.
- The visible change is that the fine-tuned model commits to its deck's engine more often. For example, it activates
  Branded Fusion where the base model normal-summoned.
- Two decks are not a distribution. Untested so far: how a fine-tuned model plays *other* decks (assume worse; use it
  only for its deck).

### Longer fine-tune: 2 hours on Blue-Eyes
Snapshots every 40 iterations, each played on separate validation deals (360 games per model, raw policy); the best
was then confirmed on the 480 deals above.

| iterations | 40 | 80 | 120 | 160 | 182 (2 h) |
|---|---|---|---|---|---|
| validation, difference vs base | +5.0 | +4.2 | +4.6 | +8.1 | +8.1 |

- Test (the 480 deals above): base 0.277 → 0.356, **+7.9 pp (+3.9, +11.9)**, against +3.8 pp after 0.75 h. The base
  model scored 0.277 again, on a different machine.
- The curve is flat for most of the run and then steps up, so 2 h is now the default (`--hours 2`); it may not be the
  top either. One deck, one run.

## The Forge
Per-deck fine-tunes help one deck each. The Forge distills many of them back into the shared model, so a single
release plays every deck better. Pipeline (`scripts/train/vast/vast_forge_round.sh`):
1. **Specialists:** one fine-tune per archetype (`finetune_deck.py`, ~1 GPU-hour), packed with `scripts/data/forge.py
   pack` (safetensors weights, deck lists, config, metrics).
2. **Verify:** a sequential paired test per pack against the current release on its own decks (opponent: the
   release's raw policy, held-out deals). Stops early when the answer is clear (3.3× fewer games than a fixed size).
3. **Distill:** behaviour cloning on the packs' own self-play games, pure KL to each pack's teacher on its own decks,
   plus anchor games of the release on 138 other decks (KL to itself) so nothing else drifts.
4. **Release card:** keep ≥ 50% of each specialist's gain; no loss on earlier archetypes, on a reserve of unrelated
   lists, or against ygo-agent.

Releases so far: **P** (the base model) → **r0** (P + 5 archetype specialists) → **r1** (r0 + 11 more), so r1 has
been distilled from 16 archetype specialists in all.

### Release r0 (5 archetypes, raw policy, r0 − P)
| archetype | vs P: r0 − P (95% CI) | specialist − P | kept | vs ygo-agent: r0 − P (95% CI) |
|---|---|---|---|---|
| branded (Light and Darkness ritual) | +6.6 (+4.5, +8.7) | +6.3 | 104% | +5.1 (+2.2, +8.0) |
| invoked | +17.6 (+14.8, +20.4) | +20.4 | 86% | +12.7 (+8.7, +16.7) |
| radiant-typhoon | +22.4 (+19.4, +25.4) | +29.2 | 77% | +19.7 (+15.6, +23.8) |
| sacred-beasts | +13.1 (+10.6, +15.5) | +15.8 | 83% | +17.9 (+13.9, +21.9) |
| atlantean-mermail | +19.1 (+16.4, +21.9) | +28.1 | 68% | +20.2 (+16.1, +24.2) |

- Left: against P's raw policy (seeds 29000+). Right: our lists of these archetypes against ygo-agent piloting its 31
  benchmark lists (pooled +15.1 (+13.4, +16.8), 3,720 games), so the gains are not an artifact of playing against P.
  (ygo-agent does not know most cards of these lists, so its absolute win rates flatter us; the paired differences
  hold.)
- Related lists (sharing an engine with the 5) gain +7.5 (+5.0, +9.9) vs P; unrelated lists +1.1 (−0.4, +2.6);
  ygo-agent's benchmark +1.1 (−0.1, +2.3).
- What changed in play: r0 commits to each deck's engine and boss lines, e.g. Radiant-typhoon summons and attacks with
  Fonix far more (selected in 25% → 66% of games), Invoked makes Hyperinvoked Aeon (35% → 66%), Sacred-beasts builds
  around Hamon.

### Release r1 (11 archetypes, raw policy, r1 − r0, opponent r0)
| archetype | r0 | r1 − r0 (95% CI) | specialist − r0 | kept |
|---|---|---|---|---|
| blitzclique | 0.737 | +7.9 (+5.7, +10.2) | +7.6 | 1.05 |
| elfnote | 0.570 | +12.3 (+9.6, +15.0) | +13.4 | 0.92 |
| fiendsmith-yummy | 0.393 | +33.7 (+31.0, +36.5) | +39.8 | 0.85 |
| ignister-maliss | 0.254 | +19.5 (+16.9, +22.2) | +28.9 | 0.68 |
| kewl-tune | 0.470 | +16.9 (+14.1, +19.7) | +16.4 | 1.03 |
| lunalight | 0.335 | +11.9 (+9.0, +14.7) | +12.7 | 0.93 |
| magistus-invoked-fairy-tail | 0.422 | +19.1 (+16.4, +21.9) | +18.9 | 1.01 |
| mitsurugi | 0.633 | +11.4 (+9.0, +13.8) | +22.5 | 0.51 |
| power-patron-artmage | 0.667 | +13.2 (+10.8, +15.7) | +13.9 | 0.95 |
| sky-striker | 0.534 | +16.3 (+13.6, +19.1) | +17.1 | 0.95 |
| trains | 0.553 | +13.8 (+11.0, +16.5) | +15.4 | 0.90 |
| **pooled** (17,048 games) | | **+16.0** | | **0.85** |

- Nothing else lost: earlier archetypes +0.2 (−0.7, +1.1) (7,680 games), a reserve of 16 unrelated lists
  +2.4 (+0.8, +4.0), ygo-agent's benchmark 0.0 (−1.2, +1.1) (5,952 games).
- A cheaper distillation (3× fewer teacher games) keeps 92% of r1's gain and is now the default. DAgger (relabelling
  the student's own games) added nothing.
- Contributors can train and submit packs: [contributing-packs.md](../guide/contributing-packs.md).

### r1 as the product (with search)
The product card plays r1 and P with the same search and value net on the same deals:

| comparison | r1 − P (95% CI) | n |
|---|---|---|
| vs ygo-agent, its 31 benchmark decks | +0.1 (−2.4, +2.6) | 1,488 |
| on the 11 Forge archetypes (opponent: r0's raw policy) | **+11.0 (+7.3, +14.7)** | 601 |
| same, on deck lists held out from distillation | +7.8 (+0.7, +15.0) | subset |

- Pre-registered gate: not worse against ygo-agent (lower 90% ≥ −2 pp, each seat ≥ −3), better on the Forge decks,
  and no new hand-trap waste (Maxx "C" on its own turn: 16.0% → 16.5% of games, within noise). It passed
  (runs `full-r1-20261030-1609`, `full-p-fresh-20261031-0608`).
- 10 of the 11 archetypes gain; Blitzclique is flat (0.0).

## Things that did not help
- **A bigger architecture (v3: longer history, categorical game-phase inputs) + the same RL**, run `stage-p3-…`:
  - −1.6 pp vs P alone;
  - −12 pp with search (`full-p3-20261021-0947`). Search added ~16 pp to P but ~2 pp to v3.
- **Continuing PPO from P:** no gain past the gate.
- **Distilling search decisions back into the policy** (student runs): neutral or worse.
- **A league with a privileged critic** (rl4) and **DAGS start states:** no gain over the base.
- **Searching turn 1 when going first:** +1.2 pp [−2.8, +5.2], not shown.
- **Single-copy tech-card swaps:** 15 real swaps, all within ±1.5 pp (controls pass).

## Known weaknesses
- Going first is weaker than going second (r1 product: first 0.593 vs second 0.655, `full-r1-20261030-1609`).
- The policy learned some hand-trap timing habits from ygo-agent's games (Maxx "C" in its own Draw/Standby phase in
  about 10% of games without search). The override rule removes most of the search-made ones.
- Long looping games are slow to search. A per-game search cap exists (`--max-searches`).
