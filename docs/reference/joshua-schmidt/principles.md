# Game principles from five Joshua Schmidt videos

Sources, read in full on 2026-11-24, all in this folder: `decision-making.md` (D, 21:25),
`deckbuilding-rules.md` (R, 25:20), `deckbuilding-tips.md` (T, 39:45), `side-deck.md` (S, 31:08),
`what-makes-a-deck-good.md` (G, 26:15). Quotes are verbatim from the YouTube auto captions, including
mishearings and caption errors as they appear ("site"/"sighting" for side/siding, "autoing", doubled words
like "it it"); `…` marks an omission and nothing else is changed.
No claim below rests on what a specific card does beyond what he says in the transcript.

The record we judge against: both deck lists (main + side, per game), the decision trace (every option, the
pick, our bot's probability and value per option), and the replay (board, LP and hands at every step,
regenerable from seed + decks + responses). **yes** = computable from that record plus the lists;
**partly** = needs one extra ingredient (branching the replay at a decision, simulating the deck over seeds,
or a per-card role annotation we do not have yet); **no** = a claim about knowledge or practice the record
does not hold. Each principle below is three lines: statement + scope, then the quote, then why and how it is
measured.

## 1. decision-making.md — 8 principles

**D1. Learn the opponent's deck as well as your own** · decision making in game
*"understanding your own deck is at least only half of the equation … understanding your opponent's decks is even more important"* [02:01] `decision-making.md`
Why: "Where do I Ash this" mostly dissolves once you know the other deck's plan, so effort goes to the 10-20 decks you will actually face [09:03]. Measurable: **partly** — both lists are in the record, so flag picks that treat a known filler card as the threat; whether the *player* knew the deck is not recorded.

**D2. Refuse "always negate card X"** · decision making in game
*"There is no rule in Yu-Gi-Oh! that always applies."* [03:31] `decision-making.md`
Why: Fixed rules are shortcuts that break on game state: the same card should be hit in one position and let resolve in another. Measurable: **partly** — detect constant policies (same card class regardless of state) and compare with state-dependent picks on identical option sets; per-pick correctness needs a counterfactual.

**D3. Judge the decision, not the result** · decision making in game
*"decisions that can be right even though they don't work out and decisions can be wrong even though they do work out"* [05:32] `decision-making.md`
Why: Results-oriented thinking: a dodged negate can be right, a successful one wrong; he repeats at [19:07] that the decision is all you control. Measurable: **partly** — impossible per record; across many, bucket by option set and compare the bot's value estimate at the pick with the realised outcome.

**D4. Count what the opponent cannot do yet** · decision making in game
*"if your opponent has a Lucius and just one other card in hand, Impermanence the Lucius can be completely safe"* [07:03] `decision-making.md`
Why: Safety depends on remaining unknowns and materials — one unknown card makes a targeted negate safe, three cards cannot produce a payoff needing four materials. Measurable: **partly** — hand size, unused summons and sets come from the replay; the materials test needs a payoff-line annotation per deck.

**D5. Learn each deck's lines and preferred openers** · decision making in game
*"It's also just knowing entire decks, their strategies, their lines, what kind of cards they want to open with."* [10:04] `decision-making.md`
Why: Whether a card is worth negating depends on which openers the deck wants and how many better targets exist. Measurable: **partly** — annotate each opponent card as opener/payoff/filler, then test whether the interruption hit the payoff more often than the alternatives offered.

**D6. Infer from the deck list, not from the board** · decision making in game
*"you can never infer from seeing a couple of darks that … this is definitely a Dominus Impetus Deck"* [11:04] `decision-making.md`
Why: A board cannot show a card the list has not played, and a set card's identity follows from the list's counts, not from what is face-down. Measurable: **yes** — check each play-around against the true list (protected a card it has none of, ignored one it has three of) and compare the bot's belief about unknown cards with the actual hand.

**D7. Play the deck yourself to find where it hurts** · decision making in game
*"I tested it. I I ran a bunch of games with it, and it helped me understand so much"* [17:37] `decision-making.md`
Why: Reading cards has limits; running a deck shows which interruptions actually cost it the turn. Measurable: **partly** — not in a record; testable on the gauntlet: does a policy that trained against deck X hit X's choke points more often than one that never met it?

**D8. Price the whole turn, not one card** · decision making in game
*"the threat of a Lunalight Fusion based on what they've used on the turn so far"* [15:06] `decision-making.md`
Why: Letting a card resolve is only safe once you have counted the search, the graveyard effect and the extra body that follow it. Measurable: **partly** — branch the replay at the decision and compare the opponent's reachable end board after resolve vs after negation.

## 2. deckbuilding-rules.md — 9 principles

**R1. Learn why a rule exists, then break it on purpose** · deck building
*"the most important rule or the Only Rule that you need to learn when it comes to deck building is that there are no rules"* [11:33] `deckbuilding-rules.md`
Why: 40 cards and playsets are good scaffolds, but the reasoning is what tells you when it does not apply. Measurable: **partly** — record the stated reason for every deviation from the defaults; a deviation with no reason and a worse measured outcome is a candidate error.

**R2. Choose deck size for consistency, not for a rule** · deck building
*"you want to make sure your deck does what it does every game if possible"* [13:04] `deckbuilding-rules.md`
Why: 40 cards works by removing the weakest cards and raising the chance of doing the plan; over 40 is legitimate when you cannot name the cut. Measurable: **yes** — hypergeometric from the list: P(open ≥1 starter), P(open ≥1 brick); compare size variants of the same core.

**R3. Price both sides of every choice** · deck building
*"every decision that you make during deck building does not only have positives it it also has negatives"* [16:05] `deckbuilding-rules.md`
Why: Extra cards buy side-out room and cost draw probability for what you side in; the cost must be named, not just the benefit. Measurable: **partly** — the draw-probability side is exact, the matchup-coverage side needs annotation; the record should carry the reason per change.

**R4. A consistent deck with no outs loses to one card** · deck building
*"your 40 card hyper consistent necros deck might have a 0% chance of outing mistake"* [17:05] `deckbuilding-rules.md`
Why: One flexible slot converts a 0% out to a game-ending floodgate into a real chance for a small consistency cost. Measurable: **yes** (static) — for each must-answer card class, does the list hold an out and at what count; **partly** for the payoff, via win rate in games where the card appeared.

**R5. Dilute bricks with cards that keep the plan's math** · deck building
*"… a deck that follows almost the same math as what you started with but with a lower chance of seeing those engine requirements"* [20:07] `deckbuilding-rules.md`
Why: Engine requirements are cards you must play but do not want to draw; more starters and hand traps can hold the odds of a play while the brick chance drops. Measurable: **yes** — count bricks and compute P(open ≥1 brick) and P(open ≥1 starter) for the 40 and 45/50 versions.

**R6. Play the count that maximizes seeing a card you want** · deck building
*"if you think the card is good why wouldn't you play three"* [21:07] `deckbuilding-rules.md`
Why: Splitting slots between two similar cards usually means one is better and should take the extra copy. Measurable: **yes** — copy counts against P(open ≥1) and the observed draw/play rate; flag high-impact cards held at two.

**R7. But spread deliberately when coverage is the goal** · deck building
*"another player who plays like I don't know two Ash two Nibiru two effect Bor which feels criminal at first glance"* [22:08] `deckbuilding-rules.md`
Why: 3+3 of two answers has a 0% chance against a board needing three different ones; a 2/2/2 spread can win that game. Measurable: **partly** — needs "how many distinct answers does this board require" per matchup, then P(draw the required mix) per configuration.

**R8. Treat per-game percentages as event-long costs** · deck building
*"this sort of stuff it adds up and this is why optimization is so important"* [24:09] `deckbuilding-rules.md`
Why: Duplicate draws look trivial in one game, but an event is up to 54 games and every eroded percentage accumulates. Measurable: **yes** — state the per-game delta as an expected total over N games; long-run rates from records give the same quantity.

**R9. Use each format to train the skill it demands** · meta/matchup
*"no two Yu-Gi-Oh formats are the same and there's always skills that you can develop"* [09:02] `deckbuilding-rules.md`
Why: Formats differ in whether deckbuilding or play decides games, so the format you dislike is usually testing your weakest skill. Measurable: **no** — about a player's practice, not the record.

## 3. deckbuilding-tips.md — 9 principles

**T1. Make the deck's ratios add up to a working loop** · deck building
*"you're just not going to draw a way to discard those cards super consistently"* [00:30] `deckbuilding-tips.md`
Why: Six enablers beside three of each payload and two recursion cards do not draw the discard often enough; check the ratio between the halves, not each card's quality. Measurable: **yes** — for every two-card loop, P(open both halves) from the list, compared with how often the pair assembled in records.

**T2. Synergy is not a reason to play a card; the format is** · deck building
*"only because Yubel has Synergy with super poly does not mean that you automatically play Super poly"* [13:04] `deckbuilding-tips.md`
Why: He rejects cards that only help after you are already playing, or that are weak against the format's other decks. Measurable: **yes** — win rate when drawn vs not, plus the share of drawn-and-unused games.

**T3. Build main and side on one logic** · side deck
*"consistent in the sense of applying the same logic to your main and your side deck"* [12:03] `deckbuilding-tips.md`
Why: A hand-trap main deck that sides a pile of board breakers contradicts its own plan. Measurable: **partly** — classify each sided card (interaction / breaker / engine) from the post-side lists and test it against the main plan's class.

**T4. Commit to the deck's identity; half-measures lose** · deck building
*"if you want to play a trap deck … you have to full commit the core"* [15:34] `deckbuilding-tips.md`
Why: A trap deck that sets three and keeps monsters in hand gets neither the upside nor a real board. Measurable: **partly** — classify the identity and check every card class serves it; a mixed list shows as a high dead-card rate.

**T5. Fewer engines, each doing more** · deck building
*"you've put a lot of different engines into this deck together is it really necessary"* [18:05] `deckbuilding-tips.md`
Why: Rather than cutting engine to fit non-engine, ask whether the deck needs four packages; dropping one frees slots and simplifies the plan. Measurable: **yes** — count engine packages and their card share; correlate with brick rate and win rate.

**T6. Size the deck for what it must draw** · deck building
*"… the best thing you can do is make it 40 cards and play cross out"* [25:37] `deckbuilding-tips.md`
Why: Many unwanted cards and a need for hand traps favours over 40; a deck weak to hand traps should go to 40 and max the out; a 50-card list should play three of its best card. Measurable: **yes** — P(open a play) and P(open a dead card) for the actual list against its 40-card core.

**T7. Do not patch inconsistency with a tutor** · deck building
*"if your deck is so inconsistent that it needs small world it's probably not good to begin with"* [38:24] `deckbuilding-tips.md`
Why: Bridge pieces force extra bad cards in and make the list worse than accepting the bricks. Measurable: **yes** — conversion rate when drawn vs dead-card rate; the "was weak already" judgement is not measurable.

**T8. Value decks that win on unfamiliarity accordingly** · deck evaluation
*"they're only good if your opponent doesn't know what to play around"* [05:31] `deckbuilding-tips.md`
Why: Old or unusual strategies work only while the opponent does not know the line that beats them; against a player who knows, he puts the chance near zero. Measurable: **partly** — win rate against exposure: does it decay as the gauntlet meets the deck more often?

**T9. Accept the deck's structural weaknesses** · deck evaluation
*"certain decks offer certain advantages and have certain disadvantages that you just accept"* [10:03] `deckbuilding-tips.md`
Why: Trying to plug every hole leaves the deck worse at what it does well. Measurable: **partly** — mark the weakness as structural in the deck profile and check it appears as a stable, seat-independent loss pattern rather than as variance.

## 4. side-deck.md — 9 principles

**S1. Budget the side deck as two-thirds of your games** · side deck
*"you really do play about 2/3 of all your games post sight"* [01:30] `side-deck.md`
Why: Most matches are three games and two are post-side, one per seat; he calls it the part players spend least time on. Measurable: **yes** — split win rate game 1 vs games 2-3; a deck that wins game 1 and loses post-side has a side problem.

**S2. Side to fix weaknesses and sharpen a known plan** · side deck
*"a way to fix weaknesses and problems of your main deck and also a way to improve your game plan for specific situations"* [02:00] `side-deck.md`
Why: The main deck must work against everything; post-side you know the deck and who chooses. Measurable: **partly** — "did the fix arrive" is yes (drawn/used sided cards per game); "was it the right fix" needs the matchup-weakness annotation.

**S3. Rank matchups by how often you will face them** · meta/matchup
*"category one is decks that you definitely have to expect facing. These are the top meta decks"* [04:31] `side-deck.md`
Why: Three tiers — must-expect, plausible but covered generically, not worth a slot — and the tiers are tournament-specific. Measurable: **yes** — deck frequency per event slice; check each side slot against the frequency it targets.

**S4. Buy flexibility when you cannot cover everything** · side deck
*"I valued the flexibility more than the high impact in fewer scenarios"* [14:07] `side-deck.md`
Why: Fifteen slots cannot hold a counter for every deck and both seats, so cards that work first or second and against several decks come first. Measurable: **partly** — count the matchups each sided card is relevant to and compare post-side win rate per matchup; a flexible card shows a flatter effect.

**S5. In a diverse format, fewer silver bullets** · meta/matchup
*"the more diverse the format is, the less you can afford to sight specific cards"* [15:38] `side-deck.md`
Why: The more decks are viable the less a specific counter pays; in narrow formats even a less popular deck can justify one. Measurable: **yes** — format diversity (share of games vs the top decks) against each slot's win-rate delta when drawn.

**S6. Side out non-engine going first, engine going second** · side deck
*"going first, I'll be taking out non-engine cards and going second, I'll be taking out some engine"* [08:03] `side-deck.md`
Why: Five cards going first cannot afford to open without a play, while the sixth card makes cutting a couple of engine pieces safe; cards that must leave going first need replacements that also work going second [13:06]. Measurable: **yes** — sided lists per game, engine density after siding, P(open a play) by seat.

**S7. Cap the number of cards you side by your engine count** · side deck
*"decks with a very high engine count … simply cannot afford to take out as many cards"* [10:34] `side-deck.md`
Why: What you side in is usually non-engine, so the number is bounded by how much engine you can remove; he runs 6-7 normally and 7-10 only into combo decks. Measurable: **yes** — sided-in count vs engine share; flag games where the sided cards produced an unplayable opener.

**S8. Spend slots on cards that need not be drawn** · side deck
*"if you include a card that is searchable … even as a one of, you have a significantly higher chance for it to come up"* [23:41] `side-deck.md`
Why: A non-searchable one-of matters only when hard-drawn; a searchable card or an extra-deck slot is reached through the deck's own access. Measurable: **yes** — per slot, how often drawn vs reached via a searcher; expected value per slot.

**S9. Do not buy game-one wins with floodgates** · side deck
*"I don't think sighting cards specifically to autoing going first is always the best idea"* [29:42] `side-deck.md`
Why: Going first feels winnable, but most decks already win going first and the slots are better spent elsewhere. Measurable: **partly** — post-side win rate of trap-heavy boards against the slot cost (cards dead when drawn going second).

## 5. what-makes-a-deck-good.md — 9 principles

His summary at [25:09]: no deck scores well on all of these; viable means not terrible at any one and good at
several. That is the frame, not a tenth principle.

**G1. Judge the ceiling: bodies, interactions, damage** · deck evaluation
*"how many bodies can the deck produce? How many disruptions can it end on?"* [01:00] `what-makes-a-deck-good.md`
Why: Higher ceiling is better if you do not pay too much elsewhere; decks with huge ceilings still fail on other aspects. Measurable: **partly** — from our own simulation over seeds (max bodies, interactions, damage); a record gives only a lower bound.

**G2. Treat consistency as a requirement** · deck evaluation
*"consistency is really more of like a requirement for a deck to be viable"* [04:31] `what-makes-a-deck-good.md`
Why: No ceiling compensates for not opening the plan; he uses a hypergeometric calculator and a rough 90% starter benchmark, noting it ignores interaction. Measurable: **yes** — exact from the list, plus observed no-play turns in records.

**G3. Test the deck against the interaction that is popular** · deck evaluation
*"if one of those starters gets hit with an Infinite Impermanence, it doesn't matter even if you have two or three in your hand"* [07:32] `what-makes-a-deck-good.md`
Why: Resilience is relative to the format's non-engine; redundant normal summons collapse to one interruption, pieces that double as extenders recover. Measurable: **yes** — what happened after the first interaction (≥1 more action vs pass), and the share of starters that are also extenders.

**G4. Weakness to Nibiru/Droll is a timing problem** · meta/matchup
*"it's important to read meta trends"* [09:33] `what-makes-a-deck-good.md`
Why: A deck that dies to those cards can still top when they are not being played, which he says happened at a recent event. Measurable: **yes** — frequency of the interaction in the record set against the deck's win rate when it appears.

**G5. Ask whether the engine works without a board** · deck evaluation
*"some decks are very reliant on the normal summon, for example, and very weak to removal"* [12:34] `what-makes-a-deck-good.md`
Why: Some decks need a monster to stick; others act from hand and even gain value going second, which decides how they play into a board. Measurable: **yes** — share of turns beginning with a normal summon, win rate when it was removed, actions available with an empty board.

**G6. Layer the end board across zones** · deck evaluation
*"a layered end board has interruptions from monsters on the field but also maybe from spells or traps"* [15:34] `what-makes-a-deck-good.md`
Why: Interruption from field, backrow, hand and graveyard survives one board breaker; an all-monster board dies to one card. Measurable: **yes** — count interruption sources by zone per end board and how much survived the opponent's breaker.

**G7. Plan for a turn three** · deck evaluation
*"you want to be playing decks that create follow-up for the next turn"* [18:06] `what-makes-a-deck-good.md`
Why: Games last longer than one turn and boards get broken, so a deck that empties itself on turn 1 loses when its board is answered. Measurable: **yes** — cards in hand/field/grave at the start of turn 3, actions then, damage after turn 1, win rate when the turn-1 board broke.

**G8. Count non-engine space, and its price** · deck evaluation
*"The more non-engine you can play, the more likely you are to interact with your opponent when you're going second"* [19:07] `what-makes-a-deck-good.md`
Why: The room usually comes from one-card engines and a lower ceiling, so it is a trade rather than free value. Measurable: **yes** — non-engine share, win rate going second against hand-trap/breaker density, correlation with the own-ceiling proxy.

**G9. Grade engine requirements by how bad the draw is** · deck evaluation
*"how bad is it if you actually end up drawing one of your engine requirements"* [22:08] `what-makes-a-deck-good.md`
Why: Damage ranges from "not ideal but usable" to "turns off my best starter", which can force extra copies and make many hands worse. Measurable: **partly** — the count is yes, severity needs a per-card annotation; records then give the win rate of hands holding the brick.

## 6. Merged across videos

Ranked by how many videos support it, then by strength within that count (named as a rule > given an
example > restated once). A principle that one video says in passing and another states as its thesis is
blended into one entry; every principle from §1-§5 appears in exactly one entry.

1. **Every change trades something away; name both sides.** [R3 T2 T4 S4 G8] The spine of the deckbuilding video, of side-deck choice (flexibility vs impact) and of deck evaluation (non-engine vs ceiling); a card's value exists only in the deck it is in.
2. **Know the other deck and the format before interpreting a decision.** [D1 D6 G3 G4 S3] Central claim of D, and the basis for which interaction a deck must beat and what to side for.
3. **Consistency first: the deck must be able to execute its plan.** [R2 R4 G2 T6] Stated as a requirement, with a ~90% starter benchmark, and used to justify deck size in every video.
4. **Slots are a budget: quality, then counts that maximize seeing the good cards.** [R6 R7 R8 T1 T7 G9] Two-ofs, deck size, brick dilution and event-long odds are the same arithmetic.
5. **First and second seat is an asymmetric budget.** [S6 S7 S9 G5 T6] Five vs six cards, which card is dead, and whether the engine needs a board to function.
6. **Weight preparation by how likely you are to face it.** [S3 S5 G4 D1] Top decks get specific answers, plausible decks generic ones, unlikely decks none.
7. **Interrupt the choke point, judged over the whole turn.** [D2 D4 D5 D8 G3] The card that matters is the one the plan runs through, and whether it is reachable at all decides whether the hit is safe.
8. **Prefer flexible answers unless a deck is popular or otherwise unbeatable.** [S4 S5 S8 T3] Flexibility also means slots that do not have to be drawn.
9. **Prepare for games 2-3, not just game 1.** [S1 S2 S3 T3] Two-thirds of games are post-side, so the side plan is where a matchup is won or lost.
10. **Minimize and dilute bricks; grade the ones you keep.** [R5 G9 T5 T6] A cost paid on every hand, so both count and severity are deck-quality measures, and extra engine packages add to it.
11. **Learn the reasoning, then deviate on purpose.** [R1 T1 S4] The rule is a starting point; knowing why it exists tells you when it does not apply.
12. **Formats rotate; knowledge and cards go stale.** [R9 G4 T8] Pick the moment, and re-check cards and lines as the field changes.
13. **One coherent identity across main deck and side deck.** [T3 T4 S2]
14. **Some weaknesses are structural; do not fix them at the cost of the plan.** [T9 G1 G8]
15. **Expect the board to be broken: layer it, and keep a turn three.** [G6 G7] Follow-up is what separates an end board from a win.
16. **Judge the process, not the result.** [D3] One video only, but it is that video's thesis and it governs how every principle here is scored.
17. **Play the opponent's deck yourself to learn its choke points.** [D7]

## 7. What depends on the deck type

Our analysis must work for any archetype, so these are the axes he says change the answer.

- **Going first vs going second** (S6, S7, G5, T6): side out engine only going second, where the sixth card covers the risk; going first keep consistency. Decks that need a body to stick are far worse on the draw.
- **Combo / all-gas vs control / grind** (S7, T6, S9, G8): into combo decks he accepts extra bricking to bring more answers; a deck that wins grind games may prefer the grindy board breaker to the swingy one [22:37]; time cards pay only for decks that bleed LP or are slow [26:11]; control decks cannot afford many engine cuts.
- **Engine density / one-card engines** (S7, G8, T5): a deck needing two or three engine pieces to start cannot side much; a one-card engine has non-engine room but usually a lower ceiling.
- **Hand-trap decks vs board-breaker decks** (T3, S9): side in the class the main plan already uses; the opposite class contradicts the plan and the slots are wasted.
- **Polarising decks with a single payoff** (D4, D8): when the plan runs through one summon, constraint counting and pricing the turn matter more than generic interaction.
- **Decks that win on opponent ignorance** (T8): strength is a function of familiarity, so the measured win rate should decay as the pool meets them more.
- **Nibiru/Droll-weak decks** (G4): playable only while those cards are unpopular; the weakness is a schedule, not a verdict.
- **Locals vs a large event** (S3): matchup tiers are event-specific, so a side deck built for one field is not transferable.
- **Smoke-screen side decks** (S, not numbered; [27:11]): only if two engines of 15 cards or fewer exist with different weaknesses; he says it has almost never worked.
- **Universal by his account** (R1, R3, R9, D1, D3): no-rule reasoning, trade-offs, consistency, knowing the other deck, and process over outcome are not deck-type dependent.

## 8. Limits of this extraction

- He gives one number (a ~90% starter benchmark, [05:31]) and otherwise argues qualitatively; thresholds are ours to calibrate, not his.
- His card-level examples are claims about specific 2024-2026 formats: evidence for the principles, not principles, and we do not generalise them to other cards.
- Several captions are garbled (card names, "site"/"side", numbers read aloud). Where the garble could carry a claim, the principle rests on the surrounding sentence instead; no principle depends on a card identity he only half-says.
