---
name: game-analysis
description: Analyze Yu-Gi-Oh! decisions, duels, and replay samples from EDOPro or Decklight records. Use for questions about legal options, interruption timing, board development, follow-up, or how a recorded game ended.
---

# Game analysis

Work from a Decklight v2 match record and a named seat. Read the [replay evidence rules](references/replay-workflow.md). Use `decklight-analyze --help` or the available Ask tools. [Tool calls and source limits](references/tools.md) covers arguments, coverage, and truncated results.

1. **Freeze the key turns first.** Call `key-turns` (Ask `key_turns`) before `identify`, `timeline`, `metrics`, or another outcome-bearing read. If the user already supplied the result, disclose that. If no turns qualify, keep the empty selection.
2. **Identify the record and read the timeline.** Collect source, kind, seat coverage, format, first player, and exact recorded end fields where available. Read the timeline for the selected turns. An event later in the game can establish what happened afterward.
3. **Reconstruct the choice.** Use `decisions` for the deciding seat and turn. Locate `k` and resolve the actual `pick` against the option indexes. For a multi-part pick, the row may carry only the first option set. Read the pending board for the chain, phase, LP, zones, and continuous effects. Use `belief` for what the seat knew about the opponent and `card` for relevant visible card text. A forced choice establishes what the engine offered.
4. **Apply the principles and report the evidence.** Use the [principle scope and evidence checklist](references/principles.md). Keep alternatives specific to the observed position. The v1 analysis tools cannot prove a better line. Report it as a hypothesis if the evidence is incomplete.

Use seat-scoped tools for evidence. End-of-game deck summaries, raw records, and unfiltered tables can expose information the player lacked. Use a published list only if it was available at the decision, and cite how that is known.

Start a full report with identity, coverage, and recorded termination. Then give the key-turn hits and a short claim table. For each factual claim, include the exact call arguments and the returned value or field selector. Add the scope ledger and evidence gaps. For a corpus, give the cohort, distinct game count, metric denominator, and interval where justified. Re-run cited calls when the tool budget allows. If a read disagrees, fix the claim or mark it unresolved.
