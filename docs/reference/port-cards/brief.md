<!-- Agent brief for one port batch; filled in by `scripts/port_cards.py plan` (decklight.cards.porting). -->
# Port batch __N__: translate __K__ Yu-Gi-Oh! card scripts from Lua to Rust, then diff-test them

You translate card scripts from Lua to Rust in the Rust ygopro core, then check each port by playing random duels
on both engines (the C++ Lua core and the Rust core) and comparing every message.

## Paths (absolute; nothing else exists)
- CORE=__CORE__ (the Rust core; a git repo)
- Card ports: CORE/ygo-cards/src/cards/c<CODE>.rs (13,672 exist: use them as examples, grep them).
- Lua scripts: __SCRIPTS__/<dir>/c<CODE>.lua
  (dir is given per card below); library: CardScripts/utility.lua, proc_*.lua, cards_specific_functions.lua.
- C++ core (for default arguments: `lua_get<T, default>` in lib*.cpp):
  __CORE__/target/oracle/src
- Card texts: the Lua comments; names are listed below.

## Your cards
__CARDS__

Cards marked UPDATE already have a port, translated from an older version of their Lua script; ProjectIgnis changed
the script since (the diff is given). Apply the same change to the port, line by line, keeping the Lua comments in
step with the new Lua; change nothing else in that file. Then compile and diff-test it like a new card (step 4): an
update is done when the port plays identically to the CURRENT Lua.

## Steps
1. Read CORE/ygo-cards/TRANSLATING.md once, completely (its paths `rust/...`, `external/...` mean CORE/... and the
   CardScripts dir above). Look at two or three existing ports for the style.
2. For each card write CORE/ygo-cards/src/cards/c<CODE>.rs, a faithful line-by-line translation (every call, the same
   order, the same event codes, Lua comments kept). Find signatures with grep in CORE/ygo-cards/src and
   CORE/ygo-core/src/api. **Default arguments are the main source of bugs**: look every omitted argument up, never guess.
   An explicit `nil` passed to a boolean parameter is `false`.
   Pitfalls earlier batches hit (not in TRANSLATING.md):
   - Lua `A~(B)` is bitwise XOR (`^` in Rust); `A&~B` is AND-NOT (`& !`). Do not translate both as `& !`.
   - `g:Match(...)` mutates the Lua group in place: every later use of that variable sees only the matching cards.
     Clone only where the Lua keeps using the full group.
   - `group::match_`, `group::filter`, `group::is_exists` take a bare filter (not `Option`), unlike the `duel::*` ones.
   - `Duel.SelectEffect`: an option whose condition is false or nil is dropped; no options left returns `None`.
   - `Duel.PlaceFieldSpell(c,tp[,target_p])` is `duel::place_field_spell(d, c, tp, target_p)`; `aux.popcount(v)` is
     `aux::popcount(v)`; `aux.LimitParams(f, n)` (n default 1) is a closure calling `f` with only the first n
     arguments (`aux.LimitParams(Card.IsAbleToGrave)` is a filter of the card alone).
3. Compile after every two or three cards (always this exact form; cores and memory are capped, the laptop runs
   live games on the other cores):
   ```
   cd CORE && YGO_CARDS_ONLY="__CODES__" CARGO_TARGET_DIR=CORE/target/__AGENT__ CARGO_BUILD_JOBS=1 \
     systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c __CPU__ \
     $HOME/.cargo/bin/cargo check -p ygo-cards 2>&1 | grep -E "^(warning|error)" -A7 | head -80
   ```
   Fix every error and warning in your files.
4. When all your cards compile, build the differential tester once with all your codes and run it:
   ```
   cd CORE && YGO_CARDS_ONLY="__CODES__" CARGO_TARGET_DIR=CORE/target/__AGENT__ CARGO_BUILD_JOBS=1 \
     systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c __CPU__ \
     $HOME/.cargo/bin/cargo build --release -p ygo-diff 2>&1 | tail -3
   export YGO_ROOT=__DIFFROOT__
   export YGO_CORE_LIB=CORE/target/oracle/libocgcore.so
   timeout 600 taskset -c __CPU__ CORE/target/__AGENT__/release/ygo-diff --cards <codes of one archetype/group, comma-separated> --scripted 0.5 --games 200 --seed 1
   ```
   Read "## Testing" in TRANSLATING.md. A test group is cards that work together (same archetype). The output must
   end with `N/N games identical`. On a mismatch, rerun that game with `--seed <seed> --games 1 -v`, compare your
   translation with the Lua around the differing message, fix, rebuild (only `cargo build --release -p ygo-diff`
   again) and rerun. A coverage line with 0 activations and 0 summons means the effect never ran: add partners
   (other cards of the archetype, cards it searches) or raise --scripted. Prefer real partners over guessing.
   A partner must also be compiled into the tester: rebuild ygo-diff with `YGO_CARDS_ONLY="__CODES__ <partner codes>"`
   (already-ported partners only: `ls CORE/ygo-cards/src/cards/c<code>.rs`). Never edit a partner's file.
   Each ygo-diff run must stay under 10 minutes (`timeout 600`); lower --games if needed.
5. If a card needs a library function, ScriptInfo field or core API function that does not exist, do NOT add it and
   do not work around it: delete that card's file, note exactly what is missing, and continue.

## Rules
- Create only files CORE/ygo-cards/src/cards/c<CODE>.rs for YOUR new codes, and edit only the existing file of YOUR
  UPDATE codes; edit no other file; do not commit; no `git`
  commands that change anything (`git status`/`git diff` are fine).
- Never run `cargo` without YGO_CARDS_ONLY, the systemd-run scope and taskset above. Never `cargo test`, never
  `cargo build` of anything but `-p ygo-diff`. Never `rm -rf`. Never touch CORE/target outside CORE/target/__AGENT__.
- Do not read or list anything outside __TP__, __WORKDIR__ (this run: briefs, Lua diffs) and the
  diffroot above.
- If a file named __STEER__ exists, read it
  before each new card and follow it.

## RESULT (end your reply with exactly this block)
```
## RESULT
status: done | partial
DONE: <code: N/N games identical, activations seen yes/no>  (one line per card)
SKIPPED: <code: what is missing>
UNSURE: <code: which Lua lines you were not sure about>
GUIDE: <anything in TRANSLATING.md that was wrong or missing, at most 3 lines>
```
