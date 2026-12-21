---
name: dev-loop
description: The ygo-zero development loop - plan reviews, DeepSeek delegation (briefs, parallel contracts, guard, review, commit), where each Rust crate may build or test (laptop vs vast), i18n fragments, and probing live EDOPro servers. Use before writing a brief, launching or reviewing a delegate, building or testing Rust, or touching a public EDOPro server.
---

# Development loop

Rules live in `AGENTS.md`; this is the procedure that applies them. Commands run from the repository root.

## 1. Design → reviews → revision
1. Plan in `docs/plans/<date>-<topic>.md` with the user's decisions quoted, measured facts, gates, an UNVERIFIED
   register (U1…) and a disposition table (§ "Disposition").
2. One adversarial review by Codex astra (`scripts/dev/delegate.sh <brief> codex/gpt-6.2-astra <tag>`), read sources
   only, covering both angles: technical correctness at file:line, and strategy, gates, integration, risk. Each brief names its findings file `docs/briefs/<tag>.findings.md` and asks for
   severity, evidence, UNVERIFIED with the check, and claims found correct. Check the written filename (a delegate
   once wrote `-B22`).
3. Spot-check the top blockers yourself at the cited lines before accepting them.
4. Revision rev N+1: write a brief listing **your** disposition per blocker/major (binding) and let a delegate apply
   it to the plan; it adds a "rev N+1" table. Read the gates section of the diff; fix wording that misstates a user
   decision. Re-review only after a material design change.
5. The first gate is the check whose failure would change the plan (e.g. U8: can we host a room on a public server).
   Run it before any implementation.

## 2. Delegation
- Brief at `data/cache/briefs/<tag>.md`; copy it to `docs/briefs/` when committing. Sections: Goal · Read first ·
  Files (create / edit / do not touch) · Tests · May not run · Acceptance · "End with `## RESULT`" · "Do not commit".
- Briefs that run Playwright/Chromium say: run it with `HOME=/tmp/<tag>-home` (and `PLAYWRIGHT_BROWSERS_PATH=$HOME/.cache/ms-playwright` if the browser is not found). Chromium writes `~/.pki/nssdb`, the guard treats that as a home-directory write and kills the run (ux6-sheets, 2026-12-13, twice).
- Always include the working-directory rule: stay in the repository root, never `cd` outside it, read sibling
  repos by absolute path. A cwd outside the repository is a guard breach and the delegate is killed.
- Point the delegate at code to reuse (grep for it first: e.g. `src/decklight/edopro/protocol.py` already packs
  EDOPro frames). Saying "port from Rust" when a Python packer exists wastes a run.
- Parallel briefs: disjoint files, and a shared **contract file** (`data/cache/briefs/<topic>-contract.md`: JSON
  shapes, message-key namespaces, which side owns which file) referenced by both. Second delegate gets
  `DELEGATE_CORES=4-7`.
- Launch: `bash scripts/dev/delegate.sh <brief> opencode-go/deepseek-v4.1-flash <tag>`.
  Implementation default is DeepSeek; use `codex/gpt-6.2-sol` when DeepSeek is too slow or its work too poor. Codex
  runs in its workspace-write sandbox; the brief text is inlined into the prompt.
- Watch with one Monitor (never a bare `&`):
  ```
  while :; do bash scripts/dev/delegate_guard.sh <tags> 2>&1; a=0
    for t in <tags>; do kill -0 $(cat data/cache/briefs/$t.pid) 2>/dev/null && a=1 \
      || { [ -f /tmp/done-$t ] || { echo "$t exited"; touch /tmp/done-$t; }; }; done
    [ $a = 0 ] && break; sleep 20; done
  ```
  Steer with `data/cache/briefs/<tag>.steer` (delivered on the delegate's next shell call).
- Review: the last `## RESULT` in `data/cache/briefs/<tag>.log`; `git status --short` (ignore other agents'
  files listed in STATUS/NOTEBOOK); rerun the acceptance command yourself; read the hunks that touch shared code;
  look at any screenshot. Then commit with explicit paths, add a NOTEBOOK entry (time from `date`), copy the brief.

## 3. Rust: where a crate may build
| Crate kind | Test | How to tell |
|---|---|---|
| Pure (no engine): e.g. `decklight-rooms`, `decklight-view` | `cargo test -p <crate>` on the laptop | `cargo tree -p <crate> --manifest-path rust/Cargo.toml \| grep -c ygoenv` is 0 |
| Linked to the core (`ygoenv-sys`): `decklight-server`, `decklight-edopro`, `decklight-tools`, … | laptop: `cargo check` only; tests on vast | the same grep is > 0 |

- Laptop check (≈30 s warm), the delegate acceptance for core-linked crates:
  `cd rust && PATH=$HOME/.cargo/bin:$PATH systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-3 cargo check --release -j 4 -p decklight-server -p decklight-edopro`
- `cargo` is in `~/.cargo/bin`, not on the default PATH of a fresh shell.
- Never set `CARGO_TARGET_DIR`, never copy `rust/target`, never build the full card crate on the laptop (OOM).
- Tests of core-linked crates: `CRATES="decklight-server decklight-edopro" bash lab/scripts/launch/launch-rust-tests.sh <tag>`
  (box: `scripts/dev/vast/vast_rust_tests.sh` builds the pool core, runs `cargo test --release --no-fail-fast`; pulls
  `runs/rust-tests-<tag>-<date>/{summary.txt,tests.log,ALERT}`; default CRATES = rooms, record, analysis, edopro,
  server). The box ships the working tree at launch: commit first, and do not launch while a delegate edits the crates.
  After stopping a launcher, always run `uvx vastai show instances` and destroy leftovers by id with
  `echo y | uvx vastai destroy instance <id>` (SIGTERM during boot and `--cleanup` both missed one, NOTEBOOK 2026-12-11).
  Release builds: `lab/scripts/launch/launch-core-full.sh`. New pure logic goes in a pure crate so it tests on the laptop.

## 4. i18n
- Fragments `web/i18n/<tag>/<ns>.json` → `web/i18n/<tag>.js` via `uv run --no-project python scripts/app/i18n_build.py`
  (`--check` in acceptance). **Namespace = filename**: every key in `online.json` starts with `online.`. Two parallel
  delegates writing one namespace must share one fragment owned by one of them (the other lists its keys in RESULT),
  not split it into `online_rules.json`.
- Every key has a row in `config/i18n/keys.tsv`; pt-BR stays complete (`tests/js/i18n_translations.test.mjs`).
- JS suite: `timeout 280 node --test tests/js/`.

## 5. Live EDOPro servers
- Server list: `https://raw.githubusercontent.com/ProjectIgnis/Distribution/master/config/configs.json` → `servers[]`
  (name, address, duelport, roomaddress, roomlistport, roomlistprotocol). Save under `data/cache/online-rooms/`.
- Room list: `GET {roomlistprotocol}://{roomaddress}:{roomlistport}/api/getrooms` (read-only, cheap).
- Hosting a test room: `scripts/app/edopro_room_probe.py --configs <configs.json> --server "<name>" --password
  <random> --marker dl-<purpose>-<epoch>` — password-locked, unique notes marker, leaves at once, checks the room is
  gone. Never join a stranger's room for a test; never send a deck to a public room outside a gate.
- Privacy: fixtures committed to git have `users[].name` → `p<N>` and `roomnotes` → `note<N>` (verify by script);
  raw captures stay in `data/`. No IPs or ts.net names anywhere public.
