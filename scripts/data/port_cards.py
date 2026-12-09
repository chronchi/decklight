"""Port Lua card scripts without a Rust port to the Rust core: plan, agents, status, verification
(decklight.cards.porting; the card-porting guide is internal).

    PYTHONPATH=src .venv/bin/python -u scripts/data/port_cards.py missing
    ... stale  [--since COMMIT]                               # ports of scripts changed upstream since SCRIPTS_COMMIT
    ... plan   --tag port-20261123 [--lines 1000] [--lanes 2] [--stale] [--no-missing]
    ... run    --tag port-20261123 [--lanes 2] [--cores 0-1] [--model M]  # foreground; resumable (skips ended batches)
    ... status --tag port-20261123
    ... oracle [--force]                                       # the C++ reference core for ygo-diff
    ... verify --tag port-20261123 [--games 300]
    ... mark                                                   # all ported and verified: SCRIPTS_COMMIT = CardScripts HEAD
    ... patch                                                  # the ygo-cards changes as third_party/patches/...-cards.patch

Exit 3 on a result that cannot be right: nothing missing to plan, a batch without a RESULT, a port that does not
compile, a ygo-diff mismatch.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

from decklight.cards import porting as P

DELEGATE = P.ROOT / "scripts/dev/delegate.sh"


def cmd_missing(a) -> int:
    cards = P.missing()
    for c in cards:
        print(f"{c.code}\t{c.dir}\t{c.lines}\t{'seen' if c.seen else ''}\t{c.name}")
    print(f"{len(cards)} scripts without a port ({sum(c.seen for c in cards)} seen in rooms, "
          f"{sum(c.lines for c in cards)} Lua lines)", flush=True)
    return 0


def cmd_stale(a) -> int:
    cards = P.stale(a.since)
    for c in cards:
        print(f"{c.code}\t{c.dir}\t{c.lines - 30} changed\t{'seen' if c.seen else ''}\t{c.name}")
    print(f"{len(cards)} ports follow an older script than CardScripts HEAD (base {a.since or P.scripts_commit()})",
          flush=True)
    return 0


def cmd_plan(a) -> int:
    cards = ([] if a.no_missing else P.missing()) + (P.stale() if a.stale else [])
    if not cards:
        print("nothing to port: every script in", ", ".join(P.DIRS), "has a current port")
        return 3
    batches = P.plan(cards, a.lines)
    for p in P.write_plan(a.tag, batches, a.lanes):
        print("brief", p.relative_to(P.ROOT))
    print(f"{len(cards)} cards in {len(batches)} batches -> {P.workdir(a.tag).relative_to(P.ROOT)}/plan.tsv", flush=True)
    return 0


def cmd_run(a) -> int:
    """Lanes of agents (one core each). A batch that already ended is skipped, a running one is waited for."""
    if not P.ORACLE.exists():
        print("building the oracle first (agents diff-test against it)", flush=True)
        P.oracle()
    batches = P.read_plan(a.tag)
    todo = [i for i in range(len(batches)) if P.result(a.tag, i) is None]
    cores = P.lane_cores(a.cores, a.lanes)
    lanes: dict[int, int | None] = {k: None for k in range(a.lanes)}  # lane -> batch
    print(f"run {a.tag}: {len(todo)}/{len(batches)} batches to go, {a.lanes} lanes on cores {cores}", flush=True)
    while todo or any(b is not None for b in lanes.values()):
        for lane, b in lanes.items():
            if b is not None and not P.running(a.tag, b):
                print(f"{time.strftime('%T')} b{b} ended: {P.result(a.tag, b) or 'NO RESULT'}, "
                      f"{len(P.ported(batches[b]))}/{len(batches[b])} files", flush=True)
                lanes[lane] = None
                t = P.agent_target(a.tag, b)
                if t.is_dir():  # derived build output, rebuildable: keep the disk cap
                    shutil.rmtree(t)
                b = None
            if b is None and todo:
                i = todo.pop(0)
                lanes[lane] = i
                if P.running(a.tag, i):
                    print(f"{time.strftime('%T')} b{i} already running: lane {lane} waits for it", flush=True)
                    continue
                brief = P.render_brief(a.tag, i, cores[lane])  # the current template, this lane's core
                subprocess.run([str(DELEGATE), str(brief), a.model, P.agent_tag(a.tag, i)],
                               env={**os.environ, "DELEGATE_CORES": cores[lane]}, check=True, cwd=P.ROOT)
                print(f"{time.strftime('%T')} lane {lane} (core {cores[lane]}) started b{i}", flush=True)
        time.sleep(30)
    return cmd_status(a)


def cmd_status(a) -> int:
    batches = P.read_plan(a.tag)
    bad = 0
    tot = 0
    for i, codes in enumerate(batches):
        r = "running" if P.running(a.tag, i) else (P.result(a.tag, i) or "not started")
        n = len(P.ported(codes))
        tot += n
        print(f"b{i}: {r:12s} {n}/{len(codes)} ported", flush=True)
        bad += r not in ("done", "partial", "running", "not started")
    print(f"{tot}/{sum(map(len, batches))} ported", flush=True)
    return 3 if bad else 0


def cmd_mark(a) -> int:
    """Record that the ports follow CardScripts HEAD. Refuses while a stale port is left (exit 3)."""
    left = P.stale()
    if left:
        print(f"ALERT port_cards: {len(left)} ports still follow an older script (port_cards.py stale): update them first")
        return 3
    head = P._git("rev-parse", "HEAD").strip()
    date = P._git("log", "-1", "--format=%cs", "HEAD").strip()
    missing = len(P.missing())
    P.SCRIPTS_COMMIT.write_text(f"{head}\n\nThe CardScripts commit ({date}) every port follows (port_cards.py mark). "
                                f"{missing} scripts have no port.\n")
    print(f"SCRIPTS_COMMIT = {head[:8]} ({date}); commit it in the core repo; {missing} scripts without a port",
          flush=True)
    return 0


def cmd_patch(a) -> int:
    """third_party/patches/ygopro-core-rust-cards.patch from the core repo's ygo-cards changes (applied by
    build_rust_core.sh; the core is tsoj's repo pinned as a submodule, so ygo-zero carries its changes as patches)."""
    n, size = P.write_patch()
    print(f"{P.PATCH.relative_to(P.ROOT)}: {n} files, {size // 1024} KiB", flush=True)
    return 0


def cmd_oracle(a) -> int:
    print("oracle", P.oracle(force=a.force), flush=True)
    return 0


def cmd_verify(a) -> int:
    """One compile of all new ports (catches what per-batch checks cannot), then ygo-diff per batch."""
    batches = [P.ported(b) for b in P.read_plan(a.tag)]
    codes = [c for b in batches for c in b]
    if not codes:
        print("ALERT port_cards: no ported files to verify")
        return 3
    P.oracle()
    print(f"verify: build ygo-diff with {len(codes)} ports", flush=True)
    r = subprocess.run(P.cargo(["build", "--release", "-p", "ygo-diff"], codes, "port-verify"), cwd=P.CORE, check=False,
                       capture_output=True, text=True)
    warn = [l for l in r.stderr.splitlines() if l.startswith(("warning", "error")) or "--> ygo-cards/src/cards/" in l]
    if r.returncode:
        print("\n".join(warn[-40:]))
        print(f"ALERT port_cards: the ports do not compile (exit {r.returncode})")
        return 3
    failed = []
    for i, b in enumerate(batches):
        if not b:
            continue
        print(f"verify b{i} ({len(b)} cards): ygo-diff {a.games} games", flush=True)
        r = subprocess.run(P.diff_cmd(b, "port-verify", a.games, a.seed), capture_output=True, text=True, check=False)
        out = r.stdout.strip().splitlines()
        tail = [l for l in out if "games identical" in l or l.startswith("  ")][-1 - len(b):]
        print("\n".join(tail), flush=True)
        if r.returncode or not out or f"{a.games}/{a.games} games identical" not in out[-1]:
            failed.append(i)
            print(f"ALERT port_cards: b{i} differs from the Lua core (exit {r.returncode}): "
                  f"{(out or ['no output'])[-1][:200]}", flush=True)
    print(f"verify: {len(batches) - len(failed)}/{len(batches)} batches identical", flush=True)
    passed = [c for i, b in enumerate(batches) if i not in failed for c in b]
    head = (P.workdir(a.tag) / "head.txt").read_text().split()[0]
    P.record(passed, head)
    print(f"recorded {len(passed)} ports as following CardScripts {head[:8]} in {P.SCRIPTS_COMMIT}", flush=True)
    return 3 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("missing")
    sub.add_parser("stale").add_argument("--since", help="CardScripts commit (default: ygo-cards/SCRIPTS_COMMIT)")
    sub.add_parser("mark")
    sub.add_parser("patch")
    for name in ("plan", "run", "status", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--tag", required=True, help="run name: briefs in data/cache/briefs/<tag>/")
        if name in ("plan", "run"):
            s.add_argument("--lanes", type=int, default=2, help="agents at once")
            s.add_argument("--cores", default="0-1", help="cores the lanes share round robin (a live product run uses 2-3)")
    sub.choices["plan"].add_argument("--lines", type=int, default=1000, help="Lua lines per batch")
    sub.choices["plan"].add_argument("--stale", action="store_true", help="also update stale ports (port_cards.py stale)")
    sub.choices["plan"].add_argument("--no-missing", action="store_true", help="only the stale ports")
    sub.choices["run"].add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    sub.choices["verify"].add_argument("--games", type=int, default=300)
    sub.choices["verify"].add_argument("--seed", type=int, default=7)
    sub.add_parser("oracle").add_argument("--force", action="store_true")
    a = ap.parse_args()
    return {"missing": cmd_missing, "stale": cmd_stale, "mark": cmd_mark, "patch": cmd_patch, "plan": cmd_plan, "run": cmd_run, "status": cmd_status, "oracle": cmd_oracle,
            "verify": cmd_verify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
