"""Port card scripts from Lua (CardScripts) to the Rust core (ygopro-core-rust/ygo-cards), regenerable in one command.

A card with a Lua script but no Rust port is effect-less in the Rust core: settable, never activatable, and every
belief world of a game that shows it is refused as `no_script` (NOTEBOOK 2026-11-23). New prerelease cards appear
upstream every few weeks, so porting is a repeatable pipeline, not a one-off (user 2026-11-23: "make this as a tool
that can be recreated/regenerated very easily, think about reusability and organization"):

    cards_fresh.py --update            new Lua scripts and card data from ProjectIgnis
    port_cards.py missing              which scripts have no port (prerelease and official)
    port_cards.py plan --tag T         batches of ~1000 Lua lines + one agent brief each (docs/briefs/port-cards/)
    port_cards.py run --tag T          DeepSeek agents translate + diff-test each batch, N lanes, resumable
    port_cards.py status --tag T       ported files, each batch's RESULT
    port_cards.py verify --tag T       one compile of every new port + ygo-diff per batch (exit 3 on a mismatch)
    an internal launcher           FULL core on vast (the full crate does not fit the laptop's memory)

The differential tester (ygo-diff, part of the core repo) plays random duels on the C++ Lua core (the "oracle") and on
the Rust core and compares every message; `oracle()` builds the oracle from the pristine ygopro-core commit (our working
tree's local patches clash with the oracle's patch) plus a root with the card data both engines read.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TP = ROOT / "third_party"
CORE = (TP / "ygopro-core-rust").resolve()  # a separate repo, shared with the main checkout
CARDS = CORE / "ygo-cards/src/cards"
SCRIPTS = (TP / "CardScripts").resolve()
CDB = (TP / "BabelCDB").resolve()
LUA_CORE = (TP / "ygopro-core").resolve()
ORACLE = CORE / "target/oracle/libocgcore.so"
DIFFROOT = ROOT / "data/cache/port/diffroot"  # external/{CardScripts,BabelCDB} for ygo-diff
BRIEFS = ROOT / "data/cache/briefs"
TEMPLATE = ROOT / "docs/reference/port-cards/brief.md"
SEEN = ROOT / "data/cache/port/seen_codes.ydk"  # optional: codes the bot met in online games, ported first
DIRS = ("official", "pre-release")  # script dirs we port; pre-errata/goat are alternates of official cards
VENV = ROOT / ".venv/bin"
CARGO = Path.home() / ".cargo/bin/cargo"
# The CardScripts commit the ports follow (first word of the file). A port of a script changed upstream since then is
# stale: it plays the old version of the card (NOTEBOOK 2026-11-23 12:55).
SCRIPTS_COMMIT = CORE / "ygo-cards/SCRIPTS_COMMIT"


@dataclass(frozen=True)
class Card:
    code: int
    dir: str
    lines: int
    name: str
    seen: bool  # played in a human room: port first
    kind: str = "new"  # "new": no port yet; "update": the port follows an older version of the script


def card_names() -> dict[int, str]:
    names: dict[int, str] = {}
    for f in sorted(CDB.glob("*.cdb")):
        with sqlite3.connect(f) as db:
            for code, name in db.execute("select id, name from texts"):
                names.setdefault(code, name)
    return names


def seen_codes() -> set[int]:
    if not SEEN.exists():
        return set()
    return {int(x) for x in SEEN.read_text().split() if x.isdigit()}


def missing() -> list[Card]:
    """Every c<code>.lua in DIRS without CARDS/c<code>.rs, room-seen first, then by code."""
    names, seen = card_names(), seen_codes()
    out = []
    for d in DIRS:
        for f in sorted((SCRIPTS / d).glob("c*.lua")):
            if not f.stem[1:].isdigit() or (CARDS / f"{f.stem}.rs").exists():
                continue
            code = int(f.stem[1:])
            out.append(Card(code, d, len(f.read_text(errors="replace").splitlines()), names.get(code, "?"), code in seen))
    out.sort(key=lambda c: (not c.seen, c.code))
    return out


def _git(*args: str, timeout: int = 300) -> str:
    return subprocess.run(["git", "-C", str(SCRIPTS), *args], check=True, capture_output=True, text=True,
                          timeout=timeout).stdout


def scripts_commit() -> str:
    """The commit every port follows unless `card_commits()` names a newer one for it."""
    return SCRIPTS_COMMIT.read_text().split()[0]


CARD_LINE = re.compile(r"^card (\d+) ([0-9a-f]{40})$")


def card_commits() -> dict[int, str]:
    """`card <code> <commit>` lines of SCRIPTS_COMMIT: ports translated (and verified) from a newer script."""
    out = {}
    for line in SCRIPTS_COMMIT.read_text().splitlines():
        m = CARD_LINE.match(line)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def record(codes: list[int], commit: str) -> None:
    """These ports now follow `commit` (after `verify` passed)."""
    known = card_commits()
    known.update({c: commit for c in codes})
    head = [line for line in SCRIPTS_COMMIT.read_text().splitlines() if not CARD_LINE.match(line)]
    while head and not head[-1]:
        head.pop()
    SCRIPTS_COMMIT.write_text("\n".join(head + [""] + [f"card {c} {k}" for c, k in sorted(known.items())]) + "\n")


def head_commit() -> str:
    return _git("rev-parse", "HEAD").strip()


def ensure_history(commit: str) -> None:
    """CardScripts is a shallow clone (cards_fresh.py): deepen it until `commit` is there (objects only, the checkout
    does not change)."""
    for _ in range(20):
        if subprocess.run(["git", "-C", str(SCRIPTS), "cat-file", "-e", f"{commit}^{{commit}}"],
                          capture_output=True, check=False).returncode == 0:
            return
        _git("fetch", "-q", "--deepen=200", "origin")
    raise RuntimeError(f"CardScripts commit {commit} not found upstream: fix {SCRIPTS_COMMIT}")


def in_flight() -> set[int]:
    """Codes planned in a run that translates the current CardScripts HEAD (data/cache/briefs/*/head.txt): their ports
    follow HEAD once that run's verify records them."""
    head = head_commit()
    out: set[int] = set()
    for h in BRIEFS.glob("*/head.txt"):
        if h.read_text().split()[:1] == [head]:
            out |= {c for b in read_plan(h.parent.name) for c in b}
    return out


def script_diff(base: str, c: Card) -> str:
    return _git("diff", card_commits().get(c.code, base), "HEAD", "--", f"{c.dir}/c{c.code}.lua")


def stale(base: str | None = None) -> list[Card]:
    """Ported scripts in DIRS that changed upstream since `base` (default SCRIPTS_COMMIT), room-seen first.
    `lines` = changed Lua lines + 30 (reading the port), for batching."""
    base = base or scripts_commit()
    ensure_history(base)
    names, seen = card_names(), seen_codes()
    own = card_commits()
    flying = in_flight()
    out = []
    for path in _git("diff", "--name-only", base, "HEAD").split():
        d, _, f = path.partition("/")
        stem = f.removesuffix(".lua")
        if d not in DIRS or not stem.startswith("c") or not stem[1:].isdigit() or not (CARDS / f"{stem}.rs").exists():
            continue
        code = int(stem[1:])
        if code in flying:
            continue
        card = Card(code, d, 0, names.get(code, "?"), code in seen, "update")
        n = sum(1 for line in script_diff(own.get(code, base), card).splitlines()
                if line[:1] in "+-" and line[:3] not in ("+++", "---"))
        if n == 0:  # its port follows a newer script that is still current
            continue
        out.append(Card(code, d, n + 30, card.name, card.seen, "update"))
    out.sort(key=lambda c: (not c.seen, c.code))
    return out


def plan(cards: list[Card], lines_per_batch: int = 1000) -> list[list[Card]]:
    """Consecutive batches of about `lines_per_batch` Lua lines (codes of one set/archetype stay together)."""
    batches: list[list[Card]] = []
    cur: list[Card] = []
    n = 0
    for c in cards:
        cur.append(c)
        n += c.lines
        if n >= lines_per_batch:
            batches.append(cur)
            cur, n = [], 0
    if cur:
        batches.append(cur)
    return batches


def workdir(tag: str) -> Path:
    return BRIEFS / tag


def write_plan(tag: str, batches: list[list[Card]], lanes: int) -> list[Path]:
    """plan.tsv + a preview brief per batch in data/cache/briefs/<tag>/. `run` renders each brief again right before
    its agent starts (current template, the lane's real core)."""
    w = workdir(tag)
    w.mkdir(parents=True, exist_ok=True)
    rows = ["batch\tcode\tdir\tlines\tseen\tname\tkind"]
    for i, b in enumerate(batches):
        rows += [f"{i}\t{c.code}\t{c.dir}\t{c.lines}\t{c.seen}\t{c.name}\t{c.kind}" for c in b]
    (w / "plan.tsv").write_text("\n".join(rows) + "\n")
    (w / "head.txt").write_text(head_commit() + "\n")  # the scripts the agents translate; recorded by verify
    updates = [c for b in batches for c in b if c.kind == "update"]
    if updates:  # the Lua diff each update brief points to, fixed at plan time
        base = scripts_commit()
        (w / "base.txt").write_text(base + "\n")
        (w / "diffs").mkdir(exist_ok=True)
        for c in updates:
            (w / "diffs" / f"c{c.code}.diff").write_text(script_diff(base, c))
    return [render_brief(tag, i, str(i % lanes)) for i in range(len(batches))]


def plan_cards(tag: str) -> list[list[Card]]:
    batches: dict[int, list[Card]] = {}
    for line in (workdir(tag) / "plan.tsv").read_text().splitlines()[1:]:
        b, code, d, lines, seen, name, *kind = line.split("\t")
        batches.setdefault(int(b), []).append(Card(int(code), d, int(lines), name, seen == "True", *kind))
    return [batches[i] for i in sorted(batches)]


def render_brief(tag: str, i: int, cpu: str) -> Path:
    """data/cache/briefs/<tag>/b<i>.md from the template in git, pinned to `cpu`."""
    w = workdir(tag)
    b = plan_cards(tag)[i]
    def line(c: Card) -> str:
        room = " — played in human rooms" if c.seen else ""
        if c.kind == "update":
            return (f"- {c.code} {c.name} — UPDATE the existing port c{c.code}.rs to CardScripts/{c.dir}/c{c.code}.lua "
                    f"(Lua diff since the port: {w / 'diffs' / f'c{c.code}.diff'}){room}")
        return f"- {c.code} {c.name} (CardScripts/{c.dir}/c{c.code}.lua, {c.lines} lines){room}"
    cards = "\n".join(line(c) for c in b)
    subs = {"N": str(i), "K": str(len(b)), "CARDS": cards, "CODES": " ".join(str(c.code) for c in b),
            "CPU": cpu, "CORE": str(CORE), "SCRIPTS": str(SCRIPTS), "LUA_CORE": str(LUA_CORE),
            "DIFFROOT": str(DIFFROOT), "STEER": str(w / f"b{i}.steer"), "TP": str(TP), "WORKDIR": str(w), "AGENT": agent_tag(tag, i)}
    text = re.sub(r"__([A-Z_]+)__", lambda m: subs[m.group(1)], TEMPLATE.read_text())
    p = w / f"b{i}.md"
    p.write_text(text)
    return p


def lane_cores(cores: str, lanes: int) -> list[str]:
    """Lane k runs on one core of `cores` ("0-1"), round robin: 4 lanes on 2 cores share them two by two."""
    cs = [str(c) for part in cores.split(",") for c in
          range(int(part.partition("-")[0]), int(part.partition("-")[2] or part.partition("-")[0]) + 1)]
    return [cs[k % len(cs)] for k in range(lanes)]


def read_plan(tag: str) -> list[list[int]]:
    return [[c.code for c in b] for b in plan_cards(tag)]


def agent_tag(tag: str, i: int) -> str:
    return f"{tag}-b{i}"


def result(tag: str, i: int) -> str | None:
    """The batch agent's RESULT status (done/partial) once it ended, else None."""
    log = BRIEFS / f"{agent_tag(tag, i)}.log"
    if not log.exists():
        return None
    text = log.read_text(errors="replace")
    if "## RESULT" not in text:
        return None
    block = text.rsplit("## RESULT", 1)[1]
    m = re.findall(r"status:\s*([a-z]+)", block)
    if m:
        return m[0]
    # Agents sometimes drop the status line (port-b6): infer it from the DONE/SKIPPED lines.
    if not re.search(r"^DONE:\s*\d", block, re.M):
        return "none"
    return "partial" if re.search(r"^SKIPPED:\s*\d", block, re.M) else "done"


def running(tag: str, i: int) -> bool:
    pid = BRIEFS / f"{agent_tag(tag, i)}.pid"
    if not pid.exists():
        return False
    try:
        os.kill(int(pid.read_text()), 0)
        return True
    except (ProcessLookupError, ValueError):
        return False


def agent_target(tag: str, i: int) -> Path:
    """The batch agent's cargo target dir (~330 MB): unique per run and batch, deleted when the batch ends."""
    return CORE / "target" / agent_tag(tag, i)


def ported(codes: list[int]) -> list[int]:
    return [c for c in codes if (CARDS / f"c{c}.rs").exists()]


def oracle(force: bool = False) -> Path:
    """Build target/oracle/libocgcore.so from the pristine ygopro-core commit (+ the core repo's oracle patch) and the
    ygo-diff root. ~2 min on 2 cores; skipped when the library exists."""
    DIFFROOT.joinpath("external").mkdir(parents=True, exist_ok=True)
    for name, src in (("CardScripts", SCRIPTS), ("BabelCDB", CDB)):
        link = DIFFROOT / "external" / name
        if not link.is_symlink():
            link.symlink_to(src)
    if ORACLE.exists() and not force:
        return ORACLE
    t = ORACLE.parent
    src = t / "src"
    if src.exists():
        shutil.rmtree(src)
    (src / "lua/src").mkdir(parents=True)
    for repo, dest in ((LUA_CORE, src), (LUA_CORE / "lua/src", src / "lua/src")):
        arch = subprocess.run(["git", "-C", str(repo), "archive", "HEAD"], check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=arch, check=True)
    subprocess.run(["patch", "-p1", "--quiet", "-i", str(CORE / "oracle/ocgcore.patch")], cwd=src, check=True)
    for f in ("ocgext.h", "ocgext.cpp"):
        shutil.copy(CORE / "oracle" / f, src / f)
    env = dict(os.environ, PATH=f"{VENV}:{os.environ['PATH']}")
    if not (t / "build/build.ninja").exists():
        subprocess.run([str(VENV / "meson"), "setup", "build", "src", "--buildtype=release",
                        "-Ddefault_library=shared", "-Db_ndebug=if-release"], cwd=t, env=env, check=True,
                       stdout=subprocess.DEVNULL)
    subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=4G", "taskset", "-c", "0-1",
                    str(VENV / "ninja"), "-j2", "-C", "build"], cwd=t, env=env, check=True)
    shutil.copy(t / "build/libocgcore.so", t / "libocgcore.so.new")
    os.replace(t / "libocgcore.so.new", ORACLE)
    return ORACLE


def ncpus(cpus: str) -> int:
    """Cores in a taskset list ("0-1,3" -> 3)."""
    n = 0
    for part in cpus.split(","):
        a, _, b = part.partition("-")
        n += int(b or a) - int(a) + 1
    return n


PATCH = ROOT / "third_party/patches/ygopro-core-rust-cards.patch"


def write_patch(path: Path = PATCH) -> tuple[int, int]:
    """Every change under CORE/ygo-cards against the pinned submodule commit (new ports, updated ports, library,
    SCRIPTS_COMMIT) as one patch that build_rust_core.sh applies. A temporary git index takes the new files, so the
    core repo's own index is untouched. Returns (files, bytes)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        idx = Path(tmp) / "index"
        real = subprocess.run(["git", "-C", str(CORE), "rev-parse", "--git-path", "index"], check=True,
                              capture_output=True, text=True).stdout.strip()
        shutil.copy(CORE / real if not Path(real).is_absolute() else real, idx)
        env = dict(os.environ, GIT_INDEX_FILE=str(idx))
        subprocess.run(["git", "-C", str(CORE), "add", "-N", "ygo-cards"], env=env, check=True)
        diff = subprocess.run(["git", "-C", str(CORE), "diff", "--binary", "HEAD", "--", "ygo-cards"], env=env,
                              check=True, capture_output=True).stdout
        files = subprocess.run(["git", "-C", str(CORE), "diff", "--name-only", "HEAD", "--", "ygo-cards"], env=env,
                               check=True, capture_output=True, text=True).stdout.split()
    if not diff:
        raise RuntimeError("no changes under ygo-cards: nothing to write")
    path.write_bytes(diff)
    return len(files), len(diff)


def cargo(args: list[str], codes: list[int], target: str, cpus: str = "0-1", mem: str = "6G") -> list[str]:
    """A capped cargo command over only `codes` (YGO_CARDS_ONLY: the full crate needs > 9 GB of rustc memory)."""
    return ["env", f"YGO_CARDS_ONLY={' '.join(map(str, codes))}", f"CARGO_TARGET_DIR={CORE / 'target' / target}",
            f"CARGO_BUILD_JOBS={ncpus(cpus)}", "flock", str(BRIEFS / "build.lock"),
            "systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
            "taskset", "-c", cpus, str(CARGO), *args]


def diff_cmd(codes: list[int], target: str, games: int, seed: int, cpus: str = "0-1") -> list[str]:
    return ["env", f"YGO_ROOT={DIFFROOT}", f"YGO_CORE_LIB={ORACLE}", "timeout", "900", "taskset", "-c", cpus,
            str(CORE / "target" / target / "release/ygo-diff"), "--cards", ",".join(map(str, codes)),
            "--scripted", "0.5", "--games", str(games), "--seed", str(seed)]
