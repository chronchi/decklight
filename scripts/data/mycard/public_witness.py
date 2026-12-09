#!/usr/bin/env python3
"""Bounded ADR 0013 conditional-public state/timing witness (test-only).

    bash scripts/dev/disk_budget.sh                       # before every build or data capture
    timeout 600 uv run python -u scripts/data/mycard/public_witness.py build
    timeout 120 uv run python -u scripts/data/mycard/public_witness.py run
    timeout 120 uv run python -u scripts/data/mycard/public_witness.py later
    timeout 120 uv run python -u scripts/data/mycard/public_witness.py later-edo
    timeout 120 uv run python -u scripts/data/mycard/public_witness.py nebula

`build` verifies the immutable pins, compiles one separate witness build from the unpatched
MyCard source plus `scripts/data/mycard/patches/mycard-core-public-witness.patch`, and checks that
the only added dynamic symbols are the `public_witness_*` test symbols. `run` executes the named
smoke (no corpus scan), writes `data/cache/briefs/adr13-public-witness/evidence.json` and
`summary.txt`, and exits non-zero on the first failed check. `later` runs the narrow
later-legal-action fixture (one D1 query on the writer, the D2 activate list in fresh oracle,
witness-off and witness-on duels), writes `data/cache/briefs/adr13-public-later-action/` and
leaves the earlier pinned outputs untouched; exit 3 means an unavailable activation window
(inconclusive, never a pass). `later-edo` adds the matched EDOPro arm of the same fixture (same
scripts, hand, D1 query target and semantic starter response, plus a fresh EDOPro no-D1-query
control), re-runs the MyCard controls against the stored later-action evidence, and writes only
`data/cache/briefs/adr13-public-later-action-edo/`; exit 3 is a classified inconclusive result.
`nebula` runs the real-card MyCard-only boundary fixture on the pinned 2026-08-15 bundle's Nebula
Dragon script (blob `68a4f6db…`) at its activation chain response, writes only
`data/cache/briefs/adr13-public-nebula/`, and leaves every earlier pinned output untouched; exit 3
is an explicit inconclusive result for a fixture that did not establish the measured row.

This is not a release patch, driver or predictor; it changes no release/metadata patch, app,
projection or cohort, and it does not fork from the Python callback path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests import witness as W  # noqa: E402

MC = ROOT / "data/cache/mycard/src"
BUILD_FLAGS = "-O2"
EVIDENCE = ROOT / "data/cache/briefs/adr13-public-witness"
LATER_EVIDENCE = ROOT / "data/cache/briefs/adr13-public-later-action"
LATER_EDO_EVIDENCE = ROOT / "data/cache/briefs/adr13-public-later-action-edo"
NEBULA_EVIDENCE = ROOT / "data/cache/briefs/adr13-public-nebula"
SMOKE = "public-witness-smoke"
LATER_SMOKE = "public-witness-later-action"
LATER_EDO_SMOKE = "public-witness-later-action-edo"
NEBULA_SMOKE = "public-witness-nebula"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def disk_budget() -> dict:
    p = subprocess.run(["bash", "scripts/dev/disk_budget.sh"], cwd=ROOT, capture_output=True, text=True)
    text = (p.stdout + p.stderr).strip()
    if p.returncode != 0:
        raise SystemExit(f"ALERT public-witness: disk budget refused the step:\n{text}")
    return {"command": "bash scripts/dev/disk_budget.sh", "returncode": p.returncode, "output": text}


def cxx_version() -> str:
    try:
        return subprocess.run(["g++", "--version"], capture_output=True, text=True,
                              check=True).stdout.splitlines()[0]
    except Exception:
        return "unknown"


def dyn_symbols(path: Path) -> set[str]:
    p = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True, check=True)
    return {line.split()[-1] for line in p.stdout.splitlines() if line.strip()}


def run(cmd, *, cwd: Path, timeout: int | None = None) -> None:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise SystemExit(f"ALERT public-witness: {' '.join(map(str, cmd))} failed\n{p.stdout}\n{p.stderr}")


def build(force: bool = False) -> dict:
    pins = W.verify_pins()
    patch_sha = sha256(W.WITNESS_PATCH)
    out = W.witness_build_dir(patch_sha)
    core = out / "libocgcore.so"
    native = out / "libwitness_native.so"
    prov_path = out / "provenance.json"
    cxx = cxx_version()

    if core.exists() and native.exists() and not force:
        added = dyn_symbols(core) - dyn_symbols(W.ORACLE)
        if added != set(W.WITNESS_SYMBOLS):
            raise SystemExit(f"ALERT public-witness: existing witness build adds {sorted(added)}")
        doc = {
            "target": "public-witness", "source_rev": W.SOURCE_REV,
            "oracle_sha256": W.ORACLE_SHA256, "patch": str(W.WITNESS_PATCH.relative_to(ROOT)),
            "patch_sha256": patch_sha, "cxx_flags": BUILD_FLAGS, "cxx": cxx,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(core.stat().st_mtime)),
            "files": {"libocgcore.so": sha256(core), "libwitness_native.so": sha256(native)},
            "symbols_added": sorted(added), "reused": True,
            "native_source": {"path": "scripts/data/mycard/witness_native.cpp",
                              "sha256": sha256(ROOT / "scripts/data/mycard/witness_native.cpp")},
        }
        out.mkdir(parents=True, exist_ok=True)
        prov_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        return {"out": str(out.relative_to(ROOT)), "provenance": doc,
                "disk": disk_budget(), "reused": True}

    disk = disk_budget()
    if out.exists():
        shutil.rmtree(out)
    (out / "core").mkdir(parents=True)
    for p in MC.joinpath("core").glob("*.[ch]pp"):
        shutil.copy2(p, out / "core" / p.name)
    for p in MC.joinpath("core").glob("*.h"):
        shutil.copy2(p, out / "core" / p.name)
    p = subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1"], cwd=out / "core",
                       input=W.WITNESS_PATCH.read_text(), capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"ALERT public-witness: witness patch did not apply\n{p.stdout}\n{p.stderr}")
    if "public_witness::evaluate(this)" not in (out / "core/card.cpp").read_text():
        raise SystemExit("ALERT public-witness: insertion point is missing")

    cmds = []
    for f in sorted((MC / "lua-5.4.7/src").glob("*.c")):
        if f.stem in ("lua", "luac"):
            continue
        cmds.append(f"g++ -O2 -x c++ -fPIC -std=c++17 -DLUA_USE_LINUX -c {f} -o lua_{f.stem}.o")
    for f in sorted((out / "core").glob("*.cpp")):
        cmds.append(f"g++ -O2 -fPIC -std=c++17 -I{MC / 'lua-5.4.7/src'} -c {f} -o core_{f.stem}.o")
    (out / "cmds.txt").write_text("\n".join(cmds) + "\n")
    p = subprocess.run(["xargs", "-P4", "-I{}", "sh", "-c", "{}"], cwd=out, input="\n".join(cmds) + "\n",
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"ALERT public-witness: compilation failed\n{p.stdout}\n{p.stderr}")
    objs = sorted(p.name for p in out.glob("*.o"))
    if not objs:
        raise SystemExit("ALERT public-witness: compilation produced no objects")
    run(["g++", "-shared", "-O2", "-o", "libocgcore.so", *objs], cwd=out)
    for o in out.glob("*.o"):
        o.unlink()
    run(["g++", "-O2", "-fPIC", "-std=c++17", "-shared", f"-I{out / 'core'}",
         str(ROOT / "scripts/data/mycard/witness_native.cpp"), "-o", "libwitness_native.so"], cwd=out)

    added = dyn_symbols(core) - dyn_symbols(W.ORACLE)
    if added != set(W.WITNESS_SYMBOLS):
        raise SystemExit(f"ALERT public-witness: witness build adds {sorted(added)}, "
                         f"expected {sorted(W.WITNESS_SYMBOLS)}")
    for forbidden in ("query_select_info", "get_message_with_meta_v1"):
        if forbidden in dyn_symbols(core):
            raise SystemExit(f"ALERT public-witness: release symbol {forbidden} leaked into the witness build")
    doc = {
        "target": "public-witness", "source_rev": W.SOURCE_REV,
        "oracle_sha256": W.ORACLE_SHA256, "patch": str(W.WITNESS_PATCH.relative_to(ROOT)),
        "patch_sha256": patch_sha, "cxx_flags": BUILD_FLAGS, "cxx": cxx,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {"libocgcore.so": sha256(core), "libwitness_native.so": sha256(native)},
        "symbols_added": sorted(added), "reused": False,
        "native_source": {"path": "scripts/data/mycard/witness_native.cpp",
                          "sha256": sha256(ROOT / "scripts/data/mycard/witness_native.cpp")},
    }
    prov_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return {"out": str(out.relative_to(ROOT)), "provenance": doc, "disk": disk, "pins": pins,
            "reused": False}


def run_smoke() -> dict:
    pins = W.verify_pins()
    disk = disk_budget()
    patch_sha = sha256(W.WITNESS_PATCH)
    out = W.witness_build_dir(patch_sha)
    if not (out / "libocgcore.so").exists():
        raise SystemExit("ALERT public-witness: run `build` first")
    started = time.time()
    result = W.run_cases(out)
    result["smoke"] = SMOKE
    result["pins"] = pins
    result["build"] = json.loads((out / "provenance.json").read_text())
    result["disk"] = disk
    result["seconds"] = round(time.time() - started, 3)
    result["scope"] = {
        "shadow": "implemented at card::get_infos after QUERY_STATUS, before QUERY_LSCALE",
        "old_abi": "oracle vs witness-off compared on every fixture",
        "edo": "matched-script reference on the prebuilt pinned EDOPro core",
        "isolation": "fresh in-process duel replay only; no fork/process isolation claimed",
        "fork": "not implemented: native one-thread callback/process requirements not demonstrated",
        "throughput": "not measured (out of scope for this witness)",
        "release": "NO release contract; the public gate stays open",
    }
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / "evidence.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    lines = []
    for c in result["checks"]:
        lines.append(f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}")
    lines.append("")
    lines.append(f"{'PASS' if result['ok'] else 'FAIL'}  {SMOKE}: "
                 f"{result['numbers']['checks']} checks, {result['numbers']['failed']} failed")
    (EVIDENCE / "summary.txt").write_text("\n".join(lines) + "\n")
    return result


def run_later() -> dict:
    """The narrow later-legal-action fixture; it never touches the pinned earlier outputs."""
    pins = W.verify_pins()
    disk = disk_budget()
    patch_sha = sha256(W.WITNESS_PATCH)
    out = W.witness_build_dir(patch_sha)
    if not (out / "libocgcore.so").exists():
        raise SystemExit("ALERT public-witness: run `build` first")
    started = time.time()
    result = W.run_later_action(out)
    result["smoke"] = LATER_SMOKE
    result["pins"] = pins
    result["build"] = json.loads((out / "provenance.json").read_text())
    result["disk"] = disk
    result["seconds"] = round(time.time() - started, 3)
    result["scope"] = {
        "fixture": "one documented D1 query on the writer, one D2 idle command's activate list",
        "arms": "fresh oracle, witness-off and witness-on duels with the same seed and hand",
        "shadow": "one existing test query path; no production schedule or process-isolation claim",
        "release": "NO release contract: a changed option rejects this persistent counterfactual as an "
                   "observation source for the authority, and the release purity gate stays open",
        "frequency": "no corpus, frequency or training claim",
        "edo": "not used: the matched EDOPro cross-engine gate is separate",
    }
    result["preserved_artifacts"] = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in (EVIDENCE / "evidence.json", EVIDENCE / "summary.txt", EVIDENCE / "report.md")
        if p.exists()
    }
    LATER_EVIDENCE.mkdir(parents=True, exist_ok=True)
    (LATER_EVIDENCE / "evidence.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    lines = [f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}" for c in result["checks"]]
    lines.append("")
    lines.append(f"{result['status'].upper()}  {LATER_SMOKE}: "
                 f"{result['numbers']['checks']} checks, {result['numbers']['failed']} failed")
    (LATER_EVIDENCE / "summary.txt").write_text("\n".join(lines) + "\n")
    return result


def run_later_edo() -> dict:
    """The matched EDOPro arm of the later-action fixture; earlier evidence is never written."""
    pins = W.verify_pins()
    disk = disk_budget()
    patch_sha = sha256(W.WITNESS_PATCH)
    out = W.witness_build_dir(patch_sha)
    if not (out / "libocgcore.so").exists():
        raise SystemExit("ALERT public-witness: run `build` first")
    preserved = {str(p.relative_to(ROOT)): sha256(p)
                 for p in (EVIDENCE / "evidence.json", EVIDENCE / "summary.txt", EVIDENCE / "report.md",
                           LATER_EVIDENCE / "evidence.json", LATER_EVIDENCE / "summary.txt")
                 if p.exists()}
    started = time.time()
    result = W.run_later_action_edo(out)
    result["smoke"] = LATER_EDO_SMOKE
    result["pins"] = pins
    result["build"] = json.loads((out / "provenance.json").read_text())
    result["disk"] = disk
    result["seconds"] = round(time.time() - started, 3)
    result["scope"] = {
        "fixture": "the existing later-action fixture with its matched-script EDOPro arm",
        "arms": "fresh oracle, witness-off, witness-on, EDOPro and EDOPro no-D1-query controls",
        "compare": "normalized option identity, starter index, writer row and public/probe bits",
        "diagnostics": "EDOPro native QUERY_IS_PUBLIC echo, Lua log deltas, script-set presence",
        "release": "NO release contract; a changed option rejects the persistent shadow as an "
                   "authority-matched source, but no production schedule or projection is claimed",
        "frequency": "no corpus, frequency, throughput or training claim",
    }
    result["preserved_artifacts"] = preserved
    after = {rel: sha256(ROOT / rel) for rel in preserved if (ROOT / rel).exists()}
    result["preserved_artifacts_after"] = after
    if after != preserved:
        raise SystemExit("ALERT public-witness: earlier evidence changed during the run")
    LATER_EDO_EVIDENCE.mkdir(parents=True, exist_ok=True)
    (LATER_EDO_EVIDENCE / "evidence.json").write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n")
    lines = [f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}" for c in result["checks"]]
    lines.append("")
    lines.append(f"{result['status'].upper()}  {LATER_EDO_SMOKE}: "
                 f"{result['numbers']['checks']} checks, {result['numbers']['failed']} failed")
    (LATER_EDO_EVIDENCE / "summary.txt").write_text("\n".join(lines) + "\n")
    return result


def run_nebula() -> dict:
    """The real-card MyCard-only Nebula Dragon boundary fixture; earlier evidence is untouched."""
    pins = W.verify_pins()
    bundle = W.bundle_pins()
    disk = disk_budget()
    patch_sha = sha256(W.WITNESS_PATCH)
    out = W.witness_build_dir(patch_sha)
    if not (out / "libocgcore.so").exists():
        raise SystemExit("ALERT public-witness: run `build` first")
    preserved = {str(p.relative_to(ROOT)): sha256(p)
                 for p in (EVIDENCE / "evidence.json", EVIDENCE / "summary.txt", EVIDENCE / "report.md",
                           LATER_EVIDENCE / "evidence.json", LATER_EVIDENCE / "summary.txt",
                           LATER_EDO_EVIDENCE / "evidence.json", LATER_EDO_EVIDENCE / "summary.txt")
                 if p.exists()}
    started = time.time()
    result = W.run_nebula_boundary(out)
    result["smoke"] = NEBULA_SMOKE
    result["pins"] = pins
    result["bundle_pins"] = bundle
    result["build"] = json.loads((out / "provenance.json").read_text())
    result["disk"] = disk
    result["seconds"] = round(time.time() - started, 3)
    result["scope"] = {
        "fixture": "Nebula Dragon (51786039) on the pinned 2026-08-15 bundle's "
                   "c51786039.lua blob 68a4f6db…, at its first activation chain response",
        "arms": "fresh ordinary oracle, disabled witness and enabled witness duels with the same "
                "seed, hand, opponent hand, queries and responses",
        "selection": "one other level-8 Dragon in hand (Blue-Eyes White Dragon), selected by the "
                     "card's own target procedure; the opponent holds Maxx \"C\" so SELECT_CHAIN is real",
        "scripts": "the measured card scripts are served from bundle/blobs and git-hash verified; "
                   "constant.lua/utility.lua are the existing harness support scripts",
        "measurement": "the selected hand row's stored position and the enabled EFFECT_PUBLIC branch "
                       "on that row; the handler row is recorded as the contrast row",
        "continuation": "the same -1 chain response in every arm, then the next idle command",
        "respect_play": "complementary materialized-path control: the pinned c8951260.lua trap is "
                        "set, genuinely activated, resolves, and its turn-player hand row is queried "
                        "at the next idle",
        "edo": "not used: the pinned EDOPro script has a different operation and no equivalent "
               "public registration, so this makes no cross-engine claim",
        "release": "NO release contract and NO projection: one MyCard registration, no corpus, "
                   "frequency or training claim, no gate change",
    }
    result["preserved_artifacts"] = preserved
    after = {rel: sha256(ROOT / rel) for rel in preserved if (ROOT / rel).exists()}
    result["preserved_artifacts_after"] = after
    if after != preserved:
        raise SystemExit("ALERT public-witness: earlier evidence changed during the run")
    NEBULA_EVIDENCE.mkdir(parents=True, exist_ok=True)
    (NEBULA_EVIDENCE / "evidence.json").write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n")
    lines = [f"{'PASS' if c['pass'] else 'FAIL'}  {c['name']}" for c in result["checks"]]
    lines.append("")
    lines.append(f"{result['status'].upper()}  {NEBULA_SMOKE}: "
                 f"{result['numbers']['checks']} checks, {result['numbers']['failed']} failed")
    if result.get("outcome"):
        lines.append(f"OUTCOME  {result['outcome']}")
    respect = result.get("respect_play") or {}
    if respect:
        lines.append(f"RESPECT_PLAY  {respect.get('status', '?').upper()}  "
                     f"{respect.get('outcome') or ''}".rstrip())
    (NEBULA_EVIDENCE / "summary.txt").write_text("\n".join(lines) + "\n")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--force", action="store_true")
    sub.add_parser("run")
    sub.add_parser("later")
    sub.add_parser("later-edo")
    sub.add_parser("nebula")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        doc = build(force=args.force)
        print(json.dumps(doc, indent=1, sort_keys=True))
        return 0
    if args.cmd in ("later", "later-edo", "nebula"):
        res = {"later": run_later, "later-edo": run_later_edo, "nebula": run_nebula}[args.cmd]()
        smoke = {"later": LATER_SMOKE, "later-edo": LATER_EDO_SMOKE,
                 "nebula": NEBULA_SMOKE}[args.cmd]
        for c in res["checks"]:
            print(f"{'PASS' if c['pass'] else 'FAIL'} {c['name']}")
        print(f"\n{res['status'].upper()} {smoke}: "
              f"{res['numbers']['checks']} checks, {res['numbers']['failed']} failed")
        if res["status"] == "inconclusive":
            print("INCONCLUSIVE", json.dumps(res.get("inconclusive"), sort_keys=True))
            for issue in res["issues"]:
                print("ALERT", issue)
            return 3
        if not res["ok"]:
            for issue in res["issues"]:
                print("ALERT", issue)
            return 2
        return 0
    res = run_smoke()
    for c in res["checks"]:
        print(f"{'PASS' if c['pass'] else 'FAIL'} {c['name']}")
    print(f"\n{'PASS' if res['ok'] else 'FAIL'} {SMOKE}: "
          f"{res['numbers']['checks']} checks, {res['numbers']['failed']} failed")
    if not res["ok"]:
        for issue in res["issues"]:
            print("ALERT", issue)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
