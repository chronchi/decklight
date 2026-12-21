#!/usr/bin/env python3
"""Stage the private live4 G0 fixture from the original, successful gate run."""

import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUN = "online-g4b-live4-20261211-164331"
CAPTURE_CARD_REV = "66552f6e"  # Card refresh immediately before the live gate.
OUT = ROOT / "data/cache/storage-g0/live4"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_digest(base: Path, suffixes: set[str]) -> str:
    paths = sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.suffix in suffixes and p.is_file()
    )
    if not paths:
        raise ValueError(f"no source files under {base}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(f"{path}\0{sha256(base / path)}\n".encode())
    return digest.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def load_context(run: Path, metadata: dict) -> dict:
    launcher = ROOT / "data/cache/briefs" / f"{RUN}.launcher.log"
    card_revs = re.search(
        r"^card data: BabelCDB ([0-9a-f]{8}), CardScripts ([0-9a-f]{8})$",
        launcher.read_text(), re.M,
    )
    versions = set(re.findall(r"^ocgcore (\d+\.\d+)$", (run / "core.log").read_text(), re.M))
    if card_revs is None or len(versions) != 1:
        raise ValueError("the live4 gate logs lack card revisions or an unambiguous OCGCore version")

    third_party = ROOT / "third_party"
    commits = {}
    for repo, key in [("BabelCDB", "cdb"), ("CardScripts", "scripts"), ("ygopro-core", "core")]:
        entry = git(ROOT, "ls-tree", CAPTURE_CARD_REV, "--", f"third_party/{repo}").split()
        if len(entry) != 4 or entry[:2] != ["160000", "commit"]:
            raise ValueError(f"missing capture gitlink for {repo}")
        commits[key] = entry[2]
        if git(third_party / repo, "rev-parse", "HEAD") != entry[2]:
            raise ValueError(f"{repo} checkout differs from the capture")
        if key != "core" and git(third_party / repo, "status", "--porcelain"):
            raise ValueError(f"{repo} checkout has local changes")
    logged = tuple(commits[key][:8] for key in ("cdb", "scripts"))
    if logged != card_revs.groups():
        raise ValueError(f"card gitlinks differ from live4 launcher revisions ({logged})")

    source_paths = ("cpp/ygoenv", "rust/ygoenv-sys/build.rs", "third_party/edopro-strings.conf", "third_party/patches")
    if git(ROOT, "diff", "--name-only", CAPTURE_CARD_REV, "--", *source_paths):
        raise ValueError("capture engine bridge, core patches or strings have changed")
    return {
        **metadata,
        "ocgcore_version": versions.pop(),
        **{f"{key}_commit": value for key, value in commits.items()},
        "cdb_sha256": tree_digest(third_party / "BabelCDB", {".cdb"}),
        "scripts_sha256": tree_digest(third_party / "CardScripts", {".lua"}),
        "core_sha256": tree_digest(third_party / "ygopro-core", {".c", ".cpp", ".h", ".hpp"}),
        "strings_sha256": sha256(third_party / "edopro-strings.conf"),
    }


def basename(value: str, suffix: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", value) or not value.endswith(suffix):
        raise ValueError(f"invalid capture filename for {suffix}")
    return value


def stage(destination: Path) -> dict:
    run = ROOT / "runs" / RUN
    gate = json.loads((run / "gate/summary.json").read_text())
    main = gate["main"]
    if gate["ok"] is not True or gate["best_of"] != 3 or main["duels"] != 3 or len(main["records"]) != 3:
        raise ValueError("live4 gate output does not identify a successful three-duel fixture")

    source = run / "gate/main/records_a"
    journal = basename(Path(main["journal"]).name, ".journal.jsonl.gz")
    records = []
    metadata = None
    for file in main["records"]:
        basename(file, ".match.json.gz")
        path = source / file
        with gzip.open(path, "rb") as stream:
            record = json.load(stream)
        record_id = record["id"]
        if not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", record_id):
            raise ValueError("invalid live4 record ID")
        provenance = record["journal"]
        if (
            file != f"{record_id}.match.json.gz" or record["kind"] != "seat"
            or provenance["file"] != journal or not record["messages"]
        ):
            raise ValueError("live4 record identity, provenance or messages differ from gate output")
        context = {k: record[k] for k in ("app", "cards", "engine")}
        if any(not context[k] for k in context) or (metadata is not None and context != metadata):
            raise ValueError("missing or inconsistent app/card/engine metadata")
        metadata = context
        copied = destination / file
        shutil.copyfile(path, copied)
        records.append({
            "id": record_id,
            "duel": provenance["duel"],
            "messages": len(record["messages"]),
            "sha256": sha256(copied),
        })
    records.sort(key=lambda pin: pin["duel"])
    if [pin["duel"] for pin in records] != [0, 1, 2] or len({pin["id"] for pin in records}) != 3:
        raise ValueError("expected one unique live4 record for each duel")
    if any((source / f"index.sqlite{s}").exists() for s in ("-wal", "-shm", "-journal")):
        raise ValueError("live4 source index has pending SQLite side files")
    shutil.copyfile(source / "index.sqlite", destination / "index.sqlite")
    shutil.copyfile(source / "journals" / journal, destination / journal)
    return {
        "version": 1,
        "journal": {"file": journal, "sha256": sha256(destination / journal)},
        "records": records,
        "index": {"file": "index.sqlite", "sha256": sha256(destination / "index.sqlite")},
        "context": load_context(run, metadata),
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent, prefix=".live4-") as temp:
        staged = Path(temp) / "live4"
        staged.mkdir(mode=0o700)
        manifest = stage(staged)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if OUT.exists():
            expected = {p.name: sha256(p) for p in staged.iterdir()}
            if {p.name for p in OUT.iterdir()} != expected.keys() or any(
                sha256(OUT / name) != digest for name, digest in expected.items()
            ):
                raise ValueError("existing live4 bundle differs from original inputs or their context")
        else:
            staged.rename(OUT)
    print(f"PROGRESS G0 fixture staged in {OUT.relative_to(ROOT)}")
    for pin in (manifest["journal"], *manifest["records"], manifest["index"]):
        file = pin["file"] if "file" in pin else f"{pin['id']}.match.json.gz"
        print(f"{pin['sha256']}  {file}  {(OUT / file).stat().st_size} B")
    print(f"{sha256(OUT / 'manifest.json')}  manifest.json")
    for key, value in manifest["context"].items():
        if key.endswith("_sha256"):
            print(f"{value}  {key}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"ALERT G0 fixture: {exc}") from exc
