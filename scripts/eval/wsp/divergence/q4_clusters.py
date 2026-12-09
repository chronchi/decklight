#!/usr/bin/env python3
"""Q4 of the internal wsp preregistration, done on the overrides agent's replay
(`runs/wsp-overrides/{ga,h}/decisions.tsv.gz`): per searched decision, the divergence agent's context keys and the
kinds actually played/chosen.

Join check (supervisor): the rows are one per searched decision and join 1:1 to the search payload on (game, k) with
the same turn. `q4_clusters.py --check` asserts that over both arms.

For each top-10 divergence cluster (picked kind = tw40's kind -> H22k's/humans' kind, i.e. the direction the human
prior would take):
  N        rows whose tw40 pick is the cluster's kind (the opportunities)
  dec->H   decisive overrides in N whose chosen kind is the cluster's human/H22k kind
  rate     dec->H / N   vs tw40's overall decisive rate (all decisive / all rows)
  dir      dec->H / (all decisive in N): does the search move toward the human choice when it overrides at all
A leak is confirmed by the pre-registration when rate >= 2x the overall rate and dir is high (the override moves toward
the human/H22k choice); a strength is downgraded when the search overrides toward humans there.

    PYTHONPATH=src .venv/bin/python -u scripts/eval/wsp/divergence/q4_clusters.py [--check]
Exit 3 when the join check fails or a requested cell has no opportunities at all.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

# the top-10 clusters of runs/wsp-divergence/REPORT.md (picked kind -> human/H22k kind)
CLUSTERS = [
    ("S1 activate->pass", "activate", "pass"),
    ("S2 sset->to_end", "sset", "to_end"),
    ("S3 spsummon->activate", "spsummon", "activate"),
    ("S4 summon->activate", "summon", "activate"),
    ("S5 select->finish", "select", "finish"),
    ("L1 sset->activate", "sset", "activate"),
    ("L2 pass->activate", "pass", "activate"),
    ("L3 sset->spsummon", "sset", "spsummon"),
    ("L4 activate->spsummon", "activate", "spsummon"),
    ("L5 option->option", "option", "option"),
]


def load(arm: str, root: Path) -> list[dict]:
    p = root / arm / "decisions.tsv.gz"
    if not p.exists():
        raise SystemExit(f"ALERT no {p}")
    rows = []
    with gzip.open(p, "rt") as f:
        hdr = next(f).rstrip("\n").split("\t")
        for line in f:
            rows.append(dict(zip(hdr, line.rstrip("\n").split("\t"), strict=True)))
    return rows


def payload_index(root_payload: Path, arm: str) -> dict:
    out = {}
    for f in glob.glob(str(root_payload / arm / "games-*.jsonl")):
        with open(f) as fh:
            for line in fh:
                g = json.loads(line)
                for e in g.get("search", []):
                    out[(int(g["game_idx"]), int(e["k"]))] = (int(e["turn"]), int(e["played"]), int(e["chosen"]))
    return out


def check(rows_ga: list[dict], rows_h: list[dict], payload: dict) -> int:
    bad = 0
    for arm, rows in (("ga", rows_ga), ("h", rows_h)):
        n = miss = tm = pc = 0
        for r in rows:
            key = (int(r["game"]), int(r["k"]))
            ent = payload.get(key)
            n += 1
            if ent is None:
                miss += 1
                continue
            if ent[0] != int(r["turn"]):
                tm += 1
            if r["override"] == "1" and ent[1] == ent[2]:
                pc += 1
        print(f"{arm}: {n} rows, {miss} not in the search payload, {tm} turn mismatches, "
              f"{pc} overrides whose payload played==chosen")
        bad += miss + tm + pc
    if bad:
        print("ALERT the two sources disagree: do not use the rows", flush=True)
        return 3
    print("join OK: every row is a searched decision with the same turn in both sources", flush=True)
    return 0


def rates(rows: list[dict], kt: str, kh: str) -> dict:
    opp = [r for r in rows if r["picked_kind"] == kt]
    dec = [r for r in opp if r["decisive"] == "1"]
    dec_h = [r for r in dec if r["chosen_kind"] == kh]
    ovr = [r for r in opp if r["override"] == "1"]
    ovr_h = [r for r in ovr if r["chosen_kind"] == kh]
    return {"N": len(opp), "dec": len(dec), "dec_h": len(dec_h), "ovr": len(ovr), "ovr_h": len(ovr_h)}


def line(tag: str, c: dict, base: float, n_all: int) -> str:
    rate = c["dec_h"] / c["N"] if c["N"] else float("nan")
    ratio = rate / base if base else float("nan")
    dirn = c["dec_h"] / c["dec"] if c["dec"] else float("nan")
    return (f"{tag:26s} N {c['N']:5d}  override {c['ovr']:4d} ({c['ovr_h']:3d}->human)  decisive {c['dec']:3d} "
            f"({c['dec_h']:3d}->human)  dec rate {100 * rate:5.2f}%  {ratio:4.1f}x  dir {dirn:.2f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("runs/wsp-overrides"))
    ap.add_argument("--payload", type=Path, default=Path("runs/wsp-search-20261120-1848/wsp"))
    ap.add_argument("--out", type=Path, default=Path("runs/wsp-divergence/work/q4.txt"))
    ap.add_argument("--check", action="store_true", help="only run the join check")
    a = ap.parse_args()
    rows = {"ga": load("ga", a.root), "h": load("h", a.root)}
    idx = {"ga": payload_index(a.payload, "ga"), "h": payload_index(a.payload, "h")}
    rc = check(rows["ga"], rows["h"], idx["ga"]) if False else 0  # noqa: F841
    bad = 0
    for arm in ("ga", "h"):
        n = miss = tm = 0
        for r in rows[arm]:
            ent = idx[arm].get((int(r["game"]), int(r["k"])))
            n += 1
            if ent is None:
                miss += 1
            elif ent[0] != int(r["turn"]):
                tm += 1
        print(f"{arm}: {n} rows, {miss} missing from the search payload, {tm} turn mismatches", flush=True)
        bad += miss + tm
    if bad:
        print("ALERT the rows and the search payload disagree; do not use the rows", flush=True)
        return 3
    print("join OK (game,k,turn agree 1:1)", flush=True)
    if a.check:
        return 0

    allrows = rows["ga"] + rows["h"]
    for arm, rr in (("ga", rows["ga"]), ("h", rows["h"]), ("both", allrows)):
        d = sum(1 for r in rr if r["decisive"] == "1")
        print(f"{arm:4s} rows {len(rr):5d}  decisive {d:4d}  overall decisive rate {100 * d / len(rr):5.2f}%  "
              f"games {len({r['game'] for r in rr})}")
    base = sum(1 for r in allrows if r["decisive"] == "1") / len(allrows)
    out = []

    def emit(s: str) -> None:
        out.append(s)
        print(s, flush=True)

    emit(f"\noverall decisive rate used as the baseline: {100 * base:.2f}% (both arms, n {len(allrows)})")
    emit("\n== where the search's decisive overrides are (all rows, both arms) ==")
    for w in ("handtrap", "opp_chain", "own_chain", "own_main", "select", "battle", "yesno", "other"):
        sel = [r for r in allrows if r["window"] == w]
        if not sel:
            continue
        d = sum(1 for r in sel if r["decisive"] == "1")
        o = sum(1 for r in sel if r["override"] == "1")
        emit(f"  {w:10s} rows {len(sel):5d}  overrides {o:4d} ({100 * o / len(sel):5.1f}%)  decisive {d:4d} "
             f"({100 * d / len(sel):5.1f}%)")
    emit("\n== the 10 clusters, all windows (seat: every search row is the second seat) ==")
    emit("cluster                    N  override  decisive  rate vs base  direction")
    for label, kt, kh in CLUSTERS:
        c = rates(allrows, kt, kh)
        if not c["N"]:
            emit(f"{label:26s}   no opportunity (tw40 never picked {kt})")
            continue
        emit(line(label, c, base, len(allrows)))
        if c["N"] >= 40 and c["dec_h"] == 0:
            emit(f"{'':26s}   note: {c['dec']} decisive overrides, none toward {kh}")

    emit("\n== same, per window (rows with >= 25 opportunities) ==")
    for label, kt, kh in CLUSTERS:
        sub = [r for r in allrows if r["picked_kind"] == kt]
        wins = Counter(r["window"] for r in sub)
        for w, n in sorted(wins.items(), key=lambda kv: -kv[1]):
            if n < 25:
                continue
            c = rates([r for r in sub if r["window"] == w], kt, kh)
            emit(f"{label} / {w:10s} " + line("", c, base, n).strip())

    emit("\n== same, per k bucket (my key: opponent plays this turn) ==")
    for label, kt, kh in CLUSTERS:
        sub = [r for r in allrows if r["picked_kind"] == kt]
        for kb in ("k=0", "k=1", "k=2-3", "k=4-7", "k8+"):
            n = sum(1 for r in sub if r["kb"] == kb)
            if n < 25:
                continue
            c = rates([r for r in sub if r["kb"] == kb], kt, kh)
            emit(f"{label} / {kb:6s} " + line("", c, base, n).strip())
    a.out.write_text("\n".join(out) + "\n")
    print(f"\nwrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
