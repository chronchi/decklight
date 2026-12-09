#!/usr/bin/env python3
"""G1 first-milestone and stage checks (the internal preregistration §6), read from the games files.

Runs on the box (through `vast_wsp_search.sh`'s MILESTONE_CHECK / STAGE_CHECK hooks) and on the laptop over a
pulled run. It never writes into a stage directory a proc is still writing to: it reads `games-*.jsonl`, skips a
torn last line, prints one `PROGRESS`-style line per check and appends one line per failure to `<run>/ALERT`.
Exit 3 when a hard check fails (the launcher's relay turns the ALERT lines into the session's monitor).

    python -u scripts/eval/wsp/g1_checks.py --stage ga-unk-either-s1 --dir runs/<name>/wsp/ga-unk-either-s1 --milestone
    python -u scripts/eval/wsp/g1_checks.py --cross runs/<name>/wsp

Checks (prereg §6): accepted worlds per searched decision >= 2; searched/game within 0.6 x A3's 23.1 band
[7, 28] (the S1 trigger searches 60% of the decisions, so A3's 23.1 does not apply unchanged);
override rate neither 0 nor > 0.8; the S1 realised share in [0.55, 0.65]; sec_per_search <= 1.5x E1's 39.9 s
(the either sampler's own world_rate screen was faster; 39.9 is the stricter, MyCard-prior figure); world skip
share reported per arm (the either sampler's whole point is fewer skips: 0.156 vs 0.242 in the $0 screen).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

A3_SEARCHED = 23.1  # A3's searched decisions per game, no S1 trigger (prereg §6)
S1_SEARCHED = (7.0, 28.0)  # G1's arms search at 60% of the trigger's decisions: 0.6 x 23.1 = 13.9; band 0.3-1.2x A3
E1_SEC = 39.9  # E1 guessv's sec per search (prereg §6); G1's arms share the same search
S1_BAND = (0.55, 0.65)  # registered share 0.60 with the tie rule


def load(dir_: Path) -> list[dict]:
    """Every complete game record in dir_/games-*.jsonl (a proc may be mid-write: a bad line is skipped)."""
    recs = []
    for f in sorted(dir_.glob("games-*.jsonl")):
        for line in f.read_text(errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return recs


def s_score(r: dict) -> float:
    w = r["winner"]
    return 1.0 if w == r["s_seat"] else (0.0 if w in (0, 1) else 0.5)


def metrics(recs: list[dict]) -> dict:
    n = len(recs)
    searched = sum(int(r.get("n_searched", 0)) for r in recs)
    s1_skip = sum(int(r.get("n_s1_skipped", 0)) for r in recs)
    accepted = sum(int(r.get("det_accepted", 0)) for r in recs)
    skipped = sum(int(r.get("det_skipped", 0)) for r in recs)
    props = sum(int(r.get("det_proposals", 0)) for r in recs)
    return {
        "games": n,
        "win": sum(s_score(r) for r in recs) / n,
        "searched": searched,
        "searched_per_game": searched / n,
        "override_rate": sum(int(r.get("n_override", 0)) for r in recs) / max(1, searched),
        "sec_per_search": sum(float(r.get("search_s", 0.0)) for r in recs) / max(1, searched),
        "accepted_per_search": accepted / max(1, searched),
        "accept_per_proposal": accepted / max(1, props),
        "skip_share": skipped / max(1, searched + skipped),
        # G2 amendment 3: n_searched excludes decisions the trigger chose but no world served (det_skipped), so the
        # trigger's own share and rate count them back in
        "triggered_per_game": (searched + skipped) / n,
        "s1_share": (searched + skipped) / max(1, searched + skipped + s1_skip),
        "turns": statistics.mean(r.get("turns", 0) for r in recs),
    }


BELIEF_SKIP_MAX = float(os.environ.get("BELIEF_SKIP_MAX", 0.35))  # G2 amendment 2: belief-adopt worlds skip 0.227 on a
# spread laptop sample (119 decisions); Determinizer 0.51. G3 registers 0.55 (G2's box skip 0.452: game-level failures)
SEC_MAX = float(os.environ.get("SEC_MAX", 1.5 * E1_SEC))  # G3 registers 100 (G2's rollouts alone 75.7 s/search)


def check(stage: str, m: dict, milestones: int) -> list[str]:
    """The prereg §6 hard checks; returns one message per failure (empty = pass).

    G2 (the internal preregistration): a `raw` stage must search nothing; a `belief` stage must also keep
    its world skip share <= BELIEF_SKIP_MAX (the reason the arm exists).
    """
    bad = []
    if "raw" in stage:
        if m["searched"]:
            bad.append(f"raw arm searched {m['searched']} decisions")
        if m["games"] < milestones:
            bad.append(f"only {m['games']} games (< {milestones})")
        return bad
    if "belief" in stage and m["skip_share"] > BELIEF_SKIP_MAX:
        bad.append(f"belief world skip {m['skip_share']:.3f} > {BELIEF_SKIP_MAX} (laptop 0.227)")
    if m["accepted_per_search"] < 2.0:
        bad.append(f"accepted worlds/search {m['accepted_per_search']:.2f} < 2")
    if not S1_SEARCHED[0] <= m["triggered_per_game"] <= S1_SEARCHED[1]:
        bad.append(f"triggered/game {m['triggered_per_game']:.1f} outside "
                   f"[{S1_SEARCHED[0]:.1f}, {S1_SEARCHED[1]:.1f}] (0.6 x A3's {A3_SEARCHED})")
    if not 0.0 < m["override_rate"] <= 0.8:
        bad.append(f"override rate {m['override_rate']:.3f} is 0 or > 0.8")
    if not S1_BAND[0] <= m["s1_share"] <= S1_BAND[1]:
        bad.append(f"S1 trigger share {m['s1_share']:.3f} outside [{S1_BAND[0]}, {S1_BAND[1]}]")
    if m["sec_per_search"] > SEC_MAX:
        bad.append(f"sec/search {m['sec_per_search']:.1f} > {SEC_MAX:.1f} (default 1.5x E1 guessv {E1_SEC})")
    if m["games"] < milestones:
        bad.append(f"only {m['games']} games (< {milestones})")
    return bad


def line(stage: str, m: dict) -> str:
    return (f"{stage}: n {m['games']} win {m['win']:.3f} searched {m['searched_per_game']:.1f}/game "
            f"override {m['override_rate']:.3f} {m['sec_per_search']:.1f} s/search accepted/search "
            f"{m['accepted_per_search']:.2f} accept/prop {m['accept_per_proposal']:.3f} "
            f"world skip {m['skip_share']:.3f} S1 share {m['s1_share']:.3f} turns {m['turns']:.1f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default=None, help="stage name (`ga-<arm>`)")
    ap.add_argument("--dir", type=Path, default=None, help="that stage's games-*.jsonl dir")
    ap.add_argument("--run", type=Path, default=None, help="run dir for ALERT lines (default: dir/..)")
    ap.add_argument("--milestone", action="store_true", help="the first-milestone check (>= 40 games required)")
    ap.add_argument("--cross", type=Path, default=None,
                    help="also/only compare every ga-* arm of this wsp dir (laptop, after the pull)")
    a = ap.parse_args()
    if a.cross is None and (a.stage is None or a.dir is None):
        ap.error("give --stage + --dir, or --cross <wsp dir>")
    if a.cross is not None:
        arms = {}
        for d in sorted(a.cross.glob("ga-*")):
            recs = load(d) if d.is_dir() else []
            if recs:
                arms[d.name] = metrics(recs)
        if not arms:
            print("ALERT g1_checks: no arm games under", a.cross, flush=True)
            return 3
        print(f"CROSS {len(arms)} arms:", flush=True)
        for name, m in arms.items():
            print(line(name, m), flush=True)
        if len(arms) == 2:
            low = min(arms, key=lambda k: arms[k]["skip_share"])
            print(f"CROSS {low} skips least ({arms[low]['skip_share']:.3f})", flush=True)
        return 0
    recs = load(a.dir)
    run = a.run or a.dir.parent
    milestones = 40 if a.milestone else 1
    if not recs:
        msg = f"{a.stage}: no complete games in {a.dir} yet"
        print(msg, flush=True)
        return 0 if a.milestone else 3
    m = metrics(recs)
    print(("MILESTONE " if a.milestone else "STAGE ") + line(a.stage, m), flush=True)
    bad = check(a.stage, m, milestones)
    with (run / "ALERT").open("a") as f:
        for b in bad:
            print(f"ALERT g1_checks: {a.stage}: {b}", flush=True)
            f.write(f"g1_checks: {a.stage}: {b}\n")
    if bad:
        print(f"ALERT g1_checks: {a.stage}: {len(bad)} prereg check(s) failed; stop and fix before reading the arm",
              flush=True)
    else:
        print(f"OK g1_checks: {a.stage}: all prereg checks pass", flush=True)
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
