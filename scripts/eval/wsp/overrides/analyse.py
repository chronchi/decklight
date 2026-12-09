"""Search-as-judge analysis (wsp A3): overrides, decisive labels, contexts, replication and metric agreement.

Reads `search_match.py` games (one JSON line per game, `search` = the searched decisions with per-candidate
per-sample rollout scores) and, optionally, the `replicate_overrides.py` output on the same games. For every searched
decision it computes the override (chosen != played), the paired z of chosen - played over the shared sample worlds,
whether the chosen candidate is a duplicate of the pick (same kind and code, a different zone/copy), decisive =
z >= 3 and not duplicate, and the context rebuilt by replaying the game to that decision with the divergence agent's
key names (window, kb, seat first/second, phase, chain bucket, n_hand/n_field bins; see
scripts/eval/wsp/divergence/join_cluster.py and profile.py).

Answers the pre-registration (kept internally):
  Q1 replication share of decisive overrides (`--repl`);
  Q2 recurring cells and the within-game permutation control;
  Q3 the share of decisive overrides in each passing metric's windows that move the pick the way the metric says is
     better, with the mapping written out in the report;
  Q4 per-context override rates and directions (cells.tsv, joinable with the divergence clusters).

    PYTHONPATH=src taskset -c 0-1 nice -n 10 .venv/bin/python -u scripts/eval/wsp/overrides/analyse.py \
        runs/full-r1-20261030-1609/full_r1 --out runs/wsp-overrides/full-r1 [--repl DIR] [--max-games N]

CPU only (engine replay). Prints i/N progress. Exit 3 on 0 searched decisions, missing required fields in the games,
or fewer than `--min-decisive` decisive overrides (the report is still written first).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import decklight

decklight.__path__.append(str(ROOT.parent / "ygo-zero/src/decklight"))  # built extensions live in the main checkout

# --- the divergence agent's context keys (scripts/eval/wsp/divergence/join_cluster.py + profile.py) ---------------
CHAIN, IDLE, BATTLE, SELECT_CARD, SELECT_UNSELECT = 0x10, 0xB, 0xA, 0xF, 0x1A
HAND = 0x2
PLAYS = {"activate", "summon", "spsummon"}
KNAMES = ["k=0", "k=1", "k=2-3", "k=4-7", "k8+"]
PHASE = {1: "draw", 2: "standby", 4: "main1", 8: "battle", 0x10: "main2", 0x20: "end"}


def kbucket(k: int) -> str:
    return KNAMES[0] if k == 0 else KNAMES[1] if k == 1 else KNAMES[2] if k <= 3 else KNAMES[3] if k <= 7 else KNAMES[4]


def window(msg: int, seat: int, tp: int, opts: list) -> str:
    own = seat == tp
    if msg == CHAIN:
        hand = any(o[0] == "activate" and o[2] == HAND for o in opts)
        if not own:
            return "handtrap" if hand else "opp_chain"
        return "own_chain"
    if msg == IDLE and own:
        return "own_main"
    if msg == BATTLE and own:
        return "battle"
    if msg in (SELECT_CARD, SELECT_UNSELECT):
        return "select"
    if msg in (0xC, 0xD, 0xE):
        return "yesno"
    return "other"


def cbucket(chain: int) -> str:
    return "c0" if chain == 0 else "c1" if chain == 1 else "c2-3" if chain <= 3 else "c4+"


def nbin(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2+"


def cell_of(r: dict) -> tuple:
    """The joinable context cell (same key names as the divergence agent)."""
    return (r["window"], r["kb"], "first" if int(r["seat"]) == int(r["first"]) else "second",
            PHASE.get(int(r["phase"]), f"ph{r['phase']}"), cbucket(int(r["chain"])), r["n_hand"], r["n_field"])


def opts_of(obs) -> list[tuple[str, int, int]]:
    """Legal options in index order: (kind name, code, location). CppEnv puts the legal options first."""
    from decklight.engine.actions import Kind

    n = int(obs["action_mask"].sum())
    return [(Kind(int(r[0])).name.lower(), int(r[2]), int(r[7])) for r in obs["actions"][:n]]


def gap_z(a: list[float], b: list[float]) -> tuple[float, float]:
    """Paired mean(a - b) and z over the shared sample worlds (search_override_se.py's gap_se)."""
    d = [x - y for x, y in zip(a, b, strict=True)]
    if len(d) < 2:
        return float("nan"), float("-inf")
    m = st.mean(d)
    sd = st.stdev(d)
    return m, (m / (sd / len(d) ** 0.5) if sd > 1e-9 else (99.0 if m > 0 else (-99.0 if m < 0 else 0.0)))


def load_games(path: Path) -> list[dict]:
    files = sorted(path.glob("games-*.jsonl")) if path.is_dir() else [path]
    if not files:
        files = sorted(path.glob("**/games-*.jsonl"))
    if not files:
        print(f"ALERT analyse: no games-*.jsonl under {path}", flush=True)
        raise SystemExit(3)
    out = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def load_repl(path: Path | None) -> dict[tuple[str, int], dict]:
    """(game_idx, k) -> replication row (replicate_overrides.py output)."""
    if path is None:
        return {}
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out = {}
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r or "k" not in r or "game_idx" not in r:
                continue
            out[(str(r["game_idx"]), int(r["k"]))] = r
    return out


def fetch_texts() -> dict[int, str]:
    try:
        from decklight.cards.embed import card_texts

        return {c: (txt or "").lower() for c, (_nm, txt) in card_texts().items()}
    except Exception as e:  # noqa: BLE001 - reported, not fatal: the fetch metric then reports n/a
        print(f"ALERT analyse: card texts unavailable ({e}); the cards-fetched mapping is skipped", flush=True)
        return {}


FETCH_RE = r"add[^.]{0,90}from your (?:main )?deck[^.]{0,40}to your hand"


def is_fetch(code: int, texts: dict[int, str]) -> bool:
    import re

    return bool(code and re.search(FETCH_RE, texts.get(int(code), "")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", type=Path, help="search_match games dir (games-*.jsonl), or a file")
    ap.add_argument("--repl", type=Path, default=None, help="replicate_overrides output (dir or jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--deck-dir", type=Path, default=None, help="override the deck search dirs")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--z", type=float, default=3.0, help="decisive threshold on the paired z")
    ap.add_argument("--min-decisive", type=int, default=1)
    ap.add_argument("--perms", type=int, default=200, help="within-game permutations for the Q2 control")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repl-decisive-min", type=int, default=40)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    from decklight.analysis.events import deck_path
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine

    def deck(name: str):
        return load_ydk(a.deck_dir / f"{name}.ydk") if a.deck_dir else load_ydk(deck_path(name))

    recs = load_games(a.games)
    if a.max_games:
        recs = recs[: a.max_games]
    repl = load_repl(a.repl)
    engine = Engine()
    texts = fetch_texts()
    rows, missing, skipped = [], Counter(), []
    n_games = 0
    for gi, rec in enumerate(recs):
        entries = {int(e["k"]): e for e in rec.get("search", []) if "k" in e}
        if not entries:
            continue
        for key in ("decks", "seed", "choices", "s_seat"):
            if key not in rec:
                print(f"ALERT analyse: game {gi} missing field {key}", flush=True)
                return 3
        n_before = len(rows)
        try:
            cfg = DuelConfig(deck(rec["decks"][0]), deck(rec["decks"][1]), seed=int(rec["seed"]))
            env = CppEnv(engine, cfg, rec.get("auto_single", True))
            obs = env.reset()
            plays: Counter = Counter()
            n_games += 1
            for k, c in enumerate(rec["choices"]):
                if obs is None:
                    break
                seat, gl = int(env.player), obs["global"]
                turn, tp = int(gl[2]), (int(env.player) if gl[5] else 1 - int(env.player))
                first = seat if int(gl[4]) else 1 - seat
                phase, chain, msg = int(gl[3]), int(gl[20]), int(gl[21])
                o = opts_of(obs)
                e = entries.get(k)
                if e is not None:
                    ok = all(x in e for x in ("chosen", "played", "cands", "samples"))
                    if not ok:
                        print(f"ALERT analyse: game {rec.get('game_idx')} k {k} missing chosen/played/cands/samples",
                              flush=True)
                        return 3
                    ch, pl = int(e["chosen"]), int(e["played"])
                    ci, pi = (e["cands"].index(ch) if ch in e["cands"] else None), (e["cands"].index(pl) if pl in e["cands"] else None)  # fmt: skip
                    if ci is None or pi is None or ch >= len(o) or pl >= len(o):
                        missing["bad_candidate_index"] += 1
                    else:
                        samples = e.get("samples") or []
                        gapl = None
                        if len(samples) > max(ci, pi):
                            gap, z = gap_z([float(x) for x in samples[ci]], [float(x) for x in samples[pi]])
                        else:
                            missing["no_samples"] += 1
                            gap, z = float("nan"), float("-inf")
                        pk, ck = o[pl], o[ch]
                        dup = pk[0] == ck[0] and pk[1] == ck[1]
                        override = ch != pl
                        decisive = override and z >= a.z and not dup
                        rk = (str(rec.get("game_idx")), k)
                        rep = repl.get(rk)
                        rows.append({
                            "game": rec.get("game_idx"), "seed": rec.get("seed"), "s_seat": int(rec["s_seat"]),
                            "deck": rec["decks"][int(rec["s_seat"])], "opp_deck": rec["decks"][1 - int(rec["s_seat"])],
                            "k": k, "turn": turn, "seat": seat, "first": first, "phase": phase, "chain": chain,
                            "msg": msg, "window": window(msg, seat, tp, o), "kb": kbucket(plays[(turn, tp)]),
                            "k_plays": plays[(turn, tp)],
                            "k_opp": plays[(turn, 1 - tp)],
                            "n_opts": len(o), "n_hand": nbin(sum(1 for x in o if x[2] == HAND)),
                            "n_field": nbin(sum(1 for x in o if x[2] not in (0, HAND))),
                            "kind": e.get("kind"), "picked_kind": pk[0], "chosen_kind": ck[0],
                            "picked_code": pk[1], "chosen_code": ck[1], "dup": dup, "override": override,
                            "gap": gap, "z": z, "decisive": decisive,
                            "chosen_is_fetch": is_fetch(ck[1], texts), "picked_is_fetch": is_fetch(pk[1], texts),
                            "repl": rep is not None, "holds": bool(rep["holds"]) if rep else None,
                            "repl_sig": bool(rep.get("sig")) if rep else None,
                        })
                kind = o[int(c)][0] if int(c) < len(o) else "?"
                if seat == tp and kind in PLAYS:
                    plays[(turn, tp)] += 1
                obs = env.step(int(c))
        except (IndexError, RuntimeError, ValueError) as e:  # replay desync (old games vs today's scripts)
            del rows[n_before:]
            skipped.append({"game": rec.get("game_idx"), "error": f"{type(e).__name__}: {e}"})
            print(f"  skip game {rec.get('game_idx')} (desync: {type(e).__name__}: {e})", flush=True)
        if (gi + 1) % 10 == 0 or gi + 1 == len(recs):
            print(f"{gi + 1}/{len(recs)} games, {len(rows)} searched decisions, {len(skipped)} skipped", flush=True)
    attempted = n_games + len(skipped)
    desync_share = len(skipped) / attempted if attempted else 0.0
    if desync_share > 0.20:
        print(f"ALERT analyse: {len(skipped)}/{attempted} games desynced ({desync_share:.1%} > 20%)", flush=True)
    if not rows:
        print(f"ALERT analyse: 0 searched decisions in {a.games}", flush=True)
        return 3

    n_search = len(rows)
    over = [r for r in rows if r["override"]]
    dec = [r for r in over if r["decisive"]]
    dec_repl = [r for r in dec if r["repl"]]
    decided_repl = [r for r in over if r["repl"]]
    dup_drop = sum(1 for r in over if r["dup"] and r["z"] >= a.z)
    print(f"searched {n_search}, overrides {len(over)} ({len(over) / n_search:.1%}), decisive {len(dec)} "
          f"(dup z>=3 dropped {dup_drop}), replicated overrides {len(decided_repl)} (decisive {len(dec_repl)})",
          flush=True)
    if len(dec) < a.min_decisive:
        print(f"ALERT analyse: only {len(dec)} decisive overrides", flush=True)

    # ---- Q1: replication ------------------------------------------------------------------------------------
    share_holds = sum(r["holds"] for r in dec_repl) / len(dec_repl) if dec_repl else float("nan")
    q1 = {"n_decisive_replicated": len(dec_repl), "share_holds": share_holds,
          "coverage_of_decisive": len(dec_repl) / len(dec) if dec else 0.0,
          "n_overrides_replicated": len(decided_repl),
          "share_holds_all_replicated_overrides": (sum(r["holds"] for r in decided_repl) / len(decided_repl)
                                                   if decided_repl else float("nan"))}  # fmt: skip

    # ---- Q2: recurring cells + within-game permutation control ----------------------------------------------
    cell = cell_of

    def direction(r: dict) -> str:
        return f"{r['picked_kind']}->{r['chosen_kind']}"

    def recurring(items: list[dict], keyfn=None, check_dir: bool = True) -> tuple[set, dict]:
        kf = keyfn or cell
        gds, decks, dirs = defaultdict(set), defaultdict(set), defaultdict(Counter)
        for r in items:
            c = kf(r)
            gds[c].add(str(r["game"]))
            decks[c].add(r["deck"])
            dirs[c][direction(r)] += 1
        rec = {c for c in gds if len(gds[c]) >= 5 and len(decks[c]) >= 3
               and (not check_dir or max(dirs[c].values()) / sum(dirs[c].values()) >= 0.75)}  # fmt: skip
        return rec, dirs

    # sensitivity: the divergence cluster granularities (direction is part of the key there)
    sens = {
        "window+kb+direction": lambda r: (r["window"], r["kb"], direction(r)),
        "window+kb+seat+direction": lambda r: (r["window"], r["kb"],
                                               "first" if int(r["seat"]) == int(r["first"]) else "second",
                                               direction(r)),  # fmt: skip
    }

    rec_cells, cell_dirs = recurring(dec)
    in_rec = [r for r in dec_repl if cell(r) in rec_cells]
    share_rec = len(in_rec) / len(dec_repl) if dec_repl else float("nan")
    share_rec_all = sum(1 for r in dec if cell(r) in rec_cells) / len(dec) if dec else float("nan")

    # control: move each decisive override (with its direction) to another searched decision of the same game
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_game[str(r["game"])].append(r)
    dec_by_game: dict[str, list[dict]] = defaultdict(list)
    for r in dec:
        dec_by_game[str(r["game"])].append(r)
    rng = random.Random(a.seed)
    sens_out = {nm: {"n_cells": len(recurring(dec, kf)[0]),
                     "share_all": (sum(1 for r in dec if kf(r) in recurring(dec, kf)[0]) / len(dec)),
                     "ctrl": []} for nm, kf in sens.items()}  # fmt: skip
    ctrl, ctrl_all = [], []
    for _ in range(a.perms if dec else 0):
        moved = []
        for g, items in dec_by_game.items():
            slots = by_game[g]
            pick = rng.sample(range(len(slots)), len(items))
            for r, j in zip(items, pick):
                moved.append({**r, "window": slots[j]["window"], "kb": slots[j]["kb"], "seat": slots[j]["seat"],
                              "first": slots[j]["first"], "phase": slots[j]["phase"], "chain": slots[j]["chain"],
                              "n_hand": slots[j]["n_hand"], "n_field": slots[j]["n_field"]})  # fmt: skip
        rc, _ = recurring(moved)
        ctrl_all.append(sum(1 for r in dec if cell(r) in rc) / len(dec))
        if dec_repl:
            ctrl.append(sum(1 for r in dec_repl if cell(r) in rc) / len(dec_repl))
        for nm, kf in sens.items():
            rcs, _ = recurring(moved, kf, check_dir=False)
            sens_out[nm]["ctrl"].append(sum(1 for r in dec if kf(r) in rcs) / len(dec))
    for nm, v in sens_out.items():
        v["control"] = st.mean(v["ctrl"]) if v["ctrl"] else float("nan")
        v["control_sd"] = st.pstdev(v["ctrl"]) if len(v["ctrl"]) > 1 else float("nan")
        v["ratio"] = v["share_all"] / v["control"] if v["control"] and v["control"] > 0 else float("nan")
        del v["ctrl"]
    ctrl_m = st.mean(ctrl) if ctrl else float("nan")
    ctrl_sd = st.pstdev(ctrl) if len(ctrl) > 1 else float("nan")
    ctrl_all_m = st.mean(ctrl_all) if ctrl_all else float("nan")
    ctrl_all_sd = st.pstdev(ctrl_all) if len(ctrl_all) > 1 else float("nan")
    too_few = len(dec_repl) < a.repl_decisive_min
    patterned = (not too_few) and share_rec >= 0.30 and share_rec >= 2 * ctrl_m
    q2 = {"n_decisive": len(dec), "n_cells": len({cell(r) for r in dec}), "n_recurring_cells": len(rec_cells),
          "share_replicated_decisive_in_recurring": share_rec, "control_share": ctrl_m, "control_sd": ctrl_sd,
          "share_all_decisive_in_recurring": share_rec_all, "control_all": ctrl_all_m,
          "control_all_sd": ctrl_all_sd,
          "ratio": (share_rec / ctrl_m if ctrl_m and ctrl_m > 0 else float("nan")),
          "ratio_all": (share_rec_all / ctrl_all_m if ctrl_all_m and ctrl_all_m > 0 else float("nan")),
          "perms": len(ctrl), "perms_all": len(ctrl_all),
          "too_few": too_few, "verdict": ("too few: no verdict" if too_few else
                                          "patterned" if patterned else "not patterned")}  # fmt: skip

    # ---- Q3: metric mappings --------------------------------------------------------------------------------
    def moves(r: dict) -> str:
        a_, b_ = r["picked_kind"], r["chosen_kind"]
        if a_ in ("pass", "no", "finish", "cancel") and b_ == "activate":
            return "activate"
        if a_ == "activate" and b_ in ("pass", "no", "finish", "cancel"):
            return "pass"
        if a_ in ("to_end",) and b_ in ("attack", "to_battle"):
            return "attack"
        if a_ == "attack" and b_ in ("to_end", "to_main2"):
            return "stop_attack"
        if not r["picked_is_fetch"] and r["chosen_is_fetch"]:
            return "fetch"
        return "other"

    PASSIVE = ("pass", "no", "finish", "cancel")
    ATTACKS = ("attack", "to_battle")

    def cls_activate(r: dict) -> str:
        a_, b_ = r["picked_kind"], r["chosen_kind"]
        if a_ in PASSIVE and b_ == "activate":
            return "better"
        if a_ == "activate" and b_ in PASSIVE:
            return "opposite"
        return "neutral"

    def cls_fetch(r: dict) -> str:
        if not r["picked_is_fetch"] and r["chosen_is_fetch"]:
            return "better"
        if r["picked_is_fetch"] and not r["chosen_is_fetch"]:
            return "opposite"
        return "neutral"

    def cls_damage(r: dict) -> str:
        a_, b_ = r["picked_kind"], r["chosen_kind"]
        if a_ in ("to_end", "pass") and b_ in ATTACKS:
            return "better"
        if a_ in ATTACKS and b_ in ("to_end", "to_main2", "pass"):
            return "opposite"
        return "neutral"

    metrics = [
        ("interrupt effect", "opp-turn chain (chain>=1): pass/no -> activate",
         lambda r: r["window"] in ("opp_chain", "handtrap") and r["chain"] >= 1, cls_activate),
        ("opp-turn chain activation", "opp-turn chain window: pass/no -> activate",
         lambda r: r["window"] in ("opp_chain", "handtrap"), cls_activate),
        ("hand-trap timing k>=1", "handtrap window with k>=1: pass/no -> activate",
         lambda r: r["window"] == "handtrap" and r["k_plays"] >= 1, cls_activate),
        ("cards fetched per turn", "own main/chain: not-a-fetch -> fetch",
         lambda r: r["window"] in ("own_main", "own_chain"), cls_fetch),
        ("damage per turn", "battle or own main: to_end/pass -> attack/to_battle",
         lambda r: r["window"] in ("battle", "own_main"), cls_damage),
    ]  # fmt: skip
    q3 = []
    for name, mapping, pred, cls in metrics:
        sub = [r for r in dec if pred(r)]
        good = sum(1 for r in sub if cls(r) == "better")
        opp = sum(1 for r in sub if cls(r) == "opposite")
        subr = [r for r in dec_repl if pred(r)]
        goodr = sum(1 for r in subr if cls(r) == "better")
        q3.append({"metric": name, "mapping": mapping, "n": len(sub), "better": good, "opposite": opp,
                   "neutral": len(sub) - good - opp, "share": good / len(sub) if sub else float("nan"),
                   "directional_share": good / (good + opp) if good + opp else float("nan"),
                   "n_replicated": len(subr), "share_replicated": goodr / len(subr) if subr else float("nan")})
    for m in q3:
        m["verdict"] = ("n/a (no decisions)" if m["n"] == 0 else "pass" if m["share"] >= 0.65
                        else "disagree" if m["share"] <= 0.35 else "no verdict")  # fmt: skip

    # ---- outputs ---------------------------------------------------------------------------------------------
    hdr = ["game", "k", "turn", "seat", "first", "window", "kb", "phase", "chain", "k_plays", "k_opp", "n_hand",
           "n_field", "n_opts", "picked_kind", "chosen_kind", "picked_code", "chosen_code", "dup", "override",
           "gap", "z", "decisive", "repl", "holds", "moves"]
    with gzip.open(a.out / "decisions.tsv.gz", "wt") as f:
        f.write("\t".join(hdr) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in [
                r["game"], r["k"], r["turn"], r["seat"], r["first"], r["window"], r["kb"], r["phase"], r["chain"],
                r["k_plays"], r["k_opp"], r["n_hand"], r["n_field"], r["n_opts"], r["picked_kind"], r["chosen_kind"],
                r["picked_code"], r["chosen_code"], int(r["dup"]), int(r["override"]),
                "" if not math.isfinite(r["gap"]) else round(r["gap"], 4),
                "" if not math.isfinite(r["z"]) else round(r["z"], 3), int(r["decisive"]), int(r["repl"]),
                "" if r["holds"] is None else int(r["holds"]), moves(r)]) + "\n")  # fmt: skip
    cells = defaultdict(lambda: {"n": 0, "over": 0, "dec": 0, "rep": 0, "holds": 0})
    for r in rows:
        c = cell(r)
        x = cells[("*", c)]
        x["n"] += 1
        x["over"] += int(r["override"])
        x["dec"] += int(r["decisive"])
        x["rep"] += int(bool(r["repl"]) and r["decisive"])
        x["holds"] += int(bool(r["holds"])) if r["decisive"] else 0
        if r["override"]:  # direction rows count overrides only
            y = cells[("dir", c + (direction(r),))]
            y["n"] += 1
            y["over"] += 1
            y["dec"] += int(r["decisive"])
            y["rep"] += int(bool(r["repl"]) and r["decisive"])
            y["holds"] += int(bool(r["holds"])) if r["decisive"] else 0
    with (a.out / "cells.tsv").open("w") as f:
        f.write("kind\twindow\tkb\tseat\tphase\tchain\tn_hand\tn_field\tdirection\tn\toverrides\tdecisive\t"
                "replicated_decisive\treplicated_hold\trate\tdecisive_rate\tcell_recurring\n")  # fmt: skip
        for (tag, c), x in sorted(cells.items(), key=lambda kv: -kv[1]["dec"]):
            f.write("\t".join(str(v) for v in [
                tag, *c, round(x["over"] / x["n"], 4) if x["n"] else 0,
                round(x["dec"] / x["over"], 4) if x["over"] else 0, int(c[:7] in rec_cells)]) + "\n")  # fmt: skip
    top_dec = sorted(rec_cells, key=lambda c: -sum(1 for r in dec if cell(r) == c))
    top_cells = []
    for c in top_dec[:20]:
        n = sum(1 for r in dec if cell(r) == c)
        g = len({str(r["game"]) for r in dec if cell(r) == c})
        d = len({r["deck"] for r in dec if cell(r) == c})
        top = cell_dirs[c].most_common(1)[0]
        codes = Counter(f"{r['picked_kind']}:{r['picked_code']}->{r['chosen_kind']}:{r['chosen_code']}"
                        for r in dec if cell(r) == c)
        pair, cnt = codes.most_common(1)[0]
        top_cells.append({"cell": c, "n_decisive": n, "games": g, "decks": d, "direction": top[0],
                          "dir_share": round(top[1] / n, 3), "codes": f"{pair} ({cnt}/{n})"})

    # ---- report ----------------------------------------------------------------------------------------------
    L = []
    L.append(f"# Search-as-judge analysis — {a.games}")
    L.append("")
    L.append(f"Games {n_games}, searched decisions {n_search}, overrides {len(over)} "
             f"({len(over) / n_search:.1%}), decisive (z >= {a.z:g}, duplicate candidates dropped) {len(dec)}; "
             f"duplicates at z >= {a.z:g} dropped: {dup_drop}. Replication rows joined: {len(repl)}; "
             f"overrides in the replication sample: {len(decided_repl)} (decisive {len(dec_repl)}, "
             f"{q1['coverage_of_decisive']:.1%} of decisive). Replay desyncs skipped: {len(skipped)}/{attempted} "
             f"games ({desync_share:.1%}).")
    if missing:
        L.append(f"Missing/ill-formed entries skipped: {dict(missing)}.")
    if skipped:
        L.append("Skipped games (replay desync, old card scripts vs today): "
                 + ", ".join(str(x["game"]) for x in skipped[:40]) + (" ..." if len(skipped) > 40 else ""))
    L.append("")
    L.append("## Q1 — is the search's judgement reliable here?")
    L.append(f"- Replication sign holds on **{q1['share_holds']:.3f}** of {len(dec_repl)} replicated decisive "
             f"overrides (gate 0.85: {'PASS' if q1['share_holds'] >= 0.85 else 'FAIL' if dec_repl else 'no data'}). "
             f"All replicated overrides: {q1['share_holds_all_replicated_overrides']:.3f} of "
             f"{len(decided_repl)}.")  # fmt: skip
    L.append("")
    L.append("## Q2 — do decisive overrides form repeatable patterns?")
    L.append(f"- {len(dec)} decisive overrides in {q2['n_cells']} context cells; **{len(rec_cells)} recurring cells** "
             f"(>= 5 games, >= 3 decks, >= 75% one picked->chosen kind).")
    L.append(f"- Share of the {len(dec_repl)} replicated decisive overrides in recurring cells: "
             f"**{q2['share_replicated_decisive_in_recurring']:.3f}**; within-game permutation control "
             f"{q2['control_share']:.3f} +- {q2['control_sd']:.3f} over {q2['perms']} permutations; ratio "
             f"{q2['ratio']:.2f}x.")  # fmt: skip
    L.append(f"- Descriptive on all decisive overrides (no replication needed): "
             f"**{q2['share_all_decisive_in_recurring']:.3f}** in recurring cells, control "
             f"{q2['control_all']:.3f} +- {q2['control_all_sd']:.3f} over {q2['perms_all']} permutations, "
             f"{q2['ratio_all']:.2f}x.")
    L.append(f"- Verdict: **{q2['verdict']}**"
             + (" (fewer than 40 replicated decisive overrides: the pre-registered 'too few: no verdict')."
                if too_few else " (patterned = share >= 0.30 and >= 2x control)."))
    L.append("- Sensitivity at the divergence cluster granularities (direction part of the key; same 5 games / 3 "
             "decks rule): " + "; ".join(
                 f"{nm}: {v['n_cells']} cells, all-decisive share {v['share_all']:.3f} vs control "
                 f"{v['control']:.3f} +- {v['control_sd']:.3f} ({v['ratio']:.1f}x)"
                 for nm, v in sens_out.items()) + ".")
    if top_cells:
        L.append("")
        L.append("| recurring cell (window, kb, seat, phase, chain, hand, field) | decisive | games | decks | direction | share | most common kind:code -> kind:code |")
        L.append("|---|---|---|---|---|---|---|")
        for t in top_cells[:10]:
            c = t["cell"]
            L.append(f"| {' / '.join(str(x) for x in c)} | {t['n_decisive']} | {t['games']} | {t['decks']} | "
                     f"{t['direction']} | {t['dir_share']:.2f} | {t['codes']} |")
    L.append("")
    L.append("## Q3 — do the metrics agree with the search?")
    L.append("| metric | mapping implemented | n decisive | better | opposite | neutral | share better | directional share | replicated n / share | verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m in q3:
        sr = f"{m['n_replicated']} / {m['share_replicated']:.2f}" if m["n_replicated"] else "0 / n/a"
        L.append(f"| {m['metric']} | {m['mapping']} | {m['n']} | {m['better']} | {m['opposite']} | "
                 f"{m['neutral']} | {m['share']:.2f} | {m['directional_share']:.2f} | {sr} | {m['verdict']} |")
    L.append("")
    L.append("## Q4 — per-context rates and directions (for joining the divergence clusters)")
    L.append("`cells.tsv` has one row per context cell (`kind=*`) and per context x picked->chosen direction "
             "(`kind=dir`), with n, override rate, decisive rate, replicated count and hold count. The 15 cells with "
             "the most decisive overrides:")
    L.append("")
    L.append("| window | kb | seat | phase | chain | hand | field | n | overrides | decisive | top direction |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    by_dec = Counter({cell(r): 0 for r in rows})
    by_dec.update(cell(r) for r in dec)
    for c, n in by_dec.most_common(15):
        if not n:
            continue
        x = cells[("*", c)]
        d = cell_dirs.get(c, Counter()).most_common(1)
        L.append(f"| {' | '.join(str(z) for z in c)} | {x['n']} | {x['over']} ({x['over'] / x['n']:.1%}) | {n} | "
                 f"{d[0][0] if d else '-'} |")
    L.append("")
    L.append("## Definitions and caveats")
    L.append("- Override: `chosen != played` in the search log. Paired z: mean(chosen - played) over the shared "
             "per-sample rollout scores / (sd/sqrt(n)). Duplicate candidate: same kind and code as the pick (only a "
             "zone/copy differs), dropped from decisive.")
    L.append("- Context keys are the divergence agent's: window (`own_main`, `battle`, `opp_chain`, `own_chain`, "
             "`handtrap` = opponent turn with a hand activation offered, `select`, `yesno`, `other`), kb "
             "(`k=0`, `k=1`, `k=2-3`, `k=4-7`, `k8+`), seat (`first`/`second`), phase names as profile.py, chain "
             "(`c0`, `c1`, `c2-3`, `c4+`), hand/field option bins (`0`, `1`, `2+`). `k_plays` is the turn player's "
             "plays before the window (the divergence k); `k_opp` is the searcher's opponent's plays (0 on own turn).")
    L.append("- Q3 mappings: cards-fetched = the chosen card's text matches "
             f"`{FETCH_RE}` (case-insensitive); damage = to_end -> attack/to_battle; the other three are "
             "pass/no -> activate in their windows. 'Share better' = better / all decisive in the window; "
             "'directional share' excludes neutral moves. Gate from the pre-registration: >= 0.65 pass, <= 0.35 "
             "disagree.")
    L.append("- Q2 recurring cells are defined from ALL decisive overrides; the share and its control are computed on "
             "the replicated decisive subset. The control moves each decisive override (with its direction) to a "
             "random searched decision of the same game, then rebuilds the recurring-cell set.")
    L.append("- The v bin of the pre-registration is not available without a value model pass and is omitted.")
    (a.out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    if desync_share > 0.20:
        return 3
    if len(dec) < a.min_decisive:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
